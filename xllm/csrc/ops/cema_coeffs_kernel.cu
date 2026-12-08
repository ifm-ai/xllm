#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/MaybeOwned.h>
#include <torch/torch.h>

#include <cmath>
#include <tuple>

#include "cuda_utils.cuh"
#include "ops/cema_coeffs.h"

namespace xllm {
namespace ops {

namespace {

constexpr int kNumThreads = 128;

__device__ __forceinline__ double Sigmoid(double v) { return 1.0 / (1.0 + exp(-v)); }

// One thread per (d, n).
__global__ void __launch_bounds__(kNumThreads) CEMACoeffsFwdKernel(
    int64_t D, int64_t N, const float* __restrict__ alpha, const float* __restrict__ delta,
    const float* __restrict__ theta, float* __restrict__ p, float2* __restrict__ q) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * kNumThreads + threadIdx.x;
  if (i >= D * N) return;
  const int64_t d = i / N;
  const int64_t n = i - d * N;
  const double a = Sigmoid(alpha[i]);
  const double r = 1.0 - a * Sigmoid(delta[i]);
  const double angle = static_cast<double>(n + 1) * Sigmoid(theta[d]) * (2.0 * M_PI / N);
  double s, c;
  sincos(angle, &s, &c);
  p[i] = static_cast<float>(a);
  q[i] = make_float2(static_cast<float>(r * c), static_cast<float>(r * s));
}

// One thread per d. q_grad holds dL/dRe(q) + i dL/dIm(q).
__global__ void __launch_bounds__(kNumThreads) CEMACoeffsBwdKernel(
    int64_t D, int64_t N, const float* __restrict__ p_grad, const float2* __restrict__ q_grad,
    const float* __restrict__ alpha, const float* __restrict__ delta,
    const float* __restrict__ theta, float* __restrict__ alpha_grad,
    float* __restrict__ delta_grad, float* __restrict__ theta_grad) {
  const int64_t d = static_cast<int64_t>(blockIdx.x) * kNumThreads + threadIdx.x;
  if (d >= D) return;
  const double st = Sigmoid(theta[d]);
  const double scale = 2.0 * M_PI / N;
  double angle_grad = 0.0;
  for (int64_t n = 0; n < N; ++n) {
    const int64_t i = d * N + n;
    const double a = Sigmoid(alpha[i]);
    const double e = Sigmoid(delta[i]);
    const double r = 1.0 - a * e;
    double s, c;
    sincos(static_cast<double>(n + 1) * st * scale, &s, &c);
    const float2 g = q_grad[i];
    // q = r e^(i angle).
    const double r_grad = g.x * c + g.y * s;
    angle_grad += (n + 1) * r * (g.y * c - g.x * s);
    alpha_grad[i] = static_cast<float>((p_grad[i] - r_grad * e) * a * (1.0 - a));
    delta_grad[i] = static_cast<float>(-r_grad * a * e * (1.0 - e));
  }
  theta_grad[d] = static_cast<float>(angle_grad * scale * st * (1.0 - st));
}

void CheckParams(const torch::Tensor& alpha, const torch::Tensor& delta,
                 const torch::Tensor& theta) {
  TORCH_CHECK(alpha.is_cuda() && alpha.dim() == 2 && alpha.scalar_type() == at::kFloat,
              "alpha must be a float32 CUDA tensor of shape [D, N]");
  TORCH_CHECK(delta.sizes() == alpha.sizes() && delta.scalar_type() == at::kFloat,
              "delta must match alpha");
  TORCH_CHECK(theta.dim() == 1 && theta.size(0) == alpha.size(0) &&
                  theta.scalar_type() == at::kFloat,
              "theta must be float32 of shape [D]");
}

unsigned Blocks(int64_t n) { return static_cast<unsigned>((n + kNumThreads - 1) / kNumThreads); }

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> CEMACoeffsCUDAFwd(const torch::Tensor& alpha,
                                                           const torch::Tensor& delta,
                                                           const torch::Tensor& theta) {
  CheckParams(alpha, delta, theta);
  const int64_t D = alpha.size(0);
  const int64_t N = alpha.size(1);
  c10::MaybeOwned<torch::Tensor> alpha_c = alpha.expect_contiguous();
  c10::MaybeOwned<torch::Tensor> delta_c = delta.expect_contiguous();
  c10::MaybeOwned<torch::Tensor> theta_c = theta.expect_contiguous();
  torch::Tensor p = torch::empty({D, N}, alpha.options());
  torch::Tensor q = torch::empty({D, N}, alpha.options().dtype(at::kComplexFloat));
  at::cuda::OptionalCUDAGuard guard(at::device_of(alpha));
  CEMACoeffsFwdKernel<<<Blocks(D * N), kNumThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      D, N, alpha_c->const_data_ptr<float>(), delta_c->const_data_ptr<float>(),
      theta_c->const_data_ptr<float>(), p.mutable_data_ptr<float>(),
      reinterpret_cast<float2*>(q.mutable_data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return std::make_tuple(std::move(p), std::move(q));
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> CEMACoeffsCUDABwd(
    const torch::Tensor& p_grad, const torch::Tensor& q_grad, const torch::Tensor& alpha,
    const torch::Tensor& delta, const torch::Tensor& theta) {
  CheckParams(alpha, delta, theta);
  TORCH_CHECK(p_grad.sizes() == alpha.sizes() && p_grad.scalar_type() == at::kFloat,
              "p_grad must be float32 like alpha");
  TORCH_CHECK(q_grad.sizes() == alpha.sizes() && q_grad.scalar_type() == at::kComplexFloat,
              "q_grad must be complex64 with alpha's shape");
  const int64_t D = alpha.size(0);
  const int64_t N = alpha.size(1);
  c10::MaybeOwned<torch::Tensor> pg_c = p_grad.expect_contiguous();
  c10::MaybeOwned<torch::Tensor> qg_c = q_grad.expect_contiguous();
  c10::MaybeOwned<torch::Tensor> alpha_c = alpha.expect_contiguous();
  c10::MaybeOwned<torch::Tensor> delta_c = delta.expect_contiguous();
  c10::MaybeOwned<torch::Tensor> theta_c = theta.expect_contiguous();
  torch::Tensor alpha_grad = torch::empty_like(*alpha_c);
  torch::Tensor delta_grad = torch::empty_like(*alpha_c);
  torch::Tensor theta_grad = torch::empty_like(*theta_c);
  at::cuda::OptionalCUDAGuard guard(at::device_of(alpha));
  CEMACoeffsBwdKernel<<<Blocks(D), kNumThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      D, N, pg_c->const_data_ptr<float>(), reinterpret_cast<const float2*>(qg_c->const_data_ptr()),
      alpha_c->const_data_ptr<float>(), delta_c->const_data_ptr<float>(),
      theta_c->const_data_ptr<float>(), alpha_grad.mutable_data_ptr<float>(),
      delta_grad.mutable_data_ptr<float>(), theta_grad.mutable_data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return std::make_tuple(std::move(alpha_grad), std::move(delta_grad), std::move(theta_grad));
}

}  // namespace ops
}  // namespace xllm
