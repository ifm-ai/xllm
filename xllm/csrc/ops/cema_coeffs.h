#pragma once

#include <torch/torch.h>

#include <tuple>

#include "utils.h"

namespace xllm {
namespace ops {

// The CEMA coefficients p = sigmoid(alpha) and
// q = polar(1 - p * sigmoid(delta), (n + 1) * sigmoid(theta) * 2 pi / N) of float32
// alpha, delta [D, N] and theta [D], computed in double.
std::tuple<torch::Tensor, torch::Tensor> CEMACoeffsFwd(const torch::Tensor& alpha,
                                                       const torch::Tensor& delta,
                                                       const torch::Tensor& theta);

std::tuple<torch::Tensor, torch::Tensor> CEMACoeffsCUDAFwd(const torch::Tensor& alpha,
                                                           const torch::Tensor& delta,
                                                           const torch::Tensor& theta);

// Gradients of alpha, delta and theta from those of p and q.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> CEMACoeffsBwd(
    const torch::Tensor& p_grad, const torch::Tensor& q_grad, const torch::Tensor& alpha,
    const torch::Tensor& delta, const torch::Tensor& theta);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> CEMACoeffsCUDABwd(
    const torch::Tensor& p_grad, const torch::Tensor& q_grad, const torch::Tensor& alpha,
    const torch::Tensor& delta, const torch::Tensor& theta);

void DefineCEMACoeffsOp(py::module& m);

}  // namespace ops
}  // namespace xllm
