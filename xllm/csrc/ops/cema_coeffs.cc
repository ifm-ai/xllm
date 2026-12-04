#include "ops/cema_coeffs.h"

namespace xllm {
namespace ops {

std::tuple<torch::Tensor, torch::Tensor> CEMACoeffsFwd(const torch::Tensor& alpha,
                                                       const torch::Tensor& delta,
                                                       const torch::Tensor& theta) {
  return CEMACoeffsCUDAFwd(alpha, delta, theta);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> CEMACoeffsBwd(
    const torch::Tensor& p_grad, const torch::Tensor& q_grad, const torch::Tensor& alpha,
    const torch::Tensor& delta, const torch::Tensor& theta) {
  return CEMACoeffsCUDABwd(p_grad, q_grad, alpha, delta, theta);
}

void DefineCEMACoeffsOp(py::module& m) {
  m.def("cema_coeffs_fwd", &CEMACoeffsFwd, "CEMA coefficients p and q")
      .def("cema_coeffs_bwd", &CEMACoeffsBwd, "CEMA coefficients backward");
}

}  // namespace ops
}  // namespace xllm
