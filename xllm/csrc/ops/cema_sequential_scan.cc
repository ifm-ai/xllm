#include "ops/cema_sequential_scan.h"

namespace xllm {
namespace ops {

std::tuple<torch::Tensor, torch::Tensor> CEMASequentialScanFwd(
    const torch::Tensor& x, const torch::Tensor& p, const torch::Tensor& q,
    const torch::Tensor& gamma, const c10::optional<torch::Tensor>& bos_mask,
    const c10::optional<torch::Tensor>& h0, bool residual) {
  return CEMASequentialScanCUDAFwd(x, p, q, gamma, bos_mask, h0, residual);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor>
CEMASequentialScanBwd(const torch::Tensor& y_grad,
                      const c10::optional<torch::Tensor>& h_grad,
                      const torch::Tensor& x, const torch::Tensor& p,
                      const torch::Tensor& q, const torch::Tensor& gamma,
                      const c10::optional<torch::Tensor>& bos_mask,
                      const c10::optional<torch::Tensor>& h0, bool residual) {
  return CEMASequentialScanCUDABwd(y_grad, h_grad, x, p, q, gamma, bos_mask, h0, residual);
}

void DefineCEMASequentialScanOp(py::module& m) {
  m.def("cema_sequential_scan_fwd", &CEMASequentialScanFwd,
        "CEMASequentialScan forward on [B, L, D]", py::arg("x"), py::arg("p"), py::arg("q"),
        py::arg("gamma"), py::arg("bos_mask"), py::arg("h0"), py::arg("residual") = false)
      .def("cema_sequential_scan_bwd", &CEMASequentialScanBwd,
           "CEMASequentialScan backward on [B, L, D]", py::arg("y_grad"), py::arg("h_grad"),
           py::arg("x"), py::arg("p"), py::arg("q"), py::arg("gamma"), py::arg("bos_mask"),
           py::arg("h0"), py::arg("residual") = false);
}

}  // namespace ops
}  // namespace xllm
