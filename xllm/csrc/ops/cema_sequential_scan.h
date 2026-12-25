#pragma once

#include <c10/util/Optional.h>
#include <torch/torch.h>

#include <tuple>

#include "utils.h"

namespace xllm {
namespace ops {

// CEMASequentialScan on x, y, y_grad and x_grad of shape [B, L, D]. With residual,
// y = scan(x) + x.
std::tuple<torch::Tensor, torch::Tensor> CEMASequentialScanFwd(
    const torch::Tensor& x, const torch::Tensor& p, const torch::Tensor& q,
    const torch::Tensor& gamma, const c10::optional<torch::Tensor>& bos_mask,
    const c10::optional<torch::Tensor>& h0, bool residual);

std::tuple<torch::Tensor, torch::Tensor> CEMASequentialScanCUDAFwd(
    const torch::Tensor& x, const torch::Tensor& p, const torch::Tensor& q,
    const torch::Tensor& gamma, const c10::optional<torch::Tensor>& bos_mask,
    const c10::optional<torch::Tensor>& h0, bool residual);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor>
CEMASequentialScanBwd(const torch::Tensor& y_grad,
                      const c10::optional<torch::Tensor>& h_grad,
                      const torch::Tensor& x, const torch::Tensor& p,
                      const torch::Tensor& q, const torch::Tensor& gamma,
                      const c10::optional<torch::Tensor>& bos_mask,
                      const c10::optional<torch::Tensor>& h0, bool residual);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor>
CEMASequentialScanCUDABwd(const torch::Tensor& y_grad,
                          const c10::optional<torch::Tensor>& h_grad,
                          const torch::Tensor& x, const torch::Tensor& p,
                          const torch::Tensor& q, const torch::Tensor& gamma,
                          const c10::optional<torch::Tensor>& bos_mask,
                          const c10::optional<torch::Tensor>& h0, bool residual);

void DefineCEMASequentialScanOp(py::module& m);

}  // namespace ops
}  // namespace xllm
