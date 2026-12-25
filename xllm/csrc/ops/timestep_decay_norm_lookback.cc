#include "ops/timestep_decay_norm_lookback.h"

namespace xllm {
namespace ops {

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor>
GroupTimestepDecayNormLookbackFwd(
    const torch::Tensor& x, const c10::optional<torch::Tensor>& bos_mask,
    const torch::Tensor& prev_count, const torch::Tensor& prev_mean,
    const torch::Tensor& prev_var, const torch::Tensor& gamma,
    const torch::Tensor& beta, const c10::optional<torch::Tensor>& padding_mask,
    int64_t num_groups, double beta1, double beta2, double eps) {
  return GroupTimestepDecayNormLookbackCUDAFwd(
      x, bos_mask, prev_count, prev_mean, prev_var, gamma, beta, padding_mask,
      num_groups, beta1, beta2, eps);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor>
GroupTimestepDecayNormLookbackBwd(
    const torch::Tensor& y_grad, const torch::Tensor& mean_grad,
    const torch::Tensor& var_grad, const torch::Tensor& x_or_y,
    const torch::Tensor& prev_count, const c10::optional<torch::Tensor>& bos_mask,
    const torch::Tensor& cummean, const torch::Tensor& cumrstd,
    const torch::Tensor& gamma, const torch::Tensor& beta,
    const c10::optional<torch::Tensor>& padding_mask, int64_t num_groups,
    double beta1, double beta2, double eps, bool memory_efficient) {
  return GroupTimestepDecayNormLookbackCUDABwd(
      y_grad, mean_grad, var_grad, x_or_y, prev_count, bos_mask, cummean,
      cumrstd, gamma, beta, padding_mask, num_groups, beta1, beta2, eps,
      memory_efficient);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor, torch::Tensor>
GroupTimestepDecayNormSurpriseFwd(
    const torch::Tensor& x, const c10::optional<torch::Tensor>& bos_mask,
    const torch::Tensor& prev_count, const torch::Tensor& prev_mean,
    const torch::Tensor& prev_log_rms, const torch::Tensor& gamma,
    const torch::Tensor& beta, const c10::optional<torch::Tensor>& padding_mask,
    int64_t num_groups, double beta1, double beta2, double control, double eps) {
  return GroupTimestepDecayNormSurpriseCUDAFwd(
      x, bos_mask, prev_count, prev_mean, prev_log_rms, gamma, beta,
      padding_mask, num_groups, beta1, beta2, control, eps);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
GroupTimestepDecayNormSurpriseBwd(
    const torch::Tensor& y_grad, const torch::Tensor& mean_grad,
    const torch::Tensor& x_or_y, const torch::Tensor& prev_count,
    const c10::optional<torch::Tensor>& bos_mask, const torch::Tensor& cummean,
    const torch::Tensor& cumscale, const torch::Tensor& cumrstd,
    const torch::Tensor& gamma, const torch::Tensor& beta,
    const c10::optional<torch::Tensor>& padding_mask, int64_t num_groups,
    double beta1, double eps, bool memory_efficient) {
  return GroupTimestepDecayNormSurpriseCUDABwd(
      y_grad, mean_grad, x_or_y, prev_count, bos_mask, cummean, cumscale,
      cumrstd, gamma, beta, padding_mask, num_groups, beta1, eps,
      memory_efficient);
}

void DefineTimestepDecayNormLookbackOp(py::module& m) {
  m.def("group_timestep_decay_norm_lookback_fwd", &GroupTimestepDecayNormLookbackFwd,
        "GroupTimestepDecayNormLookback forward")
      .def("group_timestep_decay_norm_lookback_bwd", &GroupTimestepDecayNormLookbackBwd,
           "GroupTimestepDecayNormLookback backward")
      .def("group_timestep_decay_norm_surprise_fwd", &GroupTimestepDecayNormSurpriseFwd,
           "GroupTimestepDecayNormSurprise forward")
      .def("group_timestep_decay_norm_surprise_bwd", &GroupTimestepDecayNormSurpriseBwd,
           "GroupTimestepDecayNormSurprise backward");
}

}  // namespace ops
}  // namespace xllm
