#pragma once

#include <c10/util/Optional.h>
#include <torch/torch.h>

#include <tuple>

#include "utils.h"

namespace xllm {
namespace ops {

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor>
GroupTimestepDecayNormLookbackFwd(
    const torch::Tensor& x, const c10::optional<torch::Tensor>& bos_mask,
    const torch::Tensor& prev_count, const torch::Tensor& prev_mean,
    const torch::Tensor& prev_var, const torch::Tensor& gamma,
    const torch::Tensor& beta, const c10::optional<torch::Tensor>& padding_mask,
    int64_t num_groups, double beta1, double beta2, double eps);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor>
GroupTimestepDecayNormLookbackCUDAFwd(
    const torch::Tensor& x, const c10::optional<torch::Tensor>& bos_mask,
    const torch::Tensor& prev_count, const torch::Tensor& prev_mean,
    const torch::Tensor& prev_var, const torch::Tensor& gamma,
    const torch::Tensor& beta, const c10::optional<torch::Tensor>& padding_mask,
    int64_t num_groups, double beta1, double beta2, double eps);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor>
GroupTimestepDecayNormLookbackBwd(
    const torch::Tensor& y_grad, const torch::Tensor& mean_grad,
    const torch::Tensor& var_grad, const torch::Tensor& x_or_y,
    const torch::Tensor& prev_count, const c10::optional<torch::Tensor>& bos_mask,
    const torch::Tensor& cummean, const torch::Tensor& cumrstd,
    const torch::Tensor& gamma, const torch::Tensor& beta,
    const c10::optional<torch::Tensor>& padding_mask, int64_t num_groups,
    double beta1, double beta2, double eps, bool memory_efficient);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor>
GroupTimestepDecayNormLookbackCUDABwd(
    const torch::Tensor& y_grad, const torch::Tensor& mean_grad,
    const torch::Tensor& var_grad, const torch::Tensor& x_or_y,
    const torch::Tensor& prev_count, const c10::optional<torch::Tensor>& bos_mask,
    const torch::Tensor& cummean, const torch::Tensor& cumrstd,
    const torch::Tensor& gamma, const torch::Tensor& beta,
    const c10::optional<torch::Tensor>& padding_mask, int64_t num_groups,
    double beta1, double beta2, double eps, bool memory_efficient);

// The surprise norm: y = (x - m) * rstd * gain * gamma + beta, with m the running mean of
// the group means, rstd = 1 / sqrt(mean((x - m)^2) + eps), gain =
// exp(control * tanh(e - u)), e = -log(rstd) and u its running mean (state log_rms).
// Forward outputs y, count, mean, log_rms, cummean, cumscale = rstd * gain, cumrstd.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor, torch::Tensor>
GroupTimestepDecayNormSurpriseFwd(
    const torch::Tensor& x, const c10::optional<torch::Tensor>& bos_mask,
    const torch::Tensor& prev_count, const torch::Tensor& prev_mean,
    const torch::Tensor& prev_log_rms, const torch::Tensor& gamma,
    const torch::Tensor& beta, const c10::optional<torch::Tensor>& padding_mask,
    int64_t num_groups, double beta1, double beta2, double control, double eps);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor, torch::Tensor>
GroupTimestepDecayNormSurpriseCUDAFwd(
    const torch::Tensor& x, const c10::optional<torch::Tensor>& bos_mask,
    const torch::Tensor& prev_count, const torch::Tensor& prev_mean,
    const torch::Tensor& prev_log_rms, const torch::Tensor& gamma,
    const torch::Tensor& beta, const c10::optional<torch::Tensor>& padding_mask,
    int64_t num_groups, double beta1, double beta2, double control, double eps);

// Backward with the gain held constant: x_grad, prev_mean_grad, gamma_grad, beta_grad.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
GroupTimestepDecayNormSurpriseBwd(
    const torch::Tensor& y_grad, const torch::Tensor& mean_grad,
    const torch::Tensor& x_or_y, const torch::Tensor& prev_count,
    const c10::optional<torch::Tensor>& bos_mask, const torch::Tensor& cummean,
    const torch::Tensor& cumscale, const torch::Tensor& cumrstd,
    const torch::Tensor& gamma, const torch::Tensor& beta,
    const c10::optional<torch::Tensor>& padding_mask, int64_t num_groups,
    double beta1, double eps, bool memory_efficient);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
GroupTimestepDecayNormSurpriseCUDABwd(
    const torch::Tensor& y_grad, const torch::Tensor& mean_grad,
    const torch::Tensor& x_or_y, const torch::Tensor& prev_count,
    const c10::optional<torch::Tensor>& bos_mask, const torch::Tensor& cummean,
    const torch::Tensor& cumscale, const torch::Tensor& cumrstd,
    const torch::Tensor& gamma, const torch::Tensor& beta,
    const c10::optional<torch::Tensor>& padding_mask, int64_t num_groups,
    double beta1, double eps, bool memory_efficient);

void DefineTimestepDecayNormLookbackOp(py::module& m);

}  // namespace ops
}  // namespace xllm
