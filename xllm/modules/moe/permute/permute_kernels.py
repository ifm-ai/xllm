"""Fused inverse-perm + weighted reduction Triton kernel for MoE output.

Fuses inverse-perm lookup + weighted reduction into one kernel,
replacing argsort + index_select + mul + sum in the MoE forward pass.
Includes a fused backward pass for autograd support.
"""

import triton
import triton.language as tl


@triton.jit
def _fused_y_perm_fwd_kernel(
    output_ptr,
    y_ptr,
    inverse_indices_ptr,
    routing_scores_ptr,
    K: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_token = tl.program_id(0)
    pid_d = tl.program_id(1)

    d_offsets = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offsets < D

    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for k in tl.static_range(0, K):
        flat_idx = pid_token * K + k
        inv_idx = tl.load(inverse_indices_ptr + flat_idx)
        y_vals = tl.load(y_ptr + inv_idx * D + d_offsets, mask=d_mask, other=0.0)
        score = tl.load(routing_scores_ptr + flat_idx)
        acc += y_vals.to(tl.float32) * score.to(tl.float32)

    out_offsets = pid_token * D + d_offsets
    tl.store(output_ptr + out_offsets, acc.to(output_ptr.dtype.element_ty), mask=d_mask)


@triton.jit
def _y_grad_bwd_kernel(
    grad_y_ptr,
    grad_output_ptr,
    inverse_indices_ptr,
    routing_scores_ptr,
    K: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_token = tl.program_id(0)
    pid_d = tl.program_id(1)

    d_offsets = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offsets < D

    # Load grad_output[token] once, reuse for all K experts
    go_vals = tl.load(
        grad_output_ptr + pid_token * D + d_offsets, mask=d_mask, other=0.0
    ).to(tl.float32)

    for k in tl.static_range(0, K):
        flat_idx = pid_token * K + k
        inv_idx = tl.load(inverse_indices_ptr + flat_idx)
        score = tl.load(routing_scores_ptr + flat_idx).to(tl.float32)

        # grad_y2[inv_idx] = grad_output[token] * score
        # (no race: inverse permutation is a bijection)
        grad_y2_vals = go_vals * score
        tl.store(
            grad_y_ptr + inv_idx * D + d_offsets,
            grad_y2_vals.to(grad_y_ptr.dtype.element_ty),
            mask=d_mask,
        )


@triton.jit
def _scores_grad_bwd_kernel(
    grad_scores_ptr,
    grad_output_ptr,
    y_ptr,
    inverse_indices_ptr,
    K: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_token = tl.program_id(0)
    pid_d = tl.program_id(1)

    d_offsets = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offsets < D

    # Load grad_output[token] once, reuse for all K experts
    go_vals = tl.load(
        grad_output_ptr + pid_token * D + d_offsets, mask=d_mask, other=0.0
    ).to(tl.float32)

    for k in tl.static_range(0, K):
        flat_idx = pid_token * K + k
        inv_idx = tl.load(inverse_indices_ptr + flat_idx)

        # grad_score[flat_idx] += dot(grad_output[token], y2[inv_idx])
        # partial dot over this D-block; needs atomic add across D-blocks
        y_vals = tl.load(y_ptr + inv_idx * D + d_offsets, mask=d_mask, other=0.0).to(
            tl.float32
        )
        partial_dot = tl.sum(go_vals * y_vals, axis=0)
        tl.atomic_add(grad_scores_ptr + flat_idx, partial_dot)


@triton.jit
def _fused_y_perm_bwd_kernel(
    grad_y_ptr,
    grad_scores_ptr,
    grad_output_ptr,
    y_ptr,
    inverse_indices_ptr,
    routing_scores_ptr,
    K: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_token = tl.program_id(0)
    pid_d = tl.program_id(1)

    d_offsets = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offsets < D

    # Load grad_output[token] once, reuse for all K experts
    go_vals = tl.load(
        grad_output_ptr + pid_token * D + d_offsets, mask=d_mask, other=0.0
    ).to(tl.float32)

    for k in tl.static_range(0, K):
        flat_idx = pid_token * K + k
        inv_idx = tl.load(inverse_indices_ptr + flat_idx)
        score = tl.load(routing_scores_ptr + flat_idx).to(tl.float32)

        # grad_y2[inv_idx] = grad_output[token] * score
        # (no race: inverse permutation is a bijection)
        grad_y2_vals = go_vals * score
        tl.store(
            grad_y_ptr + inv_idx * D + d_offsets,
            grad_y2_vals.to(grad_y_ptr.dtype.element_ty),
            mask=d_mask,
        )

        # grad_score[flat_idx] += dot(grad_output[token], y2[inv_idx])
        # partial dot over this D-block; needs atomic add across D-blocks
        y_vals = tl.load(y_ptr + inv_idx * D + d_offsets, mask=d_mask, other=0.0).to(
            tl.float32
        )
        partial_dot = tl.sum(go_vals * y_vals, axis=0)
        tl.atomic_add(grad_scores_ptr + flat_idx, partial_dot)


# Kernels for a varying number of routes per token (routers without a fixed K, such as dynamic QB):
# token t owns the routes order[offsets[t]:offsets[t + 1]], reduced in that order.

@triton.jit
def _fused_y_segment_fwd_kernel(
    output_ptr,
    y_ptr,
    order_ptr,
    offsets_ptr,
    weights_ptr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_token = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1)

    d_offsets = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offsets < D

    start = tl.load(offsets_ptr + pid_token)
    end = tl.load(offsets_ptr + pid_token + 1)

    # summed in fp32: summing into the output dtype rounds after every route
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for i in range(start, end):
        route = tl.load(order_ptr + i)
        y_vals = tl.load(y_ptr + route * D + d_offsets, mask=d_mask, other=0.0)
        weight = tl.load(weights_ptr + route)
        acc += y_vals.to(tl.float32) * weight.to(tl.float32)

    out_offsets = pid_token * D + d_offsets
    tl.store(output_ptr + out_offsets, acc.to(output_ptr.dtype.element_ty), mask=d_mask)


@triton.jit
def _fused_y_segment_bwd_kernel(
    grad_y_ptr,
    grad_weights_ptr,
    grad_output_ptr,
    y_ptr,
    token_indices_ptr,
    weights_ptr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    # One program per route: it reads the gradient of its token, so there is no scatter and no race.
    pid_route = tl.program_id(0).to(tl.int64)

    token = tl.load(token_indices_ptr + pid_route)
    weight = tl.load(weights_ptr + pid_route).to(tl.float32)

    dot = 0.0
    for d_start in tl.static_range(0, D, BLOCK_D):
        d_offsets = d_start + tl.arange(0, BLOCK_D)
        d_mask = d_offsets < D

        go_vals = tl.load(
            grad_output_ptr + token * D + d_offsets, mask=d_mask, other=0.0
        ).to(tl.float32)

        # grad_y[route] = grad_output[token] * weight
        tl.store(
            grad_y_ptr + pid_route * D + d_offsets,
            (go_vals * weight).to(grad_y_ptr.dtype.element_ty),
            mask=d_mask,
        )

        # grad_weight[route] = dot(grad_output[token], y[route]), over all D-blocks in this program
        y_vals = tl.load(y_ptr + pid_route * D + d_offsets, mask=d_mask, other=0.0).to(
            tl.float32
        )
        dot += tl.sum(go_vals * y_vals, axis=0)

    tl.store(grad_weights_ptr + pid_route, dot)


@triton.jit
def _y_grad_segment_bwd_kernel(
    grad_y_ptr,
    grad_output_ptr,
    token_indices_ptr,
    weights_ptr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_route = tl.program_id(0).to(tl.int64)

    token = tl.load(token_indices_ptr + pid_route)
    weight = tl.load(weights_ptr + pid_route).to(tl.float32)

    for d_start in tl.static_range(0, D, BLOCK_D):
        d_offsets = d_start + tl.arange(0, BLOCK_D)
        d_mask = d_offsets < D

        go_vals = tl.load(
            grad_output_ptr + token * D + d_offsets, mask=d_mask, other=0.0
        ).to(tl.float32)

        # grad_y[route] = grad_output[token] * weight
        tl.store(
            grad_y_ptr + pid_route * D + d_offsets,
            (go_vals * weight).to(grad_y_ptr.dtype.element_ty),
            mask=d_mask,
        )


@triton.jit
def _weights_grad_segment_bwd_kernel(
    grad_weights_ptr,
    grad_output_ptr,
    y_ptr,
    token_indices_ptr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_route = tl.program_id(0).to(tl.int64)

    token = tl.load(token_indices_ptr + pid_route)

    dot = 0.0
    for d_start in tl.static_range(0, D, BLOCK_D):
        d_offsets = d_start + tl.arange(0, BLOCK_D)
        d_mask = d_offsets < D

        go_vals = tl.load(
            grad_output_ptr + token * D + d_offsets, mask=d_mask, other=0.0
        ).to(tl.float32)

        # grad_weight[route] = dot(grad_output[token], y[route]), over all D-blocks in this program
        y_vals = tl.load(y_ptr + pid_route * D + d_offsets, mask=d_mask, other=0.0).to(
            tl.float32
        )
        dot += tl.sum(go_vals * y_vals, axis=0)

    tl.store(grad_weights_ptr + pid_route, dot)
