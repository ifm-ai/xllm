"""Hardening & regression tests for Hopper SM90 MXFP8 fake-quant kernels and FSDP2/cache/graph safety.

Covers:
  1. Fail-closed FSDP2 (and FSDP1) reshard_after_forward detection on direct units and unwrapped child
     modules (including real torch.distributed.fsdp.fully_shard via xllm.distributed.wrap).
  2. Static AST check that train.py clears _SM90_ACT_QD_CACHE at every step/restore/exception/eval boundary
     without clearing between forward and backward.
  3. _SM90_ACT_QD_CACHE storage-resize stale-hit prevention, offset/stride/dtype non-aliasing, lock safety,
     inference_mode bypass, and atexit GPU cleanup.
  4. CUDA Graph capture + replay safety for grouped experts, grouped linear, dense linear (fwd+bwd and
     backward-only with in-place weight mutation), tanh-GELU MLP, and group_sizes validation.
  5. Exhaustive 65,536-BF16 oracle, OCP MX E8M0 0x00/0xFF decoding, SwiGLU K5-dual extreme-finite overflow
     guard, lazy _neg_view resolution, FP32/FP16 tanh-GELU MLP backward, empty/unaligned/multi-GPU edges.
"""
from __future__ import annotations

import ast
import gc
from pathlib import Path
import socket
import threading
from types import SimpleNamespace
import weakref

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from xllm.distributed.wrap import (
    _bind_fsdp_owner_refs,
    _get_module_reshard_after_forward,
    enable_wrap,
    wrap,
)
from xllm.modules.moe import mxfp8_sm90 as sm90


def _is_supported_cuda_gpu() -> bool:
    return torch.cuda.is_available() and int(torch.cuda.get_device_capability()[0]) >= 8


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ref_e8m0_rceil_u8(max_abs_f32: torch.Tensor) -> torch.Tensor:
    m = max_abs_f32.to(torch.float32)
    nf = ~torch.isfinite(m)
    is_zero = m == 0.0
    safe_m = torch.where(nf, torch.zeros_like(m), m)
    ratio_i32 = (safe_m / 448.0).contiguous().view(torch.int32)
    exp_b = (ratio_i32 >> 23) & 0xFF
    has_frac = (ratio_i32 & 0x7FFFFF) != 0
    sb = exp_b + has_frac.to(torch.int32)
    pos_fin = (~nf) & (~is_zero)
    sb = torch.where(pos_fin & (sb < 1), torch.ones_like(sb), sb)
    sc = torch.clamp(sb, max=255).to(torch.uint8)
    return torch.where(nf, torch.full_like(sc, 255), sc)


def _ref_qd_blocks(blocks: torch.Tensor, reduce_dims: tuple[int, ...]):
    f = blocks.to(torch.float32)
    nf = ~torch.isfinite(f)
    has_nf = nf
    for d in sorted(reduce_dims):
        has_nf = has_nf.any(dim=d, keepdim=True)
    fin_abs = torch.where(nf, torch.zeros_like(f), f.abs())
    amax = torch.amax(fin_abs, dim=reduce_dims, keepdim=True)
    sc_u8 = _ref_e8m0_rceil_u8(amax)
    sc_u8 = torch.where(has_nf, torch.full_like(sc_u8, 255), sc_u8)

    s_i32 = sc_u8.to(torch.int32)
    eff = torch.where(s_i32 == 0, torch.ones_like(s_i32), s_i32)
    scale_q = (eff << 23).view(torch.float32)
    scaled = torch.clamp(f / scale_q, min=-448.0, max=448.0)
    scaled = torch.where(nf, torch.full_like(scaled, float("nan")), scaled)
    q_u8 = scaled.to(torch.float8_e4m3fn).view(torch.uint8)
    q_u8 = torch.where(nf, torch.full_like(q_u8, 0x7F), q_u8)

    normal = (s_i32 << 23).view(torch.float32)
    sc_deq = torch.where(s_i32 == 0, torch.full_like(normal, 2.0**-127), normal)
    sc_deq = torch.where(s_i32 == 255, torch.full_like(sc_deq, float("nan")), sc_deq)
    deq_bf16 = (q_u8.view(torch.float8_e4m3fn).to(torch.float32) * sc_deq).to(torch.bfloat16)
    return q_u8, sc_u8, deq_bf16


# =============================================================================
# 1. FSDP2 Reshard Detection (CPU mocks + Real PyTorch FSDP2 on CUDA)
# =============================================================================


class _FakeFSDPUnit(nn.Module):
    def __init__(self, child: nn.Module, state: object):
        super().__init__()
        self.child = child
        self._state = state

    def _get_fsdp_state(self):
        return self._state


def test_should_cache_mxfp8_weight_fail_closed_cpu():
    # None or disabled -> always False
    plain = nn.Linear(32, 32, bias=False)
    assert sm90.should_cache_mxfp8_weight(None, True) is False
    assert sm90.should_cache_mxfp8_weight(plain, False) is False
    assert sm90.should_cache_mxfp8_weight(plain, True) is True

    # FSDP2 unit with reshard_after_forward=True (post_forward_mesh_info != None)
    child_t = nn.Linear(32, 32, bias=False)
    unit_t = _FakeFSDPUnit(child_t, SimpleNamespace(_fsdp_param_group=SimpleNamespace(post_forward_mesh_info="mesh")))
    _bind_fsdp_owner_refs(unit_t)
    assert _get_module_reshard_after_forward(unit_t) is True
    assert _get_module_reshard_after_forward(child_t) is True
    assert sm90.should_cache_mxfp8_weight(unit_t, True) is False
    assert sm90.should_cache_mxfp8_weight(child_t, True) is False

    # FSDP2 unit with reshard_after_forward=False (post_forward_mesh_info is None)
    child_f = nn.Linear(32, 32, bias=False)
    unit_f = _FakeFSDPUnit(child_f, SimpleNamespace(_fsdp_param_group=SimpleNamespace(post_forward_mesh_info=None)))
    _bind_fsdp_owner_refs(unit_f)
    assert _get_module_reshard_after_forward(unit_f) is False
    assert _get_module_reshard_after_forward(child_f) is False
    assert sm90.should_cache_mxfp8_weight(unit_f, True) is True
    assert sm90.should_cache_mxfp8_weight(child_f, True) is True

    # Multi-group: mixed [None, "mesh"] -> True (must NOT cache)
    child_m = nn.Linear(32, 32, bias=False)
    unit_m = _FakeFSDPUnit(
        child_m,
        SimpleNamespace(
            _fsdp_param_groups=[
                SimpleNamespace(post_forward_mesh_info=None),
                SimpleNamespace(post_forward_mesh_info="mesh"),
            ]
        ),
    )
    _bind_fsdp_owner_refs(unit_m)
    assert sm90.should_cache_mxfp8_weight(unit_m, True) is False
    assert sm90.should_cache_mxfp8_weight(child_m, True) is False

    # Unknown/missing post_forward_mesh_info -> fail closed (False)
    child_u = nn.Linear(32, 32, bias=False)
    unit_u = _FakeFSDPUnit(child_u, SimpleNamespace(_fsdp_param_group=SimpleNamespace()))
    _bind_fsdp_owner_refs(unit_u)
    assert sm90.should_cache_mxfp8_weight(unit_u, True) is False
    assert sm90.should_cache_mxfp8_weight(child_u, True) is False

    # Dead owner weakref -> fail closed (False)
    child_d = nn.Linear(32, 32, bias=False)
    tmp_owner = nn.Module()
    child_d._fsdp_owner_ref = weakref.ref(tmp_owner)
    del tmp_owner
    gc.collect()
    assert sm90.should_cache_mxfp8_weight(child_d, True) is False

    # Raising _get_fsdp_state -> fail closed (False)
    class _BrokenUnit(nn.Module):
        def _get_fsdp_state(self):
            raise RuntimeError("boom")

    assert sm90.should_cache_mxfp8_weight(_BrokenUnit(), True) is False


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8")
def test_should_cache_mxfp8_weight_real_fsdp2_cuda():
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    inited_here = False
    if not dist.is_initialized():
        port = _find_free_port()
        dist.init_process_group(
            backend="gloo",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=0,
            world_size=1,
        )
        inited_here = True
    try:
        mesh = init_device_mesh("cuda", (1,))
        for reshard in (True, False):
            expected_cache = not reshard
            block = nn.Sequential(nn.Linear(64, 64, bias=False).cuda().bfloat16())
            with enable_wrap(mesh=mesh, reshard_after_forward=reshard):
                wrapped = wrap(block)
            child = wrapped[0]
            assert sm90.should_cache_mxfp8_weight(wrapped, True) is expected_cache
            assert sm90.should_cache_mxfp8_weight(child, True) is expected_cache

            seen = {}

            def _hook(_mod, _inp, _out):
                seen["block"] = sm90.should_cache_mxfp8_weight(wrapped, True)
                seen["child"] = sm90.should_cache_mxfp8_weight(child, True)

            h = child.register_forward_hook(_hook)
            _ = wrapped(torch.randn(32, 64, device="cuda", dtype=torch.bfloat16))
            h.remove()
            assert seen == {"block": expected_cache, "child": expected_cache}

        # Direct fully_shard without wrap(): child has DTensor parameter outside forward -> fail closed!
        direct_block = nn.Sequential(nn.Linear(64, 64, bias=False).cuda().bfloat16())
        fully_shard(direct_block, mesh=mesh, reshard_after_forward=True)
        assert sm90.should_cache_mxfp8_weight(direct_block, True) is False
        assert sm90.should_cache_mxfp8_weight(direct_block[0], True) is False
    finally:
        if inited_here and dist.is_initialized():
            dist.destroy_process_group()


# =============================================================================
# 2. train.py Static AST Cache-Invalidation Regression Test
# =============================================================================


def test_train_py_clears_sm90_act_qd_cache_at_all_boundaries():
    repo_root = Path(__file__).resolve().parents[2]
    train_src = (repo_root / "train.py").read_text(encoding="utf-8")
    tree = ast.parse(train_src)

    def _is_clear_call(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "clear_sm90_act_qd_cache"
        )

    # 1. Cleared immediately after every set_model_state(...) reload
    set_state_clears = 0
    for node in ast.walk(tree):
        for body in (getattr(node, "body", None), getattr(node, "orelse", None)):
            if not isinstance(body, list):
                continue
            for idx, stmt in enumerate(body):
                if (
                    isinstance(stmt, ast.Expr)
                    and isinstance(stmt.value, ast.Call)
                    and isinstance(stmt.value.func, ast.Name)
                    and stmt.value.func.id == "set_model_state"
                ):
                    nxt = body[idx + 1] if idx + 1 < len(body) else None
                    assert nxt is not None and isinstance(nxt, ast.Expr) and _is_clear_call(nxt.value)
                    set_state_clears += 1
    assert set_state_clears >= 2

    # 2. Cleared immediately after optimizer.step() before scheduler.step()
    found_opt_clear = False
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if not isinstance(body, list):
            continue
        for idx, stmt in enumerate(body):
            if (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Attribute)
                and isinstance(stmt.value.func.value, ast.Name)
                and stmt.value.func.value.id == "optimizer"
                and stmt.value.func.attr == "step"
            ):
                nxt = body[idx + 1] if idx + 1 < len(body) else None
                assert nxt is not None and isinstance(nxt, ast.Expr) and _is_clear_call(nxt.value)
                found_opt_clear = True
    assert found_opt_clear

    # 3. Cleared on overflow skip before continue
    found_overflow_clear = False
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "overflow":
            has_clear = any(isinstance(st, ast.Expr) and _is_clear_call(st.value) for st in node.body)
            has_continue = any(isinstance(st, ast.Continue) for st in node.body)
            if has_clear and has_continue:
                found_overflow_clear = True
    assert found_overflow_clear

    # 4. Cleared on step exception before re-raising
    found_exc_clear = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Try):
            has_opt_step = any(
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and isinstance(n.func.value, ast.Name)
                and n.func.value.id == "optimizer"
                and n.func.attr == "step"
                for stmt in node.body
                for n in ast.walk(stmt)
            )
            if has_opt_step:
                for handler in node.handlers:
                    has_clear = any(isinstance(st, ast.Expr) and _is_clear_call(st.value) for st in handler.body)
                    has_reraise = any(isinstance(st, ast.Raise) and st.exc is None for st in handler.body)
                    if has_clear and has_reraise:
                        found_exc_clear = True
    assert found_exc_clear

    # 5. Cleared in finally of sync eval
    found_eval_clear = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Try):
            has_eval = any(
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and n.func.id == "launch_sync_eval"
                for stmt in node.body
                for n in ast.walk(stmt)
            )
            if has_eval:
                if any(isinstance(st, ast.Expr) and _is_clear_call(st.value) for st in node.finalbody):
                    found_eval_clear = True
    assert found_eval_clear

    # 6. Must NOT clear between forward and backward
    idx_fwd = train_src.index("tok_loss, aux_loss, _ = model(")
    idx_bwd = train_src.index("train_loss.backward()")
    assert "clear_sm90_act_qd_cache" not in train_src[idx_fwd:idx_bwd]


# =============================================================================
# 3. _SM90_ACT_QD_CACHE Hardening (Storage Reuse, Offset, Lock, Inference, Atexit)
# =============================================================================


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8")
def test_act_qd_cache_dedup_aliasing_step_clear_and_lock_cuda(monkeypatch):
    dev = torch.device("cuda:0")
    sm90.clear_sm90_act_qd_cache()

    # Sibling projections share cache within step
    calls = 0
    orig_qd = sm90.quant_dequant_1x32_row_bf16

    def _spy(t):
        nonlocal calls
        calls += 1
        return orig_qd(t)

    monkeypatch.setattr(sm90, "quant_dequant_1x32_row_bf16", _spy)
    x = torch.randn((64, 64), device=dev, dtype=torch.bfloat16)
    out1 = sm90._quant_dequant_e1_row_dedup(x, owner_hint=x)
    out2 = sm90._quant_dequant_e1_row_dedup(x, owner_hint=x)
    assert calls == 1 and out1.data_ptr() == out2.data_ptr()

    # Different storage_offset slice must NOT alias
    big = torch.randn((128, 64), device=dev, dtype=torch.bfloat16)
    s0 = big[:64]
    s1 = big[64:]
    calls = 0
    o0 = sm90._quant_dequant_e1_row_dedup(s0, owner_hint=s0)
    o1 = sm90._quant_dequant_e1_row_dedup(s1, owner_hint=s1)
    assert calls == 2 and not torch.equal(o0, o1)

    # Storage resize_(0) -> resize_(N) + step-boundary clear_sm90_act_qd_cache() prevents stale hit
    buf = torch.ones((64, 64), device=dev, dtype=torch.bfloat16)
    v1 = sm90._quant_dequant_e1_row_dedup(buf, owner_hint=buf).clone()
    buf.untyped_storage().resize_(0)
    buf.untyped_storage().resize_(64 * 64 * 2)
    raw = torch.empty(0, device=dev, dtype=torch.bfloat16).set_(buf.untyped_storage(), 0, (64, 64), (64, 1))
    raw.fill_(2.0)
    sm90.clear_sm90_act_qd_cache()
    v2 = sm90._quant_dequant_e1_row_dedup(buf, owner_hint=buf).clone()
    assert abs(float(v1.float().mean()) - 1.0) < 1e-3
    assert abs(float(v2.float().mean()) - 2.0) < 1e-3

    # Inference mode bypasses cache cleanly
    sm90.clear_sm90_act_qd_cache()
    with torch.inference_mode():
        xi = torch.randn((64, 64), device=dev, dtype=torch.bfloat16)
        _ = sm90._quant_dequant_e1_row_dedup(xi, owner_hint=xi)
    assert len(sm90._SM90_ACT_QD_CACHE) == 0

    # Concurrent eviction under lock must not raise
    errors = []

    def _evict_loop():
        try:
            for sid in range(1, 200):
                sm90._evict_sm90_act_qd_slot(0, sid)
        except Exception as exc:
            errors.append(exc)

    th = threading.Thread(target=_evict_loop)
    th.start()
    for _ in range(100):
        tmp = torch.randn((32, 64), device=dev, dtype=torch.bfloat16)
        _ = sm90._quant_dequant_e1_row_dedup(tmp, owner_hint=tmp)
    th.join()
    assert not errors

    # Exit cleanup clears cache
    sm90._cleanup_sm90_act_qd_cache_at_exit()
    assert len(sm90._SM90_ACT_QD_CACHE) == 0


# =============================================================================
# 4. CUDA Graph Capture, Replay, Weight Mutation & group_sizes Validation
# =============================================================================


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8")
def test_group_sizes_validation_and_cuda_graph_capture_cuda():
    dev = torch.device("cuda:0")
    # Validation rejections
    with pytest.raises(ValueError):
        sm90._group_sizes_to_cu_seqlens_i32([-1, 5], 2, dev)
    with pytest.raises(ValueError):
        sm90._group_sizes_to_cu_seqlens_i32([True, 5], 2, dev)
    with pytest.raises(ValueError):
        sm90._group_sizes_to_cu_seqlens_i32([1, 2], 2, dev, expected_total_rows=10)
    with pytest.raises(ValueError):
        sm90._group_sizes_to_cu_seqlens_i32(torch.tensor([1.0, 2.0], device=dev), 2, dev)

    e, d, h = 4, 128, 64
    gs_list = [32, 0, 64, 32]
    x = torch.randn((128, d), device=dev, dtype=torch.bfloat16)
    w13 = torch.randn((e * 2 * h, d), device=dev, dtype=torch.bfloat16) * 0.1
    w2 = torch.randn((e * d, h), device=dev, dtype=torch.bfloat16) * 0.1
    w_gl = torch.randn((e, h, d), device=dev, dtype=torch.bfloat16) * 0.1

    # Helper to warm up on side stream
    def _warmup(fn):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn()
        torch.cuda.current_stream().wait_stream(s)

    # 1. Grouped experts with Python list group_sizes under CUDA Graph + weight mutation replay
    _warmup(lambda: sm90.sm90_mxfp8_grouped_experts_fn(x, gs_list, e, w2, w13=w13, use_32x32_weights=True))
    g1 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g1):
        y1 = sm90.sm90_mxfp8_grouped_experts_fn(x, gs_list, e, w2, w13=w13, use_32x32_weights=True)
    w13.mul_(1.5).add_(0.05)
    g1.replay()
    torch.cuda.synchronize()
    y1_ref = sm90.sm90_mxfp8_grouped_experts_fn(x, gs_list, e, w2, w13=w13, use_32x32_weights=True)
    assert torch.equal(y1, y1_ref)

    # 2. Grouped experts with CUDA tensor & contiguous pinned CPU tensor (dynamic partition update!)
    for kind in ("cuda", "pinned"):
        if kind == "cuda":
            gs_buf = torch.tensor([32, 0, 64, 32], dtype=torch.int32, device=dev)
        else:
            gs_buf = torch.tensor([32, 0, 64, 32], dtype=torch.int32, pin_memory=True)
        _warmup(lambda: sm90.sm90_mxfp8_grouped_experts_fn(x, gs_buf, e, w2, w13=w13, use_32x32_weights=True))
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            yg = sm90.sm90_mxfp8_grouped_experts_fn(x, gs_buf, e, w2, w13=w13, use_32x32_weights=True)
        # Update partition in place before replay
        gs_buf.copy_(torch.tensor([16, 48, 0, 64], dtype=torch.int32, device=gs_buf.device))
        g.replay()
        torch.cuda.synchronize()
        y_ref = sm90.sm90_mxfp8_grouped_experts_fn(x, [16, 48, 0, 64], e, w2, w13=w13, use_32x32_weights=True)
        assert torch.equal(yg, y_ref), f"Dynamic replay mismatch for {kind} group_sizes"

    # 3. Pageable & non-contiguous pinned CPU tensors rejected cleanly during capture
    pageable = torch.tensor([32, 0, 64, 32], dtype=torch.int32)
    strided_pinned = torch.tensor([32, 99, 0, 99, 64, 99, 32, 99], dtype=torch.int32, pin_memory=True)[::2]
    for bad in (pageable, strided_pinned):
        g_bad = torch.cuda.CUDAGraph()
        with pytest.raises(RuntimeError):
            with torch.cuda.graph(g_bad):
                _ = sm90.sm90_mxfp8_grouped_experts_fn(x, bad, e, w2, w13=w13, use_32x32_weights=True)

    # 4. Grouped linear with Python list group_sizes under CUDA Graph
    _warmup(lambda: sm90.sm90_mxfp8_grouped_linear_fn(x, w_gl, gs_list, use_32x32_weights=True))
    g_gl = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_gl):
        y_gl = sm90.sm90_mxfp8_grouped_linear_fn(x, w_gl, gs_list, use_32x32_weights=True)
    g_gl.replay()
    torch.cuda.synchronize()
    assert torch.equal(y_gl, sm90.sm90_mxfp8_grouped_linear_fn(x, w_gl, gs_list, use_32x32_weights=True))

    # 5. Dense linear fwd+bwd capture + in-place weight mutation replay (cache_mxfp8_weights=True!)
    xl = torch.randn((64, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
    wl = (torch.randn((128, 128), device=dev, dtype=torch.bfloat16) * 0.1).detach().requires_grad_(True)
    dyl = torch.randn((64, 128), device=dev, dtype=torch.bfloat16)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        yw = sm90.sm90_mxfp8_linear_fn(xl, wl, use_32x32_weights=True, cache_mxfp8_weights=True)
        _ = torch.autograd.grad(yw, (xl, wl), dyl)
    torch.cuda.current_stream().wait_stream(s)

    g_lin = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_lin, stream=s):
        yl_g = sm90.sm90_mxfp8_linear_fn(xl, wl, use_32x32_weights=True, cache_mxfp8_weights=True)
        dxl_g, dwl_g = torch.autograd.grad(yl_g, (xl, wl), dyl)
    with torch.no_grad():
        wl.mul_(2.5).add_(0.25)
    g_lin.replay()
    torch.cuda.synchronize()
    yl_e = sm90.sm90_mxfp8_linear_fn(xl, wl, use_32x32_weights=True, cache_mxfp8_weights=False)
    dxl_e, dwl_e = torch.autograd.grad(yl_e, (xl, wl), dyl)
    assert torch.equal(yl_g, yl_e)
    assert torch.equal(dxl_g, dxl_e)
    assert torch.equal(dwl_g, dwl_e)

    # 6. Backward-only capture (eager fwd -> captured bwd -> in-place w.data mutate -> replay)
    xl2 = torch.randn((64, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
    wl2 = (torch.randn((128, 128), device=dev, dtype=torch.bfloat16) * 0.1).detach().requires_grad_(True)
    with torch.cuda.stream(s):
        y_fwd = sm90.sm90_mxfp8_linear_fn(xl2, wl2, use_32x32_weights=True, cache_mxfp8_weights=True)
    torch.cuda.current_stream().wait_stream(s)
    g_bwd = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_bwd, stream=s):
        dxl2_g, _ = torch.autograd.grad(y_fwd, (xl2, wl2), dyl, retain_graph=True)
    with torch.no_grad():
        wl2.data.mul_(2.0).add_(0.3)
    g_bwd.replay()
    torch.cuda.synchronize()
    y_e2 = sm90.sm90_mxfp8_linear_fn(xl2, wl2, use_32x32_weights=True, cache_mxfp8_weights=False)
    (dxl2_e,) = torch.autograd.grad(y_e2, (xl2,), dyl)
    assert torch.equal(dxl2_g, dxl2_e)

    # 7. tanh-GELU MLP no_grad + grad capture with weight mutation
    xm = torch.randn((64, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w0 = (torch.randn((256, 128), device=dev, dtype=torch.bfloat16) * 0.1).detach().requires_grad_(True)
    w1 = (torch.randn((128, 256), device=dev, dtype=torch.bfloat16) * 0.1).detach().requires_grad_(True)
    with torch.cuda.stream(s):
        ym_w = sm90.sm90_mxfp8_tanh_gelu_mlp_fn(xm, w0, w1, cache_mxfp8_weights=True)
        _ = torch.autograd.grad(ym_w, (xm, w0, w1), dyl)
    torch.cuda.current_stream().wait_stream(s)
    g_mlp = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_mlp, stream=s):
        ym_g = sm90.sm90_mxfp8_tanh_gelu_mlp_fn(xm, w0, w1, cache_mxfp8_weights=True)
        dxm_g, dw0_g, dw1_g = torch.autograd.grad(ym_g, (xm, w0, w1), dyl)
    with torch.no_grad():
        w0.mul_(1.7).add_(0.05)
        w1.mul_(-1.3).add_(0.1)
    g_mlp.replay()
    torch.cuda.synchronize()
    ym_e = sm90.sm90_mxfp8_tanh_gelu_mlp_fn(xm, w0, w1, cache_mxfp8_weights=False)
    dxm_e, dw0_e, dw1_e = torch.autograd.grad(ym_e, (xm, w0, w1), dyl)
    assert torch.equal(ym_g, ym_e)
    assert torch.equal(dxm_g, dxm_e)
    assert torch.equal(dw0_g, dw0_e)
    assert torch.equal(dw1_g, dw1_e)


# =============================================================================
# 5. Exhaustive 65,536-BF16 Oracle, SwiGLU Overflow, _neg_view, Dtypes, Multi-GPU
# =============================================================================


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8")
def test_exhaustive_65536_bf16_and_ocp_e8m0_and_adversarial_cuda():
    dev = torch.device("cuda:0")
    all_u16 = torch.arange(65536, dtype=torch.int32).to(torch.uint16)
    all_bf16 = all_u16.view(torch.bfloat16).to(dev)
    iso = torch.zeros((65536, 32), device=dev, dtype=torch.bfloat16)
    iso[:, 0] = all_bf16

    # Exhaustive 65,536 BF16 quant_dequant_1x32_row_bf16 & packed varlen_m
    got_row = sm90.quant_dequant_1x32_row_bf16(iso)
    q_ref, sc_ref, ref_row = _ref_qd_blocks(iso.view(65536, 1, 32), (2,))
    ref_row = ref_row.view(65536, 32)
    assert torch.equal(torch.isnan(got_row), torch.isnan(ref_row))
    non_nan = ~torch.isnan(ref_row)
    assert torch.equal(got_row[non_nan].view(torch.uint16), ref_row[non_nan].view(torch.uint16))

    cu1 = torch.tensor([0, 65536], device=dev, dtype=torch.int32)
    q_got, sf_got = sm90.quantize_varlen_m_packed_sm90(iso, cu1)
    assert torch.equal(q_got.view(torch.uint8), q_ref.view(65536, 32))
    assert torch.equal(sm90.unpack_sf_128x4(sf_got.squeeze(0), 65536, 1).view(torch.uint8), sc_ref.view(65536, 1))

    # OCP MX E8M0 decode 0x00 -> 2^-127, 0xFF -> qNaN, 0x7F -> 1.0
    q_one = torch.full((256, 32, 32), 1.0, device=dev, dtype=torch.float32).to(torch.float8_e4m3fn)
    sc_all = torch.arange(256, device=dev, dtype=torch.uint8).view(256, 1, 1)
    deq_all = sm90.dequant_weight_32x32_bf16(q_one, sc_all, out_dtype=torch.float32)
    assert deq_all[0, 0, 0].item() == 2.0**-127
    assert torch.isnan(deq_all[255, 0, 0]).item()
    assert deq_all[127, 0, 0].item() == 1.0

    # SwiGLU K5-dual extreme-finite dh * up overflow guard (must NOT produce NaN!)
    g_ext = torch.zeros((32, 64), device=dev, dtype=torch.bfloat16)
    dh_ext = torch.zeros((32, 32), device=dev, dtype=torch.bfloat16)
    g_ext[0, 0] = -100.0; g_ext[0, 1] = 1e20; dh_ext[0, 0] = 1e20
    g_ext[1, 0] = -50.0;  g_ext[1, 1] = 1e20; dh_ext[1, 0] = 1e20
    g_ext[2, 0] = -65504.0; g_ext[2, 1] = 1.0; dh_ext[2, 0] = 1.0
    g_ext[3, 0] = 65504.0; g_ext[3, 1] = 1.0; dh_ext[3, 0] = 1.0
    g_ext[4, 0] = float("nan"); g_ext[4, 1] = 1.0; dh_ext[4, 0] = 1.0
    _, _, dg_ext = sm90.fused_swiglu_bwd_dual_quant_dequant_varlen_k_bf16(
        g_ext, dh_ext, torch.tensor([0, 32], device=dev, dtype=torch.int32),
        need_h_col=False, need_dg13_col=False, need_dg13_row=True,
    )
    assert torch.isfinite(dg_ext[0]).all() and dg_ext[0, 0].item() == 0.0
    assert torch.isfinite(dg_ext[1]).all() and dg_ext[1, 0].item() < 0.0
    assert torch.isfinite(dg_ext[2]).all() and dg_ext[2, 0].item() == 0.0
    assert torch.isfinite(dg_ext[3]).all() and dg_ext[3, 0].item() == 1.0
    assert torch.isnan(dg_ext[4, :32]).all()

    # Partial grad subset (only w2 requires grad -> dh GEMM skipped cleanly)
    xe = torch.randn((64, 128), device=dev, dtype=torch.bfloat16)
    w13 = torch.randn((4 * 128, 128), device=dev, dtype=torch.bfloat16) * 0.1
    w2 = (torch.randn((4 * 128, 64), device=dev, dtype=torch.bfloat16) * 0.1).detach().requires_grad_(True)
    ye = sm90.sm90_mxfp8_grouped_experts_fn(xe, [16, 0, 32, 16], 4, w2, w13=w13, use_32x32_weights=True)
    ye.sum().backward()
    assert w2.grad is not None and torch.isfinite(w2.grad).all()
    assert (w2.grad.view(4, 128, 64)[1] == 0).all()

    # Lazy _neg_view resolution across quant_dequant, packed quant, SwiGLU, tanh-GELU, linear
    torch.manual_seed(99)
    x_pos = torch.randn((64, 128), device=dev, dtype=torch.bfloat16)
    w_pos = torch.randn((128, 128), device=dev, dtype=torch.bfloat16) * 0.1
    x_nv = torch._neg_view(x_pos)
    w_nv = torch._neg_view(w_pos)
    assert torch.equal(sm90.quant_dequant_1x32_row_bf16(x_nv), sm90.quant_dequant_1x32_row_bf16(-x_pos))
    assert torch.equal(sm90.quant_dequant_1x32_col_bf16(x_nv), sm90.quant_dequant_1x32_col_bf16(-x_pos))
    assert torch.equal(sm90.quant_dequant_32x32_bf16(w_nv), sm90.quant_dequant_32x32_bf16(-w_pos))
    assert torch.equal(
        sm90.fused_swiglu_quant_dequant_1x32_bf16(x_nv),
        sm90.fused_swiglu_quant_dequant_1x32_bf16(-x_pos),
    )
    assert torch.equal(
        sm90.fused_tanh_gelu_quant_dequant_1x32_bf16(x_nv),
        sm90.fused_tanh_gelu_quant_dequant_1x32_bf16(-x_pos),
    )
    assert torch.equal(
        sm90.sm90_mxfp8_linear_fn(x_nv, w_nv, use_32x32_weights=True),
        sm90.sm90_mxfp8_linear_fn(-x_pos, -w_pos, use_32x32_weights=True),
    )

    # FP32 & FP16 tanh-GELU MLP forward + backward (previously crashed on empty_like(float32) -> bf16 store)
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        xm = torch.randn((64, 128), device=dev, dtype=dt, requires_grad=True)
        w0 = (torch.randn((256, 128), device=dev, dtype=dt) * 0.1).detach().requires_grad_(True)
        w1 = (torch.randn((128, 256), device=dev, dtype=dt) * 0.1).detach().requires_grad_(True)
        ym = sm90.sm90_mxfp8_tanh_gelu_mlp_fn(xm, w0, w1, cache_mxfp8_weights=True)
        assert ym.dtype == dt and torch.isfinite(ym).all()
        ym.sum().backward()
        assert xm.grad.dtype == dt and w0.grad.dtype == dt and w1.grad.dtype == dt
        assert torch.isfinite(xm.grad).all() and torch.isfinite(w0.grad).all() and torch.isfinite(w1.grad).all()

    # Empty experts / E=0 guard / CPU MXFP8Weight32x32 dequant with tile_scales=None
    with pytest.raises(AssertionError):
        sm90.quantize_varlen_m_packed_sm90(x_pos, torch.tensor([0], device=dev, dtype=torch.int32))
    w_cpu = torch.randn((2, 64, 64), dtype=torch.bfloat16)
    w32_cpu = sm90.quantize_mxfp8_weight_32x32(w_cpu)
    w32_packed_only = sm90.MXFP8Weight32x32(
        qdata=w32_cpu.qdata,
        tile_scales=None,
        fprop_sf_packed=w32_cpu.fprop_scale(),
        dgrad_sf_packed=w32_cpu.dgrad_scale(),
    )
    assert torch.equal(w32_packed_only.dequantize(), w32_cpu.dequantize())

    # Multi-GPU cuda:1 from cuda:0
    if torch.cuda.device_count() >= 2:
        torch.cuda.set_device(0)
        dev1 = torch.device("cuda:1")
        x1 = torch.randn((96, 128), device=dev1, dtype=torch.bfloat16, requires_grad=True)
        w13_1 = (torch.randn((4 * 128, 128), device=dev1, dtype=torch.bfloat16) * 0.1).detach().requires_grad_(True)
        w2_1 = (torch.randn((4 * 128, 64), device=dev1, dtype=torch.bfloat16) * 0.1).detach().requires_grad_(True)
        y1 = sm90.sm90_mxfp8_grouped_experts_fn(x1, [32, 0, 32, 32], 4, w2_1, w13=w13_1, use_32x32_weights=True)
        y1.sum().backward()
        torch.cuda.synchronize(dev1)
        assert torch.isfinite(y1).all() and torch.isfinite(x1.grad).all()


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8")
def test_varlen_k_small_operand_segment_boundary_cuda():
    """Guard against upstream quack ragged-TMA varlen_k <128 KiB segment-boundary fault."""
    dev = torch.device("cuda:0")
    torch.manual_seed(17)
    gs = [16, 0, 32, 16]
    tk, m, n, e = sum(gs), 128, 64, len(gs)
    cu = torch.tensor([0, 16, 16, 48, 64], device=dev, dtype=torch.int32)
    a_ref = torch.randn((tk, m), device=dev, dtype=torch.bfloat16) * 0.5
    b_ref = torch.randn((tk, n), device=dev, dtype=torch.bfloat16) * 0.5

    # Allocate a 20 MiB buffer AFTER small tensors so its upper edge sits at the unmapped VA top,
    # then test BOTH A and B placed at the exact 0-extra-byte tail (16 KiB / 8 KiB < 128 KiB).
    init = torch.randn((e, m, n), device=dev, dtype=torch.bfloat16)
    big = torch.zeros((20 * 1024 * 1024 // 2,), dtype=torch.bfloat16, device=dev)
    a_tail = big[-a_ref.numel() :].view(tk, m)
    a_tail.copy_(a_ref)
    out_a = sm90._sm90_bf16_grouped_varlen_k(a_tail, b_ref, cu, out_dtype=torch.bfloat16)
    torch.cuda.synchronize()
    assert out_a.shape == (e, m, n) and torch.isfinite(out_a).all() and (out_a[1] == 0).all()

    b_tail = big[-b_ref.numel() :].view(tk, n)
    b_tail.copy_(b_ref)
    out_b = sm90._sm90_bf16_grouped_varlen_k(a_ref, b_tail, cu, out_dtype=torch.bfloat16)
    torch.cuda.synchronize()
    assert torch.equal(out_a, out_b)

    out_add = init.clone()
    sm90._sm90_bf16_grouped_varlen_k(a_tail, b_ref, cu, out_dtype=torch.bfloat16, out=out_add, add_to_output=True)
    torch.cuda.synchronize()
    assert torch.equal(out_add[1], init[1])
    assert torch.allclose(out_add[0].float(), (init[0] + out_a[0]).float(), atol=1e-1, rtol=2e-2)
