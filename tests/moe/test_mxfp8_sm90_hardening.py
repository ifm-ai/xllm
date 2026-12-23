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
import math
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
    return torch.cuda.is_available() and tuple(torch.cuda.get_device_capability()) >= (8, 9)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ref_e8m0_rceil_u8(max_abs_f32: torch.Tensor) -> torch.Tensor:
    m = max_abs_f32.to(torch.float32)
    nf = ~torch.isfinite(m)
    safe_m = torch.where(nf, torch.zeros_like(m), m)
    ratio_i32 = (safe_m / 448.0).contiguous().view(torch.int32)
    sb = torch.where(
        ratio_i32 <= 0x00400000,
        torch.zeros_like(ratio_i32),
        (ratio_i32 + 0x007FFFFF) >> 23,
    )
    sc = torch.clamp(sb, max=254).to(torch.uint8)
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
    inv_bits = torch.where(
        s_i32 == 255,
        torch.zeros_like(s_i32),
        torch.where(s_i32 == 254, torch.full_like(s_i32, 0x00400000), (254 - s_i32) << 23),
    )
    inv_scale = inv_bits.view(torch.float32)
    scaled = torch.clamp(f * inv_scale, min=-448.0, max=448.0)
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

        # Direct fully_shard without wrap(): child fails closed BOTH outside AND inside forward!
        direct_block = nn.Sequential(nn.Linear(64, 64, bias=False).cuda().bfloat16())
        fully_shard(direct_block, mesh=mesh, reshard_after_forward=True)
        assert sm90.should_cache_mxfp8_weight(direct_block, True) is False
        assert sm90.should_cache_mxfp8_weight(direct_block[0], True) is False
        seen_direct = {}
        h_dir = direct_block[0].register_forward_hook(
            lambda _m, _i, _o: seen_direct.update(child=sm90.should_cache_mxfp8_weight(direct_block[0], True))
        )
        _ = direct_block(torch.randn(32, 64, device="cuda", dtype=torch.bfloat16))
        h_dir.remove()
        assert seen_direct == {"child": False}

        # Raw FSDP1 (both use_orig_params=False and True): child fails closed BOTH outside AND inside forward!
        from torch.distributed.fsdp import FullyShardedDataParallel as RawFSDP1, ShardingStrategy
        for use_orig in (False, True):
            raw_m = nn.Sequential(nn.Linear(64, 64, bias=False).cuda().bfloat16())
            raw_fsdp = RawFSDP1(raw_m, use_orig_params=use_orig, sharding_strategy=ShardingStrategy.FULL_SHARD)
            raw_child = raw_fsdp._fsdp_wrapped_module[0]
            assert sm90.should_cache_mxfp8_weight(raw_child, True) is False
            seen_f1 = {}
            h_f1 = raw_child.register_forward_hook(
                lambda _m, _i, _o: seen_f1.update(child=sm90.should_cache_mxfp8_weight(raw_child, True))
            )
            _ = raw_fsdp(torch.randn(32, 64, device="cuda", dtype=torch.bfloat16))
            h_f1.remove()
            assert seen_f1 == {"child": False}

            # With owner bound: FULL_SHARD -> False, SHARD_GRAD_OP -> True, cpu_offload -> False
            _bind_fsdp_owner_refs(raw_fsdp)
            raw_fsdp.sharding_strategy = ShardingStrategy.FULL_SHARD
            assert sm90.should_cache_mxfp8_weight(raw_fsdp, True) is False
            assert sm90.should_cache_mxfp8_weight(raw_child, True) is False
            raw_fsdp.sharding_strategy = ShardingStrategy.SHARD_GRAD_OP
            assert sm90.should_cache_mxfp8_weight(raw_fsdp, True) is True
            assert sm90.should_cache_mxfp8_weight(raw_child, True) is True
            raw_fsdp.cpu_offload = SimpleNamespace(offload_params=True)
            assert sm90.should_cache_mxfp8_weight(raw_child, True) is False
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

    # 2, 3 & 4. Step try..finally wraps optimizer.step() and unconditionally clears cache
    # on step completion, overflow continue, Exception, and KeyboardInterrupt/BaseException
    found_step_finally_clear = False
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
                if any(isinstance(st, ast.Expr) and _is_clear_call(st.value) for st in node.finalbody):
                    found_step_finally_clear = True
    assert found_step_finally_clear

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

    # 7. Loss scale is snapshotted before backward and used consistently for unscaling & g_norm logging
    assert "step_scale = state.scale" in train_src
    assert "rescale_grads(model, scale=step_scale)" in train_src
    assert '"g_norm": grad_norm / step_scale' in train_src
    assert "rescale_grads(model, scale=state.scale)" not in train_src


# =============================================================================
# 3. _SM90_ACT_QD_CACHE Hardening (Storage Reuse, Offset, Lock, Inference, Atexit)
# =============================================================================


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8.9")
def test_act_qd_cache_dedup_aliasing_step_clear_and_lock_cuda(monkeypatch):
    dev = torch.device("cuda:0")
    sm90.clear_sm90_act_qd_cache()

    calls = 0
    orig_qd = sm90.quant_dequant_1x32_row_bf16

    def _spy(t, **kw):
        nonlocal calls
        calls += 1
        return orig_qd(t, **kw)

    monkeypatch.setattr(sm90, "quant_dequant_1x32_row_bf16", _spy)
    x = torch.randn((64, 64), device=dev, dtype=torch.bfloat16)

    # Outside dedup scope: ZERO caching (prevents stale CUDA Graph replay hits)
    _ = sm90._quant_dequant_e1_row_dedup(x, owner_hint=x)
    _ = sm90._quant_dequant_e1_row_dedup(x, owner_hint=x)
    assert calls == 2

    # Inside sm90_act_qd_dedup_scope(x): always recomputes fresh (cross-call caching disabled for cross-thread alias safety)
    calls = 0
    with sm90.sm90_act_qd_dedup_scope(x):
        out1 = sm90._quant_dequant_e1_row_dedup(x, owner_hint=x)
        out2 = sm90._quant_dequant_e1_row_dedup(x, owner_hint=x)
        assert calls == 2 and torch.equal(out1, out2)
        y_other = torch.randn((64, 64), device=dev, dtype=torch.bfloat16)
        _ = sm90._quant_dequant_e1_row_dedup(y_other, owner_hint=y_other)
        _ = sm90._quant_dequant_e1_row_dedup(y_other, owner_hint=y_other)
        assert calls == 4
    assert len(sm90._SM90_ACT_QD_ACTIVE_SCOPES) == 0

    # Different storage_offset slices inside scope must NOT alias
    big = torch.randn((128, 64), device=dev, dtype=torch.bfloat16)
    s0 = big[:64]
    s1 = big[64:]
    calls = 0
    with sm90.sm90_act_qd_dedup_scope(big):
        o0 = sm90._quant_dequant_e1_row_dedup(s0, owner_hint=s0)
        o1 = sm90._quant_dequant_e1_row_dedup(s1, owner_hint=s1)
    assert calls == 2 and not torch.equal(o0, o1)

    # CUDA Graph replay mutating static output buffer (without bumping _version) MUST NOT return stale cache!
    src = torch.ones((64, 64), device=dev, dtype=torch.bfloat16)
    graph_out = torch.empty_like(src)
    w_eye = torch.eye(64, device=dev, dtype=torch.bfloat16)
    g_rep = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_rep):
        graph_out.copy_(src)
    g_rep.replay()
    torch.cuda.synchronize()
    y_r1 = sm90.sm90_mxfp8_linear_fn(graph_out, w_eye, use_32x32_weights=True)
    with sm90.sm90_act_qd_dedup_scope(graph_out):
        y_r1s = sm90.sm90_mxfp8_linear_fn(graph_out, w_eye, use_32x32_weights=True)
    assert torch.equal(y_r1, y_r1s)
    src.fill_(3.0)
    g_rep.replay()
    torch.cuda.synchronize()
    y_r2 = sm90.sm90_mxfp8_linear_fn(graph_out, w_eye, use_32x32_weights=True)
    with sm90.sm90_act_qd_dedup_scope(graph_out):
        y_r2s = sm90.sm90_mxfp8_linear_fn(graph_out, w_eye, use_32x32_weights=True)
    assert abs(float(y_r1.float().mean()) - 1.0) < 1e-3
    assert abs(float(y_r2.float().mean()) - 3.0) < 1e-3
    assert torch.equal(y_r2, y_r2s)

    # Storage resize_(0) -> resize_(N) + clear_sm90_act_qd_cache() inside scope prevents stale hit
    buf = torch.ones((64, 64), device=dev, dtype=torch.bfloat16)
    with sm90.sm90_act_qd_dedup_scope():
        v1 = sm90._quant_dequant_e1_row_dedup(buf, owner_hint=buf).clone()
        buf.untyped_storage().resize_(0)
        buf.untyped_storage().resize_(64 * 64 * 2)
        raw = torch.empty(0, device=dev, dtype=torch.bfloat16).set_(buf.untyped_storage(), 0, (64, 64), (64, 1))
        raw.fill_(2.0)
        sm90.clear_sm90_act_qd_cache()
        v2 = sm90._quant_dequant_e1_row_dedup(buf, owner_hint=buf).clone()
    assert abs(float(v1.float().mean()) - 1.0) < 1e-3
    assert abs(float(v2.float().mean()) - 2.0) < 1e-3

    # Inference mode bypasses cache cleanly (both inference tensors AND normal tensors used inside inference_mode)
    calls = 0
    x_norm = torch.randn((64, 64), device=dev, dtype=torch.bfloat16)
    with torch.inference_mode():
        xi = torch.randn((64, 64), device=dev, dtype=torch.bfloat16)
        with sm90.sm90_act_qd_dedup_scope():
            _ = sm90._quant_dequant_e1_row_dedup(xi, owner_hint=xi)
            _ = sm90._quant_dequant_e1_row_dedup(xi, owner_hint=xi)
            _ = sm90._quant_dequant_e1_row_dedup(x_norm, owner_hint=x_norm)
            _ = sm90._quant_dequant_e1_row_dedup(x_norm, owner_hint=x_norm)
    assert calls == 4

    # Concurrent clear/eviction race guarded by generation counter + lock
    errors = []

    def _clear_loop():
        try:
            for _ in range(1, 200):
                sm90.clear_sm90_act_qd_cache()
        except Exception as exc:
            errors.append(exc)

    th = threading.Thread(target=_clear_loop)
    th.start()
    with sm90.sm90_act_qd_dedup_scope():
        for _ in range(100):
            tmp = torch.randn((32, 64), device=dev, dtype=torch.bfloat16)
            _ = sm90._quant_dequant_e1_row_dedup(tmp, owner_hint=tmp)
    th.join()
    assert not errors

    # Exit cleanup clears everything
    sm90._cleanup_sm90_act_qd_cache_at_exit()
    assert len(sm90._SM90_ACT_QD_CACHE) == 0 and len(sm90._SM90_ACT_QD_ACTIVE_SCOPES) == 0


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
    with pytest.raises(ValueError):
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


# =============================================================================
# 6. Round-1 Review Regressions (P1 #3..#13 + P2 Nits)
# =============================================================================


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8.9")
def test_tanh_gelu_bwd_fp32_direct_quant_parity_cuda():
    """P1 #3: preact = 16^2 + 4^2 + 1^2 = 273 quantizes to 288 in fwd AND bwd (not BF16 272 -> 256)."""
    dev = torch.device("cuda:0")
    x = torch.zeros((1, 32), device=dev, dtype=torch.float32, requires_grad=True)
    w0 = torch.zeros((32, 32), device=dev, dtype=torch.float32, requires_grad=True)
    w1 = torch.zeros((32, 32), device=dev, dtype=torch.float32, requires_grad=True)
    with torch.no_grad():
        x[0, 0] = 16.0
        x[0, 1] = 4.0
        x[0, 2] = 1.0
        w0[0, 0] = 16.0
        w0[0, 1] = 4.0
        w0[0, 2] = 1.0
        w1[0, 0] = 1.0
    y = sm90.sm90_mxfp8_tanh_gelu_mlp_fn(x, w0, w1, cache_mxfp8_weights=True)
    assert y[0, 0].item() == 288.0
    dy = torch.zeros_like(y)
    dy[0, 0] = 1.0
    y.backward(dy)
    assert w1.grad[0, 0].item() == 288.0


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8.9")
@pytest.mark.parametrize("backend", ["quack", "torch"])
def test_gemm_fp32_and_fp16_single_round_precision_cuda(backend, monkeypatch):
    """P1 #4: FP32 16^2+1^2=257 and FP16 256^2-4*8=65504 never round through BF16 before out_dtype."""
    monkeypatch.setenv("XLLM_SM90_MXFP8_GROUPED_BACKEND", backend)
    dev = torch.device("cuda:0")

    # Dense linear FP32 & FP16
    for dt, vals_a, vals_b, expected in (
        (torch.float32, (16.0, 1.0), (16.0, 1.0), 257.0),
        (torch.float16, (256.0, -4.0), (256.0, 8.0), 65504.0),
    ):
        x = torch.zeros((1, 32), device=dev, dtype=dt)
        w = torch.zeros((32, 32), device=dev, dtype=dt)
        x[0, 0], x[0, 1] = vals_a
        w[0, 0], w[0, 1] = vals_b
        y = sm90.sm90_mxfp8_linear_fn(x, w, use_32x32_weights=True)
        assert y.dtype == dt and y[0, 0].item() == expected

        # Grouped varlen_m (E=1 and E=2 with empty second expert!)
        for gs in ([1], [1, 0]):
            w_g = torch.zeros((len(gs), 32, 32), device=dev, dtype=dt)
            w_g[0, 0, 0], w_g[0, 0, 1] = vals_b
            yg = sm90.sm90_mxfp8_grouped_linear_fn(x, w_g, gs, use_32x32_weights=True)
            assert yg.dtype == dt and yg[0, 0].item() == expected

            # Grouped varlen_k wgrad_hp (E=1 and E=2 with empty second expert!)
            lhs = torch.zeros((2, 32), device=dev, dtype=dt)
            rhs = torch.zeros((2, 32), device=dev, dtype=dt)
            lhs[0, 0], lhs[1, 0] = vals_a
            rhs[0, 0], rhs[1, 0] = vals_b
            cu_k = torch.tensor(([0, 2] if len(gs) == 1 else [0, 2, 2]), device=dev, dtype=torch.int32)
            dw = sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(lhs, rhs, cu_k, out_dtype=dt)
            assert dw.dtype == dt and dw[0, 0, 0].item() == expected
            if len(gs) == 2:
                assert (dw[1] == 0).all()


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8.9")
def test_varlen_cu_seqlens_and_scale_buffer_validation_and_int32_blk_overflow_cuda():
    """P1 #6, #7, #8: validate cu_seqlens, scale extents, device agreement, zero_empty_groups, and INT32_MAX blks."""
    dev = torch.device("cuda:0")
    x = torch.randn((32, 32), device=dev, dtype=torch.bfloat16)
    cu_ok = torch.tensor([0, 32], device=dev, dtype=torch.int32)
    q_m, sf_m = sm90.quantize_varlen_m_packed_sm90(x, cu_ok)
    q_k, sf_k = sm90.quantize_varlen_k_packed_sm90(x, cu_ok)

    # P1 #6: bad CPU cu_seqlens rejected cleanly across all exported varlen APIs
    for bad_cu in (
        torch.tensor([1, 32], dtype=torch.int32),             # non-zero start
        torch.tensor([0, 20, 10, 32], dtype=torch.int32),     # non-monotonic
        torch.tensor([0, 64], dtype=torch.int32),             # oversized endpoint
        torch.tensor([0, 16], dtype=torch.int32),             # undersized endpoint
        torch.tensor([0, (1 << 31) + 5], dtype=torch.int64),  # > INT32_MAX
        torch.tensor([0.0, 32.0], dtype=torch.float32),       # float dtype
        torch.tensor([[0, 32]], dtype=torch.int32),           # 2D rank
    ):
        with pytest.raises(ValueError):
            sm90.quant_dequant_varlen_k_bf16(x, bad_cu)
        with pytest.raises(ValueError):
            sm90.quantize_varlen_m_packed_sm90(x, bad_cu)
        with pytest.raises(ValueError):
            sm90.quantize_varlen_k_packed_sm90(x, bad_cu)
        with pytest.raises(ValueError):
            sm90.dequant_varlen_m_bf16(q_m, sf_m, bad_cu)
        with pytest.raises(ValueError):
            sm90.dequant_varlen_k_bf16(q_k, sf_k, bad_cu)

    # P1 #6: wgrad_hp rejects mismatched lhs/rhs row counts
    with pytest.raises(ValueError):
        sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(
            torch.randn((32, 32), device=dev, dtype=torch.bfloat16),
            torch.randn((16, 32), device=dev, dtype=torch.bfloat16),
            cu_ok,
        )

    # P1 #7: undersized tile_scales / packed SF / wrong batch / device mismatch / bad zero_empty_groups
    w64 = torch.randn((64, 64), device=dev, dtype=torch.bfloat16)
    w32 = sm90.quantize_mxfp8_weight_32x32(w64)
    with pytest.raises(ValueError):
        sm90.dequant_weight_32x32_bf16(w32.qdata, torch.zeros((1, 1), dtype=torch.uint8, device=dev))
    with pytest.raises(ValueError):
        sm90.dequant_weight_32x32_bf16(w32.qdata, w32.tile_scales.cpu())
    with pytest.raises(ValueError):
        sm90.dequant_varlen_m_bf16(q_m, torch.zeros((2, 1, 1, 32, 4, 4), dtype=torch.uint8, device=dev), cu_ok)
    with pytest.raises(ValueError):
        sm90.dequant_varlen_m_bf16(
            q_m, torch.zeros((1, 1, 1, 32, 4, 4), dtype=torch.uint8, device=dev), torch.tensor([0, 16, 32], dtype=torch.int32)
        )
    with pytest.raises(ValueError):
        sm90.dequant_varlen_k_bf16(q_k, torch.zeros((1, 1, 0, 32, 4, 4), dtype=torch.uint8, device=dev), cu_ok)
    with pytest.raises(ValueError):
        sm90.zero_empty_groups_triton(torch.zeros((4, 32, 32), device=dev), torch.tensor([0, 1, 2], device=dev, dtype=torch.int32))
    with pytest.raises(ValueError):
        sm90.zero_empty_groups_triton(torch.zeros((2, 32, 32), device=dev), torch.tensor([0.0, 1.0, 2.0], device=dev))

    # P1 #8: INT32_MAX group length does not overflow block-count calculation
    cu_max = torch.tensor([0, (1 << 31) - 1, (1 << 31) - 1], dtype=torch.int32, device=dev)
    cu_blks = sm90._compute_varlen_k_cu_blks_i32(cu_max)
    assert cu_blks.tolist() == [0, 1 << 26, 1 << 26]


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8.9")
def test_packed_dequant_fp8_neg_view_and_pinned_neg_view_live_replay_cuda():
    """P1 #9 (FP8 _neg_view in packed dequant) & P1 #10 (pinned CPU _neg_view live CUDA Graph replay)."""
    dev = torch.device("cuda:0")
    torch.manual_seed(51)

    # P1 #9: contiguous FP8 torch._neg_view(qdata) across all packed dequantizers + CPU MXFP8Weight32x32
    w = torch.randn((2, 64, 64), device=dev, dtype=torch.bfloat16)
    w32 = sm90.quantize_mxfp8_weight_32x32(w)
    q_neg = torch._neg_view(w32.qdata)
    assert q_neg.is_neg() and q_neg.is_contiguous()
    pos_32 = sm90.dequant_weight_32x32_bf16(w32.qdata, w32.tile_scales)
    neg_32 = sm90.dequant_weight_32x32_bf16(q_neg, w32.tile_scales)
    assert torch.equal(neg_32, -pos_32)

    sf_fp = w32.fprop_scale()
    sf_dg = w32.dgrad_scale()
    assert torch.equal(sm90.dequant_dense_3d_bf16(q_neg, sf_fp, quant_dim=-1), -pos_32)
    assert torch.equal(sm90.dequant_dense_3d_bf16(q_neg, sf_dg, quant_dim=-2), -pos_32)

    # CPU MXFP8Weight32x32.dequantize with FP8 _neg_view
    w32_cpu = sm90.quantize_mxfp8_weight_32x32(w.cpu())
    w32_cpu_neg = sm90.MXFP8Weight32x32(qdata=torch._neg_view(w32_cpu.qdata), tile_scales=w32_cpu.tile_scales)
    assert torch.equal(w32_cpu_neg.dequantize(), -w32_cpu.dequantize())

    x = torch.randn((64, 64), device=dev, dtype=torch.bfloat16)
    cu = torch.tensor([0, 32, 64], device=dev, dtype=torch.int32)
    qm, sfm = sm90.quantize_varlen_m_packed_sm90(x, cu)
    assert torch.equal(sm90.dequant_varlen_m_bf16(torch._neg_view(qm), sfm, cu), -sm90.dequant_varlen_m_bf16(qm, sfm, cu))
    qk, sfk = sm90.quantize_varlen_k_packed_sm90(x, cu)
    assert torch.equal(sm90.dequant_varlen_k_bf16(torch._neg_view(qk), sfk, cu), -sm90.dequant_varlen_k_bf16(qk, sfk, cu))

    # P1 #10: pinned CPU _neg_view for BOTH group_sizes AND cu_seqlens must track live source mutations across replay!
    gs_base = torch.tensor([-32, 0, -64, -32], dtype=torch.int32, pin_memory=True)
    gs_neg = torch._neg_view(gs_base)
    assert gs_base.is_pinned() and gs_neg.is_contiguous() and gs_neg.is_neg()

    xe = torch.randn((128, 64), device=dev, dtype=torch.bfloat16)
    w_gl = torch.randn((4, 64, 64), device=dev, dtype=torch.bfloat16) * 0.1
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _ = sm90.sm90_mxfp8_grouped_linear_fn(xe, w_gl, gs_neg, use_32x32_weights=True)
    torch.cuda.current_stream().wait_stream(s)
    g_gs = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_gs, stream=s):
        y_gs = sm90.sm90_mxfp8_grouped_linear_fn(xe, w_gl, gs_neg, use_32x32_weights=True)
    gs_base.copy_(torch.tensor([-16, -48, 0, -64], dtype=torch.int32))
    g_gs.replay()
    torch.cuda.synchronize()
    y_gs_ref = sm90.sm90_mxfp8_grouped_linear_fn(xe, w_gl, [16, 48, 0, 64], use_32x32_weights=True)
    assert torch.equal(y_gs, y_gs_ref)

    cu_base = torch.tensor([0, -32, -32, -96, -128], dtype=torch.int32, pin_memory=True)
    cu_neg = torch._neg_view(cu_base)
    with torch.cuda.stream(s):
        _ = sm90._cu_to_i32(cu_neg, dev, expected_total_rows=128)
    torch.cuda.current_stream().wait_stream(s)
    g_cu = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_cu, stream=s):
        cu_live = sm90._cu_to_i32(cu_neg, dev, expected_total_rows=128)
    cu_base.copy_(torch.tensor([0, -16, -64, -64, -128], dtype=torch.int32))
    g_cu.replay()
    torch.cuda.synchronize()
    assert cu_live.tolist() == [0, 16, 64, 64, 128]


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8.9")
def test_e8m0_full_range_0x00_and_exponent_boundary_dot_products_and_grid_batch_cuda():
    """P1 #11 (E8M0 0x00), P1 #12 (2^128 * 0.5 = 2^127 & 2^128 * 0 = 0), P2 #3 ((M,0)), P2 #4 (e=65536)."""
    dev = torch.device("cuda:0")

    # P1 #11: amax = 448 * 2^-127 must select scale 0x00 (2^-127) and q = 448.0 (NOT 0x01 and 224.0!)
    v_exact = 448.0 * (2.0**-127)
    v_above = 448.0 * (2.0**-127) * 1.01
    v_sub = 2.0**-136  # 2^-9 * 2^-127 (smallest E4M3 subnormal at scale 0x00)
    sc_py = sm90._compute_e8m0_scale_rceil(torch.tensor([0.0, v_sub, v_exact, v_above], dtype=torch.float32))
    assert sc_py.tolist() == [0, 0, 0, 1]

    x_lo = torch.zeros((4, 32), device=dev, dtype=torch.float32)
    x_lo[0, 0] = 0.0
    x_lo[1, 0] = v_sub
    x_lo[2, 0] = v_exact
    x_lo[3, 0] = v_above
    cu_lo = torch.tensor([0, 4], device=dev, dtype=torch.int32)
    q_lo, sf_lo = sm90.quantize_varlen_m_packed_sm90(x_lo, cu_lo)
    sf_unpacked = sm90.unpack_sf_128x4(sf_lo.squeeze(0), 4, 1).view(torch.uint8).squeeze(-1).tolist()
    assert sf_unpacked == [0, 0, 0, 1]
    assert q_lo[1, 0].float().item() == 2.0**-9
    assert q_lo[2, 0].float().item() == 448.0

    # 32x32 packed weight also emits 0x00 & q=448.0
    w_lo = torch.zeros((32, 32), device=dev, dtype=torch.float32)
    w_lo[0, 0] = v_exact
    w32_lo = sm90.quantize_mxfp8_weight_32x32(w_lo)
    assert int(w32_lo.tile_scales.view(torch.uint8)[0, 0].item()) == 0
    assert w32_lo.qdata[0, 0].float().item() == 448.0

    # P1 #12: finite MXFP8 2^128 (= BF16_MAX quantized to q=256, sf=247) * 0.5 == 2^127 (NOT +Inf!)
    #         and 2^128 * 0.0 == 0.0 (NOT NaN!), plus subnormal 2^-136 * 2^120 == 2^-16 (NOT 0.0!)
    bf16_max = torch.finfo(torch.bfloat16).max
    xa = torch.zeros((2, 32), device=dev, dtype=torch.bfloat16)
    xa[0, 0] = bf16_max  # quantizes to q=256, sf=247 (2^120) -> 2^128
    wb = torch.zeros((32, 32), device=dev, dtype=torch.bfloat16)
    wb[0, 0] = 0.5       # col 0 -> 2^128 * 0.5 = 2^127
    wb[1, 0] = 0.0       # col 1 -> 2^128 * 0.0 = 0.0

    # Dense linear (32x32 & 1x32)
    for use_32 in (True, False):
        yl = sm90.sm90_mxfp8_linear_fn(xa, wb, use_32x32_weights=use_32)
        assert yl[0, 0].float().item() == 2.0**127
        assert yl[0, 1].float().item() == 0.0

    # Grouped linear & packed fwd / dgrad / wgrad (both add_to_output=False and True!)
    wg = wb.unsqueeze(0).repeat(2, 1, 1)
    ygl = sm90.sm90_mxfp8_grouped_linear_fn(xa, wg, [1, 1], use_32x32_weights=True)
    assert ygl[0, 0].float().item() == 2.0**127 and ygl[0, 1].float().item() == 0.0

    cu2 = torch.tensor([0, 1, 2], device=dev, dtype=torch.int32)
    aq, asf = sm90.quantize_varlen_m_packed_sm90(xa, cu2)
    w32_b = sm90.quantize_mxfp8_weight_32x32(wg)
    yf = sm90.sm90_mxfp8_grouped_gemm_fwd(aq, asf, w32_b, cu2)
    assert yf[0, 0].float().item() == 2.0**127 and yf[0, 1].float().item() == 0.0

    # Subnormal underflow protection in packed fwd: (q=2^-9, sf=0 -> 2^-136) * (2^120) = 2^-16
    xs = torch.zeros((2, 32), device=dev, dtype=torch.float32)
    xs[0, 0] = 2.0**-136
    ws = torch.zeros((2, 32, 32), device=dev, dtype=torch.float32)
    ws[0, 0, 0] = 2.0**120
    aqs, asfs = sm90.quantize_varlen_m_packed_sm90(xs, cu2)
    w32_s = sm90.quantize_mxfp8_weight_32x32(ws)
    yfs = sm90.sm90_mxfp8_grouped_gemm_fwd(aqs, asfs, w32_s, cu2, out_dtype=torch.float32)
    assert yfs[0, 0].item() == 2.0**-16

    # Packed wgrad & wgrad_hp with add_to_output=True (init buffer must not be polluted by Inf/NaN!)
    lhs_b = torch.zeros((2, 32), device=dev, dtype=torch.bfloat16)
    rhs_b = torch.zeros((2, 32), device=dev, dtype=torch.bfloat16)
    lhs_b[0, 0] = bf16_max
    rhs_b[0, 0] = 0.5
    rhs_b[0, 1] = 0.0
    out_init = torch.full((2, 32, 32), 5.0, device=dev, dtype=torch.bfloat16)
    sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(lhs_b, rhs_b, cu2, out=out_init, add_to_output=True)
    assert out_init[0, 0, 0].float().item() == 2.0**127
    assert out_init[0, 0, 1].float().item() == 5.0
    assert out_init[1, 0, 0].float().item() == 5.0

    # CUDA Graph dynamic boundary transition: captured on normal input, replayed after mutating to BF16_MAX!
    xg_dyn = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _ = sm90.sm90_mxfp8_linear_fn(xg_dyn, wb, use_32x32_weights=True)
    torch.cuda.current_stream().wait_stream(s)
    g_ovf = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_ovf, stream=s):
        yg_dyn = sm90.sm90_mxfp8_linear_fn(xg_dyn, wb, use_32x32_weights=True)
    xg_dyn.zero_()
    xg_dyn[0, 0] = bf16_max
    g_ovf.replay()
    torch.cuda.synchronize()
    assert yg_dyn[0, 0].float().item() == 2.0**127
    assert yg_dyn[0, 1].float().item() == 0.0

    # P2 #3: (M > 0, K == 0) preserves leading row count M
    x_k0 = torch.empty((4, 0), device=dev, dtype=torch.bfloat16)
    w0_k0 = torch.empty((32, 0), device=dev, dtype=torch.bfloat16)
    w1_k0 = torch.zeros((64, 32), device=dev, dtype=torch.bfloat16)
    assert sm90.sm90_mxfp8_linear_fn(x_k0, w0_k0).shape == (4, 32)
    assert sm90.sm90_mxfp8_tanh_gelu_mlp_fn(x_k0, w0_k0, w1_k0).shape == (4, 64)

    # P2 #4: batch dim e = 65536 (> CUDA maxGridSize[1] = 65535) works cleanly via grid X folding
    w_big = torch.ones((65536, 32, 32), device=dev, dtype=torch.bfloat16)
    qd_big = sm90.quant_dequant_32x32_bf16(w_big)
    assert qd_big.shape == (65536, 32, 32) and qd_big[-1, 0, 0].item() == 1.0
    w32_big = sm90.quantize_mxfp8_weight_32x32(w_big)
    deq_big = sm90.dequant_weight_32x32_bf16(w32_big.qdata, w32_big.tile_scales)
    assert deq_big[-1, 0, 0].item() == 1.0
    col_big = sm90.quant_dequant_1x32_col_bf16(w_big)
    assert col_big[-1, 0, 0].item() == 1.0


def test_enable_wrap_thread_local_isolation_cpu():
    """P2 #7: _ConfigAutoWrap uses thread-local state so concurrent threads never collide."""
    from xllm.distributed.wrap import _ConfigAutoWrap

    results = {}
    barrier = threading.Barrier(2)

    def _worker(tag: str, val: int):
        with enable_wrap(tag=tag, val=val):
            barrier.wait()
            results[tag] = dict(_ConfigAutoWrap.get_kwargs())
        results[f"{tag}_after"] = _ConfigAutoWrap.is_in_autowrap_context()

    t1 = threading.Thread(target=_worker, args=("a", 1))
    t2 = threading.Thread(target=_worker, args=("b", 2))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert results == {"a": {"tag": "a", "val": 1}, "b": {"tag": "b", "val": 2}, "a_after": False, "b_after": False}


# =============================================================================
# 7. Round-2 Review Regressions (R2 P1 #1..#16)
# =============================================================================


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8.9")
def test_r2_output_weight_scale_and_direct_autograd_validation_cuda(monkeypatch):
    """R2 P1 #1, #2, #11, #13, #15, #16: out/w_q/scale validation, direct .apply(), FSDP marker, CC gating."""
    dev = torch.device("cuda:0")
    x = torch.randn((32, 32), device=dev, dtype=torch.bfloat16)
    w = torch.randn((2, 32, 32), device=dev, dtype=torch.bfloat16) * 0.1
    cu2 = torch.tensor([0, 16, 32], device=dev, dtype=torch.int32)
    cu1 = torch.tensor([0, 32], device=dev, dtype=torch.int32)
    aq, asf = sm90.quantize_varlen_m_packed_sm90(x, cu2)
    qk, sfk = sm90.quantize_varlen_k_packed_sm90(x, cu2)
    w32 = sm90.quantize_mxfp8_weight_32x32(w)

    # R2 P1 #1: undersized / wrong-device / unsupported-dtype `out` and missing `out` for add_to_output
    with pytest.raises(ValueError):
        sm90.sm90_mxfp8_grouped_gemm_fwd(aq, asf, w32, cu2, out=torch.empty((16, 32), device=dev, dtype=torch.bfloat16))
    with pytest.raises(ValueError):
        sm90.sm90_mxfp8_grouped_gemm_fwd(aq, asf, w32, cu2, out=torch.empty((32, 32), device="cpu", dtype=torch.bfloat16))
    with pytest.raises(ValueError):
        sm90.sm90_mxfp8_grouped_gemm_fwd(aq, asf, w32, cu2, out=torch.empty((32, 32), device=dev, dtype=torch.int32))
    with pytest.raises(ValueError):
        sm90.sm90_mxfp8_grouped_gemm_dgrad(aq, asf, w32, cu2, out=torch.empty((32, 16), device=dev, dtype=torch.bfloat16))
    with pytest.raises(ValueError):
        sm90.sm90_mxfp8_grouped_gemm_wgrad(qk, sfk, qk, sfk, cu2, out=torch.empty((1, 32, 32), device=dev, dtype=torch.bfloat16))
    with pytest.raises(ValueError):
        sm90.sm90_mxfp8_grouped_gemm_wgrad(qk, sfk, qk, sfk, cu2, add_to_output=True, out=None)
    with pytest.raises(ValueError):
        sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(x, x, cu2, out=torch.empty((1, 32, 32), device=dev, dtype=torch.bfloat16))
    with pytest.raises(ValueError):
        sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(x, x, cu2, add_to_output=True, out=None)
    # Even on M=0 early return, undersized out must be rejected!
    x0 = torch.empty((0, 32), device=dev, dtype=torch.bfloat16)
    cu0 = torch.tensor([0, 0, 0], device=dev, dtype=torch.int32)
    aq0, asf0 = sm90.quantize_varlen_m_packed_sm90(x0, cu0)
    with pytest.raises(ValueError):
        sm90.sm90_mxfp8_grouped_gemm_fwd(aq0, asf0, w32, cu0, out=torch.empty((0, 16), device=dev, dtype=torch.bfloat16))

    # R2 P1 #2: mismatched optional packed weight (w_q, w_sf) shape / pairing / device
    w1_nom = torch.randn((1, 32, 32), device=dev, dtype=torch.bfloat16)
    aq1, asf1 = sm90.quantize_varlen_m_packed_sm90(x, cu1)
    wq_bad = torch.zeros((1, 1, 32), device=dev, dtype=torch.float8_e4m3fn)
    wsf_bad = torch.full((1, 1, 1), 127, device=dev, dtype=torch.uint8)
    with pytest.raises(ValueError):
        sm90.sm90_mxfp8_grouped_gemm_fwd(aq1, asf1, w1_nom, cu1, w_q=wq_bad, w_sf=None)
    with pytest.raises(ValueError):
        sm90.sm90_mxfp8_grouped_gemm_fwd(aq1, asf1, w1_nom, cu1, w_q=wq_bad, w_sf=wsf_bad)
    with pytest.raises(ValueError):
        sm90.sm90_mxfp8_grouped_gemm_fwd(aq1, asf1, w1_nom.cpu(), cu1)

    # R2 P1 #11: unpacked dense scale shape validated before pack_sf_128x4 (missing entries rejected!)
    w64_q = torch.ones((64, 64), device=dev, dtype=torch.float32).to(torch.float8_e4m3fn)
    sc_tiny = torch.full((1, 1), 127, device=dev, dtype=torch.uint8)
    with pytest.raises(ValueError):
        sm90.dequant_dense_3d_bf16(w64_q, sc_tiny, quant_dim=-1)
    with pytest.raises(ValueError):
        sm90.dequant_dense_3d_bf16(w64_q, sc_tiny, quant_dim=-2)

    # R2 P1 #13: direct _Sm90Mxfp8GroupedLinearFunc.apply & _Sm90Mxfp8GroupedExpertsFunc.apply validate & normalize strided cu
    with pytest.raises(ValueError):
        sm90._Sm90Mxfp8GroupedLinearFunc.apply(x, w, torch.tensor([0, 64, 64], dtype=torch.int32), True, False, 0)
    with pytest.raises(ValueError):
        sm90._Sm90Mxfp8GroupedLinearFunc.apply(x, w, torch.tensor([0, 32], dtype=torch.int32), True, False, 0)
    # Strided CUDA cu_seqlens_m on a boundary-hit fallback must normalize cleanly!
    bf16_max = torch.finfo(torch.bfloat16).max
    x_ovf = torch.zeros((2, 32), device=dev, dtype=torch.bfloat16)
    x_ovf[0, 0] = bf16_max
    w_ovf = torch.zeros((2, 32, 32), device=dev, dtype=torch.bfloat16)
    w_ovf[0, 0, 0] = 0.5
    cu_strided = torch.tensor([0, 999, 1, 999, 2, 999], device=dev, dtype=torch.int32)[::2]
    assert not cu_strided.is_contiguous()
    y_st = sm90._Sm90Mxfp8GroupedLinearFunc.apply(x_ovf, w_ovf, cu_strided, True, False, 0)
    assert y_st[0, 0].float().item() == 2.0**127
    # Direct GroupedExpertsFunc validates cu_seqlens_m too
    w13_e = torch.zeros((2 * 64, 32), device=dev, dtype=torch.bfloat16)
    w2_e = torch.zeros((2 * 32, 32), device=dev, dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        sm90._Sm90Mxfp8GroupedExpertsFunc.apply(x, w2_e, None, None, w13_e, torch.tensor([0, 64, 64], dtype=torch.int32), 2, True, False)

    # R2 P1 #15: _fsdp_flattened detected even if FlatParameter import fails
    import importlib

    real_import_module = importlib.import_module

    def _fail_flat_param(name, *args, **kwargs):
        if "flat_param" in name:
            raise ImportError("simulated missing flat_param")
        return real_import_module(name, *args, **kwargs)

    m_flat = nn.Linear(32, 32)
    m_flat.weight._fsdp_flattened = True
    monkeypatch.setattr(importlib, "import_module", _fail_flat_param)
    assert sm90._is_fsdp_managed_module(m_flat) is True
    assert sm90.should_cache_mxfp8_weight(m_flat, True) is False
    monkeypatch.undo()

    # R2 P1 #16: quantize_mxfp8_weight_32x32 uses portable fallback on CC < 8.9 (SM80/SM86)
    w_ref = sm90.quantize_mxfp8_weight_32x32(w)
    monkeypatch.setattr(sm90, "_cuda_compute_capability", lambda _dev=None: (8, 0))
    w_sm80 = sm90.quantize_mxfp8_weight_32x32(w)
    assert torch.equal(w_sm80.qdata.view(torch.uint8), w_ref.qdata.view(torch.uint8))
    assert torch.equal(w_sm80.tile_scales.view(torch.uint8), w_ref.tile_scales.view(torch.uint8))
    with pytest.raises(RuntimeError):
        sm90.quant_dequant_1x32_row_bf16(x)


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8.9")
def test_r2_dot_overflow_fp64_cancellation_fp16_add_autocast_and_k0_capture_cuda(monkeypatch):
    """R2 P1 #4, #5, #6, #7, #8: dot overflow, cancellation residual, FP16 add, autocast, K=0 capture."""
    dev = torch.device("cuda:0")

    # R2 P1 #4: two K blocks contributing -2^127 and +2^128 from finite BF16 powers of 2 -> exact +2^127!
    xa = torch.zeros((2, 64), device=dev, dtype=torch.bfloat16)
    xa[0, 0] = 2.0**64
    xa[0, 32] = 2.0**64
    wb = torch.zeros((32, 64), device=dev, dtype=torch.bfloat16)
    wb[0, 0] = -(2.0**63)
    wb[0, 32] = 2.0**64
    y_dense = sm90.sm90_mxfp8_linear_fn(xa, wb, use_32x32_weights=True)
    assert y_dense[0, 0].float().item() == 2.0**127
    wg = wb.unsqueeze(0).repeat(2, 1, 1)
    y_grp = sm90.sm90_mxfp8_grouped_linear_fn(xa, wg, [1, 1], use_32x32_weights=True)
    assert y_grp[0, 0].float().item() == 2.0**127
    # Also test forced capture fallback on varlen_m with -2^127 + 2^128
    monkeypatch.setenv("XLLM_SM90_MXFP8_GROUPED_BACKEND", "torch")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    xa_f32 = xa.float()
    wg_f32 = wg.float()
    with torch.cuda.stream(s):
        _ = sm90.sm90_mxfp8_grouped_linear_fn(xa_f32, wg_f32, [1, 1], use_32x32_weights=True)
    torch.cuda.current_stream().wait_stream(s)
    g_dot = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_dot, stream=s):
        y_cap_dot = sm90.sm90_mxfp8_grouped_linear_fn(xa_f32, wg_f32, [1, 1], use_32x32_weights=True)
    g_dot.replay()
    torch.cuda.synchronize()
    assert y_cap_dot[0, 0].item() == 2.0**127
    monkeypatch.delenv("XLLM_SM90_MXFP8_GROUPED_BACKEND", raising=False)

    # R2 P1 #5: packed fallback preserves finite cancellation residual 256^2 + (2^-9)^2 - 256^2 = 2^-18
    cu1 = torch.tensor([0, 1], device=dev, dtype=torch.int32)
    qa_f32 = torch.zeros((1, 64), device=dev, dtype=torch.float32)
    qa_f32[0, 0] = 256.0
    qa_f32[0, 1] = 2.0**-9
    qa_f32[0, 32] = 256.0
    qa_fp8 = qa_f32.to(torch.float8_e4m3fn)
    # Packed varlen_m SF: (1, 1, 1, 32, 4, 4) with scale byte 247 (2^120) for both K-blocks
    a_sf_2d = torch.full((1, 2), 247, device=dev, dtype=torch.uint8)
    a_sf_packed = sm90.pack_sf_128x4(a_sf_2d).unsqueeze(0).view(torch.float8_e8m0fnu)
    wb_f32 = torch.zeros((1, 32, 64), device=dev, dtype=torch.float32)
    wb_f32[0, 0, 0] = 256.0
    wb_f32[0, 0, 1] = 2.0**-9
    wb_f32[0, 0, 32] = -256.0
    wb_fp8 = wb_f32.to(torch.float8_e4m3fn)
    wb_sc = torch.full((1, 1, 2), 7, device=dev, dtype=torch.uint8).view(torch.float8_e8m0fnu)  # 2^-120
    w_cancel = sm90.MXFP8Weight32x32(qdata=wb_fp8, tile_scales=wb_sc)
    y_cancel = sm90.sm90_mxfp8_grouped_gemm_fwd(qa_fp8, a_sf_packed, w_cancel, cu1, out_dtype=torch.float32)
    assert y_cancel[0, 0].item() == 2.0**-18

    # R2 P1 #6: FP16 accumulating wgrad rounds ONCE: out = -32 + 256*256 (=65536) -> exact 65504.0 (NOT +Inf!)
    lhs_add = torch.zeros((1, 32), device=dev, dtype=torch.float16)
    rhs_add = torch.zeros((1, 32), device=dev, dtype=torch.float16)
    lhs_add[0, 0] = 256.0
    rhs_add[0, 0] = 256.0
    for backend in ("quack", "torch"):
        monkeypatch.setenv("XLLM_SM90_MXFP8_GROUPED_BACKEND", backend)
        for cu_k, n_e in ((torch.tensor([0, 1], device=dev, dtype=torch.int32), 1),
                          (torch.tensor([0, 1, 1], device=dev, dtype=torch.int32), 2)):
            out_c = torch.full((n_e, 32, 32), -32.0, device=dev, dtype=torch.float16)
            sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(lhs_add, rhs_add, cu_k, out_dtype=torch.float16, out=out_c, add_to_output=True)
            assert out_c[0, 0, 0].item() == 65504.0
            # Non-contiguous FP16 out
            out_nc_base = torch.full((n_e, 32, 64), -32.0, device=dev, dtype=torch.float16)
            out_nc = out_nc_base[:, :, ::2]
            assert not out_nc.is_contiguous()
            sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(lhs_add, rhs_add, cu_k, out_dtype=torch.float16, out=out_nc, add_to_output=True)
            assert out_nc[0, 0, 0].item() == 65504.0
    # Captured non-contiguous FP16 accumulating wgrad under torch backend
    monkeypatch.setenv("XLLM_SM90_MXFP8_GROUPED_BACKEND", "torch")
    cu_k2 = torch.tensor([0, 1, 1], device=dev, dtype=torch.int32)
    out_cap_base = torch.full((2, 32, 64), -32.0, device=dev, dtype=torch.float16)
    out_cap_nc = out_cap_base[:, :, ::2]
    with torch.cuda.stream(s):
        _ = sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(lhs_add, rhs_add, cu_k2, out_dtype=torch.float16, out=out_cap_nc.clone(), add_to_output=True)
    torch.cuda.current_stream().wait_stream(s)
    g_fp16 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_fp16, stream=s):
        sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(lhs_add, rhs_add, cu_k2, out_dtype=torch.float16, out=out_cap_nc, add_to_output=True)
    out_cap_base.fill_(-32.0)
    g_fp16.replay()
    torch.cuda.synchronize()
    assert out_cap_nc[0, 0, 0].item() == 65504.0
    monkeypatch.delenv("XLLM_SM90_MXFP8_GROUPED_BACKEND", raising=False)

    # R2 P1 #7: CUDA BF16 autocast does NOT defeat explicit FP32 output precision (16^2 + 1^2 == 257.0)
    x_ac = torch.zeros((1, 32), device=dev, dtype=torch.float32)
    w_ac = torch.zeros((32, 32), device=dev, dtype=torch.float32)
    x_ac[0, 0], x_ac[0, 1] = 16.0, 1.0
    w_ac[0, 0], w_ac[0, 1] = 16.0, 1.0
    wg_ac = torch.zeros((2, 32, 32), device=dev, dtype=torch.float32)
    wg_ac[0, 0, 0], wg_ac[0, 0, 1] = 16.0, 1.0
    lhs_ac = torch.zeros((2, 32), device=dev, dtype=torch.float32)
    rhs_ac = torch.zeros((2, 32), device=dev, dtype=torch.float32)
    lhs_ac[0, 0], lhs_ac[1, 0] = 16.0, 1.0
    rhs_ac[0, 0], rhs_ac[1, 0] = 16.0, 1.0
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        assert sm90.sm90_mxfp8_linear_fn(x_ac, w_ac, use_32x32_weights=True)[0, 0].item() == 257.0
        for backend in ("quack", "torch"):
            monkeypatch.setenv("XLLM_SM90_MXFP8_GROUPED_BACKEND", backend)
            assert sm90.sm90_mxfp8_grouped_linear_fn(x_ac, wg_ac[:1], [1], use_32x32_weights=True)[0, 0].item() == 257.0
            assert sm90.sm90_mxfp8_grouped_linear_fn(x_ac, wg_ac, [1, 0], use_32x32_weights=True)[0, 0].item() == 257.0
            assert sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(lhs_ac, rhs_ac, torch.tensor([0, 2], device=dev, dtype=torch.int32), out_dtype=torch.float32)[0, 0, 0].item() == 257.0
            assert sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(lhs_ac, rhs_ac, torch.tensor([0, 2, 2], device=dev, dtype=torch.int32), out_dtype=torch.float32)[0, 0, 0].item() == 257.0

    # R2 P1 #8: captured grouped GEMM for K == 0 returns exact zeros (never unwritten memory)
    monkeypatch.setenv("XLLM_SM90_MXFP8_GROUPED_BACKEND", "torch")
    x_k0 = torch.empty((2, 0), device=dev, dtype=torch.float32)
    w_k0 = torch.empty((2, 32, 0), device=dev, dtype=torch.float32)
    with torch.cuda.stream(s):
        _ = sm90.sm90_mxfp8_grouped_linear_fn(x_k0, w_k0, [1, 1], use_32x32_weights=True)
    torch.cuda.current_stream().wait_stream(s)
    g_k0 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_k0, stream=s):
        y_k0 = sm90.sm90_mxfp8_grouped_linear_fn(x_k0, w_k0, [1, 1], use_32x32_weights=True)
    g_k0.replay()
    torch.cuda.synchronize()
    assert y_k0.shape == (2, 32) and (y_k0 == 0.0).all()


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8.9")
def test_r2_neg_overlap_out_fp64_dequant_uint8_neg_routing_and_fallback_capture_cuda():
    """R2 P1 #9, #10, #12, #14: neg/overlapping out, FP64 dequant, uint8/int8 neg routing, fallback capture."""
    dev = torch.device("cuda:0")
    bf16_max = torch.finfo(torch.bfloat16).max

    # R2 P1 #9: negative output view & overlapping output storage in fwd and wgrad_hp (with boundary hit!)
    xa = torch.zeros((2, 32), device=dev, dtype=torch.bfloat16)
    xa[0, 0] = bf16_max
    wb = torch.zeros((2, 32, 32), device=dev, dtype=torch.bfloat16)
    wb[0, 0, 0] = 0.5
    cu2 = torch.tensor([0, 1, 2], device=dev, dtype=torch.int32)
    aq, asf = sm90.quantize_varlen_m_packed_sm90(xa, cu2)
    w32 = sm90.quantize_mxfp8_weight_32x32(wb)
    out_base = torch.zeros((2, 32), device=dev, dtype=torch.bfloat16)
    out_neg = torch._neg_view(out_base)
    sm90.sm90_mxfp8_grouped_gemm_fwd(aq, asf, w32, cu2, out=out_neg)
    assert out_neg[0, 0].float().item() == 2.0**127
    assert out_base[0, 0].float().item() == -(2.0**127)

    # Overlapping out aliasing lhs storage in wgrad_hp with BF16_MAX * 0.5 -> must yield exact 2^127 (NOT NaN!)
    shared = torch.zeros((1, 32, 32), device=dev, dtype=torch.bfloat16)
    shared[0, 0, 0] = bf16_max
    lhs_alias = shared[0]  # (32, 32) shares storage with `shared`!
    rhs_w = torch.zeros((32, 32), device=dev, dtype=torch.bfloat16)
    rhs_w[0, 0] = 0.5
    cu_w1 = torch.tensor([0, 32], device=dev, dtype=torch.int32)
    sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(lhs_alias, rhs_w, cu_w1, out_dtype=torch.bfloat16, out=shared)
    assert shared[0, 0, 0].float().item() == 2.0**127
    assert torch.isfinite(shared).all()

    # Negative output view on wgrad_hp with add_to_output=True
    w_out_base = torch.full((1, 32, 32), -4.0, device=dev, dtype=torch.bfloat16)
    w_out_neg = torch._neg_view(w_out_base)  # logical +4.0
    lhs_s = torch.zeros((32, 32), device=dev, dtype=torch.bfloat16)
    rhs_s = torch.zeros((32, 32), device=dev, dtype=torch.bfloat16)
    lhs_s[0, 0] = 3.0
    rhs_s[0, 0] = 5.0
    sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(lhs_s, rhs_s, cu_w1, out_dtype=torch.bfloat16, out=w_out_neg, add_to_output=True)
    assert w_out_neg[0, 0, 0].float().item() == 19.0

    # R2 P1 #10: explicit FP64 dequantization of (q=256, sf=247) -> exact 2^128 (NOT +Inf!) across all dequantizers
    q256 = torch.full((1, 32, 32), 256.0, device=dev, dtype=torch.float32).to(torch.float8_e4m3fn)
    sc247 = torch.full((1, 1, 1), 247, device=dev, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    w256_gpu = sm90.MXFP8Weight32x32(qdata=q256, tile_scales=sc247)
    w256_cpu = sm90.MXFP8Weight32x32(qdata=q256.cpu(), tile_scales=sc247.cpu())
    w256_cpu_packed = sm90.MXFP8Weight32x32(qdata=q256.cpu(), tile_scales=None, fprop_sf_packed=w256_cpu.fprop_scale())
    assert w256_cpu.dequantize(out_dtype=torch.float64)[0, 0, 0].item() == 2.0**128
    assert w256_cpu_packed.dequantize(out_dtype=torch.float64)[0, 0, 0].item() == 2.0**128
    assert w256_gpu.dequantize(out_dtype=torch.float64)[0, 0, 0].item() == 2.0**128
    assert sm90.dequant_weight_32x32_bf16(q256, sc247, out_dtype=torch.float64)[0, 0, 0].item() == 2.0**128
    assert sm90.dequant_dense_3d_bf16(q256, w256_gpu.fprop_scale(), quant_dim=-1, out_dtype=torch.float64)[0, 0, 0].item() == 2.0**128
    assert sm90.dequant_dense_3d_bf16(q256, w256_gpu.dgrad_scale(), quant_dim=-2, out_dtype=torch.float64)[0, 0, 0].item() == 2.0**128
    sf_vm = sm90.pack_sf_128x4(torch.full((32, 1), 247, device=dev, dtype=torch.uint8)).unsqueeze(0).view(torch.float8_e8m0fnu)
    assert sm90.dequant_varlen_m_bf16(q256[0], sf_vm, cu_w1, out_dtype=torch.float64)[0, 0].item() == 2.0**128
    assert sm90.dequant_varlen_k_bf16(q256[0].t().contiguous(), sf_vm, cu_w1, out_dtype=torch.float64)[0, 0].item() == 2.0**128

    # R2 P1 #12: live CUDA uint8/int8/int16/int32/int64 _neg_view matches eager CPU resolve_neg()!
    gs_u8_cpu = torch._neg_view(torch.tensor([255, 255], dtype=torch.uint8))  # logical [1, 1]
    gs_u8_gpu = torch._neg_view(torch.tensor([255, 255], dtype=torch.uint8, device=dev))
    cu_from_cpu = sm90._group_sizes_to_cu_seqlens_i32(gs_u8_cpu, 2, dev, expected_total_rows=2)
    cu_from_gpu = sm90._group_sizes_to_cu_seqlens_i32(gs_u8_gpu, 2, dev, expected_total_rows=2)
    assert cu_from_cpu.tolist() == [0, 1, 2]
    assert cu_from_gpu.tolist() == [0, 1, 2]
    cu_u8_gpu = torch._neg_view(torch.tensor([0, 255, 254], dtype=torch.uint8, device=dev))  # logical [0, 1, 2]
    assert sm90._cu_to_i32(cu_u8_gpu, dev, expected_total_rows=2).tolist() == [0, 1, 2]
    for signed_dt in (torch.int8, torch.int16, torch.int32, torch.int64):
        gs_s_gpu = torch._neg_view(torch.tensor([-1, -1], dtype=signed_dt, device=dev))
        assert sm90._group_sizes_to_cu_seqlens_i32(gs_s_gpu, 2, dev, expected_total_rows=2).tolist() == [0, 1, 2]
        cu_s_gpu = torch._neg_view(torch.tensor([0, -1, -2], dtype=signed_dt, device=dev))
        assert sm90._cu_to_i32(cu_s_gpu, dev, expected_total_rows=2).tolist() == [0, 1, 2]

    # R2 P1 #14: fallback Expert / GroupRowParallelLinear reject tensor group_sizes under CUDA Graph capture
    from xllm.modules.moe.expert import Expert
    from xllm.modules.model_parallel.layers import GroupRowParallelLinear

    exp_fb = Expert(
        model_dim=32,
        expert_inter_dim=32,
        num_experts=2,
        backend="torch",
        use_mxfp8=False,
    ).to(dev, dtype=torch.bfloat16)
    grpl_fb = GroupRowParallelLinear(
        in_features=32,
        out_features=32,
        num_groups=2,
        backend="torch",
        input_is_parallel=True,
        parallel_output=True,
        use_mxfp8=False,
    ).to(dev, dtype=torch.bfloat16)
    x_fb = torch.randn((4, 32), device=dev, dtype=torch.bfloat16)
    gs_pin = torch.tensor([2, 2], dtype=torch.int32, pin_memory=True)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    for mod_fb in (exp_fb, grpl_fb):
        g_fb = torch.cuda.CUDAGraph()
        with pytest.raises(RuntimeError, match="SM90 MXFP8"):
            with torch.cuda.graph(g_fb, stream=s):
                _ = mod_fb(x_fb, gs_pin)
    torch.cuda.synchronize()


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8.9")
def test_large_k_wgrad_broadcast_capture_and_boundary_flag_guards_cuda(monkeypatch):
    """Verify K >= 2^22 additive wgrad single-add, broadcast/shape capture safety, and boundary-flag validation."""
    dev = torch.device("cuda:0")

    # 1. Large-K (total_k == 2^22) accumulating wgrad must add the contribution ONCE (1.0, never 2.0!)
    k_big = 1 << 22
    cu_big = torch.tensor([0, k_big], device=dev, dtype=torch.int32)
    lhs_big = torch.zeros((k_big, 1), device=dev, dtype=torch.bfloat16)
    rhs_big = torch.zeros((k_big, 1), device=dev, dtype=torch.bfloat16)
    lhs_big[0, 0] = 1.0
    rhs_big[0, 0] = 1.0
    out_hp = torch.zeros((1, 1, 1), device=dev, dtype=torch.float32)
    sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(lhs_big, rhs_big, cu_big, out_dtype=torch.float32, out=out_hp, add_to_output=True)
    assert out_hp.item() == 1.0

    qa_big, sfa_big = sm90.quantize_varlen_k_packed_sm90(lhs_big, cu_big)
    qb_big, sfb_big = sm90.quantize_varlen_k_packed_sm90(rhs_big, cu_big)
    out_pk = torch.zeros((1, 1, 1), device=dev, dtype=torch.float32)
    sm90.sm90_mxfp8_grouped_gemm_wgrad(qa_big, sfa_big, qb_big, sfb_big, cu_big, out_dtype=torch.float32, out=out_pk, add_to_output=True)
    assert out_pk.item() == 1.0
    del lhs_big, rhs_big, qa_big, sfa_big, qb_big, sfb_big

    # 2. Captured varlen_m with expanded/broadcast A and K mismatch validation + spoofed weight container rejection
    monkeypatch.setenv("XLLM_SM90_MXFP8_GROUPED_BACKEND", "torch")
    a_bcast = torch.ones((1, 1), device=dev, dtype=torch.bfloat16).expand(2, 32)
    b_ok = torch.ones((2, 32, 32), device=dev, dtype=torch.bfloat16)
    cu2 = torch.tensor([0, 1, 2], device=dev, dtype=torch.int32)
    with pytest.raises(ValueError, match="K mismatch"):
        sm90._sm90_bf16_grouped_varlen_m(a_bcast, torch.ones((2, 32, 64), device=dev, dtype=torch.bfloat16), cu2, b_is_nk=True)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _ = sm90._sm90_bf16_grouped_varlen_m(a_bcast, b_ok, cu2, b_is_nk=True, out_dtype=torch.float32)
    torch.cuda.current_stream().wait_stream(s)
    g_bc = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_bc, stream=s):
        y_bc = sm90._sm90_bf16_grouped_varlen_m(a_bcast, b_ok, cu2, b_is_nk=True, out_dtype=torch.float32)
    g_bc.replay()
    torch.cuda.synchronize()
    assert torch.all(y_bc == 32.0)
    monkeypatch.delenv("XLLM_SM90_MXFP8_GROUPED_BACKEND", raising=False)

    # Spoofed weight container with shape != qdata.shape rejected before dispatch
    class _SpoofWeight:
        shape = (2, 32, 64)
        ndim = 3
        def __init__(self, qdata, tile_scales):
            self.qdata = qdata
            self.tile_scales = tile_scales

    x64 = torch.zeros((2, 64), device=dev, dtype=torch.bfloat16)
    aq64, asf64 = sm90.quantize_varlen_m_packed_sm90(x64, cu2)
    w_small = sm90.quantize_mxfp8_weight_32x32(torch.zeros((2, 32, 32), device=dev, dtype=torch.bfloat16))
    spoof = _SpoofWeight(w_small.qdata, w_small.tile_scales)
    with pytest.raises(ValueError):
        sm90.sm90_mxfp8_grouped_gemm_fwd(aq64, asf64, spoof, cu2)

    # 3. Undersized / invalid _boundary_flags rejected before launch (preventing OOB atomics)
    g13_f = torch.zeros((2, 64), device=dev, dtype=torch.bfloat16)
    g13_f[0, 0] = 2.0**60
    dh_f = torch.ones((2, 32), device=dev, dtype=torch.bfloat16)
    short_flag = torch.zeros((1,), device=dev, dtype=torch.int32)
    with pytest.raises(ValueError, match="slot"):
        sm90.fused_swiglu_bwd_dual_quant_dequant_varlen_k_bf16(g13_f, dh_f, cu2, _boundary_flags=short_flag)
    with pytest.raises(ValueError, match="int32"):
        sm90.quant_dequant_1x32_row_bf16(x64, _boundary_flag=torch.zeros((1,), device=dev, dtype=torch.float32))
    with pytest.raises(ValueError, match="Device mismatch"):
        sm90.quant_dequant_1x32_row_bf16(x64, _boundary_flag=torch.zeros((1,), device="cpu", dtype=torch.int32))
    with pytest.raises(ValueError, match="contiguous non-negative"):
        sm90.quant_dequant_1x32_row_bf16(x64, _boundary_flag=torch._neg_view(short_flag))


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8.9")
def test_kulisch_cancellation_fp16_single_round_bf16_add_neg_overlap_and_hooks_cuda(monkeypatch):
    """Verify Kulisch cross-block cancellation, single-round FP16/BF16 add, -0.0 preservation, neg/slice overlap, and hooks."""
    dev = torch.device("cuda:0")

    # 1. Contiguous negative FP32 view under torch graph capture add_to_output=True -> logical +1.0 (NOT -1.0!)
    monkeypatch.setenv("XLLM_SM90_MXFP8_GROUPED_BACKEND", "torch")
    lhs_u = torch.zeros((2, 32), device=dev, dtype=torch.bfloat16)
    rhs_u = torch.zeros((2, 32), device=dev, dtype=torch.bfloat16)
    lhs_u[0, 0], rhs_u[0, 0] = 1.0, 1.0
    lhs_u[1, 0], rhs_u[1, 0] = 1.0, 1.0
    cu2 = torch.tensor([0, 1, 2], device=dev, dtype=torch.int32)
    out_neg_base = torch.zeros((2, 32, 32), device=dev, dtype=torch.float32)
    out_neg = torch._neg_view(out_neg_base)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _ = sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(
            lhs_u, rhs_u, cu2, out_dtype=torch.float32, out=torch._neg_view(torch.zeros_like(out_neg_base)), add_to_output=True
        )
    torch.cuda.current_stream().wait_stream(s)
    g_neg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_neg, stream=s):
        sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(lhs_u, rhs_u, cu2, out_dtype=torch.float32, out=out_neg, add_to_output=True)
    out_neg_base.zero_()
    g_neg.replay()
    torch.cuda.synchronize()
    assert out_neg[0, 0, 0].item() == 1.0
    assert out_neg[1, 0, 0].item() == 1.0
    assert out_neg_base[0, 0, 0].item() == -1.0
    monkeypatch.delenv("XLLM_SM90_MXFP8_GROUPED_BACKEND", raising=False)

    # 2. Intersecting UntypedStorage slices with DIFFERENT base data_ptr() detected as overlapping
    big_buf = torch.zeros((64, 32), device=dev, dtype=torch.bfloat16)
    big_buf[1, 0] = 2.0**60
    lhs_sl = big_buf[1:33]  # starts at byte offset 64
    sub_storage = big_buf.untyped_storage()[32:]  # different base data_ptr(), intersects lhs_sl!
    out_sub = torch.empty((0,), device=dev, dtype=torch.bfloat16).set_(sub_storage, 16, (1, 32, 32), (1024, 32, 1))
    assert out_sub.untyped_storage().data_ptr() != lhs_sl.untyped_storage().data_ptr()
    assert sm90._tensors_overlap_bytes(out_sub, lhs_sl) is True
    rhs_sl = torch.zeros((32, 32), device=dev, dtype=torch.bfloat16)
    rhs_sl[0, 0] = 2.0**-60
    cu32 = torch.tensor([0, 32], device=dev, dtype=torch.int32)
    sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(lhs_sl, rhs_sl, cu32, out_dtype=torch.bfloat16, out=out_sub)
    assert out_sub[0, 0, 0].float().item() == 1.0

    # 3. Native wgmma hooks run ONLY after packed-scale validation, nominal-w device check, and output staging
    hook_calls = []
    def _rec_fwd(a_q, a_sf, w, cu, **kw):
        hook_calls.append(("fwd", kw["out"].is_contiguous(), kw["out"].is_neg()))
        kw["out"].fill_(7.0)
        return kw["out"]
    def _rec_dg(dy_q, dy_sf, w, cu, **kw):
        hook_calls.append(("dgrad", kw["out"].is_contiguous(), kw["out"].is_neg()))
        kw["out"].fill_(8.0)
        return kw["out"]
    def _rec_wg(qa, a_sf, qb, b_sf, cu, **kw):
        hook_calls.append(("wgrad", kw["out"].is_contiguous(), kw["out"].is_neg()))
        kw["out"].fill_(9.0)
        return kw["out"]

    old_hooks = dict(sm90._WGMMA_BACKEND_HOOKS)
    old_caps = dict(sm90._WGMMA_BACKEND_CAPS)
    monkeypatch.setenv("XLLM_SM90_MXFP8_GEMM_BACKEND", "wgmma")
    try:
        sm90.register_sm90_wgmma_backend(
            fwd=_rec_fwd,
            dgrad=_rec_dg,
            wgrad=_rec_wg,
            supports_capability=lambda cap: cap >= (9, 0),
        )
        aq1 = torch.zeros((1, 32), device=dev, dtype=torch.uint8)
        sf_zero_tiles = torch.zeros((1, 0, 1, 32, 4, 4), device=dev, dtype=torch.uint8)
        w1 = torch.zeros((1, 32, 32), device=dev, dtype=torch.bfloat16)
        cu1 = torch.tensor([0, 1], device=dev, dtype=torch.int32)
        with pytest.raises(ValueError, match="tiles"):
            sm90.sm90_mxfp8_grouped_gemm_fwd(aq1, sf_zero_tiles, w1, cu1)
        with pytest.raises(ValueError, match="tiles"):
            sm90.sm90_mxfp8_grouped_gemm_dgrad(aq1, sf_zero_tiles, w1, cu1)
        with pytest.raises(ValueError, match="tiles"):
            sm90.sm90_mxfp8_grouped_gemm_wgrad(aq1.t(), torch.zeros((1, 1, 0, 32, 4, 4), device=dev, dtype=torch.uint8), aq1.t(), torch.zeros((1, 1, 0, 32, 4, 4), device=dev, dtype=torch.uint8), cu1)
        sf_ok = torch.zeros((1, 1, 1, 32, 4, 4), device=dev, dtype=torch.uint8)
        wq_ok = torch.zeros((1, 32, 32), device=dev, dtype=torch.uint8)
        wsf_ok = torch.zeros((1, 1, 1, 32, 4, 4), device=dev, dtype=torch.uint8)
        with pytest.raises(ValueError, match="Device mismatch"):
            sm90.sm90_mxfp8_grouped_gemm_fwd(aq1, sf_ok, w1.cpu(), cu1, w_q=wq_ok, w_sf=wsf_ok)
        assert hook_calls == []
        # Valid call with negative out stages disjoint non-negative buffer for hook and writes logical 7.0 back!
        out_hk_base = torch.zeros((1, 32), device=dev, dtype=torch.bfloat16)
        out_hk_neg = torch._neg_view(out_hk_base)
        ret_hk = sm90.sm90_mxfp8_grouped_gemm_fwd(aq1, sf_ok, w1, cu1, out=out_hk_neg)
        assert ret_hk is out_hk_neg
        assert hook_calls == [("fwd", True, False)]
        assert torch.all(out_hk_neg == 7.0) and torch.all(out_hk_base == -7.0)
    finally:
        sm90._WGMMA_BACKEND_HOOKS.clear()
        sm90._WGMMA_BACKEND_HOOKS.update(old_hooks)
        sm90._WGMMA_BACKEND_CAPS.clear()
        sm90._WGMMA_BACKEND_CAPS.update(old_caps)
        monkeypatch.delenv("XLLM_SM90_MXFP8_GEMM_BACKEND", raising=False)

    # 4. Cross-K-block Kulisch exact cancellation: 2^100 + 1 - 2^100 == 1.0 (and negated == -1.0)
    cu_c = torch.tensor([0, 1], device=dev, dtype=torch.int32)
    qa_c = torch.zeros((1, 96), device=dev, dtype=torch.float32)
    qa_c[0, 0], qa_c[0, 32], qa_c[0, 64] = 1.0, 1.0, -1.0
    qa_c_fp8 = qa_c.to(torch.float8_e4m3fn)
    asf_c = sm90.pack_sf_128x4(torch.tensor([[227, 127, 227]], device=dev, dtype=torch.uint8)).unsqueeze(0).view(torch.float8_e8m0fnu)
    wb_c = torch.zeros((1, 32, 96), device=dev, dtype=torch.float32)
    wb_c[0, 0, 0], wb_c[0, 0, 32], wb_c[0, 0, 64] = 1.0, 1.0, 1.0
    wb_c[0, 1, 0], wb_c[0, 1, 32], wb_c[0, 1, 64] = -1.0, -1.0, -1.0  # -2^100 - 1 + 2^100 == -1.0
    w_c = sm90.MXFP8Weight32x32(
        qdata=wb_c.to(torch.float8_e4m3fn),
        tile_scales=torch.full((1, 1, 3), 127, device=dev, dtype=torch.uint8).view(torch.float8_e8m0fnu),
    )
    y_c = sm90.sm90_mxfp8_grouped_gemm_fwd(qa_c_fp8, asf_c, w_c, cu_c, out_dtype=torch.float32)
    assert y_c[0, 0].item() == 1.0
    assert y_c[0, 1].item() == -1.0

    # 5. Staged strided FP16 boundary result avoids double rounding: 65504 + 16 - 2^-12 == 65504.0 (NOT +Inf!)
    lhs_f16 = torch.zeros((64, 32), device=dev, dtype=torch.bfloat16)
    rhs_f16 = torch.zeros((64, 32), device=dev, dtype=torch.bfloat16)
    lhs_f16[0, 0], rhs_f16[0, 0] = 2.0**60, 2.0**-56  # product = +16.0 (triggers boundary flag)
    lhs_f16[32, 0], rhs_f16[32, 0] = 1.0, -(2.0**-12)  # product = -2^-12
    cu64 = torch.tensor([0, 64], device=dev, dtype=torch.int32)
    out_f16_base = torch.full((1, 32, 64), 65504.0, device=dev, dtype=torch.float16)
    out_f16_st = out_f16_base[:, :, ::2]
    assert not out_f16_st.is_contiguous()
    sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(lhs_f16, rhs_f16, cu64, out_dtype=torch.float16, out=out_f16_st, add_to_output=True)
    assert out_f16_st[0, 0, 0].item() == 65504.0
    # Same via packed wgrad
    qa_f16, sfa_f16 = sm90.quantize_varlen_k_packed_sm90(lhs_f16, cu64)
    qb_f16, sfb_f16 = sm90.quantize_varlen_k_packed_sm90(rhs_f16, cu64)
    out_f16_base.fill_(65504.0)
    sm90.sm90_mxfp8_grouped_gemm_wgrad(qa_f16, sfa_f16, qb_f16, sfb_f16, cu64, out_dtype=torch.float16, out=out_f16_st, add_to_output=True)
    assert out_f16_st[0, 0, 0].item() == 65504.0
    # Exact FP16 overflow midpoint 65504 + 16 == 65520 -> +Inf (IEEE-754 RNE)
    rhs_f16[32, 0] = 0.0
    out_f16_base.fill_(65504.0)
    sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(lhs_f16, rhs_f16, cu64, out_dtype=torch.float16, out=out_f16_st, add_to_output=True)
    assert torch.isinf(out_f16_st[0, 0, 0]) and out_f16_st[0, 0, 0].item() > 0

    # 6. Grouped BF16 add_to_output single-rounding (-256 + (16*16 + 1*1) == 1.0) AND empty expert -0.0 signbit preserved
    lhs_bf = torch.zeros((2, 32), device=dev, dtype=torch.bfloat16)
    rhs_bf = torch.zeros((2, 32), device=dev, dtype=torch.bfloat16)
    lhs_bf[0, 0], rhs_bf[0, 0] = 16.0, 16.0
    lhs_bf[1, 0], rhs_bf[1, 0] = 1.0, 1.0
    cu_e1 = torch.tensor([0, 2], device=dev, dtype=torch.int32)
    out_e1_bf = torch.full((1, 32, 32), -256.0, device=dev, dtype=torch.bfloat16)
    sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(lhs_bf, rhs_bf, cu_e1, out_dtype=torch.bfloat16, out=out_e1_bf, add_to_output=True)
    assert out_e1_bf[0, 0, 0].float().item() == 1.0
    cu_e2 = torch.tensor([0, 2, 2], device=dev, dtype=torch.int32)  # expert 1 is empty!
    for backend in ("quack", "torch"):
        monkeypatch.setenv("XLLM_SM90_MXFP8_GROUPED_BACKEND", backend)
        for strided in (False, True):
            for dt in (torch.bfloat16, torch.float16):
                base = torch.full((2, 32, 64 if strided else 32), -256.0, device=dev, dtype=dt)
                base[1].fill_(-0.0)
                dst = base[:, :, ::2] if strided else base
                sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(lhs_bf, rhs_bf, cu_e2, out_dtype=dt, out=dst, add_to_output=True)
                assert dst[0, 0, 0].float().item() == 1.0, f"backend={backend} strided={strided} dt={dt}"
                assert torch.signbit(dst[1, 0, 0]).item() is True, f"-0.0 lost: backend={backend} strided={strided} dt={dt}"
    monkeypatch.delenv("XLLM_SM90_MXFP8_GROUPED_BACKEND", raising=False)


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8.9")
def test_device_checks_unforgeable_cu_sm80_dequant_overlap_quant_e0_and_wide_grid_cuda(monkeypatch):
    """Verify cross-GPU guards, unforgeable autograd cu validation, SM80 dequant gate, quant out overlap, e=0, and wide grids."""
    dev = torch.device("cuda:0")
    other_dev = torch.device("cuda:1") if torch.cuda.device_count() >= 2 else torch.device("cpu")

    # 1. Cross-device mismatch caught BEFORE flag allocation / kernel launch
    x_d0 = torch.randn((4, 32), device=dev, dtype=torch.bfloat16)
    w_d1 = torch.randn((32, 32), device=other_dev, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="Device mismatch"):
        sm90.sm90_mxfp8_linear_fn(x_d0, w_d1)
    with pytest.raises(ValueError, match="Device mismatch"):
        sm90.sm90_mxfp8_tanh_gelu_mlp_fwd_no_grad(x_d0, w_d1, torch.randn((32, 32), device=dev, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="Device mismatch"):
        sm90.sm90_mxfp8_tanh_gelu_mlp_fn(x_d0.requires_grad_(True), w_d1, torch.randn((32, 32), device=dev, dtype=torch.bfloat16))

    # 2. Direct autograd .apply() has no caller-accessible cu_validated bypass and clones untrusted cu against mutation
    w_grp = torch.randn((2, 32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    x_grp = torch.randn((2, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    cu_mut = torch.tensor([0, 1, 2], device=dev, dtype=torch.int32)
    with pytest.raises(TypeError):
        sm90._Sm90Mxfp8GroupedLinearFunc.apply(x_grp, w_grp, cu_mut, True, False, 0, True)
    y_mut = sm90._Sm90Mxfp8GroupedLinearFunc.apply(x_grp, w_grp, cu_mut, True, False, 0)
    cu_mut[1] = 9999  # mutate caller's tensor before backward: must NOT corrupt backward!
    y_mut.sum().backward()
    assert torch.isfinite(x_grp.grad).all() and torch.isfinite(w_grp.grad).all()

    # 3. Packed-only MXFP8Weight32x32.dequantize falls back cleanly on SM80; native dequant launchers gate on CC >= 8.9
    w32_full = sm90.quantize_mxfp8_weight_32x32(torch.randn((1, 32, 32), device=dev, dtype=torch.bfloat16))
    w32_packed_only = sm90.MXFP8Weight32x32(qdata=w32_full.qdata, tile_scales=None, fprop_sf_packed=w32_full.fprop_scale())
    ref_deq = w32_packed_only.dequantize(out_dtype=torch.float32)
    cu_one = torch.tensor([0, 32], device=dev, dtype=torch.int32)
    aq_one, asf_one = sm90.quantize_varlen_m_packed_sm90(torch.randn((32, 32), device=dev, dtype=torch.bfloat16), cu_one)
    qk_one, sfk_one = sm90.quantize_varlen_k_packed_sm90(torch.randn((32, 32), device=dev, dtype=torch.bfloat16), cu_one)
    monkeypatch.setattr(sm90, "_cuda_compute_capability", lambda _dev=None: (8, 0))
    sm80_deq = w32_packed_only.dequantize(out_dtype=torch.float32)
    assert torch.equal(sm80_deq, ref_deq)
    with pytest.raises(RuntimeError):
        sm90.dequant_dense_3d_bf16(w32_full.qdata, w32_full.fprop_scale(), quant_dim=-1)
    with pytest.raises(RuntimeError):
        sm90.dequant_weight_32x32_bf16(w32_full.qdata, w32_full.tile_scales)
    with pytest.raises(RuntimeError):
        sm90.dequant_varlen_m_bf16(aq_one, asf_one, cu_one)
    with pytest.raises(RuntimeError):
        sm90.dequant_varlen_k_bf16(qk_one, sfk_one, cu_one)
    monkeypatch.undo()

    # 4. quantize_varlen_m_packed_sm90: out[1] overlapping FP32 x does not erase x; mutually overlapping out rejected
    x_ov = torch.ones((1, 128), device=dev, dtype=torch.float32)
    cu_ov = torch.tensor([0, 1], device=dev, dtype=torch.int32)
    q_ref, sf_ref = sm90.quantize_varlen_m_packed_sm90(x_ov, cu_ov)
    q_dst = torch.empty((1, 128), device=dev, dtype=torch.float8_e4m3fn)
    sf_alias = x_ov.view(torch.uint8).view(1, 1, 1, 32, 4, 4).view(torch.float8_e8m0fnu)
    q_got, sf_got = sm90.quantize_varlen_m_packed_sm90(x_ov, cu_ov, out=(q_dst, sf_alias))
    assert torch.equal(q_got.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(sf_got.view(torch.uint8), sf_ref.view(torch.uint8))
    # Mutually overlapping out[0] and out[1] rejected
    shared_out = torch.empty((512,), device=dev, dtype=torch.uint8)
    with pytest.raises(ValueError, match="overlap"):
        sm90.quantize_varlen_m_packed_sm90(
            x_ov,
            cu_ov,
            out=(shared_out[:128].view(1, 128).view(torch.float8_e4m3fn), shared_out.view(1, 1, 1, 32, 4, 4).view(torch.float8_e8m0fnu)),
        )

    # 5. Zero hidden width (e == 0) works for separate expert weights w1/w3 forward + backward
    x_e0 = torch.randn((2, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w1_e0 = torch.empty((0, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w3_e0 = torch.empty((0, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w2_e0 = torch.empty((64, 0), device=dev, dtype=torch.bfloat16, requires_grad=True)
    y_e0 = sm90.sm90_mxfp8_grouped_experts_fn(x_e0, [1, 1], 2, w2_e0, w1=w1_e0, w3=w3_e0)
    assert y_e0.shape == (2, 32) and (y_e0 == 0.0).all()
    y_e0.sum().backward()
    assert x_e0.grad is not None and (x_e0.grad == 0.0).all()

    # 6. Wide tensors that would exceed CUDA grid.y = 65535 launch cleanly via flattened 1D grids
    x_wide_row = torch.ones((1, 1 << 24), device=dev, dtype=torch.bfloat16)
    y_wide_row = sm90.quant_dequant_1x32_row_bf16(x_wide_row)
    assert y_wide_row[0, 0].item() == 1.0 and y_wide_row[0, -1].item() == 1.0
    del x_wide_row, y_wide_row
    x_wide_k = torch.ones((1, 1 << 22), device=dev, dtype=torch.bfloat16)
    q_wk, sf_wk = sm90.quantize_varlen_k_packed_sm90(x_wide_k, torch.tensor([0, 1], device=dev, dtype=torch.int32))
    assert q_wk[0, 0].float().item() == 256.0 and q_wk[-1, 0].float().item() == 256.0
    del x_wide_k, q_wk, sf_wk


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8.9")
def test_flag_overlap_alignment_fp16_epilogue_raw_capture_and_mixed_dtypes_cuda(monkeypatch):
    """Verify boundary-flag overlap/alignment rejection, exact FP16/BF16 additive epilogue, raw capture Kulisch, and mixed dtypes."""
    dev = torch.device("cuda:0")

    # 1. Boundary flag overlapping live routing or operands MUST be rejected before launch
    cu = torch.tensor([0, 1], device=dev, dtype=torch.int32)
    aq = torch.ones((1, 32), device=dev, dtype=torch.float32).to(torch.float8_e4m3fn)
    asf = torch.full((1, 1, 1, 32, 4, 4), 171, device=dev, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    with pytest.raises(ValueError, match="overlap"):
        sm90.dequant_varlen_m_bf16(aq, asf, cu, _boundary_flag=cu[:1])
    x_k = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="overlap"):
        sm90.quant_dequant_varlen_k_bf16(x_k, cu, _boundary_flag=cu[:1])
    g13_ov = torch.ones((1, 64), device=dev, dtype=torch.bfloat16)
    dh_ov = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)
    cu3 = torch.tensor([0, 1, 1, 1], device=dev, dtype=torch.int32)
    with pytest.raises(ValueError, match="overlap"):
        sm90.fused_swiglu_bwd_dual_quant_dequant_varlen_k_bf16(g13_ov, dh_ov, cu3, _boundary_flags=cu3[:3])

    # 2. Misaligned 32-bit boundary flag (UntypedStorage byte offset 1) MUST be rejected before atomic_or
    raw_bytes = torch.zeros((16,), device=dev, dtype=torch.uint8)
    misaligned_storage = raw_bytes.untyped_storage()[1:5]
    misaligned_flag = torch.empty((0,), device=dev, dtype=torch.int32).set_(misaligned_storage, 0, (1,), (1,))
    assert misaligned_flag.is_contiguous() and (misaligned_flag.data_ptr() % 4) == 1
    with pytest.raises(ValueError, match="aligned"):
        sm90.quant_dequant_1x32_row_bf16(torch.ones((1, 32), device=dev, dtype=torch.bfloat16), _boundary_flag=misaligned_flag)

    # 3. Fast additive epilogue exact single-rounding: FP16 65504 + (16 - 2^-12) -> 65504.0 (NOT +Inf!)
    # Uses in-range scales (127 and 115) so boundary flags stay clear on E=1, quack, and torch eager!
    for num_e, cu_ep in ((1, torch.tensor([0, 64], device=dev, dtype=torch.int32)), (2, torch.tensor([0, 64, 64], device=dev, dtype=torch.int32))):
        qa_r = torch.zeros((64, 32), device=dev, dtype=torch.float32)
        qb_r = torch.zeros((64, 32), device=dev, dtype=torch.float32)
        qa_r[0, 0] = 4.0
        qb_r[0, 0] = 4.0
        qa_r[32, 0] = -1.0
        qb_r[32, 0] = 1.0
        qa_p = qa_r.to(torch.float8_e4m3fn).t()
        qb_p = qb_r.to(torch.float8_e4m3fn).t()
        sf_a_raw = torch.full((32, 2), 127, device=dev, dtype=torch.uint8)
        sf_a_raw[:, 1] = 115  # 2^-12
        sf_b_raw = torch.full((32, 2), 127, device=dev, dtype=torch.uint8)
        sf_a_p = sm90.pack_sf_128x4(sf_a_raw.view(torch.float8_e8m0fnu)).unsqueeze(0)
        sf_b_p = sm90.pack_sf_128x4(sf_b_raw.view(torch.float8_e8m0fnu)).unsqueeze(0)
        backends = ("torch",) if num_e == 1 else ("quack", "torch")
        for backend in backends:
            monkeypatch.setenv("XLLM_SM90_MXFP8_GROUPED_BACKEND", backend)
            for strided in (False, True):
                base = torch.full((num_e, 32, 64 if strided else 32), 65504.0, device=dev, dtype=torch.float16)
                dst = base[:, :, ::2] if strided else base
                sm90.sm90_mxfp8_grouped_gemm_wgrad(
                    qa_p, sf_a_p, qb_p, sf_b_p, cu_ep, out_dtype=torch.float16, out=dst, add_to_output=True
                )
                assert dst[0, 0, 0].item() == 65504.0, f"num_e={num_e} backend={backend} strided={strided} got={dst[0, 0, 0].item()}"
    monkeypatch.delenv("XLLM_SM90_MXFP8_GROUPED_BACKEND", raising=False)
    # Also verify BF16 TwoSum+RTO helper at extreme exponent separation (2^120 + 2^112 +/- 1.0)
    mid_f32 = torch.tensor([2.0**120 + 2.0**112], device=dev, dtype=torch.float32)
    assert sm90._add_seed_single_round(torch.tensor([-1.0], device=dev, dtype=torch.bfloat16), mid_f32).item() == 2.0**120
    assert sm90._add_seed_single_round(torch.tensor([1.0], device=dev, dtype=torch.bfloat16), mid_f32).item() == 2.0**120 + 2.0**113

    # 4. Raw BF16 capture fallback: exact per-element Kulisch (2^100 + 1 - 2^100 == 1.0 on BOTH varlen_k and varlen_m!)
    monkeypatch.setenv("XLLM_SM90_MXFP8_GROUPED_BACKEND", "torch")
    s = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(s):
        a_rk = torch.tensor([[2.0**100], [1.0]], device=dev, dtype=torch.bfloat16)
        b_rk = torch.tensor([[1.0], [1.0]], device=dev, dtype=torch.bfloat16)
        cu_rk = torch.tensor([0, 2, 2], device=dev, dtype=torch.int32)
        out_rk = torch.tensor([[[-2.0**100]], [[-0.0]]], device=dev, dtype=torch.float32)
        # Warmup outside capture
        _ = sm90._sm90_bf16_grouped_varlen_k(a_rk, b_rk, cu_rk, out_dtype=torch.float32, out=out_rk.clone(), add_to_output=True)
        g_rk = torch.cuda.CUDAGraph()
        out_rk.copy_(torch.tensor([[[-2.0**100]], [[-0.0]]], device=dev, dtype=torch.float32))
        with torch.cuda.graph(g_rk, stream=s):
            sm90._sm90_bf16_grouped_varlen_k(a_rk, b_rk, cu_rk, out_dtype=torch.float32, out=out_rk, add_to_output=True)
        out_rk.copy_(torch.tensor([[[-2.0**100]], [[-0.0]]], device=dev, dtype=torch.float32))
        g_rk.replay()
        s.synchronize()
        assert out_rk[0, 0, 0].item() == 1.0
        assert torch.signbit(out_rk[1, 0, 0]).item() is True

        a_rm = torch.tensor([[2.0**100, 1.0, -2.0**100]], device=dev, dtype=torch.bfloat16)
        b_rm = torch.ones((2, 1, 3), device=dev, dtype=torch.bfloat16)
        cu_rm = torch.tensor([0, 1, 1], device=dev, dtype=torch.int32)
        out_rm = torch.empty((1, 1), device=dev, dtype=torch.float32)
        g_rm = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_rm, stream=s):
            sm90._sm90_bf16_grouped_varlen_m(a_rm, b_rm, cu_rm, b_is_nk=True, out_dtype=torch.float32, out=out_rm)
        g_rm.replay()
        s.synchronize()
        assert out_rm[0, 0].item() == 1.0
    monkeypatch.delenv("XLLM_SM90_MXFP8_GROUPED_BACKEND", raising=False)

    # 5. Dense mixed dtypes: FP16 x (2^-10) + FP32 w (2^16) must NOT overflow weight to FP16 Inf; FP64 weight rejected!
    x_f16 = torch.zeros((1, 32), device=dev, dtype=torch.float16, requires_grad=True)
    with torch.no_grad():
        x_f16[0, 0] = 2.0**-10
    w_f32 = torch.zeros((32, 32), device=dev, dtype=torch.float32, requires_grad=True)
    with torch.no_grad():
        w_f32[0, 0] = 2.0**16
    y_mix = sm90.sm90_mxfp8_linear_fn(x_f16, w_f32)
    assert y_mix.dtype == torch.float16 and y_mix[0, 0].item() == 64.0
    dy_mix = torch.zeros_like(y_mix)
    dy_mix[0, 0] = 2.0**-10
    y_mix.backward(dy_mix)
    assert x_f16.grad is not None and x_f16.grad.dtype == torch.float16 and x_f16.grad[0, 0].item() == 64.0
    assert w_f32.grad is not None and w_f32.grad.dtype == torch.float32 and w_f32.grad[0, 0].item() == 2.0**-20
    # FP32 x + FP64 w must NOT silently emit FP32 Inf widened to FP64
    x_f32_d = torch.zeros((1, 32), device=dev, dtype=torch.float32)
    w_f64_d = torch.zeros((32, 32), device=dev, dtype=torch.float64, requires_grad=True)
    with pytest.raises((RuntimeError, ValueError)):
        sm90.sm90_mxfp8_linear_fn(x_f32_d, w_f64_d)
    with pytest.raises(ValueError, match="Unsupported"):
        sm90._Sm90Mxfp8LinearFunc.apply(x_f32_d, w_f64_d, x_f32_d, True, False)

    # 6. Separate frozen BF16 w1 + trainable FP32 w3 must accumulate dw3 in FP32 (257.0, NOT BF16 256.0!)
    x_exp = torch.zeros((2, 32), device=dev, dtype=torch.bfloat16)
    x_exp[0, 0] = 16.0
    x_exp[1, 0] = 1.0
    x_exp[:, 1] = 1.0  # drives gate = 32.0 via w1[:, 1]
    w1_bf = torch.zeros((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=False)
    w1_bf[0, 1] = 32.0
    w3_f32 = torch.zeros((32, 32), device=dev, dtype=torch.float32, requires_grad=True)
    w2_bf = torch.zeros((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=False)
    w2_bf[0, 0] = 1.0
    y_exp = sm90.sm90_mxfp8_grouped_experts_fn(x_exp, [2], 1, w2_bf, w1=w1_bf, w3=w3_f32, use_32x32_weights=False)
    dy_exp = torch.zeros_like(y_exp)
    dy_exp[0, 0] = 0.5
    dy_exp[1, 0] = 1.0 / 32.0
    y_exp.backward(dy_exp)
    assert w3_f32.grad is not None and w3_f32.grad.dtype == torch.float32
    assert w3_f32.grad[0, 0].item() == 257.0
    # Also test BOTH trainable w1 (float16) + w3 (float32)
    w1_f16 = w1_bf.to(torch.float16).detach().requires_grad_(True)
    w3_f32_b = w3_f32.detach().clone().requires_grad_(True)
    y_exp2 = sm90.sm90_mxfp8_grouped_experts_fn(x_exp, [2], 1, w2_bf, w1=w1_f16, w3=w3_f32_b, use_32x32_weights=False)
    y_exp2.backward(dy_exp)
    assert w1_f16.grad is not None and w1_f16.grad.dtype == torch.float16
    assert w3_f32_b.grad is not None and w3_f32_b.grad.dtype == torch.float32 and w3_f32_b.grad[0, 0].item() == 257.0


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8.9")
def test_wgmma_hooks_portable_rank_workspace_out_grid_cap_version_and_empty_zero_cuda(monkeypatch):
    """Verify wgmma cached SF/fresh-out/device/capability guards, portable dequant rank, workspace out, grid cap, version bump, and zero_empty overlap."""
    dev = torch.device("cuda:0")

    # 1. Native wgmma hook: cached fprop_sf_packed validated & alias-staged, fresh return populates contiguous out,
    #    device guard sets current device, and SM80 capability rejects hook dispatch.
    cu1 = torch.tensor([0, 32], device=dev, dtype=torch.int32)
    aq1, asf1 = sm90.quantize_varlen_m_packed_sm90(torch.randn((32, 32), device=dev, dtype=torch.bfloat16), cu1)
    w32_base = sm90.quantize_mxfp8_weight_32x32(torch.randn((1, 32, 32), device=dev, dtype=torch.bfloat16))
    valid_fprop_sf = w32_base.fprop_scale()
    valid_dgrad_sf = w32_base.dgrad_scale()

    hook_calls: list[tuple[str, int, int]] = []

    def _fresh_fwd(a_q, a_sf, w, cu, **kw):
        hook_calls.append(("fwd", torch.cuda.current_device(), int(kw["out"].data_ptr()) if kw.get("out") is not None else 0))
        return torch.full((a_q.shape[0], w.qdata.shape[1] if hasattr(w, "qdata") else w.shape[1]), 7.0, dtype=kw["out_dtype"], device=a_q.device)

    def _fresh_dg(dy_q, dy_sf, w, cu, **kw):
        hook_calls.append(("dgrad", torch.cuda.current_device(), int(kw["out"].data_ptr()) if kw.get("out") is not None else 0))
        return torch.full((dy_q.shape[0], w.qdata.shape[2] if hasattr(w, "qdata") else w.shape[2]), 8.0, dtype=kw["out_dtype"], device=dy_q.device)

    def _fresh_wg(qa, a_sf, qb, b_sf, cu, **kw):
        hook_calls.append(("wgrad", torch.cuda.current_device(), int(kw["out"].data_ptr()) if kw.get("out") is not None else 0))
        return torch.full((cu.numel() - 1, qa.shape[0], qb.shape[0]), 9.0, dtype=kw["out_dtype"], device=qa.device)

    old_hooks = dict(sm90._WGMMA_BACKEND_HOOKS)
    old_caps = dict(sm90._WGMMA_BACKEND_CAPS)
    monkeypatch.setenv("XLLM_SM90_MXFP8_GEMM_BACKEND", "wgmma")
    try:
        sm90.register_sm90_wgmma_backend(
            fwd=_fresh_fwd,
            dgrad=_fresh_dg,
            wgrad=_fresh_wg,
            supports_capability=lambda cap: cap >= (9, 0),
        )
        # Empty cached fprop_sf_packed with valid tile_scales MUST be rejected before hook!
        w_bad_cache = sm90.MXFP8Weight32x32(
            qdata=w32_base.qdata,
            tile_scales=w32_base.tile_scales,
            fprop_sf_packed=torch.empty((0,), device=dev, dtype=torch.uint8).view(torch.float8_e8m0fnu),
        )
        with pytest.raises(ValueError, match="fprop_sf_packed"):
            sm90.sm90_mxfp8_grouped_gemm_fwd(aq1, asf1, w_bad_cache, cu1)
        assert hook_calls == []

        # Valid cached fprop_sf_packed aliasing `out` MUST trigger staging so hook gets a disjoint `out`!
        out_alias_buf = torch.zeros((32, 32), device=dev, dtype=torch.bfloat16)
        sf_alias_out = out_alias_buf.view(torch.uint8).reshape(-1)[:512].view(1, 1, 1, 32, 4, 4).view(torch.float8_e8m0fnu)
        w_alias_cache = sm90.MXFP8Weight32x32(
            qdata=w32_base.qdata, tile_scales=w32_base.tile_scales, fprop_sf_packed=sf_alias_out
        )
        ret_alias = sm90.sm90_mxfp8_grouped_gemm_fwd(aq1, asf1, w_alias_cache, cu1, out=out_alias_buf)
        assert ret_alias is out_alias_buf and (out_alias_buf == 7.0).all()
        assert hook_calls[-1][2] != int(out_alias_buf.data_ptr())

        # Contiguous disjoint `out` MUST still be populated when hook returns a fresh tensor!
        out_contig_f = torch.zeros((32, 32), device=dev, dtype=torch.bfloat16)
        ret_f = sm90.sm90_mxfp8_grouped_gemm_fwd(aq1, asf1, w32_base, cu1, out=out_contig_f)
        assert ret_f is out_contig_f and (out_contig_f == 7.0).all()
        out_contig_d = torch.zeros((32, 32), device=dev, dtype=torch.bfloat16)
        w32_with_dg = sm90.MXFP8Weight32x32(qdata=w32_base.qdata, tile_scales=w32_base.tile_scales, dgrad_sf_packed=valid_dgrad_sf)
        ret_d = sm90.sm90_mxfp8_grouped_gemm_dgrad(aq1, asf1, w32_with_dg, cu1, out=out_contig_d)
        assert ret_d is out_contig_d and (out_contig_d == 8.0).all()
        qk1, sfk1 = sm90.quantize_varlen_k_packed_sm90(torch.randn((32, 32), device=dev, dtype=torch.bfloat16), cu1)
        out_contig_w = torch.zeros((1, 32, 32), device=dev, dtype=torch.bfloat16)
        ret_w = sm90.sm90_mxfp8_grouped_gemm_wgrad(qk1, sfk1, qk1, sfk1, cu1, out=out_contig_w)
        assert ret_w is out_contig_w and (out_contig_w == 9.0).all()

        # Multi-GPU device guard: cuda:0 current while operands live on cuda:1
        if torch.cuda.device_count() >= 2:
            dev1 = torch.device("cuda:1")
            torch.cuda.set_device(0)
            hook_calls.clear()
            sm90.sm90_mxfp8_grouped_gemm_fwd(
                aq1.to(dev1),
                asf1.to(dev1),
                sm90.MXFP8Weight32x32(qdata=w32_base.qdata.to(dev1), tile_scales=w32_base.tile_scales.to(dev1)),
                cu1.to(dev1),
            )
            assert hook_calls == [("fwd", 1, hook_calls[0][2])]

        # Mocked SM80 must NOT invoke native SM90 wgmma hook
        hook_calls.clear()
        monkeypatch.setattr(sm90, "_cuda_compute_capability", lambda _d=None: (8, 0))
        with pytest.raises(RuntimeError):
            sm90.sm90_mxfp8_grouped_gemm_fwd(aq1, asf1, w32_base, cu1)
        assert hook_calls == []
    finally:
        sm90._WGMMA_BACKEND_HOOKS.clear()
        sm90._WGMMA_BACKEND_HOOKS.update(old_hooks)
        sm90._WGMMA_BACKEND_CAPS.clear()
        sm90._WGMMA_BACKEND_CAPS.update(old_caps)
        monkeypatch.delenv("XLLM_SM90_MXFP8_GEMM_BACKEND", raising=False)
        monkeypatch.undo()

    # 2. Portable packed-only MXFP8Weight32x32.dequantize preserves 2D rank and rejects batch mismatch
    w2d_native = sm90.MXFP8Weight32x32(qdata=w32_base.qdata[0], tile_scales=None, fprop_sf_packed=valid_fprop_sf)
    ref_2d = w2d_native.dequantize(out_dtype=torch.float32)
    assert ref_2d.shape == (32, 32)
    w2d_cpu = sm90.MXFP8Weight32x32(qdata=w32_base.qdata[0].cpu(), tile_scales=None, fprop_sf_packed=valid_fprop_sf.cpu())
    cpu_2d = w2d_cpu.dequantize(out_dtype=torch.float32)
    assert cpu_2d.shape == (32, 32) and torch.equal(cpu_2d, ref_2d.cpu())
    w_bad_batch = sm90.MXFP8Weight32x32(
        qdata=w32_base.qdata.expand(4, 32, 32).contiguous().cpu(), tile_scales=None, fprop_sf_packed=valid_fprop_sf.cpu()
    )
    with pytest.raises(ValueError, match="fprop_sf_packed"):
        w_bad_batch.dequantize(out_dtype=torch.float32)

    # 3. quantize_varlen_m_packed_sm90: disjoint slices in ONE workspace accepted; internal overlap rejected!
    x_ws = torch.randn((1, 128), device=dev, dtype=torch.bfloat16)
    cu_ws = torch.tensor([0, 1], device=dev, dtype=torch.int32)
    q_ws_ref, sf_ws_ref = sm90.quantize_varlen_m_packed_sm90(x_ws, cu_ws)
    ws = torch.empty((640,), device=dev, dtype=torch.uint8)
    q_ws_out = ws[:128].view(1, 128).view(torch.float8_e4m3fn)
    sf_ws_out = ws[128:640].view(1, 1, 1, 32, 4, 4).view(torch.float8_e8m0fnu)
    q_ws_got, sf_ws_got = sm90.quantize_varlen_m_packed_sm90(x_ws, cu_ws, out=(q_ws_out, sf_ws_out))
    assert torch.equal(q_ws_got.view(torch.uint8), q_ws_ref.view(torch.uint8))
    assert torch.equal(sf_ws_got.view(torch.uint8), sf_ws_ref.view(torch.uint8))
    # Internally overlapping destination (strides (1, 1) on shape (2, 32)) MUST be rejected!
    ov_q = torch.empty((64,), device=dev, dtype=torch.uint8).as_strided((2, 32), (1, 1)).view(torch.float8_e4m3fn)
    ov_sf = torch.empty((1, 1, 1, 32, 4, 4), device=dev, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    with pytest.raises(ValueError, match="internal memory overlap"):
        sm90.quantize_varlen_m_packed_sm90(
            torch.randn((2, 32), device=dev, dtype=torch.bfloat16),
            torch.tensor([0, 2], device=dev, dtype=torch.int32),
            out=(ov_q, ov_sf),
        )
    # Internally overlapping GEMM out also rejected!
    ov_gemm_out = torch.empty((128,), device=dev, dtype=torch.bfloat16).as_strided((32, 32), (1, 1))
    with pytest.raises(ValueError, match="internal memory overlap"):
        sm90.sm90_mxfp8_grouped_gemm_fwd(aq1, asf1, w32_base, cu1, out=ov_gemm_out)

    # 4. Bounded 1D grid-stride loops: monkeypatch _MAX_TRITON_GRID_X = 2 and verify bit-exact parity!
    x_gs = torch.randn((40, 256), device=dev, dtype=torch.bfloat16)
    cu_gs = torch.tensor([0, 17, 40], device=dev, dtype=torch.int32)
    w_gs = torch.randn((2, 64, 128), device=dev, dtype=torch.bfloat16)
    g13_gs = torch.randn((40, 256), device=dev, dtype=torch.bfloat16)
    dh_gs = torch.randn((40, 128), device=dev, dtype=torch.bfloat16)
    ref_row = sm90.quant_dequant_1x32_row_bf16(x_gs)
    ref_col = sm90.quant_dequant_1x32_col_bf16(w_gs)
    ref_32 = sm90.quant_dequant_32x32_bf16(w_gs)
    ref_vk = sm90.quant_dequant_varlen_k_bf16(x_gs, cu_gs)
    ref_sw = sm90.fused_swiglu_quant_dequant_1x32_bf16(g13_gs)
    ref_swb = sm90.fused_swiglu_bwd_dual_quant_dequant_varlen_k_bf16(g13_gs, dh_gs, cu_gs)
    ref_tg = sm90.fused_tanh_gelu_quant_dequant_1x32_bf16(x_gs)
    ref_tgb = sm90.fused_tanh_gelu_fwd_bwd_bf16(x_gs, x_gs)
    ref_qvm, ref_sfvm = sm90.quantize_varlen_m_packed_sm90(x_gs, cu_gs)
    ref_qvk, ref_sfvk = sm90.quantize_varlen_k_packed_sm90(x_gs, cu_gs)
    ref_w32 = sm90.quantize_mxfp8_weight_32x32(w_gs)
    ref_dvm = sm90.dequant_varlen_m_bf16(ref_qvm, ref_sfvm, cu_gs)
    ref_dvk = sm90.dequant_varlen_k_bf16(ref_qvk, ref_sfvk, cu_gs)
    ref_dw32 = sm90.dequant_weight_32x32_bf16(ref_w32.qdata, ref_w32.tile_scales)
    ref_dd1 = sm90.dequant_dense_3d_bf16(ref_w32.qdata, ref_w32.fprop_scale(), quant_dim=-1)
    ref_dd2 = sm90.dequant_dense_3d_bf16(ref_w32.qdata, ref_w32.dgrad_scale(), quant_dim=-2)

    monkeypatch.setattr(sm90, "_MAX_TRITON_GRID_X", 2)
    assert torch.equal(sm90.quant_dequant_1x32_row_bf16(x_gs), ref_row)
    assert torch.equal(sm90.quant_dequant_1x32_col_bf16(w_gs), ref_col)
    assert torch.equal(sm90.quant_dequant_32x32_bf16(w_gs), ref_32)
    assert torch.equal(sm90.quant_dequant_varlen_k_bf16(x_gs, cu_gs), ref_vk)
    assert torch.equal(sm90.fused_swiglu_quant_dequant_1x32_bf16(g13_gs), ref_sw)
    got_swb = sm90.fused_swiglu_bwd_dual_quant_dequant_varlen_k_bf16(g13_gs, dh_gs, cu_gs)
    for g_t, r_t in zip(got_swb, ref_swb):
        assert torch.equal(g_t, r_t)
    assert torch.equal(sm90.fused_tanh_gelu_quant_dequant_1x32_bf16(x_gs), ref_tg)
    got_tgb = sm90.fused_tanh_gelu_fwd_bwd_bf16(x_gs, x_gs)
    assert torch.equal(got_tgb[0], ref_tgb[0]) and torch.equal(got_tgb[1], ref_tgb[1])
    got_qvm, got_sfvm = sm90.quantize_varlen_m_packed_sm90(x_gs, cu_gs)
    assert torch.equal(got_qvm.view(torch.uint8), ref_qvm.view(torch.uint8))
    assert torch.equal(got_sfvm.view(torch.uint8), ref_sfvm.view(torch.uint8))
    got_qvk, got_sfvk = sm90.quantize_varlen_k_packed_sm90(x_gs, cu_gs)
    assert torch.equal(got_qvk.view(torch.uint8), ref_qvk.view(torch.uint8))
    assert torch.equal(got_sfvk.view(torch.uint8), ref_sfvk.view(torch.uint8))
    got_w32 = sm90.quantize_mxfp8_weight_32x32(w_gs)
    assert torch.equal(got_w32.qdata.view(torch.uint8), ref_w32.qdata.view(torch.uint8))
    assert torch.equal(got_w32.tile_scales.view(torch.uint8), ref_w32.tile_scales.view(torch.uint8))
    assert torch.equal(sm90.dequant_varlen_m_bf16(ref_qvm, ref_sfvm, cu_gs), ref_dvm)
    assert torch.equal(sm90.dequant_varlen_k_bf16(ref_qvk, ref_sfvk, cu_gs), ref_dvk)
    assert torch.equal(sm90.dequant_weight_32x32_bf16(ref_w32.qdata, ref_w32.tile_scales), ref_dw32)
    assert torch.equal(sm90.dequant_dense_3d_bf16(ref_w32.qdata, ref_w32.fprop_scale(), quant_dim=-1), ref_dd1)
    assert torch.equal(sm90.dequant_dense_3d_bf16(ref_w32.qdata, ref_w32.dgrad_scale(), quant_dim=-2), ref_dd2)
    # Multi-chunk (> BLOCK_E=1024) int64 routing validation check
    gs_many = torch.zeros((4096,), device=dev, dtype=torch.int32)
    gs_many[0] = 3
    gs_many[-1] = 5
    cu_many = sm90._group_sizes_to_cu_seqlens_i32(gs_many, 4096, dev, expected_total_rows=8)
    assert cu_many.shape == (4097,) and cu_many[0].item() == 0 and cu_many[-1].item() == 8
    cu_many2 = sm90._cu_to_i32(cu_many, dev, expected_total_rows=8)
    assert torch.equal(cu_many2, cu_many)
    monkeypatch.undo()

    # 5. Raw Triton/quack writes MUST bump PyTorch autograd version counter so saved-tensor checks catch mutation!
    out_v = torch.ones((1, 32, 32), device=dev, dtype=torch.float32, requires_grad=True)
    loss_v = out_v.square().sum()
    monkeypatch.setattr(sm90, "_FORCE_FALLBACK_K_THRESHOLD", 16)
    with torch.no_grad():
        lhs_v = torch.ones((32, 32), device=dev, dtype=torch.bfloat16)
        rhs_v = torch.ones((32, 32), device=dev, dtype=torch.bfloat16)
        sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(lhs_v, rhs_v, cu1, out_dtype=torch.float32, out=out_v)
    monkeypatch.undo()
    with pytest.raises(RuntimeError, match="inplace operation"):
        loss_v.backward()

    # 6. zero_empty_groups_triton overlapping cu_seqlens snapshots offsets before writing!
    cu_self = torch.tensor([0, 1, 2, 2], device=dev, dtype=torch.int32)
    out_self = cu_self[:3].view(3, 1)
    assert sm90.zero_empty_groups_triton(out_self, cu_self) is True
    assert out_self.view(-1).tolist() == [0, 1, 0]
    assert cu_self[-1].item() == 2


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8.9")
def test_alignment_mixed_capture_replay_flag_version_and_kulisch_carry_cuda(monkeypatch):
    """Verify misaligned pointer rejection, captured mixed-dtype dw3 invariance, replay invalidation, flag version bump, and Kulisch carry."""
    dev = torch.device("cuda:0")

    def _misaligned_cuda_view(dtype: torch.dtype, shape: tuple[int, ...], vals=None) -> torch.Tensor:
        el = torch.empty((), dtype=dtype).element_size()
        nbytes = int(math.prod(shape)) * el
        raw = torch.zeros((nbytes + 16,), device=dev, dtype=torch.uint8)
        if vals is not None:
            src_bytes = torch.tensor(vals, device=dev, dtype=dtype).contiguous().view(torch.uint8)
            raw[1 : 1 + src_bytes.numel()].copy_(src_bytes)
        st = raw.untyped_storage()[1 : 1 + nbytes]
        strides = []
        acc = 1
        for s in reversed(shape):
            strides.append(acc)
            acc *= s
        strides.reverse()
        t = torch.empty((0,), device=dev, dtype=dtype).set_(st, 0, shape, tuple(strides))
        assert t.is_contiguous() and (t.data_ptr() % el) == 1
        return t

    # 1. Misaligned routing & GEMM tensors MUST be rejected before any typed Triton load/store!
    bad_cu64 = _misaligned_cuda_view(torch.int64, (2,), [0, 1])
    with pytest.raises(ValueError, match="aligned"):
        sm90._cu_to_i32(bad_cu64, dev, expected_total_rows=1)
    bad_gs64 = _misaligned_cuda_view(torch.int64, (1,), [1])
    with pytest.raises(ValueError, match="aligned"):
        sm90._group_sizes_to_cu_seqlens_i32(bad_gs64, 1, dev, expected_total_rows=1)
    bad_out_f32 = _misaligned_cuda_view(torch.float32, (1, 32, 32))
    cu1 = torch.tensor([0, 32], device=dev, dtype=torch.int32)
    lhs32 = torch.ones((32, 32), device=dev, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="aligned"):
        sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(lhs32, lhs32, cu1, out_dtype=torch.float32, out=bad_out_f32)
    with pytest.raises(ValueError, match="aligned"):
        sm90.zero_empty_groups_triton(bad_out_f32, cu1)
    bad_a_bf16 = _misaligned_cuda_view(torch.bfloat16, (1, 32))
    with pytest.raises(ValueError, match="aligned"):
        sm90._sm90_bf16_grouped_varlen_m(bad_a_bf16, torch.ones((1, 32, 32), device=dev, dtype=torch.bfloat16), torch.tensor([0, 1], device=dev, dtype=torch.int32), b_is_nk=True)

    # 2. Captured FP16 dw3 MUST stay identical (1 + 2^-10) whether FP32 w1 also requests grad or not!
    monkeypatch.setenv("XLLM_SM90_MXFP8_GROUPED_BACKEND", "torch")
    s_cap = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(s_cap):
        x_m = torch.zeros((3, 32), device=dev, dtype=torch.bfloat16)
        x_m[:, 1] = 1.0  # drives gate = 32.0 via w1[0, 1] = 32.0
        x_m[0, 0] = 1.0
        x_m[1, 0] = 2.0**-6
        x_m[2, 0] = 2.0**-13
        w2_m = torch.zeros((64, 32), device=dev, dtype=torch.bfloat16)
        w2_m[0, 0] = 1.0
        dy_m = torch.zeros((3, 32), device=dev, dtype=torch.bfloat16)
        dy_m[0, 0] = 2.0**-5
        dy_m[1, 0] = 2.0**-10
        dy_m[2, 0] = 2.0**-17
        gs_m = torch.tensor([3, 0], device=dev, dtype=torch.int32)

        def _capture_dw3(w1_req_grad: bool) -> float:
            w1_t = torch.zeros((64, 32), device=dev, dtype=torch.float32, requires_grad=w1_req_grad)
            with torch.no_grad():
                w1_t[0, 1] = 32.0
            w3_t = torch.zeros((64, 32), device=dev, dtype=torch.float16, requires_grad=True)
            # Warmup outside capture
            y_w = sm90.sm90_mxfp8_grouped_experts_fn(x_m, gs_m, 2, w2_m, w1=w1_t, w3=w3_t, use_32x32_weights=False)
            y_w.backward(dy_m)
            w3_t.grad = None
            if w1_req_grad:
                w1_t.grad = None
            g_m = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_m, stream=s_cap):
                y_c = sm90.sm90_mxfp8_grouped_experts_fn(x_m, gs_m, 2, w2_m, w1=w1_t, w3=w3_t, use_32x32_weights=False)
                y_c.backward(dy_m)
            g_m.replay()
            s_cap.synchronize()
            assert w3_t.grad is not None and w3_t.grad.dtype == torch.float16
            return float(w3_t.grad[0, 0].item())

        dw3_only = _capture_dw3(False)
        dw3_both = _capture_dw3(True)
        expected_f16 = float(torch.tensor(1.0 + 2.0**-10, dtype=torch.float16).item())
        assert dw3_only == expected_f16, f"dw3_only={dw3_only} != {expected_f16}"
        assert dw3_both == expected_f16, f"dw3_both={dw3_both} != {expected_f16}"
    monkeypatch.delenv("XLLM_SM90_MXFP8_GROUPED_BACKEND", raising=False)

    # 3. Boundary-flag atomics MUST bump version counter so saved-tensor index_select backward catches mutation!
    p_idx = torch.tensor([1.0, 2.0], device=dev, dtype=torch.float32, requires_grad=True)
    flag_idx = torch.zeros((1,), device=dev, dtype=torch.int32)
    loss_idx = p_idx.index_select(0, flag_idx).sum()
    q_b = torch.ones((1, 32, 32), device=dev, dtype=torch.float32).to(torch.float8_e4m3fn)
    sc_b = torch.full((1, 1, 1), 171, device=dev, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    _ = sm90.dequant_weight_32x32_bf16(q_b, sc_b, _boundary_flag=flag_idx)
    assert flag_idx[0].item() == 1
    with pytest.raises(RuntimeError, match="inplace operation"):
        loss_idx.backward()
    # Dual SwiGLU 3-slot flags also bump version counter!
    flag_sw = torch.zeros((3,), device=dev, dtype=torch.int32)
    loss_sw = p_idx.index_select(0, flag_sw[:1]).sum()
    g13_sw = torch.full((1, 64), 2.0**60, device=dev, dtype=torch.bfloat16)
    dh_sw = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)
    _ = sm90.fused_swiglu_bwd_dual_quant_dequant_varlen_k_bf16(
        g13_sw, dh_sw, torch.tensor([0, 1], device=dev, dtype=torch.int32), _boundary_flags=flag_sw
    )
    with pytest.raises(RuntimeError, match="inplace operation"):
        loss_sw.backward()

    # 4. CUDA Graph replay invalidates active dedup cache AND bumps version counters of captured mutated outputs!
    s_rep = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(s_rep):
        x_rep = torch.zeros((4, 32), device=dev, dtype=torch.bfloat16)
        w_rep = torch.ones((32, 32), device=dev, dtype=torch.bfloat16)
        g_fill = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_fill, stream=s_rep):
            x_rep.fill_(1.0)
        x_rep.zero_()
        with sm90.sm90_act_qd_dedup_scope(x_rep):
            y_zero = sm90.sm90_mxfp8_linear_fn(x_rep, w_rep)
            assert (y_zero == 0.0).all()
            g_fill.replay()
            y_ones = sm90.sm90_mxfp8_linear_fn(x_rep, w_rep)
            assert (y_ones == 32.0).all(), f"Stale dedup hit after replay: {y_ones[0, 0].item()}"

        # Replay of captured raw wgrad write MUST trip eager autograd saved-tensor version check!
        monkeypatch.setenv("XLLM_SM90_MXFP8_GROUPED_BACKEND", "torch")
        a_cg = torch.ones((2, 32), device=dev, dtype=torch.bfloat16)
        b_cg = torch.ones((2, 32), device=dev, dtype=torch.bfloat16)
        cu_cg = torch.tensor([0, 2, 2], device=dev, dtype=torch.int32)
        out_cg = torch.zeros((2, 32, 32), device=dev, dtype=torch.float32)
        _ = sm90._sm90_bf16_grouped_varlen_k(a_cg, b_cg, cu_cg, out_dtype=torch.float32, out=out_cg.clone())
        g_wg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_wg, stream=s_rep):
            sm90._sm90_bf16_grouped_varlen_k(a_cg, b_cg, cu_cg, out_dtype=torch.float32, out=out_cg)
        s_rep.synchronize()
        p_cg = torch.ones_like(out_cg, requires_grad=True)
        loss_cg = (p_cg * out_cg).sum()
        g_wg.replay()
        s_rep.synchronize()
        with pytest.raises(RuntimeError, match="inplace operation"):
            loss_cg.backward()
        monkeypatch.delenv("XLLM_SM90_MXFP8_GROUPED_BACKEND", raising=False)

    # 5. Periodic _kulisch_carry_propagate (tested directly with CARRY_MASK=3 across +/- cancellation!)
    k_carry = 32
    a_car = torch.zeros((1, k_carry), device=dev, dtype=torch.bfloat16)
    b_car = torch.ones((1, 1, k_carry), device=dev, dtype=torch.bfloat16)
    vals_car = [2.0**100, -2.0**100, -1.0, 255.0 / 256.0] * 8  # sum = 8 * (-1/256) = -1/32
    for idx_k, v_k in enumerate(vals_car):
        a_car[0, idx_k] = v_k
    out_car_m = torch.empty((1, 1), device=dev, dtype=torch.float32)
    cu_car = torch.tensor([0, 1], device=dev, dtype=torch.int32)
    sm90._mxfp8_block_scaled_fallback_varlen_m_kernel[(1,)](
        a_car, a_car, b_car, b_car, cu_car, out_car_m, cu_car, cu_car,
        1, 1, k_carry, 1, 0, 0, 0, int(b_car.stride(0)), int(b_car.stride(1)), 0, 0,
        IS_VARLEN=True, A_KIND=5, B_KIND=4, B_IS_NK=True, NEGATE_A_Q=False, NEGATE_B_Q=False,
        FORCE_RUN=True, CARRY_MASK=3, num_warps=4,
    )
    assert out_car_m[0, 0].item() == -1.0 / 32.0
    out_car_k = torch.empty((1, 1, 1), device=dev, dtype=torch.float32)
    cu_car_k = torch.tensor([0, k_carry], device=dev, dtype=torch.int32)
    sm90._mxfp8_block_scaled_fallback_varlen_k_kernel[(1,)](
        a_car.t().contiguous(), a_car.t().contiguous(), b_car.view(k_carry, 1).contiguous(), b_car.view(k_carry, 1).contiguous(),
        cu_car_k, out_car_k, cu_car_k, cu_car_k,
        k_carry, 1, 1, 1, 0, 0, int(out_car_k.stride(0)), int(out_car_k.stride(1)),
        IS_VARLEN=True, A_KIND=3, B_KIND=3, NEGATE_A_Q=False, NEGATE_B_Q=False,
        ADD_TO_OUTPUT=False, FORCE_RUN=True, CARRY_MASK=3, num_warps=4,
    )
    assert out_car_k[0, 0, 0].item() == -1.0 / 32.0


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8.9")
def test_exact_overlap_grad_out_wgmma_contracts_mixed_fallback_and_dtype_parity_cuda(monkeypatch):
    """Verify exact overlap checks, pack_sf out validation, grad-tracked out rejection, wgmma contracts, fallback dtypes, FP64 rejection, and dequant parity."""
    dev = torch.device("cuda:0")

    # 1. Exact overlap predicates accept valid interleaved views and reject true collisions
    buf_ov = torch.empty((2048,), device=dev, dtype=torch.uint8)
    valid_q_interleaved = buf_ov.as_strided((2, 32), (3, 2)).view(torch.float8_e4m3fn)
    assert sm90._tensor_has_internal_overlap(valid_q_interleaved) is False
    sf_disjoint = torch.empty((1, 1, 1, 32, 4, 4), device=dev, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    x_2x32 = torch.randn((2, 32), device=dev, dtype=torch.bfloat16)
    cu_2 = torch.tensor([0, 2], device=dev, dtype=torch.int32)
    q_ref2, sf_ref2 = sm90.quantize_varlen_m_packed_sm90(x_2x32, cu_2)
    q_got2, sf_got2 = sm90.quantize_varlen_m_packed_sm90(x_2x32, cu_2, out=(valid_q_interleaved, sf_disjoint))
    assert torch.equal(q_got2.view(torch.uint8), q_ref2.view(torch.uint8))
    assert torch.equal(sf_got2.view(torch.uint8), sf_ref2.view(torch.uint8))

    # Even bytes for q_out + odd bytes for sf_out in ONE shared workspace -> disjoint!
    ws_eo = torch.empty((1024,), device=dev, dtype=torch.uint8)
    q_even = ws_eo[0::2][:128].view(1, 128).view(torch.float8_e4m3fn)
    sf_odd = ws_eo[1::2][:512].view(1, 1, 1, 32, 4, 4).view(torch.float8_e8m0fnu)
    assert sm90._tensors_overlap_bytes_exact(q_even, sf_odd) is False
    x_1x128 = torch.randn((1, 128), device=dev, dtype=torch.bfloat16)
    cu_1 = torch.tensor([0, 1], device=dev, dtype=torch.int32)
    q_ref128, sf_ref128 = sm90.quantize_varlen_m_packed_sm90(x_1x128, cu_1)
    q_got128, sf_got128 = sm90.quantize_varlen_m_packed_sm90(x_1x128, cu_1, out=(q_even, sf_odd))
    assert torch.equal(q_got128.view(torch.uint8), q_ref128.view(torch.uint8))
    assert torch.equal(sf_got128.view(torch.uint8), sf_ref128.view(torch.uint8))

    # 3D tangled collision (2+3==5) rejected; 3D separated valid view accepted
    assert sm90._tensor_has_internal_overlap(buf_ov.as_strided((2, 2, 2), (2, 3, 5))) is True
    assert sm90._tensor_has_internal_overlap(torch.empty((4096,), device=dev, dtype=torch.uint8).as_strided((4, 2, 32), (1000, 3, 2))) is False

    # 2. pack_sf_128x4 rejects overlapping out and preserves exact identity for valid out
    sc_128x4 = torch.randint(100, 150, (128, 4), device=dev, dtype=torch.uint8)
    bad_sf_out = torch.empty((64,), device=dev, dtype=torch.uint8).as_strided((1, 1, 32, 4, 4), (1, 1, 1, 1, 1))
    with pytest.raises(ValueError, match="internal memory overlap"):
        sm90.pack_sf_128x4(sc_128x4, out=bad_sf_out)
    good_sf_out = torch.empty((1, 1, 32, 4, 4), device=dev, dtype=torch.uint8)
    ret_sf = sm90.pack_sf_128x4(sc_128x4, out=good_sf_out)
    assert ret_sf is good_sf_out and torch.equal(good_sf_out, sm90.pack_sf_128x4(sc_128x4))

    # 3. Grad-tracked destinations rejected when grad mode enabled (preventing silent zero/stale gradients)
    seed_g = torch.ones((1, 32, 32), device=dev, dtype=torch.float16, requires_grad=True)
    out_seed_g = seed_g.clone()
    z32 = torch.zeros((32, 32), device=dev, dtype=torch.bfloat16)
    cu32 = torch.tensor([0, 32], device=dev, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="requires_grad"):
        sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(z32, z32, cu32, out_dtype=torch.float16, out=out_seed_g, add_to_output=True)
    x_zg = torch.ones((1, 32), device=dev, dtype=torch.float32, requires_grad=True)
    y_zg = 2.0 * x_zg
    with pytest.raises(RuntimeError, match="requires_grad"):
        sm90.zero_empty_groups_triton(y_zg, torch.tensor([0, 0], device=dev, dtype=torch.int32))
    assert (y_zg == 2.0).all()

    # 4. Native wgmma contracts: dgrad fprop_sf alias staging, partial-overlap return, bad-shape return,
    #    default Hopper-only (9, 0) capability gating, and arbitrary non-Tensor w rejection!
    aq32, asf32 = sm90.quantize_varlen_m_packed_sm90(torch.ones((32, 32), device=dev, dtype=torch.bfloat16), cu32)
    w_unit = sm90.quantize_mxfp8_weight_32x32(torch.ones((1, 32, 32), device=dev, dtype=torch.bfloat16))
    fprop_sf_buf = w_unit.fprop_scale().clone()
    dgrad_sf_buf = w_unit.dgrad_scale().clone()
    w_packed_both = sm90.MXFP8Weight32x32(
        qdata=w_unit.qdata, tile_scales=None, fprop_sf_packed=fprop_sf_buf, dgrad_sf_packed=dgrad_sf_buf
    )
    old_hooks = dict(sm90._WGMMA_BACKEND_HOOKS)
    old_caps = dict(sm90._WGMMA_BACKEND_CAPS)
    monkeypatch.setenv("XLLM_SM90_MXFP8_GEMM_BACKEND", "wgmma")
    try:
        # 4a. Default SM90-only hook skipped on non-(9, 0) (e.g., B300 (10, 3)), invoked on mocked (9, 0)
        default_calls: list[str] = []
        def _hopper_only_fwd(a_q, a_sf, w, cu, **kw):
            default_calls.append("fwd")
            return torch.full((a_q.shape[0], w.qdata.shape[1]), 42.0, dtype=kw["out_dtype"], device=a_q.device)
        sm90.register_sm90_wgmma_backend(fwd=_hopper_only_fwd)
        if tuple(torch.cuda.get_device_capability(dev)) != (9, 0):
            res_skip = sm90.sm90_mxfp8_grouped_gemm_fwd(aq32, asf32, w_unit, cu32)
            assert default_calls == [] and (res_skip == 32.0).all()
        with monkeypatch.context() as mp:
            mp.setattr(sm90, "_cuda_compute_capability", lambda _d=None: (9, 0))
            res_h90 = sm90.sm90_mxfp8_grouped_gemm_fwd(aq32, asf32, w_unit, cu32)
            assert default_calls == ["fwd"] and (res_h90 == 42.0).all()

        # 4b. Dgrad alias staging protects fprop_sf_packed when out aliases it and hook calls w.dequantize()!
        def _dg_zero_then_deq(dy_q, dy_sf, w, cu, **kw):
            kw["out"].zero_()
            w_deq = w.dequantize(out_dtype=torch.float32)
            kw["out"].copy_(w_deq[0, : dy_q.shape[0], : kw["out"].shape[1]].to(kw["out"].dtype))
            return kw["out"]
        sm90.register_sm90_wgmma_backend(
            dgrad=_dg_zero_then_deq, supports_capability=lambda cap: cap >= (9, 0)
        )
        out_alias_fprop = fprop_sf_buf.view(torch.uint8).reshape(-1)[:512].view(torch.float32).view(4, 32)
        aq4, asf4 = sm90.quantize_varlen_m_packed_sm90(torch.ones((4, 32), device=dev, dtype=torch.bfloat16), torch.tensor([0, 4], device=dev, dtype=torch.int32))
        ret_dg = sm90.sm90_mxfp8_grouped_gemm_dgrad(aq4, asf4, w_packed_both, torch.tensor([0, 4], device=dev, dtype=torch.int32), out_dtype=torch.float32, out=out_alias_fprop)
        assert ret_dg is out_alias_fprop and (out_alias_fprop == 1.0).all()

        # 4c. Partial-overlap return copied cleanly; wrong broadcastable shape rejected!
        ov_buf = torch.zeros((33, 32), device=dev, dtype=torch.bfloat16)
        ov_out = ov_buf[:-1]
        def _partial_ov_fwd(a_q, a_sf, w, cu, **kw):
            ov_buf[1:].fill_(6.0)
            return ov_buf[1:]
        sm90.register_sm90_wgmma_backend(fwd=_partial_ov_fwd, supports_capability=lambda cap: cap >= (9, 0))
        ret_pov = sm90.sm90_mxfp8_grouped_gemm_fwd(aq32, asf32, w_unit, cu32, out=ov_out)
        assert ret_pov is ov_out and (ov_out == 6.0).all()

        def _bad_shape_fwd(a_q, a_sf, w, cu, **kw):
            return torch.ones((1, 32), device=dev, dtype=kw["out_dtype"])
        sm90.register_sm90_wgmma_backend(fwd=_bad_shape_fwd, supports_capability=lambda cap: cap >= (9, 0))
        with pytest.raises(ValueError, match="shape"):
            sm90.sm90_mxfp8_grouped_gemm_fwd(aq32, asf32, w_unit, cu32, out=torch.empty((32, 32), device=dev, dtype=torch.bfloat16))
        with pytest.raises(ValueError, match="shape"):
            sm90.sm90_mxfp8_grouped_gemm_fwd(aq32, asf32, w_unit, cu32)

        # 4d. Arbitrary non-Tensor non-weight-container object rejected before hook!
        class _BadShapedWeight:
            shape = (1, 32, 32)
            device = torch.device("cpu")
        bad_w_calls: list[str] = []
        sm90.register_sm90_wgmma_backend(
            fwd=lambda *a, **kw: bad_w_calls.append("fwd") or torch.zeros((32, 32), device=dev, dtype=torch.bfloat16),
            dgrad=lambda *a, **kw: bad_w_calls.append("dgrad") or torch.zeros((32, 32), device=dev, dtype=torch.bfloat16),
            supports_capability=lambda cap: cap >= (9, 0),
        )
        with pytest.raises(TypeError, match="weight"):
            sm90.sm90_mxfp8_grouped_gemm_fwd(aq32, asf32, _BadShapedWeight(), cu32)
        with pytest.raises(TypeError, match="weight"):
            sm90.sm90_mxfp8_grouped_gemm_dgrad(aq32, asf32, _BadShapedWeight(), cu32)
        assert bad_w_calls == []
    finally:
        sm90._WGMMA_BACKEND_HOOKS.clear()
        sm90._WGMMA_BACKEND_HOOKS.update(old_hooks)
        sm90._WGMMA_BACKEND_CAPS.clear()
        sm90._WGMMA_BACKEND_CAPS.update(old_caps)
        monkeypatch.delenv("XLLM_SM90_MXFP8_GEMM_BACKEND", raising=False)

    # 5. Consistent mixed-dtype fallback: eager FP32->BF16 grouped varlen_m & unaligned FP16/FP32 linear_fn
    a_f32_2 = torch.ones((2, 32), device=dev, dtype=torch.float32)
    b_f32_2 = torch.full((2, 32, 32), 2.0, device=dev, dtype=torch.float32)
    y_m_bf16 = sm90._sm90_bf16_grouped_varlen_m(
        a_f32_2, b_f32_2, torch.tensor([0, 1, 2], device=dev, dtype=torch.int32), b_is_nk=True, out_dtype=torch.bfloat16
    )
    assert y_m_bf16.dtype == torch.bfloat16 and (y_m_bf16 == 64.0).all()
    x_un_f16 = torch.ones((1, 32), device=dev, dtype=torch.float16, requires_grad=True)
    w_un_f32 = torch.full((31, 32), 2.0, device=dev, dtype=torch.float32, requires_grad=True)
    y_un = sm90.sm90_mxfp8_linear_fn(x_un_f16, w_un_f32)
    assert y_un.dtype == torch.float16 and y_un.shape == (1, 31) and (y_un == 64.0).all()
    y_un.sum().backward()
    assert x_un_f16.grad is not None and x_un_f16.grad.dtype == torch.float16
    assert w_un_f32.grad is not None and w_un_f32.grad.dtype == torch.float32

    # 6. Public HP quantizers reject FP64 (e.g. finite 2^130 never silently poisoned to NaN tile!)
    w_f64_130 = torch.full((32, 32), 2.0**130, device=dev, dtype=torch.float64)
    with pytest.raises(ValueError, match="Unsupported"):
        sm90.quantize_mxfp8_weight_32x32(w_f64_130)
    with pytest.raises(ValueError, match="Unsupported"):
        sm90.quantize_mxfp8_weight_32x32(w_f64_130.cpu())
    with pytest.raises(ValueError, match="Unsupported"):
        sm90.quant_dequant_1x32_row_bf16(w_f64_130)
    with pytest.raises(ValueError, match="Unsupported"):
        sm90.quantize_varlen_m_packed_sm90(w_f64_130, cu32)
    with pytest.raises(ValueError, match="Unsupported"):
        sm90.quantize_varlen_k_packed_sm90(w_f64_130, cu32)
    with pytest.raises(ValueError, match="Unsupported"):
        sm90.fused_tanh_gelu_fwd_bwd_bf16(w_f64_130, w_f64_130)
    # _add_seed_single_round rejects FP32 seed directly (only FP16/BF16 supported)
    with pytest.raises(ValueError, match="float16 or bfloat16"):
        sm90._add_seed_single_round(torch.ones((1,), device=dev, dtype=torch.float32), torch.ones((1,), device=dev, dtype=torch.float32))

    # 7. Uniform packed-only dequantize() and dequant_dense_3d_bf16 validation across CUDA and CPU
    for d_chk in (dev, torch.device("cpu")):
        q_empty_b2 = torch.empty((2, 0, 32), device=d_chk, dtype=torch.uint8).view(torch.float8_e4m3fn)
        sf_b1 = torch.empty((1, 0, 1, 32, 4, 4), device=d_chk, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        with pytest.raises(ValueError, match="shape"):
            sm90.MXFP8Weight32x32(qdata=q_empty_b2, tile_scales=None, fprop_sf_packed=sf_b1).dequantize()
        if d_chk.type == "cuda":
            with pytest.raises(ValueError, match="shape"):
                sm90.dequant_dense_3d_bf16(q_empty_b2, sf_b1, quant_dim=-1)
        q_2d_32 = torch.zeros((32, 32), device=d_chk, dtype=torch.uint8).view(torch.float8_e4m3fn)
        sf_unpacked = torch.full((32, 1), 127, device=d_chk, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        with pytest.raises(ValueError, match="5D or 6D"):
            sm90.MXFP8Weight32x32(qdata=q_2d_32, tile_scales=None, fprop_sf_packed=sf_unpacked).dequantize()


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8.9")
def test_r6_alignment_and_cuda_graph_replay_hardening(monkeypatch):
    """Regression suite for R6 P0 #1 and P1 #1-#6 (alignment before reads, CUDAGraph replay/streams/lifetime/aliases, FP64 flag)."""
    import gc
    import importlib.util
    import sys

    dev = torch.device("cuda:0")

    def _make_misaligned_f32(shape, strides=None):
        total_elems = int(math.prod(shape))
        if strides is not None:
            total_elems = max(total_elems, 1 + sum((s - 1) * abs(st) for s, st in zip(shape, strides)))
        nbytes = total_elems * 4
        raw = torch.zeros((nbytes + 16,), device=dev, dtype=torch.uint8)
        st = raw.untyped_storage()[1 : 1 + nbytes]
        t = torch.empty((0,), device=dev, dtype=torch.float32)
        t.set_(
            st,
            0,
            shape,
            strides if strides is not None else tuple(torch.empty(shape, dtype=torch.float32).stride()),
        )
        assert (t.data_ptr() % 4) == 1
        return t, raw

    # P0 #1: Alignment validation precedes ALL typed CUDA reads (bias add, reshape copy, bwd dy, wgmma ret)
    x_ok = torch.ones((1, 32), device=dev, dtype=torch.float32)
    w_ok = torch.ones((32, 32), device=dev, dtype=torch.float32)
    bias_mis, _raw_b = _make_misaligned_f32((32,))
    with pytest.raises(ValueError, match="aligned"):
        sm90.sm90_mxfp8_linear_fn(x_ok, w_ok, bias=bias_mis)

    x_nc_mis, _raw_x = _make_misaligned_f32((2, 2, 32), strides=(32, 64, 1))
    with pytest.raises(ValueError, match="aligned"):
        sm90.sm90_mxfp8_linear_fn(x_nc_mis, w_ok)
    with pytest.raises(ValueError, match="aligned"):
        sm90.sm90_mxfp8_tanh_gelu_mlp_fn(x_nc_mis, w_ok, w_ok)

    # Misaligned backward dy rejected before reshape/copy
    x_tr = torch.ones((4, 32), device=dev, dtype=torch.float32, requires_grad=True)
    w_tr = torch.ones((32, 32), device=dev, dtype=torch.float32, requires_grad=True)
    y_tr = sm90.sm90_mxfp8_linear_fn(x_tr, w_tr)
    dy_mis, _raw_dy = _make_misaligned_f32((4, 32))
    with pytest.raises(ValueError, match="aligned"):
        y_tr.backward(dy_mis)

    # Misaligned native wgmma return rejected before cast/copy
    ret_mis, _raw_ret = _make_misaligned_f32((2, 32), strides=(64, 1))
    with pytest.raises(ValueError, match="aligned"):
        sm90._finalize_wgmma_hook_return(ret_mis, None, (2, 32), dev, torch.float32)
    with pytest.raises(ValueError, match="aligned"):
        sm90._finalize_wgmma_hook_return(
            ret_mis, torch.empty((2, 32), device=dev, dtype=torch.float32), (2, 32), dev, torch.float32
        )

    # P1 #1: Joined fork/join capture stream retains replay version tracking
    torch.cuda.synchronize()
    out_join = torch.ones((1, 4, 4), device=dev, dtype=torch.float32)
    cu_empty = torch.tensor([0, 0], device=dev, dtype=torch.int32)
    stream_a = torch.cuda.Stream(device=dev)
    stream_b = torch.cuda.Stream(device=dev)
    ev_fork = torch.cuda.Event()
    ev_join = torch.cuda.Event()
    # Warmup Triton kernel on stream_b before capture
    with torch.cuda.stream(stream_b):
        sm90.zero_empty_groups_triton(out_join, cu_empty)
    torch.cuda.synchronize()
    g_join = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g_join, stream=stream_a):
            ev_fork.record(stream_a)
            stream_b.wait_event(ev_fork)
            with torch.cuda.stream(stream_b):
                sm90.zero_empty_groups_triton(out_join, cu_empty)
            ev_join.record(stream_b)
            stream_a.wait_event(ev_join)
        out_join.fill_(1.0)
        p_join = torch.ones((1, 4, 4), device=dev, dtype=torch.float32, requires_grad=True)
        loss_join = (p_join * out_join).sum()
        g_join.replay()
        torch.cuda.synchronize()
        assert (out_join == 0.0).all()
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss_join.backward()
    finally:
        g_join.reset()
        del g_join

    # P1 #2: Detached temporary buf.detach() passed to zeroer during capture retains replay tracking after temp dies
    buf_det = torch.ones((1, 4, 4), device=dev, dtype=torch.float32)
    g_det = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g_det, stream=stream_a):
            sm90.zero_empty_groups_triton(buf_det.detach(), cu_empty)
        gc.collect()
        buf_det.fill_(1.0)
        p_det = torch.ones((1, 4, 4), device=dev, dtype=torch.float32, requires_grad=True)
        loss_det = (p_det * buf_det).sum()
        g_det.replay()
        torch.cuda.synchronize()
        assert (buf_det == 0.0).all()
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss_det.backward()
    finally:
        g_det.reset()
        del g_det

    # P1 #3: Empty-K wgrad_hp public zeroing & fresh quant_dequant output both register on CUDAGraph capture
    lhs_0 = torch.empty((0, 1), device=dev, dtype=torch.bfloat16)
    rhs_0 = torch.empty((0, 1), device=dev, dtype=torch.bfloat16)
    out_111 = torch.ones((1, 1, 1), device=dev, dtype=torch.float32)
    g_ek = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g_ek, stream=stream_a):
            sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(lhs_0, rhs_0, cu_empty, out=out_111)
        out_111.fill_(1.0)
        p_ek = torch.ones((1, 1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        loss_ek = (p_ek * out_111).sum()
        g_ek.replay()
        torch.cuda.synchronize()
        assert (out_111 == 0.0).all()
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss_ek.backward()
    finally:
        g_ek.reset()
        del g_ek

    x_fresh = torch.ones((2, 32), device=dev, dtype=torch.bfloat16)
    _ = sm90.quant_dequant_1x32_row_bf16(x_fresh)
    torch.cuda.synchronize()
    g_fresh = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g_fresh, stream=stream_a):
            y_fresh = sm90.quant_dequant_1x32_row_bf16(x_fresh)
        x_fresh.fill_(1.0)
        g_fresh.replay()
        torch.cuda.synchronize()
        p_fr = torch.ones_like(y_fresh, requires_grad=True)
        loss_fr = (p_fr * y_fresh).sum()
        x_fresh.zero_()
        g_fresh.replay()
        torch.cuda.synchronize()
        assert (y_fresh == 0.0).all()
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss_fr.backward()
    finally:
        g_fresh.reset()
        del g_fresh

    # P1 #4: Second module import instance subscribes to shared process-wide CUDAGraph replay dispatcher
    alias_name = "_mxfp8_sm90_r6_standalone_alias"
    spec = importlib.util.spec_from_file_location(alias_name, sm90.__file__)
    assert spec is not None and spec.loader is not None
    sm90_alias = importlib.util.module_from_spec(spec)
    sys.modules[alias_name] = sm90_alias
    g_alias = torch.cuda.CUDAGraph()
    try:
        spec.loader.exec_module(sm90_alias)
        x_al = torch.zeros((4, 32), device=dev, dtype=torch.bfloat16)
        w_al = torch.ones((32, 32), device=dev, dtype=torch.bfloat16)
        with torch.cuda.graph(g_alias, stream=stream_a):
            x_al.fill_(1.0)
        torch.cuda.synchronize()
        x_al.zero_()
        with sm90_alias.sm90_act_qd_dedup_scope(x_al):
            y0 = sm90_alias.sm90_mxfp8_linear_fn(x_al, w_al)
            assert (y0 == 0.0).all()
            g_alias.replay()
            torch.cuda.synchronize()
            y1 = sm90_alias.sm90_mxfp8_linear_fn(x_al, w_al)
            assert (y1 == 32.0).all(), f"Expected 32.0 after replay invalidation across module alias, got {y1}"
    finally:
        g_alias.reset()
        del g_alias
        sm90_alias.clear_sm90_act_qd_cache()
        state = getattr(torch.cuda.CUDAGraph, "_xllm_sm90_replay_state", None)
        if state is not None:
            with state["lock"]:
                state["clear_callbacks"].discard(sm90_alias.clear_sm90_act_qd_cache)
        sys.modules.pop(alias_name, None)

    # P1 #5: Scope docstring specifies independent version counters (set_ aliases); explicit clear invalidates
    doc = sm90.sm90_act_qd_dedup_scope.__doc__ or ""
    assert "independent version counter" in doc and "set_(" in doc
    x_st = torch.zeros((4, 32), device=dev, dtype=torch.bfloat16)
    st = x_st.untyped_storage()
    alias_st = torch.empty((0,), device=dev, dtype=torch.bfloat16)
    alias_st.set_(st, x_st.storage_offset(), x_st.shape, x_st.stride())
    w_st = torch.ones((32, 32), device=dev, dtype=torch.bfloat16)
    with sm90.sm90_act_qd_dedup_scope(x_st):
        y_z = sm90.sm90_mxfp8_linear_fn(x_st, w_st)
        assert (y_z == 0.0).all()
        alias_st.fill_(1.0)
        sm90.clear_sm90_act_qd_cache()
        y_o = sm90.sm90_mxfp8_linear_fn(x_st, w_st)
        assert (y_o == 32.0).all()

    # P1 #6: FP64 dequantization never marks _boundary_flag (kernel USE_FP64 branch cannot write it)
    flag_f64 = torch.zeros((1,), device=dev, dtype=torch.int32)
    p_idx = torch.ones((2, 4), device=dev, dtype=torch.float32, requires_grad=True)
    loss_idx = p_idx.index_select(0, flag_f64).sum()
    v_before = flag_f64._version
    w_q32 = sm90.quantize_mxfp8_weight_32x32(torch.ones((1, 32, 32), device=dev, dtype=torch.bfloat16))
    cu_1 = torch.tensor([0, 32], device=dev, dtype=torch.int32)
    aq_1, asf_1 = sm90.quantize_varlen_m_packed_sm90(torch.ones((32, 32), device=dev, dtype=torch.bfloat16), cu_1)
    qk_1, sfk_1 = sm90.quantize_varlen_k_packed_sm90(torch.ones((32, 32), device=dev, dtype=torch.bfloat16), cu_1)
    _ = sm90.dequant_weight_32x32_bf16(w_q32.qdata, w_q32.tile_scales, out_dtype=torch.float64, _boundary_flag=flag_f64)
    _ = sm90.dequant_dense_3d_bf16(w_q32.qdata, w_q32.fprop_scale(), quant_dim=-1, out_dtype=torch.float64, _boundary_flag=flag_f64)
    _ = sm90.dequant_varlen_m_bf16(aq_1, asf_1, cu_1, out_dtype=torch.float64, _boundary_flag=flag_f64)
    _ = sm90.dequant_varlen_k_bf16(qk_1, sfk_1, cu_1, out_dtype=torch.float64, _boundary_flag=flag_f64)
    assert flag_f64._version == v_before, "FP64 dequantization spuriously bumped _boundary_flag version"
    loss_idx.backward()
    assert p_idx.grad is not None and (p_idx.grad[0] == 1.0).all()


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8.9")
def test_r6_overlap_wgmma_ad_fallback_tf32_and_empty_sf_hardening(monkeypatch):
    """Regression suite for R6 P1 #7-#18 and P2 nit."""
    dev = torch.device("cuda:0")

    # P1 #7: Exact overlap predicates accept provably disjoint large layouts
    buf_lg = torch.empty((2_100_000,), device=dev, dtype=torch.bfloat16)
    t_inj_lg = buf_lg.as_strided((2, 1024, 1024), (3, 2048, 2), 0)
    assert not sm90._tensor_has_internal_overlap(t_inj_lg)
    # Also verify opposite-sign flipped contiguous dims
    t_inj_neg = SimpleNamespace(
        shape=(2, 1024, 1024),
        stride=lambda: (3, -2048, 2),
        numel=lambda: 2 * 1024 * 1024,
        is_contiguous=lambda: False,
    )
    assert not sm90._tensor_has_internal_overlap(t_inj_neg)

    d_gap = 1 << 18
    buf_gap = torch.empty((6 * d_gap,), device=dev, dtype=torch.uint8)
    q_gap = buf_gap.as_strided((2, d_gap), (5 * d_gap, 1), 0).view(torch.float8_e4m3fn)
    sf_gap = buf_gap[d_gap : 5 * d_gap].view(torch.float8_e8m0fnu)
    assert not sm90._tensors_overlap_bytes_exact(q_gap, sf_gap)
    # Large interleaved multi-byte blocks (2^19 runs of 100 bytes at stride 500 vs offset 200)
    buf_blk = torch.empty((500 * (1 << 19),), device="cpu", dtype=torch.uint8)
    t_blk_a = buf_blk.as_strided((1 << 19, 100), (500, 1), 0)
    t_blk_b = buf_blk.as_strided((1 << 19, 100), (500, 1), 200)
    assert not sm90._tensors_overlap_bytes_exact(t_blk_a, t_blk_b)
    t_blk_ov = buf_blk.as_strided((1 << 19, 100), (500, 1), 99)
    assert sm90._tensors_overlap_bytes_exact(t_blk_a, t_blk_ov)

    # P1 #8: CPU overlap checks stay on CPU and never sync under torch.set_default_device("cuda") during capture
    buf_sm = torch.empty((1024,), device=dev, dtype=torch.float32)
    t_sm_inj = buf_sm.as_strided((2, 3, 32), (3, 64, 2), 0)
    t_sm_q = buf_sm.view(torch.uint8).as_strided((2, 64), (128, 1), 0)
    t_sm_sf = buf_sm.view(torch.uint8).as_strided((2, 64), (128, 1), 64)
    stream_cap = torch.cuda.Stream(device=dev)
    g_def = torch.cuda.CUDAGraph()
    try:
        torch.set_default_device("cuda")
        with torch.cuda.graph(g_def, stream=stream_cap):
            assert not sm90._tensor_has_internal_overlap(t_sm_inj)
            assert not sm90._tensors_overlap_bytes_exact(t_sm_q, t_sm_sf)
    finally:
        torch.set_default_device("cpu")
        g_def.reset()
        del g_def

    # P1 #9, #10, #11, #12: Native wgmma hook dtype enforcement, reused workspace tracking, atomic resolve, Tensor+container validation
    old_hooks = dict(sm90._WGMMA_BACKEND_HOOKS)
    old_caps = dict(sm90._WGMMA_BACKEND_CAPS)
    old_reg = dict(sm90._WGMMA_BACKEND_REGISTRY)
    try:
        monkeypatch.setenv("XLLM_SM90_MXFP8_GEMM_BACKEND", "wgmma")
        cu2 = torch.tensor([0, 2], device=dev, dtype=torch.int32)
        aq2, asf2 = sm90.quantize_varlen_m_packed_sm90(torch.ones((2, 32), device=dev, dtype=torch.bfloat16), cu2)
        w2 = sm90.quantize_mxfp8_weight_32x32(torch.ones((1, 32, 32), device=dev, dtype=torch.bfloat16))

        # #9: Hook returning FP32 when out=None, out_dtype=torch.float16 is rejected
        sm90.register_sm90_wgmma_backend(
            fwd=lambda *a, **kw: torch.ones((2, 32), device=dev, dtype=torch.float32),
            supports_capability=lambda cap: cap >= (9, 0),
        )
        with pytest.raises(ValueError, match="dtype"):
            sm90.sm90_mxfp8_grouped_gemm_fwd(aq2, asf2, w2, cu2, out_dtype=torch.float16)

        # #10: Reused persistent workspace returned with out=None is isolated (never mutates external version or aliases callers)
        ws = torch.ones((2, 32), device=dev, dtype=torch.float32)
        ws_v0 = int(ws._version)
        call_n = [0]

        def _reuse_hook(*a, **kw):
            call_n[0] += 1
            if call_n[0] == 2:
                with torch.no_grad():
                    ws.fill_(9.0)
            return ws

        sm90.register_sm90_wgmma_backend(fwd=_reuse_hook, supports_capability=lambda cap: cap >= (9, 0))
        r1 = sm90.sm90_mxfp8_grouped_gemm_fwd(aq2, asf2, w2, cu2, out_dtype=torch.float32)
        assert int(ws._version) == ws_v0
        p_ws = torch.ones_like(r1, requires_grad=True)
        loss_ws = (p_ws * r1).sum()
        r2 = sm90.sm90_mxfp8_grouped_gemm_fwd(aq2, asf2, w2, cu2, out_dtype=torch.float32)
        assert (r1 == 1.0).all() and (r2 == 9.0).all()
        loss_ws.backward()
        assert p_ws.grad is not None and (p_ws.grad == 1.0).all()

        # #11: Atomic (hook, predicate) resolution prevents pairing Hopper-only hook A with hook B's predicate
        def _hopper_a(*a, **kw):
            return torch.ones((2, 32), device=dev, dtype=torch.bfloat16)

        def _multi_b(*a, **kw):
            return torch.ones((2, 32), device=dev, dtype=torch.bfloat16)

        sm90.register_sm90_wgmma_backend(fwd=_hopper_a, supports_capability=None)
        hook_a, pred_a = sm90._resolve_wgmma_entry("fwd")
        assert hook_a is _hopper_a and pred_a is None
        # Concurrent swap to multi-arch hook B AFTER resolve does NOT affect resolved (hook_a, pred_a)!
        sm90.register_sm90_wgmma_backend(fwd=_multi_b, supports_capability=lambda cap: cap >= (9, 0))
        if torch.cuda.get_device_capability(dev) != (9, 0):
            assert not sm90._can_use_sm90_wgmma(dev, hook=hook_a, pred=pred_a)
            hook_b, pred_b = sm90._resolve_wgmma_entry("fwd")
            assert hook_b is _multi_b and sm90._can_use_sm90_wgmma(dev, hook=hook_b, pred=pred_b)

        # #12: Tensor subclass/attr-attached container with CPU w.qdata + valid CUDA w_q/w_sf rejected before hook
        hook_calls = []
        sm90.register_sm90_wgmma_backend(
            fwd=lambda *a, **kw: hook_calls.append(a) or torch.ones((2, 32), device=dev, dtype=torch.bfloat16),
            supports_capability=lambda cap: cap >= (9, 0),
        )
        w_hybrid = torch.ones((1, 32, 32), device=dev, dtype=torch.bfloat16)
        w_hybrid.qdata = torch.zeros((1, 32, 32), device="cpu", dtype=torch.uint8).view(torch.float8_e4m3fn)
        w_hybrid.tile_scales = torch.full((1, 1, 1), 127, device="cpu", dtype=torch.uint8).view(torch.float8_e8m0fnu)
        with pytest.raises(ValueError, match="Device mismatch"):
            sm90.sm90_mxfp8_grouped_gemm_fwd(
                aq2, asf2, w_hybrid, cu2, w_q=w2.qdata, w_sf=w2.fprop_scale()
            )
        assert hook_calls == []
    finally:
        sm90._WGMMA_BACKEND_HOOKS.clear()
        sm90._WGMMA_BACKEND_HOOKS.update(old_hooks)
        sm90._WGMMA_BACKEND_CAPS.clear()
        sm90._WGMMA_BACKEND_CAPS.update(old_caps)
        sm90._WGMMA_BACKEND_REGISTRY.clear()
        sm90._WGMMA_BACKEND_REGISTRY.update(old_reg)
        monkeypatch.delenv("XLLM_SM90_MXFP8_GEMM_BACKEND", raising=False)

    # P1 #13: Reverse-mode operand AD & forward-mode AD dual tensors rejected on non-differentiable primitives
    a_tr = torch.tensor([[2.0]], device=dev, dtype=torch.float32, requires_grad=True)
    b_c = torch.tensor([[3.0]], device=dev, dtype=torch.float32)
    out_z = torch.zeros((1, 1, 1), device=dev, dtype=torch.float16)
    cu_1x = torch.tensor([0, 1], device=dev, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="automatic differentiation"):
        sm90._sm90_bf16_grouped_varlen_k(a_tr, b_c, cu_1x, out=out_z, add_to_output=True)
    with pytest.raises(RuntimeError, match="automatic differentiation"):
        sm90.quant_dequant_1x32_row_bf16(torch.ones((1, 32), device=dev, dtype=torch.bfloat16, requires_grad=True))

    with torch.autograd.forward_ad.dual_level():
        primal = torch.ones((1, 2, 2), device=dev, dtype=torch.float32)
        tangent = torch.ones_like(primal)
        dual_out = torch.autograd.forward_ad.make_dual(primal, tangent)
        with pytest.raises(RuntimeError, match="forward-mode"):
            sm90.zero_empty_groups_triton(dual_out, torch.tensor([0, 0], device=dev, dtype=torch.int32))
        dual_x = torch.autograd.forward_ad.make_dual(
            torch.ones((1, 32), device=dev, dtype=torch.bfloat16),
            torch.ones((1, 32), device=dev, dtype=torch.bfloat16),
        )
        w32_b = torch.ones((32, 32), device=dev, dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match="forward-mode"):
            sm90.quant_dequant_1x32_row_bf16(dual_x)
        with torch.no_grad(), pytest.raises(RuntimeError, match="forward-mode"):
            sm90.sm90_mxfp8_tanh_gelu_mlp_fn(dual_x, w32_b, w32_b)

    # P1 #14, #15, #16: Mixed-dtype bias linear fallback, all-FP64 rejection, unaligned tanh-GELU MLP fallback
    x_h = torch.ones((1, 32), device=dev, dtype=torch.float16)
    w_h31 = torch.ones((31, 32), device=dev, dtype=torch.float16)
    b_f31 = torch.full((31,), 0.5, device=dev, dtype=torch.float32)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        y_mb = sm90.sm90_mxfp8_linear_fn(x_h, w_h31, bias=b_f31)
    assert y_mb.dtype == torch.float32 and y_mb.shape == (1, 31) and torch.allclose(y_mb, torch.full_like(y_mb, 32.5))

    x_64 = torch.ones((1, 32), device=dev, dtype=torch.float64)
    w_64 = torch.ones((32, 32), device=dev, dtype=torch.float64)
    with pytest.raises(ValueError, match="Unsupported"):
        sm90.sm90_mxfp8_linear_fn(x_64, w_64)
    with pytest.raises(ValueError, match="Unsupported"):
        sm90.sm90_mxfp8_tanh_gelu_mlp_fn(x_64, w_64, w_64)

    w0_f31 = torch.full((31, 32), 0.125, device=dev, dtype=torch.float32)
    w1_h31 = torch.full((32, 31), 0.25, device=dev, dtype=torch.float16)
    y_mlp_un = sm90.sm90_mxfp8_tanh_gelu_mlp_fn(x_h, w0_f31, w1_h31)
    ref_mlp_un = F.linear(F.gelu(F.linear(x_h.float(), w0_f31).to(torch.float16), approximate="tanh"), w1_h31)
    assert y_mlp_un.dtype == torch.float16 and y_mlp_un.shape == (1, 32)
    assert torch.allclose(y_mlp_un, ref_mlp_un)

    # P1 #17: Mixed-operand grouped fallback preserves IEEE FP32 precision even when CUDA TF32 is enabled
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    prev_prec = torch.get_float32_matmul_precision()
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        a_tf = torch.zeros((64, 64), device=dev, dtype=torch.float16)
        a_tf[:, 0] = 1.0
        a_tf[:, 1] = -1.0
        b_tf = torch.zeros((2, 64, 64), device=dev, dtype=torch.float32)
        b_tf[:, :, 0] = 1.0 + 2.0**-12
        b_tf[:, :, 1] = 1.0
        cu_tf = torch.tensor([0, 32, 64], device=dev, dtype=torch.int32)
        y_tf = sm90._sm90_bf16_grouped_varlen_m(a_tf, b_tf, cu_tf, b_is_nk=True, out_dtype=torch.bfloat16)
        assert (y_tf == torch.tensor(2.0**-12, device=dev, dtype=torch.bfloat16)).all(), (
            f"TF32 truncated 1+2^-12 in grouped fallback: got {y_tf[0, 0].item()}"
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        torch.set_float32_matmul_precision(prev_prec)

    # P1 #18 & P2 nit: Full empty packed SF shape validation & early pack_sf_128x4 out check
    q_em = torch.empty((2, 0, 32), device=dev, dtype=torch.uint8).view(torch.float8_e4m3fn)
    sf_bad_tiles = torch.empty((2, 1, 0, 32, 4, 4), device=dev, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    w_bad_em = sm90.MXFP8Weight32x32(qdata=q_em, tile_scales=None, fprop_sf_packed=sf_bad_tiles)
    with pytest.raises(ValueError, match="shape"):
        w_bad_em.dequantize()
    with pytest.raises(ValueError, match="shape"):
        w_bad_em.fprop_scale(sf_pad_byte=1)
    with pytest.raises(ValueError, match="shape"):
        sm90.dequant_dense_3d_bf16(q_em, sf_bad_tiles, quant_dim=-1)
    with pytest.raises(ValueError, match="smaller than required"):
        sm90.unpack_sf_128x4(sf_bad_tiles, 0, 1)
    cu_2em = torch.tensor([0, 0, 0], device=dev, dtype=torch.int32)
    aq_0, asf_0 = sm90.quantize_varlen_m_packed_sm90(torch.empty((0, 32), device=dev, dtype=torch.bfloat16), cu_2em)
    with pytest.raises(ValueError, match="shape"):
        sm90.sm90_mxfp8_grouped_gemm_fwd(aq_0, asf_0, w_bad_em, cu_2em)

    # P2 nit: pack_sf_128x4 rejects invalid out shape before padding/swizzling
    sc_ok = torch.full((4, 2), 127, device=dev, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    bad_out = torch.empty((2, 1, 32, 4, 4), device=dev, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    with pytest.raises(ValueError, match="Expected out shape"):
        sm90.pack_sf_128x4(sc_ok, out=bad_out)


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8.9")
def test_r7_p0_p1_p2_hardening_regression_cuda(monkeypatch):
    """Comprehensive regression suite covering all R7 P0 #1-#4, P1 #1-#15, P2 nit, and 16B output-pitch guard."""
    import gc
    import importlib.abc
    import importlib.machinery
    import sys
    import threading
    import types

    dev = torch.device("cuda:0")

    def _make_misaligned_f32(shape, strides=None, byte_off=1):
        if strides is None:
            strides = []
            acc = 1
            for s in reversed(shape):
                strides.append(acc)
                acc *= s
            strides = tuple(reversed(strides))
        max_el = sum((s - 1) * st for s, st in zip(shape, strides) if s > 0) + 1
        raw = torch.zeros((max_el * 4 + byte_off + 16,), device=dev, dtype=torch.uint8)
        st = raw.untyped_storage()[byte_off : byte_off + max_el * 4]
        t = torch.empty((0,), device=dev, dtype=torch.float32).set_(st, 0, shape, strides)
        assert (t.data_ptr() % 4) == (byte_off % 4)
        return t, raw

    # P0 #1: Exact byte-overlap catches outer-shifted collision at byte 1083
    u_ov = torch.zeros((1146,), device=dev, dtype=torch.uint8)
    q_ov = u_ov.as_strided((2, 32), (1083, 2), 0).view(torch.float8_e4m3fn)
    sf_ov = u_ov[61:1084:2].view(1, 1, 1, 32, 4, 4).view(torch.float8_e8m0fnu)
    assert sm90._tensors_overlap_bytes_exact(q_ov, sf_ov) is True
    with pytest.raises(ValueError, match="overlap"):
        sm90.quantize_varlen_m_packed_sm90(
            torch.ones((2, 32), device=dev, dtype=torch.bfloat16),
            torch.tensor([0, 2], device=dev, dtype=torch.int32),
            sf_pad_byte=0,
            out=(q_ov, sf_ov),
        )

    # P0 #2: Dense linear (bias-free & biased) & tanh-GELU MLP reject misaligned ND dy BEFORE reshape/copy
    x_nd = torch.ones((2, 2, 32), device=dev, dtype=torch.float32, requires_grad=True)
    w_nd = torch.ones((32, 32), device=dev, dtype=torch.float32, requires_grad=True)
    b_nd = torch.full((32,), 0.5, device=dev, dtype=torch.float32, requires_grad=True)
    dy_nd_mis, _raw_dy_nd = _make_misaligned_f32((2, 2, 32), strides=(32, 64, 1))

    y_lin_nb = sm90.sm90_mxfp8_linear_fn(x_nd, w_nd)
    with pytest.raises(ValueError, match="aligned"):
        y_lin_nb.backward(dy_nd_mis)

    y_lin_b = sm90.sm90_mxfp8_linear_fn(x_nd, w_nd, b_nd)
    with pytest.raises(ValueError, match="aligned"):
        y_lin_b.backward(dy_nd_mis)

    w0_nd = torch.ones((32, 32), device=dev, dtype=torch.float32, requires_grad=True)
    w1_nd = torch.ones((32, 32), device=dev, dtype=torch.float32, requires_grad=True)
    y_mlp_nd = sm90.sm90_mxfp8_tanh_gelu_mlp_fn(x_nd, w0_nd, w1_nd)
    with pytest.raises(ValueError, match="aligned"):
        y_mlp_nd.backward(dy_nd_mis)

    # Verify valid biased ND linear (including mixed FP32 bias on BF16 input) produces exact grads
    x_bf_nd = torch.randn((2, 3, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w_bf_nd = torch.randn((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    b_f32_nd = torch.randn((32,), device=dev, dtype=torch.float32, requires_grad=True)
    y_b_ok = sm90.sm90_mxfp8_linear_fn(x_bf_nd, w_bf_nd, b_f32_nd)
    assert y_b_ok.shape == (2, 3, 32) and y_b_ok.dtype == torch.float32
    dy_ok = torch.randn_like(y_b_ok)
    y_b_ok.backward(dy_ok)
    assert x_bf_nd.grad is not None and x_bf_nd.grad.shape == (2, 3, 32) and x_bf_nd.grad.dtype == torch.bfloat16
    assert w_bf_nd.grad is not None and w_bf_nd.grad.shape == (32, 32) and w_bf_nd.grad.dtype == torch.bfloat16
    assert b_f32_nd.grad is not None and torch.allclose(b_f32_nd.grad, dy_ok.sum(dim=(0, 1)), atol=1e-4, rtol=1e-4)

    # P0 #3 & P2: unpack_sf_128x4 validates dtype BEFORE contiguous() and rejects negative logical extents
    bad_sf_f32, _raw_sf = _make_misaligned_f32((1, 1, 32, 4, 4), strides=(1024, 1024, 32, 8, 2))
    with pytest.raises(TypeError, match="float8_e8m0fnu or uint8"):
        sm90.unpack_sf_128x4(bad_sf_f32, 128, 4)
    valid_sf_5d = torch.full((1, 1, 32, 4, 4), 127, device=dev, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    with pytest.raises(ValueError, match="non-negative"):
        sm90.unpack_sf_128x4(valid_sf_5d, -1, 4)
    with pytest.raises(ValueError, match="non-negative"):
        sm90.unpack_sf_128x4(valid_sf_5d, 128, -1)

    # P0 #4: _resolve_wgmma_entry releases _WGMMA_BACKEND_LOCK before importing mxfp8_sm90_wgmma (zero AB/BA deadlock)
    entered_import = threading.Event()
    proceed_import = threading.Event()
    fake_mod_name = "xllm.modules.moe.mxfp8_sm90_wgmma"
    fake_hook = lambda *a, **kw: None

    class _SlowWgmmaLoader(importlib.abc.Loader):
        def create_module(self, spec):
            return types.ModuleType(spec.name)

        def exec_module(self, module):
            entered_import.set()
            assert proceed_import.wait(timeout=5.0), "Timed out waiting for concurrent resolver thread"
            sm90.register_sm90_wgmma_backend(fwd=fake_hook)

    class _SlowWgmmaFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == fake_mod_name:
                return importlib.machinery.ModuleSpec(fullname, _SlowWgmmaLoader())
            return None

    old_hooks = dict(sm90._WGMMA_BACKEND_HOOKS)
    old_caps = dict(sm90._WGMMA_BACKEND_CAPS)
    old_reg = dict(sm90._WGMMA_BACKEND_REGISTRY)
    old_checked = sm90._WGMMA_MODULE_CHECKED
    import xllm.modules.moe as _moe_pkg
    had_pkg_attr = hasattr(_moe_pkg, "mxfp8_sm90_wgmma")
    old_pkg_attr = getattr(_moe_pkg, "mxfp8_sm90_wgmma", None)
    old_sys_mod = sys.modules.pop(fake_mod_name, None)
    finder = _SlowWgmmaFinder()
    sys.meta_path.insert(0, finder)
    try:
        for k_m in ("fwd", "dgrad", "wgrad"):
            sm90._WGMMA_BACKEND_HOOKS[k_m] = None
            sm90._WGMMA_BACKEND_CAPS[k_m] = None
            sm90._WGMMA_BACKEND_REGISTRY[k_m] = None
        sm90._WGMMA_MODULE_CHECKED = False
        err_holder: list[BaseException] = []
        res_holder: list[object] = []

        def _t_import():
            try:
                __import__(fake_mod_name)
            except BaseException as exc:
                err_holder.append(exc)

        def _t_resolve():
            try:
                res_holder.append(sm90._resolve_wgmma_entry("fwd"))
            except BaseException as exc:
                err_holder.append(exc)

        ta = threading.Thread(target=_t_import)
        tb = threading.Thread(target=_t_resolve)
        ta.start()
        assert entered_import.wait(timeout=5.0)
        tb.start()
        # Give thread B a brief moment to enter _resolve_wgmma_entry and wait on Python's module import lock
        tb.join(timeout=0.05)
        proceed_import.set()
        ta.join(timeout=5.0)
        tb.join(timeout=5.0)
        assert not ta.is_alive() and not tb.is_alive(), "Deadlock between module import and _resolve_wgmma_entry"
        assert err_holder == [], f"Unexpected thread error: {err_holder}"
        assert len(res_holder) == 1 and res_holder[0][0] is fake_hook
    finally:
        sys.meta_path.remove(finder)
        sys.modules.pop(fake_mod_name, None)
        if old_sys_mod is not None:
            sys.modules[fake_mod_name] = old_sys_mod
        if had_pkg_attr:
            setattr(_moe_pkg, "mxfp8_sm90_wgmma", old_pkg_attr)
        elif hasattr(_moe_pkg, "mxfp8_sm90_wgmma"):
            delattr(_moe_pkg, "mxfp8_sm90_wgmma")
        sm90._WGMMA_BACKEND_HOOKS.clear()
        sm90._WGMMA_BACKEND_HOOKS.update(old_hooks)
        sm90._WGMMA_BACKEND_CAPS.clear()
        sm90._WGMMA_BACKEND_CAPS.update(old_caps)
        sm90._WGMMA_BACKEND_REGISTRY.clear()
        sm90._WGMMA_BACKEND_REGISTRY.update(old_reg)
        sm90._WGMMA_MODULE_CHECKED = old_checked

    # P1 #1: Forward-only CUDAGraph capture of tanh-GELU MLP & grouped experts allows replay -> eager backward,
    # while second replay still trips saved-tensor version check on the output!
    s_cg = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(s_cg):
        x_m1 = torch.randn((2, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
        w0_m1 = torch.randn((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
        w1_m1 = torch.randn((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
        _ = sm90.sm90_mxfp8_tanh_gelu_mlp_fn(x_m1, w0_m1, w1_m1)
        torch.cuda.synchronize()
        g_mlp = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g_mlp, stream=s_cg):
                y_mlp_cg = sm90.sm90_mxfp8_tanh_gelu_mlp_fn(x_m1, w0_m1, w1_m1)
            g_mlp.replay()
            torch.cuda.synchronize()
            y_mlp_cg.sum().backward()
            assert x_m1.grad is not None and w0_m1.grad is not None and w1_m1.grad is not None
            p_m1 = torch.ones_like(y_mlp_cg, requires_grad=True)
            loss_m1 = (p_m1 * y_mlp_cg).sum()
            g_mlp.replay()
            torch.cuda.synchronize()
            with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                loss_m1.backward()
        finally:
            g_mlp.reset()
            del g_mlp

        x_e1 = torch.randn((4, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
        w13_e1 = torch.randn((64, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
        w2_e1 = torch.randn((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
        gs_e1 = torch.tensor([4], device=dev, dtype=torch.int32)
        _ = sm90.sm90_mxfp8_grouped_experts_fn(x_e1, gs_e1, 1, w2_e1, w13=w13_e1, use_32x32_weights=True)
        torch.cuda.synchronize()
        g_exp = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g_exp, stream=s_cg):
                y_exp_cg = sm90.sm90_mxfp8_grouped_experts_fn(x_e1, gs_e1, 1, w2_e1, w13=w13_e1, use_32x32_weights=True)
            g_exp.replay()
            torch.cuda.synchronize()
            y_exp_cg.sum().backward()
            assert x_e1.grad is not None and w13_e1.grad is not None and w2_e1.grad is not None
        finally:
            g_exp.reset()
            del g_exp

    # P1 #2: Public MXFP8Weight32x32.dequantize() registers replay version tracking on tile_scales path
    q_ts = torch.full((32, 32), 0x38, device=dev, dtype=torch.uint8).view(torch.float8_e4m3fn)
    sc_ts = torch.full((1, 1), 127, device=dev, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    w_ts = sm90.MXFP8Weight32x32(qdata=q_ts, tile_scales=sc_ts)
    _ = w_ts.dequantize(out_dtype=torch.float32)
    torch.cuda.synchronize()
    g_deq = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g_deq, stream=s_cg):
            y_deq = w_ts.dequantize(out_dtype=torch.float32)
        g_deq.replay()
        torch.cuda.synchronize()
        p_deq = torch.ones_like(y_deq, requires_grad=True)
        loss_deq = (p_deq * y_deq).sum()
        q_ts.view(torch.uint8).zero_()
        g_deq.replay()
        torch.cuda.synchronize()
        assert (y_deq == 0.0).all()
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss_deq.backward()
    finally:
        g_deq.reset()
        del g_deq

    # P1 #3: Cross-thread relaxed capture prunes ended G1 from Thread A's TLS stack so ops record on G2
    s_rlx = torch.cuda.Stream(device=dev)
    out_rlx = torch.ones((1, 4, 4), device=dev, dtype=torch.float32)
    cu_rlx = torch.tensor([0, 0], device=dev, dtype=torch.int32)
    with torch.cuda.stream(s_rlx):
        sm90.zero_empty_groups_triton(out_rlx, cu_rlx)
    torch.cuda.synchronize()
    g1_rlx = torch.cuda.CUDAGraph()
    g2_rlx = torch.cuda.CUDAGraph()
    ev_g1_started = threading.Event()
    ev_g2_started = threading.Event()
    ev_op_done = threading.Event()
    rlx_errs: list[BaseException] = []

    def _thread_a():
        try:
            torch.cuda.set_device(dev)
            with torch.cuda.stream(s_rlx):
                g1_rlx.capture_begin(capture_error_mode="relaxed")
                ev_g1_started.set()
                assert ev_g2_started.wait(timeout=5.0)
                sm90.zero_empty_groups_triton(out_rlx, cu_rlx)
                ev_op_done.set()
        except BaseException as exc:
            rlx_errs.append(exc)
            ev_g1_started.set()
            ev_op_done.set()

    def _thread_b():
        try:
            torch.cuda.set_device(dev)
            assert ev_g1_started.wait(timeout=5.0)
            with torch.cuda.stream(s_rlx):
                g1_rlx.capture_end()
                g2_rlx.capture_begin(capture_error_mode="relaxed")
                ev_g2_started.set()
                assert ev_op_done.wait(timeout=5.0)
                g2_rlx.capture_end()
        except BaseException as exc:
            rlx_errs.append(exc)
            ev_g2_started.set()

    t_ra = threading.Thread(target=_thread_a)
    t_rb = threading.Thread(target=_thread_b)
    try:
        t_ra.start()
        t_rb.start()
        t_ra.join(timeout=10.0)
        t_rb.join(timeout=10.0)
        assert rlx_errs == [], f"Cross-thread relaxed capture error: {rlx_errs}"
        out_rlx.fill_(1.0)
        p_rlx = torch.ones_like(out_rlx, requires_grad=True)
        loss_rlx = (p_rlx * out_rlx).sum()
        g2_rlx.replay()
        torch.cuda.synchronize()
        assert (out_rlx == 0.0).all()
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss_rlx.backward()
    finally:
        g1_rlx.reset()
        g2_rlx.reset()
        del g1_rlx, g2_rlx

    # P1 #4: Zero-element replay handles pin 0 GPU bytes across 16 discarded 32 MiB capture temporaries
    x_big = torch.ones((4096, 4096), device=dev, dtype=torch.bfloat16)
    _ = sm90.quant_dequant_1x32_row_bf16(x_big)
    torch.cuda.synchronize()
    gc.collect()
    mem_before = torch.cuda.memory_allocated(dev)
    g_mem = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g_mem, stream=s_cg):
            for _ in range(16):
                _tmp_q = sm90.quant_dequant_1x32_row_bf16(x_big)
                del _tmp_q
            y_keep = sm90.quant_dequant_1x32_row_bf16(x_big)
        gc.collect()
        mem_delta = torch.cuda.memory_allocated(dev) - mem_before
        # 16 discarded 32 MiB buffers would pin 512 MiB if retained; only y_keep (32 MiB) + small pool overhead may remain!
        assert mem_delta < 128 * 1024 * 1024, f"Capture handles pinned too much GPU memory: {mem_delta / (1024**2):.1f} MiB"
        # Kept output still tracks replay version across subsequent replays!
        g_mem.replay()
        torch.cuda.synchronize()
        p_kp = torch.ones((1, 1), device=dev, dtype=torch.bfloat16, requires_grad=True)
        loss_kp = (p_kp * y_keep[:1, :1]).sum()
        g_mem.replay()
        torch.cuda.synchronize()
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss_kp.backward()
    finally:
        g_mem.reset()
        del g_mem, y_keep, x_big

    # P1 #5: Process-wide install lock exists on torch.cuda for atomic replay-hook installation
    assert hasattr(torch.cuda, "_xllm_sm90_install_lock")

    # P1 #6: Modular residue peeling accepts large provably disjoint layouts in both overlap predicates
    buf_p6a = torch.empty((2_000_000,), device="cpu", dtype=torch.float32)
    t_p6a = buf_p6a.as_strided((2, 2, 262145), (6, 7, 5), 0)
    assert sm90._tensor_has_internal_overlap(t_p6a) is False
    out_p6a = torch.empty((2_000_000,), device=dev, dtype=torch.bfloat16).as_strided((2, 2, 262145), (6, 7, 5), 0)
    ret_p6a = sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(
        torch.empty((0, 2), device=dev, dtype=torch.bfloat16),
        torch.empty((0, 262145), device=dev, dtype=torch.bfloat16),
        torch.tensor([0, 0, 0], device=dev, dtype=torch.int32),
        out=out_p6a,
    )
    assert ret_p6a is out_p6a
    d_p6 = 65536
    buf_p6b = torch.empty((10 * d_p6 + 64,), device="cpu", dtype=torch.uint8)
    q_p6b = buf_p6b.as_strided((2, d_p6), (5 * d_p6, 5), 0).view(torch.float8_e4m3fn)
    sf_p6b_exact = buf_p6b.as_strided((1, 1, 512, 32, 4, 4), (0, 0, 640, 20, 5, 6), 1).view(torch.float8_e8m0fnu)
    assert sm90._tensors_overlap_bytes_exact(q_p6b, sf_p6b_exact) is False
    del buf_p6a, out_p6a, buf_p6b

    # P1 #7: Zero-width dequant_varlen_m_bf16 does NOT bump _boundary_flag version
    flag_zw = torch.zeros((1,), device=dev, dtype=torch.int32)
    p_zw = torch.ones((2, 4), device=dev, dtype=torch.float32, requires_grad=True)
    loss_zw = p_zw.index_select(0, flag_zw).sum()
    v_zw0 = flag_zw._version
    out_zw = sm90.dequant_varlen_m_bf16(
        torch.empty((1, 0), device=dev, dtype=torch.uint8).view(torch.float8_e4m3fn),
        torch.empty((1, 1, 0, 32, 4, 4), device=dev, dtype=torch.uint8).view(torch.float8_e8m0fnu),
        torch.tensor([0, 1], device=dev, dtype=torch.int32),
        _boundary_flag=flag_zw,
    )
    assert out_zw.shape == (1, 0) and flag_zw._version == v_zw0
    loss_zw.backward()
    assert p_zw.grad is not None

    # P1 #8 & #9: Native hook return workspace tracked across out!=None calls, and supports_capability=None ignores hook attr
    old_hooks2 = dict(sm90._WGMMA_BACKEND_HOOKS)
    old_caps2 = dict(sm90._WGMMA_BACKEND_CAPS)
    old_reg2 = dict(sm90._WGMMA_BACKEND_REGISTRY)
    try:
        monkeypatch.setenv("XLLM_SM90_MXFP8_GEMM_BACKEND", "wgmma")
        cu_h = torch.tensor([0, 2], device=dev, dtype=torch.int32)
        aq_h, asf_h = sm90.quantize_varlen_m_packed_sm90(torch.ones((2, 32), device=dev, dtype=torch.bfloat16), cu_h)
        w_h = sm90.quantize_mxfp8_weight_32x32(torch.ones((1, 32, 32), device=dev, dtype=torch.bfloat16))

        # #8 (updated R13 P1 #8): persistent external workspace returned on out=None is isolated via clone
        # and its version counter is NEVER mutated across out=None / out=dst calls!
        r_persist = torch.ones((2, 32), device=dev, dtype=torch.float32)
        v_rp0 = r_persist._version
        sm90.register_sm90_wgmma_backend(
            fwd=lambda *a, **kw: r_persist, supports_capability=lambda cap: cap >= (9, 0)
        )
        r_first = sm90.sm90_mxfp8_grouped_gemm_fwd(aq_h, asf_h, w_h, cu_h, out_dtype=torch.float32)
        assert r_first is not r_persist and (r_first == 1.0).all() and r_persist._version == v_rp0
        p_rp = torch.ones_like(r_persist, requires_grad=True)
        loss_rp = (p_rp * r_first).sum()
        dst_sep = torch.empty((2, 32), device=dev, dtype=torch.float32)
        _ = sm90.sm90_mxfp8_grouped_gemm_fwd(aq_h, asf_h, w_h, cu_h, out_dtype=torch.float32, out=dst_sep)
        assert r_persist._version == v_rp0 and (dst_sep == 1.0).all()
        r_persist.fill_(9.0)
        assert (r_first == 1.0).all()
        loss_rp.backward()
        assert p_rp.grad is not None and (p_rp.grad == 1.0).all()

        # #9: Hook with .supports_capability=lambda cap: True registered with supports_capability=None stays Hopper-only!
        attr_calls: list[int] = []

        def _attr_hook(*a, **kw):
            attr_calls.append(1)
            return torch.ones((2, 32), device=dev, dtype=torch.bfloat16)

        _attr_hook.supports_capability = lambda cap: True  # type: ignore[attr-defined]
        sm90.register_sm90_wgmma_backend(fwd=_attr_hook)
        if tuple(torch.cuda.get_device_capability(dev)) != (9, 0):
            _ = sm90.sm90_mxfp8_grouped_gemm_fwd(aq_h, asf_h, w_h, cu_h)
            assert attr_calls == [], "supports_capability=None leaked hook.supports_capability attribute on non-Hopper GPU"
    finally:
        sm90._WGMMA_BACKEND_HOOKS.clear()
        sm90._WGMMA_BACKEND_HOOKS.update(old_hooks2)
        sm90._WGMMA_BACKEND_CAPS.clear()
        sm90._WGMMA_BACKEND_CAPS.update(old_caps2)
        sm90._WGMMA_BACKEND_REGISTRY.clear()
        sm90._WGMMA_BACKEND_REGISTRY.update(old_reg2)
        monkeypatch.delenv("XLLM_SM90_MXFP8_GEMM_BACKEND", raising=False)

    # P1 #10 & #11: IEEE FP32 context restores "medium" cleanly & shares process-wide lock on torch.cuda
    assert sm90._IEEE_FP32_LOCK is getattr(torch.cuda, "_xllm_sm90_ieee_fp32_lock")
    prev_prec = torch.get_float32_matmul_precision()
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    try:
        torch.set_float32_matmul_precision("medium")
        y_med = sm90.sm90_mxfp8_linear_fn(
            torch.ones((1, 32), device=dev, dtype=torch.float16),
            torch.ones((31, 32), device=dev, dtype=torch.float32),
        )
        assert y_med.shape == (1, 31) and torch.get_float32_matmul_precision() == "medium"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        torch.set_float32_matmul_precision(prev_prec)

    # P1 #12, #13 & 16B output-pitch guard: non-16B pitch falls back cleanly under torch & quack, and 4B-offset FP32 out succeeds
    monkeypatch.setenv("XLLM_SM90_MXFP8_GROUPED_BACKEND", "torch")
    y_p12 = sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(
        torch.ones((16, 3), device=dev, dtype=torch.bfloat16),
        torch.ones((16, 3), device=dev, dtype=torch.bfloat16),
        torch.tensor([0, 8, 16], device=dev, dtype=torch.int32),
        out_dtype=torch.bfloat16,
    )
    assert y_p12.shape == (2, 3, 3) and (y_p12 == 8.0).all()

    monkeypatch.setenv("XLLM_SM90_MXFP8_GROUPED_BACKEND", "quack")
    out_4b = torch.empty((2049,), device=dev, dtype=torch.float32)[1:].view(2, 32, 32)
    assert (out_4b.data_ptr() % 16) == 4
    y_p13 = sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(
        torch.ones((64, 32), device=dev, dtype=torch.bfloat16),
        torch.ones((64, 32), device=dev, dtype=torch.bfloat16),
        torch.tensor([0, 32, 64], device=dev, dtype=torch.int32),
        out_dtype=torch.float32,
        out=out_4b,
    )
    assert y_p13 is out_4b and (out_4b == 32.0).all()

    # 8B output pitch (n=4 BF16) with 64B operand pitch (k=32) must also avoid 16B-pitch kernels cleanly
    for b_sel in ("quack", "torch"):
        monkeypatch.setenv("XLLM_SM90_MXFP8_GROUPED_BACKEND", b_sel)
        y_n4 = sm90._sm90_bf16_grouped_varlen_m(
            torch.ones((16, 32), device=dev, dtype=torch.bfloat16),
            torch.ones((2, 4, 32), device=dev, dtype=torch.bfloat16),
            torch.tensor([0, 8, 16], device=dev, dtype=torch.int32),
            b_is_nk=True,
            out_dtype=torch.bfloat16,
        )
        assert y_n4.shape == (16, 4) and (y_n4 == 32.0).all()
    monkeypatch.delenv("XLLM_SM90_MXFP8_GROUPED_BACKEND", raising=False)

    # P1 #14 & #15: Scale accessors validate malformed cached packed SF even when tile_scales exists, and reject grad-tracked tile_scales
    q_em2 = torch.empty((2, 0, 32), device=dev, dtype=torch.uint8).view(torch.float8_e4m3fn)
    ts_em2 = torch.empty((2, 0, 1), device=dev, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    bad_fp_sf = torch.empty((2, 1, 0, 32, 4, 4), device=dev, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    w_coexist_fp = sm90.MXFP8Weight32x32(qdata=q_em2, tile_scales=ts_em2, fprop_sf_packed=bad_fp_sf)
    with pytest.raises(ValueError, match="shape"):
        w_coexist_fp.fprop_scale()
    bad_dg_sf = torch.empty((2, 0, 1, 32, 4, 4), device=dev, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    w_coexist_dg = sm90.MXFP8Weight32x32(qdata=q_em2, tile_scales=ts_em2, dgrad_sf_packed=bad_dg_sf)
    with pytest.raises(ValueError, match="shape"):
        w_coexist_dg.dgrad_scale()

    sc_grad = torch.full((1, 1), 127, device=dev, dtype=torch.uint8).view(torch.float8_e8m0fnu).detach().requires_grad_(True)
    w_grad_sc = sm90.MXFP8Weight32x32(
        qdata=torch.ones((32, 32), device=dev, dtype=torch.bfloat16).to(torch.float8_e4m3fn),
        tile_scales=sc_grad,
    )
    with pytest.raises(RuntimeError, match="automatic differentiation"):
        w_grad_sc.fprop_scale()
    with pytest.raises(RuntimeError, match="automatic differentiation"):
        w_grad_sc.dgrad_scale()

    # Non-view ND outputs from _Sm90Mxfp8LinearFunc & _Sm90Mxfp8TanhGeluMLPFunc allow downstream in-place mark_dirty (e.g. TP all-reduce)
    class _InplaceDirtyIdentity(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inp):
            inp.add_(0.0)
            ctx.mark_dirty(inp)
            return inp

        @staticmethod
        def backward(ctx, grad):
            return grad

    x_nv = torch.randn((2, 3, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w_nv = torch.randn((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    y_nv_lin = sm90.sm90_mxfp8_linear_fn(x_nv, w_nv)
    assert y_nv_lin._base is None
    _InplaceDirtyIdentity.apply(y_nv_lin).sum().backward()
    assert x_nv.grad is not None and w_nv.grad is not None

    x_nv2 = torch.randn((2, 3, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w0_nv = torch.randn((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w1_nv = torch.randn((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    y_nv_mlp = sm90.sm90_mxfp8_tanh_gelu_mlp_fn(x_nv2, w0_nv, w1_nv)
    assert y_nv_mlp._base is None
    _InplaceDirtyIdentity.apply(y_nv_mlp).sum().backward()
    assert x_nv2.grad is not None and w0_nv.grad is not None and w1_nv.grad is not None

    # 3D MXFP8Weight32x32 exponent-boundary fallback in sm90_mxfp8_grouped_gemm_fwd & dgrad (verifies tile_scales strides)
    w_3d_hi = torch.full((1, 64, 64), 1.0, device=dev, dtype=torch.bfloat16)
    w_3d_hi[0, 32:, 32:] = 2.0
    w_3d_q = sm90.quantize_mxfp8_weight_32x32(w_3d_hi)
    # Force an exponent-boundary tile (scale byte 0x00 -> 2^-127) on tile (0, 1, 1) to exercise the exact Kulisch fallback
    w_3d_q.tile_scales.view(torch.uint8)[0, 1, 1] = 0
    a_3d_hi = torch.ones((32, 64), device=dev, dtype=torch.bfloat16)
    cu_3d = torch.tensor([0, 32], device=dev, dtype=torch.int32)
    qa_3d, sfa_3d = sm90.quantize_varlen_m_packed_sm90(a_3d_hi, cu_3d)
    y_3d_fb = sm90.sm90_mxfp8_grouped_gemm_fwd(qa_3d, sfa_3d, w_3d_q, cu_3d, out_dtype=torch.float32)
    w_3d_ref = sm90.dequant_weight_32x32_bf16(w_3d_q.qdata, w_3d_q.tile_scales, out_dtype=torch.float32)[0]
    a_3d_ref = sm90.dequant_varlen_m_bf16(qa_3d, sfa_3d, cu_3d, out_dtype=torch.float32)
    assert torch.allclose(y_3d_fb, a_3d_ref @ w_3d_ref.t(), rtol=1e-4, atol=1e-5)
    dy_3d_q, sfdy_3d = sm90.quantize_varlen_m_packed_sm90(a_3d_hi, cu_3d)
    dx_3d_fb = sm90.sm90_mxfp8_grouped_gemm_dgrad(dy_3d_q, sfdy_3d, w_3d_q, cu_3d, out_dtype=torch.float32)
    assert torch.allclose(dx_3d_fb, a_3d_ref @ w_3d_ref, rtol=1e-4, atol=1e-5)

    # Fast Triton launcher safety: unaligned slice fallback, non-16-divisible col fallback, live HookChain bypass, CUDAGraph replay
    buf_unaligned = torch.randn((32 * 64 + 1,), device=dev, dtype=torch.bfloat16)
    x_unaligned = buf_unaligned[1:].view(32, 64)
    assert (x_unaligned.data_ptr() & 15) != 0
    y_unaligned_row = sm90.quant_dequant_1x32_row_bf16(x_unaligned)
    y_aligned_row = sm90.quant_dequant_1x32_row_bf16(x_unaligned.clone())
    assert torch.equal(y_unaligned_row, y_aligned_row)
    y_unaligned_col = sm90.quant_dequant_1x32_col_bf16(x_unaligned)
    y_aligned_col = sm90.quant_dequant_1x32_col_bf16(x_unaligned.clone())
    assert torch.equal(y_unaligned_col, y_aligned_col)
    x_n6 = torch.randn((32, 6), device=dev, dtype=torch.bfloat16)
    y_n6 = sm90.quant_dequant_1x32_col_bf16(x_n6)
    assert y_n6.shape == (32, 6) and torch.isfinite(y_n6).all()
    pre_n7 = torch.randn((7,), device=dev, dtype=torch.bfloat16)
    dp_n7 = torch.randn((7,), device=dev, dtype=torch.bfloat16)
    post_n7, dpre_n7 = sm90.fused_tanh_gelu_fwd_bwd_bf16(pre_n7, dp_n7, out_dtype=torch.float32)
    assert post_n7.shape == (7,) and dpre_n7.shape == (7,) and torch.isfinite(post_n7).all() and torch.isfinite(dpre_n7).all()

    import triton.knobs as _t_knobs
    hook_hits = [0]
    def _cnt_hook(_meta):
        hook_hits[0] += 1
    _t_knobs.runtime.launch_enter_hook.add(_cnt_hook)
    try:
        _ = sm90.quant_dequant_1x32_row_bf16(torch.randn((32, 64), device=dev, dtype=torch.bfloat16))
        assert hook_hits[0] >= 1, "Fast Triton launcher must bypass cache when launch_enter_hook is active"
    finally:
        _t_knobs.runtime.launch_enter_hook.remove(_cnt_hook)

    # Expanded scalar weights (2-byte storage, stride=(0, 0)) must materialize safely in grouped experts & grouped linear
    for use_32 in (False, True):
        x_exp = torch.randn((8, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
        s_w13 = torch.tensor(0.5, device=dev, dtype=torch.bfloat16, requires_grad=True)
        s_w2 = torch.tensor(0.25, device=dev, dtype=torch.bfloat16, requires_grad=True)
        w13_exp = s_w13.expand(2 * 2 * 32, 32)
        w2_exp = s_w2.expand(2 * 32, 32)
        gs_exp = torch.tensor([4, 4], device=dev, dtype=torch.int32)
        y_exp_s = sm90.sm90_mxfp8_grouped_experts_fn(
            x_exp, gs_exp, 2, w2_exp, w13=w13_exp, use_32x32_weights=use_32, cache_mxfp8_weights=use_32
        )
        y_exp_c = sm90.sm90_mxfp8_grouped_experts_fn(
            x_exp.detach(), gs_exp, 2, w2_exp.contiguous(), w13=w13_exp.contiguous(), use_32x32_weights=use_32
        )
        assert torch.allclose(y_exp_s, y_exp_c, rtol=1e-3, atol=1e-3)
        y_exp_s.sum().backward()
        assert x_exp.grad is not None and s_w13.grad is not None and s_w2.grad is not None
        assert torch.isfinite(x_exp.grad).all() and torch.isfinite(s_w13.grad) and torch.isfinite(s_w2.grad)

    # Monkeypatched non-JITFunction spy kernel falls back cleanly through _triton_launch_1d
    spy_calls: list[int] = []
    orig_kfn = sm90._quant_dequant_1x32_row_bf16_kernel

    class _SpyKernel:
        def __getitem__(self, grid):
            def _run(*a, **kw):
                spy_calls.append(grid[0])
                return orig_kfn[grid](*a, **kw)
            return _run

    monkeypatch.setattr(sm90, "_quant_dequant_1x32_row_bf16_kernel", _SpyKernel())
    y_spy = sm90.quant_dequant_1x32_row_bf16(torch.randn((32, 64), device=dev, dtype=torch.bfloat16))
    assert y_spy.shape == (32, 64) and len(spy_calls) == 1
    monkeypatch.setattr(sm90, "_quant_dequant_1x32_row_bf16_kernel", orig_kfn)

    # Shape-mismatch validation rejects mismatched weight dims BEFORE trusted weight quant kernels run
    x_sv = torch.ones((2, 32), device=dev, dtype=torch.bfloat16)
    w_bad_k = torch.ones((32, 31), device=dev, dtype=torch.bfloat16)
    w_ok32 = torch.ones((32, 32), device=dev, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="mismatch"):
        sm90.sm90_mxfp8_linear_fn(x_sv, w_bad_k)
    with pytest.raises(ValueError, match="mismatch"):
        sm90._Sm90Mxfp8LinearFunc.apply(x_sv, w_bad_k, x_sv, True, False, None)
    with pytest.raises(ValueError, match="mismatch"):
        sm90.sm90_mxfp8_tanh_gelu_mlp_fn(x_sv, w_bad_k, w_ok32)
    with pytest.raises(ValueError, match="mismatch"):
        sm90.sm90_mxfp8_tanh_gelu_mlp_fn(x_sv, w_ok32, w_bad_k)
    with pytest.raises(ValueError, match="mismatch"):
        sm90.sm90_mxfp8_tanh_gelu_mlp_fwd_no_grad(x_sv, w_bad_k, w_ok32)
    with pytest.raises(ValueError, match="2D weights"):
        sm90.sm90_mxfp8_tanh_gelu_mlp_fwd_no_grad(x_sv, w_ok32.unsqueeze(0), w_ok32)

    # Two chained dense layers captured together in one CUDAGraph succeed on Replay #1 -> eager backward,
    # while Replay #2 still invalidates eager saved tensors created after Replay #1!
    x_2l = torch.randn((4, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w1_2l = torch.randn((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w2_2l = torch.randn((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    with torch.cuda.stream(s_cg):
        _ = sm90.sm90_mxfp8_linear_fn(sm90.sm90_mxfp8_linear_fn(x_2l, w1_2l), w2_2l)
    torch.cuda.synchronize()
    g_2l = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g_2l, stream=s_cg):
            y1_2l = sm90.sm90_mxfp8_linear_fn(x_2l, w1_2l)
            y2_2l = sm90.sm90_mxfp8_linear_fn(y1_2l, w2_2l)
        g_2l.replay()
        torch.cuda.synchronize()
        y2_2l.sum().backward()
        assert x_2l.grad is not None and w1_2l.grad is not None and w2_2l.grad is not None
        assert torch.isfinite(x_2l.grad).all() and torch.isfinite(w1_2l.grad).all() and torch.isfinite(w2_2l.grad).all()
        p_2l = torch.ones_like(y2_2l, requires_grad=True)
        loss_2l = (p_2l * y2_2l).sum()
        g_2l.replay()
        torch.cuda.synchronize()
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss_2l.backward()
    finally:
        g_2l.reset()
        del g_2l


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8.9")
def test_r8_p0_p1_hardening_regression_cuda(monkeypatch, tmp_path):
    """Comprehensive regression suite covering all R8 P0 #1-#3, P1 #1-#14, and saved-tensor replay guards."""
    import gc
    import threading
    import weakref
    import triton
    import triton.language as tl
    import triton.knobs as _t_knobs

    dev = torch.device("cuda:0")
    s_cg = torch.cuda.Stream(device=dev)

    # P0 #1: Direct 1x32 linear and grouped-linear .apply reject non-block-sized N (e.g. N=1)
    x_p01 = torch.ones((1, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w_p01 = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="divisible by 32"):
        sm90._Sm90Mxfp8LinearFunc.apply(x_p01, w_p01, x_p01, False, False)
    wg_p01 = torch.ones((1, 1, 32), device=dev, dtype=torch.bfloat16)
    cu_p01 = torch.tensor([0, 1], device=dev, dtype=torch.int32)
    with pytest.raises(ValueError, match="divisible by 32"):
        sm90._Sm90Mxfp8GroupedLinearFunc.apply(x_p01, wg_p01, cu_p01, False, False, 0)

    # P0 #2: Untrusted _cu_blks is ignored on quant_dequant_varlen_k_bf16 & fused_swiglu_bwd_dual_quant_dequant_varlen_k_bf16
    x_p02 = torch.ones((2, 1), device=dev, dtype=torch.bfloat16)
    cu_p02 = torch.tensor([0, 1, 2], device=dev, dtype=torch.int32)
    bad_blks_zero = torch.zeros((3,), device=dev, dtype=torch.int32)
    bad_blks_short = torch.zeros((1,), device=dev, dtype=torch.int32)
    y_p02_a = sm90.quant_dequant_varlen_k_bf16(x_p02, cu_p02, _cu_blks=bad_blks_zero)
    y_p02_b = sm90.quant_dequant_varlen_k_bf16(x_p02, cu_p02, _cu_blks=bad_blks_short)
    assert torch.equal(y_p02_a, torch.ones_like(x_p02))
    assert torch.equal(y_p02_b, torch.ones_like(x_p02))
    g13_p02 = torch.ones((2, 64), device=dev, dtype=torch.bfloat16)
    dh_p02 = torch.ones((2, 32), device=dev, dtype=torch.bfloat16)
    h_ref, dgc_ref, dgr_ref = sm90.fused_swiglu_bwd_dual_quant_dequant_varlen_k_bf16(g13_p02, dh_p02, cu_p02)
    h_bad, dgc_bad, dgr_bad = sm90.fused_swiglu_bwd_dual_quant_dequant_varlen_k_bf16(
        g13_p02, dh_p02, cu_p02, _cu_blks=bad_blks_zero
    )
    assert torch.equal(h_bad, h_ref) and torch.equal(dgc_bad, dgc_ref) and torch.equal(dgr_bad, dgr_ref)

    # P0 #3 & P1 #11: In-place tile_scales update invalidates cached packed scales, and malformed primary tile_scales rejected
    q_p03 = torch.full((32, 32), 0x38, device=dev, dtype=torch.uint8).view(torch.float8_e4m3fn)
    ts_p03 = torch.full((1, 1), 127, device=dev, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    w_p03_init = sm90.MXFP8Weight32x32(qdata=q_p03, tile_scales=ts_p03)
    w_p03 = sm90.MXFP8Weight32x32(
        qdata=q_p03,
        tile_scales=ts_p03,
        fprop_sf_packed=w_p03_init.fprop_scale(),
        dgrad_sf_packed=w_p03_init.dgrad_scale(),
    )
    assert sm90.unpack_sf_128x4(w_p03.fprop_scale(), 32, 1).view(torch.uint8)[0, 0].item() == 127
    ts_p03.view(torch.uint8).fill_(128)
    assert (w_p03.dequantize() == 2.0).all()
    assert (sm90.unpack_sf_128x4(w_p03.fprop_scale(), 32, 1).view(torch.uint8) == 128).all()
    assert (sm90.unpack_sf_128x4(w_p03.dgrad_scale(), 32, 1).view(torch.uint8) == 128).all()
    w_bad_ts_fp = sm90.MXFP8Weight32x32(
        qdata=torch.full((64, 32), 0x38, device=dev, dtype=torch.uint8).view(torch.float8_e4m3fn),
        tile_scales=torch.full((1, 1), 127, device=dev, dtype=torch.uint8).view(torch.float8_e8m0fnu),
    )
    with pytest.raises(ValueError, match="tile_scales shape"):
        w_bad_ts_fp.fprop_scale()
    w_bad_ts_dg = sm90.MXFP8Weight32x32(
        qdata=torch.full((32, 64), 0x38, device=dev, dtype=torch.uint8).view(torch.float8_e4m3fn),
        tile_scales=torch.full((1, 1), 127, device=dev, dtype=torch.uint8).view(torch.float8_e8m0fnu),
    )
    with pytest.raises(ValueError, match="tile_scales shape"):
        w_bad_ts_dg.dgrad_scale()

    # P1 #1: Captured in-place op y1.add_(0) between chained layers succeeds on Replay #1 backward, fails on Replay #2
    x_p1 = torch.ones((1, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w1_p1 = torch.ones((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w2_p1 = torch.ones((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    with torch.cuda.stream(s_cg):
        _t1 = sm90.sm90_mxfp8_linear_fn(x_p1, w1_p1)
        _ = sm90.sm90_mxfp8_linear_fn(_t1, w2_p1)
    torch.cuda.synchronize()
    g_p1 = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g_p1, stream=s_cg):
            y1_p1 = sm90.sm90_mxfp8_linear_fn(x_p1, w1_p1)
            with torch.no_grad():
                y1_p1.add_(0)
            y2_p1 = sm90.sm90_mxfp8_linear_fn(y1_p1, w2_p1)
        g_p1.replay()
        torch.cuda.synchronize()
        y2_p1.sum().backward()
        assert x_p1.grad is not None and w1_p1.grad is not None and w2_p1.grad is not None
        p_p1 = torch.ones_like(y2_p1, requires_grad=True)
        loss_p1 = (p_p1 * y2_p1).sum()
        g_p1.replay()
        torch.cuda.synchronize()
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss_p1.backward()
    finally:
        g_p1.reset()
        del g_p1

    # P1 #2: Live CUDA group_sizes mutated between Replay #1 (loss = y.sum()) and Replay #2 trips saved-tensor version check
    x_p2 = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)
    w_p2 = torch.ones((2, 32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    gs_p2 = torch.tensor([1, 0], device=dev, dtype=torch.int32)
    with torch.cuda.stream(s_cg):
        _ = sm90.sm90_mxfp8_grouped_linear_fn(x_p2, w_p2, gs_p2)
    torch.cuda.synchronize()
    g_p2 = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g_p2, stream=s_cg):
            y_p2 = sm90.sm90_mxfp8_grouped_linear_fn(x_p2, w_p2, gs_p2)
        g_p2.replay()
        torch.cuda.synchronize()
        loss_p2 = y_p2.sum()
        gs_p2.copy_(torch.tensor([0, 1], device=dev, dtype=torch.int32))
        g_p2.replay()
        torch.cuda.synchronize()
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss_p2.backward()
    finally:
        g_p2.reset()
        del g_p2

    # Extra saved-tensor replay check: non-contiguous x_c saved inside captured linear trips on Replay #2 even for y.sum()
    x_nc_base = torch.ones((1, 64), device=dev, dtype=torch.bfloat16)
    x_nc = x_nc_base[:, ::2]
    w_nc = torch.ones((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    with torch.cuda.stream(s_cg):
        _ = sm90.sm90_mxfp8_linear_fn(x_nc, w_nc)
    torch.cuda.synchronize()
    g_nc = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g_nc, stream=s_cg):
            y_nc = sm90.sm90_mxfp8_linear_fn(x_nc, w_nc)
        g_nc.replay()
        torch.cuda.synchronize()
        loss_nc = y_nc.sum()
        x_nc_base.fill_(2.0)
        g_nc.replay()
        torch.cuda.synchronize()
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss_nc.backward()
    finally:
        g_nc.reset()
        del g_nc

    # P1 #3: Both grouped wgrad APIs classify caller-owned contiguous out as non-fresh (bumps on Replay #1)
    lhs_p3 = torch.ones((1, 1), device=dev, dtype=torch.bfloat16)
    rhs_p3 = torch.ones((1, 1), device=dev, dtype=torch.bfloat16)
    cu_p3 = torch.tensor([0, 1], device=dev, dtype=torch.int32)
    out_p3_hp = torch.zeros((1, 1, 1), device=dev, dtype=torch.float32)
    qa_p3, sfa_p3 = sm90.quantize_varlen_k_packed_sm90(lhs_p3, cu_p3)
    qb_p3, sfb_p3 = sm90.quantize_varlen_k_packed_sm90(rhs_p3, cu_p3)
    out_p3_pk = torch.zeros((1, 1, 1), device=dev, dtype=torch.float32)
    with torch.cuda.stream(s_cg):
        _ = sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(lhs_p3, rhs_p3, cu_p3, out_dtype=torch.float32, out=out_p3_hp.clone())
        _ = sm90.sm90_mxfp8_grouped_gemm_wgrad(qa_p3, sfa_p3, qb_p3, sfb_p3, cu_p3, out_dtype=torch.float32, out=out_p3_pk.clone())
    torch.cuda.synchronize()
    g_p3 = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g_p3, stream=s_cg):
            sm90.sm90_mxfp8_grouped_gemm_wgrad_hp(lhs_p3, rhs_p3, cu_p3, out_dtype=torch.float32, out=out_p3_hp)
            sm90.sm90_mxfp8_grouped_gemm_wgrad(qa_p3, sfa_p3, qb_p3, sfb_p3, cu_p3, out_dtype=torch.float32, out=out_p3_pk)
        v_hp0 = out_p3_hp._version
        v_pk0 = out_p3_pk._version
        p_hp = torch.ones_like(out_p3_hp, requires_grad=True)
        p_pk = torch.ones_like(out_p3_pk, requires_grad=True)
        loss_hp = (p_hp * out_p3_hp).sum()
        loss_pk = (p_pk * out_p3_pk).sum()
        g_p3.replay()
        torch.cuda.synchronize()
        assert out_p3_hp._version > v_hp0 and out_p3_pk._version > v_pk0
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss_hp.backward()
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss_pk.backward()
    finally:
        g_p3.reset()
        del g_p3

    # P1 #4: Native wgmma hook returning wrapper-allocated fresh out works on Replay #1 backward, bumps on Replay #2
    if tuple(torch.cuda.get_device_capability(dev)) >= (9, 0):
        old_h4 = dict(sm90._WGMMA_BACKEND_HOOKS)
        old_c4 = dict(sm90._WGMMA_BACKEND_CAPS)
        old_r4 = dict(sm90._WGMMA_BACKEND_REGISTRY)
        g_p4 = torch.cuda.CUDAGraph()
        try:
            monkeypatch.setenv("XLLM_SM90_MXFP8_GEMM_BACKEND", "wgmma")
            sm90.register_sm90_wgmma_backend(
                fwd=lambda *a, **kw: kw["out"].fill_(1.0),
                dgrad=lambda *a, **kw: kw["out"].fill_(2.0),
                supports_capability=lambda cap: True,
            )
            cu_p4 = torch.tensor([0, 2], device=dev, dtype=torch.int32)
            aq_p4, asf_p4 = sm90.quantize_varlen_m_packed_sm90(torch.ones((2, 32), device=dev, dtype=torch.bfloat16), cu_p4)
            w_p4 = sm90.quantize_mxfp8_weight_32x32(torch.ones((1, 32, 32), device=dev, dtype=torch.bfloat16))
            with torch.cuda.stream(s_cg):
                _ = sm90.sm90_mxfp8_grouped_gemm_fwd(aq_p4, asf_p4, w_p4, cu_p4, out_dtype=torch.float32)
                _ = sm90.sm90_mxfp8_grouped_gemm_dgrad(aq_p4, asf_p4, w_p4, cu_p4, out_dtype=torch.float32)
            torch.cuda.synchronize()
            p_f4 = torch.ones((2, 32), device=dev, dtype=torch.float32, requires_grad=True)
            p_d4 = torch.ones((2, 32), device=dev, dtype=torch.float32, requires_grad=True)
            with torch.cuda.graph(g_p4, stream=s_cg):
                rf4 = sm90.sm90_mxfp8_grouped_gemm_fwd(aq_p4, asf_p4, w_p4, cu_p4, out_dtype=torch.float32)
                rd4 = sm90.sm90_mxfp8_grouped_gemm_dgrad(aq_p4, asf_p4, w_p4, cu_p4, out_dtype=torch.float32)
                loss_f4 = (p_f4 * rf4).sum()
                loss_d4 = (p_d4 * rd4).sum()
            g_p4.replay()
            torch.cuda.synchronize()
            loss_f4.backward()
            loss_d4.backward()
            assert p_f4.grad is not None and (p_f4.grad == 1.0).all()
            assert p_d4.grad is not None and (p_d4.grad == 2.0).all()
            p_f4b = torch.ones((2, 32), device=dev, dtype=torch.float32, requires_grad=True)
            loss_f4b = (p_f4b * rf4).sum()
            g_p4.replay()
            torch.cuda.synchronize()
            with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                loss_f4b.backward()
        finally:
            g_p4.reset()
            del g_p4
            sm90._WGMMA_BACKEND_HOOKS.clear()
            sm90._WGMMA_BACKEND_HOOKS.update(old_h4)
            sm90._WGMMA_BACKEND_CAPS.clear()
            sm90._WGMMA_BACKEND_CAPS.update(old_c4)
            sm90._WGMMA_BACKEND_REGISTRY.clear()
            sm90._WGMMA_BACKEND_REGISTRY.update(old_r4)
            monkeypatch.delenv("XLLM_SM90_MXFP8_GEMM_BACKEND", raising=False)

    # P1 #5: Rank-1 dbias is dy does NOT mutate dy._version during captured autograd.grad
    x_p5 = torch.ones((32,), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w_p5 = torch.ones((32, 32), device=dev, dtype=torch.bfloat16)
    b_p5 = torch.ones((32,), device=dev, dtype=torch.bfloat16, requires_grad=True)
    dy_p5 = torch.ones((32,), device=dev, dtype=torch.bfloat16)
    with torch.cuda.stream(s_cg):
        _y5w = sm90.sm90_mxfp8_linear_fn(x_p5, w_p5, b_p5)
        _ = torch.autograd.grad(_y5w, (x_p5, b_p5), dy_p5)
    torch.cuda.synchronize()
    p_p5 = torch.ones((32,), device=dev, dtype=torch.bfloat16, requires_grad=True)
    eager_loss_p5 = (p_p5 * dy_p5).sum()
    v_dy5 = dy_p5._version
    g_p5 = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g_p5, stream=s_cg):
            y_p5 = sm90.sm90_mxfp8_linear_fn(x_p5, w_p5, b_p5)
            dx_p5, db_p5 = torch.autograd.grad(y_p5, (x_p5, b_p5), dy_p5)
        assert dy_p5._version == v_dy5
        g_p5.replay()
        torch.cuda.synchronize()
        assert dy_p5._version == v_dy5
        eager_loss_p5.backward()
        assert p_p5.grad is not None
    finally:
        g_p5.reset()
        del g_p5

    # P1 #6: Cross-thread relaxed capture does NOT retain strong graph ref on idle initiating thread A
    s_p6 = torch.cuda.Stream(device=dev)
    ev_p6_beg = threading.Event()
    ev_p6_end = threading.Event()
    ev_p6_rel = threading.Event()
    p6_errs: list[BaseException] = []
    g_p6_box: list[Any] = [torch.cuda.CUDAGraph()]
    g_p6_ref = weakref.ref(g_p6_box[0])

    def _p6_thread_a():
        try:
            torch.cuda.set_device(dev)
            with torch.cuda.stream(s_p6):
                g_p6_box[0].capture_begin(capture_error_mode="relaxed")
            ev_p6_beg.set()
            assert ev_p6_rel.wait(timeout=10.0)
        except BaseException as exc:
            p6_errs.append(exc)
            ev_p6_beg.set()

    def _p6_thread_b():
        try:
            torch.cuda.set_device(dev)
            assert ev_p6_beg.wait(timeout=5.0)
            with torch.cuda.stream(s_p6):
                g_p6_box[0].capture_end()
            g_p6_box[0].reset()
            ev_p6_end.set()
        except BaseException as exc:
            p6_errs.append(exc)
            ev_p6_end.set()

    t_p6a = threading.Thread(target=_p6_thread_a)
    t_p6b = threading.Thread(target=_p6_thread_b)
    t_p6a.start()
    t_p6b.start()
    try:
        assert ev_p6_end.wait(timeout=5.0)
        t_p6b.join(timeout=5.0)
        g_p6_box.clear()
        gc.collect()
        assert g_p6_ref() is None, "Initiating idle worker thread A retained strong reference to ended CUDAGraph"
    finally:
        ev_p6_rel.set()
        t_p6a.join(timeout=5.0)
        t_p6b.join(timeout=5.0)
    assert p6_errs == []

    # P1 #7: Rejected g.capture_end(unexpected=True) and g.reset(unexpected=True) preserve replay tracking
    out_p7 = torch.ones((1, 4, 4), device=dev, dtype=torch.float32)
    cu_p7 = torch.tensor([0, 0], device=dev, dtype=torch.int32)
    with torch.cuda.stream(s_cg):
        sm90.zero_empty_groups_triton(out_p7, cu_p7)
    torch.cuda.synchronize()
    g_p7 = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(s_cg):
            g_p7.capture_begin()
            with pytest.raises(TypeError):
                g_p7.capture_end(unexpected=True)
            sm90.zero_empty_groups_triton(out_p7, cu_p7)
            g_p7.capture_end()
        with pytest.raises(TypeError):
            g_p7.reset(unexpected=True)
        out_p7.fill_(1.0)
        p_p7 = torch.ones_like(out_p7, requires_grad=True)
        loss_p7 = (p_p7 * out_p7).sum()
        g_p7.replay()
        torch.cuda.synchronize()
        assert (out_p7 == 0.0).all()
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss_p7.backward()
    finally:
        g_p7.reset()
        del g_p7

    # P1 #8: Re-entering the same sm90_act_qd_dedup_scope() context leaves zero leaked scopes/state
    ctx_p8 = sm90.sm90_act_qd_dedup_scope()
    with ctx_p8:
        with ctx_p8:
            assert len(sm90._SM90_ACT_QD_ACTIVE_SCOPES) == 0
    assert len(sm90._SM90_ACT_QD_ACTIVE_SCOPES) == 0
    assert not getattr(sm90._SM90_ACT_QD_TLS, "scopes", None)

    # P1 #9 & #10: Non-wrapping modular overlap proofs accept alternating packed (q, sf) and injective 3D (L, L, L)
    d_p9 = 32896
    s_p9 = 2 * d_p9 + 1
    buf_p9 = torch.empty((8 * d_p9 + 3,), device=dev, dtype=torch.uint8)
    q_p9 = buf_p9.as_strided((4, d_p9), (s_p9, 2), 0).view(torch.float8_e4m3fn)
    sf_p9 = buf_p9.as_strided((1, 1, d_p9 // 128, 32, 4, 4), (0, 0, 256, 8, s_p9, 2), 1).view(torch.float8_e8m0fnu)
    assert sm90._tensors_overlap_bytes_exact(q_p9, sf_p9) is False
    x_p9 = torch.ones((4, d_p9), device=dev, dtype=torch.bfloat16)
    q_out_p9, sf_out_p9 = sm90.quantize_varlen_m_packed_sm90(
        x_p9, torch.tensor([0, 4], device=dev, dtype=torch.int32), out=(q_p9, sf_p9)
    )
    assert q_out_p9 is q_p9 and sf_out_p9 is sf_p9
    del buf_p9, x_p9

    l_p10 = 513
    s_p10 = l_p10 * l_p10 + 1
    t_p10 = torch.empty_strided((l_p10, l_p10, l_p10), (s_p10, s_p10 + 1, s_p10 + l_p10), device="meta")
    assert sm90._tensor_has_internal_overlap(t_p10) is False

    # P1 #12: Fast-launch cache hit honors Triton's changed-global check (raises RuntimeError like JITFunction.run)
    import importlib.util

    p12_src = tmp_path / "_p12_global_kernel.py"
    p12_src.write_text(
        "import triton\n"
        "import triton.language as tl\n"
        "V_P12 = tl.constexpr(1)\n"
        "@triton.jit\n"
        "def _p12_store_k(p):\n"
        "    tl.store(p, V_P12)\n"
    )
    p12_spec = importlib.util.spec_from_file_location("_p12_global_kernel", p12_src)
    assert p12_spec is not None and p12_spec.loader is not None
    p12_mod = importlib.util.module_from_spec(p12_spec)
    p12_spec.loader.exec_module(p12_mod)
    k_p12 = p12_mod._p12_store_k
    out_p12 = torch.zeros((1,), device=dev, dtype=torch.int32)
    ck_p12 = (id(k_p12), dev.index, out_p12.dtype)
    try:
        sm90._triton_launch_1d(k_p12, 1, dev, ck_p12, (out_p12,), {"num_warps": 1})
        assert out_p12.item() == 1
        p12_mod.V_P12 = tl.constexpr(2)
        with pytest.raises(RuntimeError, match="Global variable V_P12 has changed"):
            sm90._triton_launch_1d(k_p12, 1, dev, ck_p12, (out_p12,), {"num_warps": 1})
    finally:
        sm90._TRITON_FAST_CACHE.pop(ck_p12, None)

    # P1 #13: Callable recorder hook with `.calls = []` is treated as active on cache hits
    _ = sm90.quant_dequant_1x32_row_bf16(torch.ones((1, 32), device=dev, dtype=torch.bfloat16))

    class _CallableHookWithCalls:
        def __init__(self):
            self.calls: list[Any] = []

        def __call__(self, meta):
            self.calls.append(meta)

    rec_hook = _CallableHookWithCalls()
    prev_enter_hook = _t_knobs.runtime.launch_enter_hook
    _t_knobs.runtime.launch_enter_hook = rec_hook
    try:
        _ = sm90.quant_dequant_1x32_row_bf16(torch.ones((1, 32), device=dev, dtype=torch.bfloat16))
        assert len(rec_hook.calls) >= 1, "Callable launch_enter_hook with `.calls=[]` was skipped on cache hit"
    finally:
        _t_knobs.runtime.launch_enter_hook = prev_enter_hook

    # P1 #14: PyTorch CUDA fallback in quantize_mxfp8_weight_32x32 records replay version tracking
    w_p14 = torch.ones((32, 32), device=dev, dtype=torch.bfloat16)
    monkeypatch.setattr(sm90, "triton", None)
    g_p14 = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(s_cg):
            _ = sm90.quantize_mxfp8_weight_32x32(w_p14)
        torch.cuda.synchronize()
        with torch.cuda.graph(g_p14, stream=s_cg):
            wq_p14 = sm90.quantize_mxfp8_weight_32x32(w_p14)
        g_p14.replay()
        torch.cuda.synchronize()
        vq0 = wq_p14.qdata._version
        vs0 = wq_p14.tile_scales._version
        w_p14.zero_()
        g_p14.replay()
        torch.cuda.synchronize()
        assert wq_p14.qdata._version > vq0 and wq_p14.tile_scales._version > vs0
    finally:
        g_p14.reset()
        del g_p14
        monkeypatch.undo()


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8.9")
def test_r9_p0_p1_p2_hardening_regression_cuda(monkeypatch, tmp_path):
    """Comprehensive regression suite covering all R9 P0 #1-#2, P1 #1-#11, and P2 #1."""
    import gc
    import importlib.util
    import subprocess
    import sys
    import threading
    import weakref
    import triton
    import triton.language as tl
    import triton.knobs as _t_knobs

    dev = torch.device("cuda:0")
    s_cg = torch.cuda.Stream(device=dev)

    # P0 #1: MXFP8Weight32x32 fprop_scale/dgrad_scale materialize from live primary tile_scales during CUDA Graph capture
    W = sm90.MXFP8Weight32x32
    q_c1 = torch.full((32, 32), 0x38, dtype=torch.uint8, device=dev)
    ts_c1 = torch.full((1, 1), 127, dtype=torch.uint8, device=dev)
    base_c1 = W(q_c1, ts_c1)
    w_c1 = W(q_c1, ts_c1, fprop_sf_packed=base_c1.fprop_scale(), dgrad_sf_packed=base_c1.dgrad_scale())
    dst_fp = torch.empty_like(w_c1.fprop_sf_packed.view(torch.uint8))
    dst_dg = torch.empty_like(w_c1.dgrad_sf_packed.view(torch.uint8))
    with torch.cuda.stream(s_cg):
        _ = w_c1.fprop_scale()
        _ = w_c1.dgrad_scale()
    torch.cuda.synchronize()
    g_c1 = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g_c1, stream=s_cg):
            dst_fp.copy_(w_c1.fprop_scale().view(torch.uint8))
            dst_dg.copy_(w_c1.dgrad_scale().view(torch.uint8))
        g_c1.replay()
        torch.cuda.synchronize()
        assert dst_fp.flatten()[0].item() == 127 and dst_dg.flatten()[0].item() == 127
        ts_c1.fill_(128)
        g_c1.replay()
        torch.cuda.synchronize()
        assert dst_fp.flatten()[0].item() == 128 and dst_dg.flatten()[0].item() == 128
    finally:
        g_c1.reset()
        del g_c1

    # P0 #2: In-place write to returned packed scale buffer invalidates cache when primary tile_scales exists
    ts_c2 = torch.full((1, 1), 127, dtype=torch.uint8, device=dev)
    base_c2 = W(q_c1, ts_c2)
    w_c2 = W(q_c1, ts_c2, fprop_sf_packed=base_c2.fprop_scale(), dgrad_sf_packed=base_c2.dgrad_scale())
    w_c2.fprop_scale().view(torch.uint8).fill_(128)
    w_c2.dgrad_scale().view(torch.uint8).fill_(128)
    assert w_c2.dequantize()[0, 0].item() == 1.0
    assert (sm90.unpack_sf_128x4(w_c2.fprop_scale(), 32, 1).view(torch.uint8) == 127).all()
    assert (sm90.unpack_sf_128x4(w_c2.dgrad_scale(), 32, 1).view(torch.uint8) == 127).all()

    # P1 #1: Captured linear with contiguous PyTorch-produced input (x.clone()) & mixed-dtype fallback raise on Replay #2
    x_p1a = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)
    w_p1a = torch.ones((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    with torch.cuda.stream(s_cg):
        _ = sm90.sm90_mxfp8_linear_fn(x_p1a.clone(), w_p1a)
    torch.cuda.synchronize()
    g_p1a = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g_p1a, stream=s_cg):
            y_p1a = sm90.sm90_mxfp8_linear_fn(x_p1a.clone(), w_p1a)
        g_p1a.replay()
        torch.cuda.synchronize()
        loss_p1a = y_p1a.sum()
        x_p1a.fill_(2.0)
        g_p1a.replay()
        torch.cuda.synchronize()
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss_p1a.backward()
    finally:
        g_p1a.reset()
        del g_p1a

    # Also verify Replay #1 backward succeeds cleanly for x.clone()
    w_p1a_ok = torch.ones((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    x_p1a_ok = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)
    g_p1a_ok = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g_p1a_ok, stream=s_cg):
            y_p1a_ok = sm90.sm90_mxfp8_linear_fn(x_p1a_ok.clone(), w_p1a_ok)
        g_p1a_ok.replay()
        torch.cuda.synchronize()
        y_p1a_ok.sum().backward()
        assert w_p1a_ok.grad is not None and (w_p1a_ok.grad == 1.0).all()
    finally:
        g_p1a_ok.reset()
        del g_p1a_ok

    # Mixed-dtype fallback (1, 1) FP16 x + FP32 weight raises on Replay #2
    x_p1b = torch.ones((1, 1), device=dev, dtype=torch.float16)
    w_p1b = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
    with torch.cuda.stream(s_cg):
        _ = sm90.sm90_mxfp8_linear_fn(x_p1b, w_p1b)
    torch.cuda.synchronize()
    g_p1b = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g_p1b, stream=s_cg):
            y_p1b = sm90.sm90_mxfp8_linear_fn(x_p1b, w_p1b)
        g_p1b.replay()
        torch.cuda.synchronize()
        loss_p1b = y_p1b.sum()
        x_p1b.fill_(2.0)
        g_p1b.replay()
        torch.cuda.synchronize()
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss_p1b.backward()
    finally:
        g_p1b.reset()
        del g_p1b

    # P1 #2: Writing through view_as(y) or y.detach() of a fresh captured output succeeds on Replay #1 backward, bumps on Replay #2
    x_p2 = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)
    cu_p2 = torch.tensor([0, 0], device=dev, dtype=torch.int32)
    with torch.cuda.stream(s_cg):
        _yt = sm90.quant_dequant_1x32_row_bf16(x_p2)
        sm90.zero_empty_groups_triton(_yt.view_as(_yt), cu_p2)
    torch.cuda.synchronize()
    for alias_fn in (lambda t: t.view_as(t), lambda t: t.detach()):
        p_p2 = torch.ones((1, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
        g_p2 = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g_p2, stream=s_cg):
                y_p2 = sm90.quant_dequant_1x32_row_bf16(x_p2)
                sm90.zero_empty_groups_triton(alias_fn(y_p2), cu_p2)
                loss_p2 = (p_p2 * y_p2).sum()
            g_p2.replay()
            torch.cuda.synchronize()
            loss_p2.backward()
            assert p_p2.grad is not None and (p_p2.grad == 0.0).all()
            p_p2b = torch.ones((1, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
            loss_p2b = (p_p2b * y_p2).sum()
            g_p2.replay()
            torch.cuda.synchronize()
            with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                loss_p2b.backward()
        finally:
            g_p2.reset()
            del g_p2

    # P1 #3: WGMMA hook returning view_as(kw["out"]) or kw["out"].detach() succeeds on Replay #1 backward, bumps on Replay #2
    if tuple(torch.cuda.get_device_capability(dev)) >= (9, 0):
        old_h3 = dict(sm90._WGMMA_BACKEND_HOOKS)
        old_c3 = dict(sm90._WGMMA_BACKEND_CAPS)
        old_r3 = dict(sm90._WGMMA_BACKEND_REGISTRY)
        try:
            monkeypatch.setenv("XLLM_SM90_MXFP8_GEMM_BACKEND", "wgmma")
            sm90.register_sm90_wgmma_backend(
                fwd=lambda *a, **kw: kw["out"].fill_(1.0).view_as(kw["out"]),
                dgrad=lambda *a, **kw: kw["out"].fill_(2.0).detach(),
                supports_capability=lambda cap: True,
            )
            cu_p3 = torch.tensor([0, 2], device=dev, dtype=torch.int32)
            aq_p3, asf_p3 = sm90.quantize_varlen_m_packed_sm90(torch.ones((2, 32), device=dev, dtype=torch.bfloat16), cu_p3)
            w_p3 = sm90.quantize_mxfp8_weight_32x32(torch.ones((1, 32, 32), device=dev, dtype=torch.bfloat16))
            with torch.cuda.stream(s_cg):
                _ = sm90.sm90_mxfp8_grouped_gemm_fwd(aq_p3, asf_p3, w_p3, cu_p3, out_dtype=torch.float32)
                _ = sm90.sm90_mxfp8_grouped_gemm_dgrad(aq_p3, asf_p3, w_p3, cu_p3, out_dtype=torch.float32)
            torch.cuda.synchronize()
            p_f3 = torch.ones((2, 32), device=dev, dtype=torch.float32, requires_grad=True)
            p_d3 = torch.ones((2, 32), device=dev, dtype=torch.float32, requires_grad=True)
            g_p3 = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(g_p3, stream=s_cg):
                    rf3 = sm90.sm90_mxfp8_grouped_gemm_fwd(aq_p3, asf_p3, w_p3, cu_p3, out_dtype=torch.float32)
                    rd3 = sm90.sm90_mxfp8_grouped_gemm_dgrad(aq_p3, asf_p3, w_p3, cu_p3, out_dtype=torch.float32)
                    loss_f3 = (p_f3 * rf3).sum()
                    loss_d3 = (p_d3 * rd3).sum()
                g_p3.replay()
                torch.cuda.synchronize()
                loss_f3.backward()
                loss_d3.backward()
                assert p_f3.grad is not None and (p_f3.grad == 1.0).all()
                assert p_d3.grad is not None and (p_d3.grad == 2.0).all()
                p_f3b = torch.ones((2, 32), device=dev, dtype=torch.float32, requires_grad=True)
                loss_f3b = (p_f3b * rf3).sum()
                g_p3.replay()
                torch.cuda.synchronize()
                with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                    loss_f3b.backward()
            finally:
                g_p3.reset()
                del g_p3
        finally:
            sm90._WGMMA_BACKEND_HOOKS.clear()
            sm90._WGMMA_BACKEND_HOOKS.update(old_h3)
            sm90._WGMMA_BACKEND_CAPS.clear()
            sm90._WGMMA_BACKEND_CAPS.update(old_c3)
            sm90._WGMMA_BACKEND_REGISTRY.clear()
            sm90._WGMMA_BACKEND_REGISTRY.update(old_r3)
            monkeypatch.delenv("XLLM_SM90_MXFP8_GEMM_BACKEND", raising=False)

    # P1 #4: Rejected g.capture_end() on another idle stream B preserves active capture tracking on stream A
    s_a = torch.cuda.Stream(device=dev)
    s_b = torch.cuda.Stream(device=dev)
    out_p4 = torch.ones((1, 1, 1), device=dev, dtype=torch.float32)
    cu_p4 = torch.tensor([0, 0], device=dev, dtype=torch.int32)
    with torch.cuda.stream(s_a):
        sm90.zero_empty_groups_triton(out_p4, cu_p4)
    torch.cuda.synchronize()
    g_p4 = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(s_a):
            g_p4.capture_begin(capture_error_mode="relaxed")
        with torch.cuda.stream(s_b):
            with pytest.raises(RuntimeError):
                g_p4.capture_end()
        with torch.cuda.stream(s_a):
            sm90.zero_empty_groups_triton(out_p4, cu_p4)
            g_p4.capture_end()
        out_p4.fill_(1.0)
        p_p4 = torch.ones_like(out_p4, requires_grad=True)
        loss_p4 = (p_p4 * out_p4).sum()
        g_p4.replay()
        torch.cuda.synchronize()
        assert (out_p4 == 0.0).all()
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss_p4.backward()
    finally:
        g_p4.reset()
        del g_p4

    # P1 #5 & #6: Centered-signed modular proofs accept D=52480/S=2*D+9 packed pair and injective (S, S+1, S-L) layout
    d_p5 = 52480
    s_p5 = 2 * d_p5 + 9
    buf_p5 = torch.empty((7 * s_p5,), device=dev, dtype=torch.uint8)
    q_p5 = buf_p5.as_strided((4, d_p5), (s_p5, 2), 0).view(torch.float8_e4m3fn)
    sf_p5 = buf_p5.as_strided((1, 1, d_p5 // 128, 32, 4, 4), (0, 0, 256, 8, 2 * s_p5 - 2, 2), 7).view(torch.float8_e8m0fnu)
    assert sm90._tensors_overlap_bytes_exact(q_p5, sf_p5) is False
    x_p5 = torch.ones((4, d_p5), device=dev, dtype=torch.bfloat16)
    qo5, sfo5 = sm90.quantize_varlen_m_packed_sm90(x_p5, torch.tensor([0, 4], device=dev, dtype=torch.int32), out=(q_p5, sf_p5))
    assert qo5 is q_p5 and sfo5 is sf_p5
    del buf_p5, x_p5

    l_p6 = 513
    s_p6 = l_p6 * l_p6 + 1
    t_p6 = torch.empty_strided((l_p6, l_p6, l_p6), (s_p6, s_p6 + 1, s_p6 - l_p6), device="meta")
    assert sm90._tensor_has_internal_overlap(t_p6) is False

    # P1 #7: Same-size in-place mutation of jit_fn.used_global_vals raises on fast-launch cache hit
    p7_src = tmp_path / "_p7_global_mut.py"
    p7_src.write_text(
        "import triton\n"
        "import triton.language as tl\n"
        "V_P7 = tl.constexpr(1)\n"
        "@triton.jit\n"
        "def _p7_store_k(p):\n"
        "    tl.store(p, V_P7)\n"
    )
    p7_spec = importlib.util.spec_from_file_location("_p7_global_mut", p7_src)
    assert p7_spec is not None and p7_spec.loader is not None
    p7_mod = importlib.util.module_from_spec(p7_spec)
    p7_spec.loader.exec_module(p7_mod)
    k_p7 = p7_mod._p7_store_k
    out_p7 = torch.zeros((1,), device=dev, dtype=torch.int32)
    ck_p7 = (id(k_p7), dev.index, out_p7.dtype)
    try:
        sm90._triton_launch_1d(k_p7, 1, dev, ck_p7, (out_p7,), {"num_warps": 1})
        assert out_p7.item() == 1
        key_v = next(k for k in k_p7.used_global_vals if k[0] == "V_P7")
        _old_val, g_dict = k_p7.used_global_vals[key_v]
        k_p7.used_global_vals[key_v] = (tl.constexpr(2), g_dict)
        with pytest.raises(RuntimeError, match="Global variable V_P7 has changed"):
            sm90._triton_launch_1d(k_p7, 1, dev, ck_p7, (out_p7,), {"num_warps": 1})
    finally:
        sm90._TRITON_FAST_CACHE.pop(ck_p7, None)

    # P1 #8: HookChain subclass with calls=[], __bool__=True, overridden __call__ is NOT skipped on cache hits
    _ = sm90.quant_dequant_1x32_row_bf16(torch.ones((1, 32), device=dev, dtype=torch.bfloat16))
    assert sm90._TRITON_HOOK_CHAIN_CLS is not None

    class _SubHookChain(sm90._TRITON_HOOK_CHAIN_CLS):
        def __init__(self):
            super().__init__()
            self.events: list[Any] = []

        def __bool__(self):
            return True

        def __call__(self, meta):
            self.events.append(meta)

    sub_hc = _SubHookChain()
    prev_eh8 = _t_knobs.runtime.launch_enter_hook
    _t_knobs.runtime.launch_enter_hook = sub_hc
    try:
        _ = sm90.quant_dequant_1x32_row_bf16(torch.ones((1, 32), device=dev, dtype=torch.bfloat16))
        assert len(sub_hc.events) >= 1, "HookChain subclass with overridden __call__ was skipped on cache hit"
    finally:
        _t_knobs.runtime.launch_enter_hook = prev_eh8

    # P1 #9: Packed-only scale accessors reject non-32-divisible quantized dimension
    q_p9 = torch.zeros((1, 1), dtype=torch.uint8, device=dev)
    sf_p9 = torch.zeros((1, 1, 32, 4, 4), dtype=torch.uint8, device=dev)
    w_p9_fp = W(q_p9, None, fprop_sf_packed=sf_p9)
    with pytest.raises(ValueError, match="divisible by 32"):
        w_p9_fp.fprop_scale()
    w_p9_dg = W(q_p9, None, dgrad_sf_packed=sf_p9)
    with pytest.raises(ValueError, match="divisible by 32"):
        w_p9_dg.dgrad_scale()

    # P1 #10: Dense shape fallback preserves finite FP32 product 65536.0 under FP16 autocast (with & without bias)
    x_p10 = torch.tensor([[65536.0]], device=dev, dtype=torch.float32)
    w_p10 = torch.tensor([[1.0]], device=dev, dtype=torch.float32)
    b_p10 = torch.zeros((1,), device=dev, dtype=torch.bfloat16)
    with torch.autocast("cuda", dtype=torch.float16):
        y_p10_b = sm90.sm90_mxfp8_linear_fn(x_p10, w_p10, b_p10)
        y_p10_nb = sm90.sm90_mxfp8_linear_fn(x_p10, w_p10)
    assert y_p10_b.dtype == torch.float32 and y_p10_b.item() == 65536.0
    assert y_p10_nb.dtype == torch.float32 and y_p10_nb.item() == 65536.0

    # P1 #11: Under python -O, malformed w2 shape (16, 64) still raises ValueError (not silent view!)
    proc_o = subprocess.run(
        [
            sys.executable,
            "-O",
            "-c",
            (
                "import torch\n"
                "from xllm.modules.moe import mxfp8_sm90 as sm90\n"
                "dev = torch.device('cuda:0')\n"
                "x = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)\n"
                "w13 = torch.ones((64, 32), device=dev, dtype=torch.bfloat16)\n"
                "w2 = torch.ones((16, 64), device=dev, dtype=torch.bfloat16)\n"
                "try:\n"
                "    sm90.sm90_mxfp8_grouped_experts_fn(x, [1], 1, w2, w13=w13)\n"
                "    raise SystemExit('UNEXPECTED_SUCCESS')\n"
                "except ValueError as e:\n"
                "    if 'Expected 2D w2' not in str(e):\n"
                "        raise SystemExit(str(e))\n"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_o.returncode == 0, f"python -O check failed: {proc_o.stdout} {proc_o.stderr}"

    # P2 #1: Repeated cross-thread relaxed A-begins/B-ends keeps Thread A TLS stack bounded at <= 1
    s_p21 = torch.cuda.Stream(device=dev)
    p21_errs: list[BaseException] = []
    ev_a_ready = threading.Event()
    ev_b_done = threading.Event()
    ev_stop = threading.Event()
    g_box21: list[Any] = []
    a_stack_len: list[int] = []

    def _p21_worker_a():
        try:
            torch.cuda.set_device(dev)
            for _ in range(8):
                g_cur = torch.cuda.CUDAGraph()
                g_box21.clear()
                g_box21.append(g_cur)
                with torch.cuda.stream(s_p21):
                    g_cur.capture_begin(capture_error_mode="relaxed")
                ev_b_done.clear()
                ev_a_ready.set()
                assert ev_b_done.wait(timeout=5.0)
                del g_cur
            a_stack_len.append(len(getattr(sm90._CG_REPLAY_STATE["tls"], "stack", [])))
            ev_stop.set()
        except BaseException as exc:
            p21_errs.append(exc)
            ev_a_ready.set()
            ev_stop.set()

    def _p21_worker_b():
        try:
            torch.cuda.set_device(dev)
            for _ in range(8):
                assert ev_a_ready.wait(timeout=5.0)
                ev_a_ready.clear()
                g_cur = g_box21[0]
                with torch.cuda.stream(s_p21):
                    g_cur.capture_end()
                g_cur.reset()
                g_box21.clear()
                ev_b_done.set()
        except BaseException as exc:
            p21_errs.append(exc)
            ev_b_done.set()

    ta21 = threading.Thread(target=_p21_worker_a)
    tb21 = threading.Thread(target=_p21_worker_b)
    ta21.start()
    tb21.start()
    ta21.join(timeout=15.0)
    tb21.join(timeout=15.0)
    assert p21_errs == [], f"P2 #1 error: {p21_errs}"
    assert a_stack_len == [1], f"Expected bounded TLS stack len 1, got {a_stack_len}"


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8.9")
def test_r10_p0_p1_p2_hardening_regression_cuda(monkeypatch):
    """Comprehensive regression suite covering all R10 P0 #1-#3, P1 #1-#7, and P2 #1-#2."""
    import subprocess
    import sys
    import threading
    import typing

    dev = torch.device("cuda:0")
    s_cg = torch.cuda.Stream(device=dev)

    # P0 #1: saved_tensors_hooks returning transposed/non-contiguous or expanded tensors must NOT corrupt dw or read OOB
    x_h = torch.ones((2, 32), device=dev, dtype=torch.bfloat16)
    x_h[1].fill_(2.0)
    w_h = torch.ones((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: t.detach(),
        lambda t: t.T.contiguous().T if tuple(t.shape) == (2, 32) else t,
    ):
        y_h = sm90.sm90_mxfp8_linear_fn(x_h, w_h)
        y_h.sum().backward()
    assert w_h.grad is not None and (w_h.grad == 3.0).all(), f"Expected all 3.0, got {w_h.grad[0, :8]}"

    # Expanded scalar activation from unpack hook (2-byte storage -> must materialize safely!)
    x_h2 = torch.ones((2, 32), device=dev, dtype=torch.bfloat16)
    w_h2 = torch.ones((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: t.detach(),
        lambda t: torch.ones((1, 1), device=dev, dtype=torch.bfloat16).expand(2, 32) if tuple(t.shape) == (2, 32) else t,
    ):
        y_h2 = sm90.sm90_mxfp8_linear_fn(x_h2, w_h2)
        y_h2.sum().backward()
    assert w_h2.grad is not None and (w_h2.grad == 2.0).all()

    # Also verify grouped linear, grouped experts, and tanh-GELU MLP backward under transposed unpack hook
    wg_h = torch.ones((1, 32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: t.detach(),
        lambda t: t.T.contiguous().T if tuple(t.shape) == (2, 32) else t,
    ):
        yg_h = sm90.sm90_mxfp8_grouped_linear_fn(x_h, wg_h, [2])
        yg_h.sum().backward()
    assert wg_h.grad is not None and (wg_h.grad == 3.0).all()

    w0_h = torch.ones((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w1_h = torch.ones((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w0_ref = w0_h.detach().clone().requires_grad_(True)
    w1_ref = w1_h.detach().clone().requires_grad_(True)
    sm90.sm90_mxfp8_tanh_gelu_mlp_fn(x_h, w0_ref, w1_ref).sum().backward()
    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: t.detach(),
        lambda t: t.T.contiguous().T if t.ndim == 2 and t.shape[0] == 2 else t,
    ):
        sm90.sm90_mxfp8_tanh_gelu_mlp_fn(x_h, w0_h, w1_h).sum().backward()
    assert torch.equal(w0_h.grad, w0_ref.grad) and torch.equal(w1_h.grad, w1_ref.grad)

    # P0 #2: Plain PyTorch CUDAGraph tile_scales.copy_(src) replay invalidates cached packed scales
    W = sm90.MXFP8Weight32x32
    src_ts = torch.full((1, 1), 127, dtype=torch.uint8, device=dev)
    ts_live = torch.empty_like(src_ts)
    g_ts = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g_ts, stream=s_cg):
            ts_live.copy_(src_ts)
        g_ts.replay()
        torch.cuda.synchronize()
        q_ts = torch.full((32, 32), 0x38, dtype=torch.uint8, device=dev)
        base_ts = W(q_ts, ts_live)
        w_ts = W(q_ts, ts_live, fprop_sf_packed=base_ts.fprop_scale(), dgrad_sf_packed=base_ts.dgrad_scale())
        src_ts.fill_(128)
        g_ts.replay()
        torch.cuda.synchronize()
        assert w_ts.dequantize()[0, 0].item() == 2.0
        assert (sm90.unpack_sf_128x4(w_ts.fprop_scale(), 32, 1).view(torch.uint8) == 128).all()
        assert (sm90.unpack_sf_128x4(w_ts.dgrad_scale(), 32, 1).view(torch.uint8) == 128).all()
    finally:
        g_ts.reset()
        del g_ts

    # P0 #3: Overlapping multi-thread uses of one dedup context close only the exiting thread's scope
    x_mt = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)
    w_id = torch.eye(32, device=dev, dtype=torch.bfloat16)
    cm_mt = sm90.sm90_act_qd_dedup_scope(x_mt)
    ev_a_in = threading.Event()
    ev_b_in = threading.Event()
    ev_a_done = threading.Event()
    mt_errs: list[BaseException] = []

    def _mt_thread_b():
        try:
            torch.cuda.set_device(dev)
            assert ev_a_in.wait(timeout=5.0)
            with cm_mt:
                ev_b_in.set()
                assert ev_a_done.wait(timeout=5.0)
                y_mt_b = sm90.sm90_mxfp8_linear_fn(x_mt, w_id)
                assert torch.isfinite(y_mt_b).all()
        except BaseException as exc:
            mt_errs.append(exc)
            ev_b_in.set()

    tb_mt = threading.Thread(target=_mt_thread_b)
    tb_mt.start()
    try:
        with cm_mt:
            y_mt1 = sm90.sm90_mxfp8_linear_fn(x_mt, w_id)
            assert (y_mt1 == 1.0).all()
            ev_a_in.set()
            assert ev_b_in.wait(timeout=5.0)
        # Thread A has exited cm_mt while Thread B is still inside cm_mt!
        assert not getattr(sm90._SM90_ACT_QD_TLS, "scopes", None), "Thread A retained stale dedup scope after exit!"
        alias_mt = torch.empty((0,), device=dev, dtype=torch.bfloat16).set_(x_mt.untyped_storage(), 0, x_mt.shape, x_mt.stride())
        alias_mt.fill_(2.0)
        y_mt2 = sm90.sm90_mxfp8_linear_fn(x_mt, w_id)
        assert (y_mt2 == 2.0).all(), f"Expected 2.0 after exiting dedup scope, got {y_mt2[0, 0].item()}"
    finally:
        ev_a_done.set()
        tb_mt.join(timeout=5.0)
    assert mt_errs == [], f"Multi-thread dedup context error: {mt_errs}"

    # P1 #1: Pre-import bound g.capture_begin (unregistered capture) still catches Replay #2 before backward
    proc_unreg = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import torch\n"
                "dev = torch.device('cuda:0')\n"
                "g = torch.cuda.CUDAGraph()\n"
                "begin = g.capture_begin\n"
                "from xllm.modules.moe import mxfp8_sm90 as sm90\n"
                "s = torch.cuda.Stream(device=dev)\n"
                "x = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)\n"
                "w = torch.ones((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)\n"
                "with torch.cuda.stream(s):\n"
                "    _ = sm90.sm90_mxfp8_linear_fn(x.clone(), w)\n"
                "torch.cuda.synchronize()\n"
                "with torch.cuda.stream(s):\n"
                "    begin()\n"
                "    y = sm90.sm90_mxfp8_linear_fn(x.clone(), w)\n"
                "    g.capture_end()\n"
                "g.replay()\n"
                "torch.cuda.synchronize()\n"
                "loss = y.sum()\n"
                "x.fill_(2.0)\n"
                "g.replay()\n"
                "torch.cuda.synchronize()\n"
                "try:\n"
                "    loss.backward()\n"
                "    raise SystemExit('UNEXPECTED_SUCCESS')\n"
                "except RuntimeError as e:\n"
                "    if 'modified by an inplace operation' not in str(e):\n"
                "        raise SystemExit(str(e))\n"
                "finally:\n"
                "    g.reset()\n"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_unreg.returncode == 0, f"Unregistered capture test failed: {proc_unreg.stdout} {proc_unreg.stderr}"

    # P1 #2 & #3: WGMMA hook mutating kw["out"] in-place before returning view, AND wgrad hook allocating its own result
    if tuple(torch.cuda.get_device_capability(dev)) >= (9, 0):
        old_h = dict(sm90._WGMMA_BACKEND_HOOKS)
        old_c = dict(sm90._WGMMA_BACKEND_CAPS)
        old_r = dict(sm90._WGMMA_BACKEND_REGISTRY)
        try:
            monkeypatch.setenv("XLLM_SM90_MXFP8_GEMM_BACKEND", "wgmma")
            cu_zero = torch.tensor([0, 0], device=dev, dtype=torch.int32)

            def _hook_inplace_then_view(*a, **kw):
                sm90.zero_empty_groups_triton(kw["out"], cu_zero)
                return kw["out"].view_as(kw["out"])

            def _hook_wgrad_alloc(*a, **kw):
                return torch.ones((1, 1, 1), device=dev, dtype=kw["out_dtype"])

            sm90.register_sm90_wgmma_backend(
                fwd=_hook_inplace_then_view,
                wgrad=_hook_wgrad_alloc,
                supports_capability=lambda cap: True,
            )
            cu1 = torch.tensor([0, 1], device=dev, dtype=torch.int32)
            aq1, asf1 = sm90.quantize_varlen_m_packed_sm90(torch.ones((1, 32), device=dev, dtype=torch.bfloat16), cu1)
            w1_z = sm90.quantize_mxfp8_weight_32x32(torch.zeros((1, 32, 32), device=dev, dtype=torch.bfloat16))
            lhs1 = torch.ones((1, 1), device=dev, dtype=torch.bfloat16)
            qa1, sfa1 = sm90.quantize_varlen_k_packed_sm90(lhs1, cu1)
            qb1, sfb1 = sm90.quantize_varlen_k_packed_sm90(lhs1, cu1)
            with torch.cuda.stream(s_cg):
                _ = sm90.sm90_mxfp8_grouped_gemm_fwd(aq1, asf1, w1_z, cu1, out_dtype=torch.float32)
                _ = sm90.sm90_mxfp8_grouped_gemm_wgrad(qa1, sfa1, qb1, sfb1, cu1, out_dtype=torch.float32)
            torch.cuda.synchronize()
            p_fwd = torch.ones((1, 32), device=dev, dtype=torch.float32, requires_grad=True)
            p_wg = torch.ones((1, 1, 1), device=dev, dtype=torch.float32, requires_grad=True)
            g_hk = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(g_hk, stream=s_cg):
                    r_fwd = sm90.sm90_mxfp8_grouped_gemm_fwd(aq1, asf1, w1_z, cu1, out_dtype=torch.float32)
                    r_wg = sm90.sm90_mxfp8_grouped_gemm_wgrad(qa1, sfa1, qb1, sfb1, cu1, out_dtype=torch.float32)
                    loss_fwd = (p_fwd * r_fwd).sum()
                    loss_wg = (p_wg * r_wg).sum()
                g_hk.replay()
                torch.cuda.synchronize()
                loss_fwd.backward()
                loss_wg.backward()
                assert p_fwd.grad is not None and (p_fwd.grad == 0.0).all()
                assert p_wg.grad is not None and (p_wg.grad == 1.0).all()
                p_wg2 = torch.ones((1, 1, 1), device=dev, dtype=torch.float32, requires_grad=True)
                loss_wg2 = (p_wg2 * r_wg).sum()
                g_hk.replay()
                torch.cuda.synchronize()
                with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                    loss_wg2.backward()
            finally:
                g_hk.reset()
                del g_hk
        finally:
            sm90._WGMMA_BACKEND_HOOKS.clear()
            sm90._WGMMA_BACKEND_HOOKS.update(old_h)
            sm90._WGMMA_BACKEND_CAPS.clear()
            sm90._WGMMA_BACKEND_CAPS.update(old_c)
            sm90._WGMMA_BACKEND_REGISTRY.clear()
            sm90._WGMMA_BACKEND_REGISTRY.update(old_r)
            monkeypatch.delenv("XLLM_SM90_MXFP8_GEMM_BACKEND", raising=False)

    # P1 #4: 3D qdata (1, 32, 32) with 5D cached fprop_sf_packed/dgrad_sf_packed keeps invariant 6D rank across mutation & capture
    q_rk = torch.full((1, 32, 32), 0x38, dtype=torch.uint8, device=dev)
    ts_rk = torch.full((1, 1, 1), 127, dtype=torch.uint8, device=dev)
    base_rk = W(q_rk, ts_rk)
    w_rk = W(
        q_rk,
        ts_rk,
        fprop_sf_packed=base_rk.fprop_scale().squeeze(0),
        dgrad_sf_packed=base_rk.dgrad_scale().squeeze(0),
    )
    dst_rk_fp = torch.empty_like(w_rk.fprop_scale())
    dst_rk_dg = torch.empty_like(w_rk.dgrad_scale())
    assert dst_rk_fp.ndim == 6 and dst_rk_dg.ndim == 6
    ts_rk.fill_(128)
    dst_rk_fp.copy_(w_rk.fprop_scale())
    dst_rk_dg.copy_(w_rk.dgrad_scale())
    assert (sm90.unpack_sf_128x4(dst_rk_fp, 32, 1).view(torch.uint8) == 128).all()
    assert (sm90.unpack_sf_128x4(dst_rk_dg, 32, 1).view(torch.uint8) == 128).all()

    # P1 #5 & #6: Unconditional box pruning accepts coprime (8193, 8225) vs buf[1:8193], and boundary proof accepts S=L*L-1
    buf_p5 = torch.empty(1 + 511 * (8193 + 8225), dtype=torch.uint8, device=dev)
    q_p5 = buf_p5.as_strided((512, 512), (8193, 8225)).view(torch.float8_e4m3fn)
    sf_p5 = buf_p5[1:8193].view(1, 4, 4, 32, 4, 4).view(torch.float8_e8m0fnu)
    assert sm90._tensors_overlap_bytes_exact(q_p5, sf_p5) is False
    qo5, sfo5 = sm90.quantize_varlen_m_packed_sm90(
        torch.ones((512, 512), device=dev, dtype=torch.bfloat16),
        torch.tensor([0, 512], device=dev, dtype=torch.int32),
        out=(q_p5, sf_p5),
    )
    assert qo5 is q_p5 and sfo5 is sf_p5
    del buf_p5

    l_p6 = 513
    s_p6 = l_p6 * l_p6 - 1
    t_p6 = torch.empty_strided((l_p6, l_p6, l_p6), (s_p6, s_p6 + 1, s_p6 + l_p6), device="meta")
    assert sm90._tensor_has_internal_overlap(t_p6) is False

    # P1 #7: Dense fallback broadcasts leading-dim bias identically for same-dtype FP32 and mixed-dtype BF16
    x_b7 = torch.ones((1, 1), device=dev, dtype=torch.float32)
    w_b7 = torch.ones((1, 1), device=dev, dtype=torch.float32)
    y_b7_f32 = sm90.sm90_mxfp8_linear_fn(x_b7, w_b7, torch.zeros((2, 1), device=dev, dtype=torch.float32))
    y_b7_bf16 = sm90.sm90_mxfp8_linear_fn(x_b7, w_b7, torch.zeros((2, 1), device=dev, dtype=torch.bfloat16))
    assert y_b7_f32.shape == (2, 1) and y_b7_bf16.shape == (2, 1)
    assert torch.equal(y_b7_f32, y_b7_bf16)

    # P2 #2: typing.get_type_hints resolves cleanly on _get_active_capture_replay_cnts and _check_cg_replay_cnts
    hints_1 = typing.get_type_hints(sm90._get_active_capture_replay_cnts)
    hints_2 = typing.get_type_hints(sm90._check_cg_replay_cnts)
    assert "return" in hints_1 and "cnts" in hints_2


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8.9")
def test_r11_p0_p1_hardening_regression_cuda(monkeypatch):
    """Comprehensive regression suite covering all R11 P0 #1-#8 and P1 #1-#6."""
    import subprocess
    import sys
    import threading
    import typing

    dev = torch.device("cuda:0")
    s_cg = torch.cuda.Stream(device=dev)
    W = sm90.MXFP8Weight32x32

    # P0 #1: Misaligned int32 cu_seqlens_m and weight from saved_tensors_hooks must align safely before Triton
    def _misalign_copy(t: Tensor) -> Tensor:
        raw_u8 = t.contiguous().reshape(-1).view(torch.uint8)
        buf = torch.empty(raw_u8.numel() + 1, dtype=torch.uint8, device=t.device)
        buf[1:].copy_(raw_u8)
        out_mis = torch.empty((0,), dtype=t.dtype, device=t.device).set_(
            buf.untyped_storage()[1:], 0, tuple(t.shape), tuple(t.stride())
        )
        assert (out_mis.data_ptr() % max(1, t.element_size())) != 0
        return out_mis

    x_g1 = torch.ones((2, 32), device=dev, dtype=torch.bfloat16)
    w_g1 = torch.ones((2, 32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: t.detach(),
        lambda t: _misalign_copy(t) if t.dtype == torch.int32 else t,
    ):
        y_g1 = sm90.sm90_mxfp8_grouped_linear_fn(x_g1, w_g1, [1, 1])
        y_g1.sum().backward()
    assert w_g1.grad is not None and (w_g1.grad == 1.0).all()

    w2_e1 = torch.ones((2 * 32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w13_e1 = torch.ones((2 * 64, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w2_e1_ref = w2_e1.detach().clone().requires_grad_(True)
    w13_e1_ref = w13_e1.detach().clone().requires_grad_(True)
    sm90.sm90_mxfp8_grouped_experts_fn(x_g1, [1, 1], 2, w2_e1_ref, w13=w13_e1_ref).sum().backward()
    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: t.detach(),
        lambda t: _misalign_copy(t) if t.dtype == torch.int32 else t,
    ):
        sm90.sm90_mxfp8_grouped_experts_fn(x_g1, [1, 1], 2, w2_e1, w13=w13_e1).sum().backward()
    assert torch.equal(w2_e1.grad, w2_e1_ref.grad) and torch.equal(w13_e1.grad, w13_e1_ref.grad)

    x_d1 = torch.ones((2, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w_d1 = torch.ones((32, 32), device=dev, dtype=torch.bfloat16)
    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: t.detach(),
        lambda t: _misalign_copy(t) if tuple(t.shape) == (32, 32) else t,
    ):
        sm90.sm90_mxfp8_linear_fn(x_d1, w_d1).sum().backward()
    assert x_d1.grad is not None and (x_d1.grad == 32.0).all()

    # P0 #2: Nested use of shared dedup context across two threads closes inner scope strictly LIFO
    x_nest = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)
    w_id = torch.eye(32, device=dev, dtype=torch.bfloat16)
    cm_nest = sm90.sm90_act_qd_dedup_scope(x_nest)
    ev_a_entered = threading.Event()
    ev_b_nested = threading.Event()
    ev_a_exited = threading.Event()
    nest_errs: list[BaseException] = []

    def _nest_thread_b():
        try:
            torch.cuda.set_device(dev)
            assert ev_a_entered.wait(timeout=5.0)
            with cm_nest:
                with cm_nest:
                    y_inner = sm90.sm90_mxfp8_linear_fn(x_nest, w_id)
                    assert (y_inner == 1.0).all()
                    ev_b_nested.set()
                    assert ev_a_exited.wait(timeout=5.0)
                # Exited B_inner while still inside B_outer (which never cached x_nest)
                alias_n = torch.empty((0,), device=dev, dtype=torch.bfloat16).set_(
                    x_nest.untyped_storage(), 0, x_nest.shape, x_nest.stride()
                )
                alias_n.fill_(2.0)
                y_outer = sm90.sm90_mxfp8_linear_fn(x_nest, w_id)
                assert (y_outer == 2.0).all(), f"Stale inner dedup slot leaked into outer scope: got {y_outer[0, 0].item()}"
        except BaseException as exc:
            nest_errs.append(exc)
            ev_b_nested.set()

    tb_n = threading.Thread(target=_nest_thread_b)
    tb_n.start()
    try:
        with cm_nest:
            ev_a_entered.set()
            assert ev_b_nested.wait(timeout=5.0)
        ev_a_exited.set()
    finally:
        ev_a_entered.set()
        ev_a_exited.set()
        tb_n.join(timeout=5.0)
    assert nest_errs == [], f"Nested multi-thread dedup context error: {nest_errs}"

    # P0 #3: Pre-import bound g.replay mutating tile_scales still reflects live scales in fprop_scale/dgrad_scale
    proc_p03 = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import torch\n"
                "dev = torch.device('cuda:0')\n"
                "g = torch.cuda.CUDAGraph()\n"
                "launch = g.replay\n"
                "from xllm.modules.moe import mxfp8_sm90 as sm90\n"
                "s = torch.cuda.Stream(device=dev)\n"
                "src = torch.full((1, 1), 127, dtype=torch.uint8, device=dev)\n"
                "ts = torch.empty_like(src)\n"
                "with torch.cuda.graph(g, stream=s):\n"
                "    ts.copy_(src)\n"
                "launch()\n"
                "torch.cuda.synchronize()\n"
                "q = torch.full((32, 32), 0x38, dtype=torch.uint8, device=dev)\n"
                "base = sm90.MXFP8Weight32x32(q, ts)\n"
                "w = sm90.MXFP8Weight32x32(q, ts, fprop_sf_packed=base.fprop_scale(), dgrad_sf_packed=base.dgrad_scale())\n"
                "src.fill_(128)\n"
                "launch()\n"
                "torch.cuda.synchronize()\n"
                "assert w.dequantize()[0, 0].item() == 2.0\n"
                "assert (sm90.unpack_sf_128x4(w.fprop_scale(), 32, 1).view(torch.uint8) == 128).all()\n"
                "assert (sm90.unpack_sf_128x4(w.dgrad_scale(), 32, 1).view(torch.uint8) == 128).all()\n"
                "g.reset()\n"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_p03.returncode == 0, f"P0 #3 pre-bound replay failed: {proc_p03.stdout} {proc_p03.stderr}"

    # P0 #4, P0 #5 & P1 #3: Eager storage-alias writes (CPU & CUDA) and uint8 packed-cache dtype invariance
    for test_dev in (torch.device("cpu"), dev):
        q_al = torch.full((32, 32), 0x38, dtype=torch.uint8, device=test_dev)
        ts_al = torch.full((1, 1), 127, dtype=torch.uint8, device=test_dev)
        base_al = W(q_al, ts_al)
        w_al = W(
            q_al,
            ts_al,
            fprop_sf_packed=base_al.fprop_scale().view(torch.uint8),
            dgrad_sf_packed=base_al.dgrad_scale().view(torch.uint8),
        )
        fp_pre = w_al.fprop_scale()
        dg_pre = w_al.dgrad_scale()
        assert fp_pre.dtype == torch.float8_e8m0fnu and dg_pre.dtype == torch.float8_e8m0fnu
        assert fp_pre.float()[0, 0, 0, 0, 0].item() == 1.0
        # Packed-only container with uint8 packed field must also return canonical float8_e8m0fnu
        w_po_u8 = W(
            q_al,
            None,
            fprop_sf_packed=base_al.fprop_scale().view(torch.uint8),
            dgrad_sf_packed=base_al.dgrad_scale().view(torch.uint8),
        )
        assert w_po_u8.fprop_scale().dtype == torch.float8_e8m0fnu
        assert w_po_u8.dgrad_scale().dtype == torch.float8_e8m0fnu
        # Value-preserving mutation keeps identical dtype & logical value
        ts_al.fill_(127)
        assert w_al.fprop_scale().dtype == torch.float8_e8m0fnu
        assert w_al.dgrad_scale().dtype == torch.float8_e8m0fnu
        # Independent PyTorch storage alias mutation (version counter unchanged on ts_al!)
        alias_ts = torch.empty((0,), dtype=torch.uint8, device=test_dev).set_(
            ts_al.untyped_storage(), 0, (1, 1), (1, 1)
        )
        alias_ts.fill_(128)
        assert w_al.dequantize()[0, 0].item() == 2.0
        assert (sm90.unpack_sf_128x4(w_al.fprop_scale(), 32, 1).view(torch.uint8) == 128).all()
        assert (sm90.unpack_sf_128x4(w_al.dgrad_scale(), 32, 1).view(torch.uint8) == 128).all()

    # P0 #6 & P1 #2: Unregistered capture downstream version tracking + unrelated graph replay isolation
    for prebind_end in (False, True):
        proc_unreg2 = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import torch\n"
                    "dev = torch.device('cuda:0')\n"
                    "g_q = torch.cuda.CUDAGraph()\n"
                    "begin_q = g_q.capture_begin\n"
                    f"end_q = g_q.capture_end if {prebind_end!r} else None\n"
                    "g_l = torch.cuda.CUDAGraph()\n"
                    "begin_l = g_l.capture_begin\n"
                    f"end_l = g_l.capture_end if {prebind_end!r} else None\n"
                    "from xllm.modules.moe import mxfp8_sm90 as sm90\n"
                    "s = torch.cuda.Stream(device=dev)\n"
                    "xq = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)\n"
                    "xl = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)\n"
                    "wl = torch.ones((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)\n"
                    "with torch.cuda.stream(s):\n"
                    "    _ = sm90.quant_dequant_1x32_row_bf16(xq)\n"
                    "    _ = sm90.sm90_mxfp8_linear_fn(xl.clone(), wl)\n"
                    "torch.cuda.synchronize()\n"
                    "# P0 #6: unregistered capture of quant_dequant + downstream PyTorch mul\n"
                    "with torch.cuda.stream(s):\n"
                    "    begin_q()\n"
                    "    q = sm90.quant_dequant_1x32_row_bf16(xq)\n"
                    "    end_q() if end_q is not None else g_q.capture_end()\n"
                    "g_q.replay()\n"
                    "torch.cuda.synchronize()\n"
                    "p = torch.ones((1, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)\n"
                    "loss_q = (p * q).sum()\n"
                    "xq.fill_(2.0)\n"
                    "g_q.replay()\n"
                    "torch.cuda.synchronize()\n"
                    "try:\n"
                    "    loss_q.backward()\n"
                    "    raise SystemExit('P0_6_UNEXPECTED_SUCCESS')\n"
                    "except RuntimeError as e:\n"
                    "    if 'modified by an inplace operation' not in str(e):\n"
                    "        raise SystemExit(f'P0_6_WRONG_ERR: {e}')\n"
                    "# P1 #2: unregistered linear capture + unrelated registered graph replay must NOT reject valid backward\n"
                    "with torch.cuda.stream(s):\n"
                    "    begin_l()\n"
                    "    yl = sm90.sm90_mxfp8_linear_fn(xl.clone(), wl)\n"
                    "    end_l() if end_l is not None else g_l.capture_end()\n"
                    "g_other = torch.cuda.CUDAGraph()\n"
                    "z_dst = torch.empty((1, 32), device=dev, dtype=torch.bfloat16)\n"
                    "z_src = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)\n"
                    "with torch.cuda.graph(g_other, stream=s):\n"
                    "    z_dst.copy_(z_src)\n"
                    "g_l.replay()\n"
                    "g_other.replay()\n"
                    "g_other.replay()\n"
                    "torch.cuda.synchronize()\n"
                    "yl.sum().backward()\n"
                    "assert wl.grad is not None and (wl.grad == 1.0).all(), f'bad grad {wl.grad[0, :4]}'\n"
                    "g_q.reset(); g_l.reset(); g_other.reset()\n"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_unreg2.returncode == 0, (
            f"P0 #6 / P1 #2 (prebind_end={prebind_end}) failed: {proc_unreg2.stdout} {proc_unreg2.stderr}"
        )

    # P0 #7: Eager MXFP8 forward (dense, fallback, grouped, experts, tanh-gelu) protected against intervening CUDAGraph.replay()
    src_e = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)
    x_e = torch.empty_like(src_e)
    g_e = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g_e, stream=s_cg):
            x_e.copy_(src_e)
        g_e.replay()
        torch.cuda.synchronize()

        # Dense 2D + retain_graph=True
        w_e = torch.ones((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
        loss_e = sm90.sm90_mxfp8_linear_fn(x_e, w_e).sum()
        # 3D contiguous view sharing storage with x_e
        w_e3 = torch.ones((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
        loss_e3 = sm90.sm90_mxfp8_linear_fn(x_e.view(1, 1, 32), w_e3).sum()
        # Fallback unaligned linear
        w_efb = torch.ones((31, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
        loss_efb = sm90.sm90_mxfp8_linear_fn(x_e, w_efb).sum()
        # Grouped linear
        w_egl = torch.ones((1, 32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
        loss_egl = sm90.sm90_mxfp8_grouped_linear_fn(x_e, w_egl, [1]).sum()
        # Tanh-GELU MLP
        w0_em = torch.ones((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
        w1_em = torch.ones((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
        w0_em_ref = w0_em.detach().clone().requires_grad_(True)
        w1_em_ref = w1_em.detach().clone().requires_grad_(True)
        sm90.sm90_mxfp8_tanh_gelu_mlp_fn(x_e.clone(), w0_em_ref, w1_em_ref).sum().backward()
        loss_em = sm90.sm90_mxfp8_tanh_gelu_mlp_fn(x_e, w0_em, w1_em).sum()

        src_e.fill_(2.0)
        g_e.replay()
        torch.cuda.synchronize()
        assert (x_e == 2.0).all()

        loss_e.backward(retain_graph=True)
        assert w_e.grad is not None and (w_e.grad == 1.0).all(), f"Expected 1.0 grad, got {w_e.grad[0, :4]}"
        w_e.grad = None
        loss_e.backward()
        assert w_e.grad is not None and (w_e.grad == 1.0).all()
        loss_e3.backward()
        assert w_e3.grad is not None and (w_e3.grad == 1.0).all()
        loss_efb.backward()
        assert w_efb.grad is not None and (w_efb.grad == 1.0).all()
        loss_egl.backward()
        assert w_egl.grad is not None and (w_egl.grad == 1.0).all()
        loss_em.backward()
        assert torch.equal(w0_em.grad, w0_em_ref.grad) and torch.equal(w1_em.grad, w1_em_ref.grad)

        # Native PyTorch eager in-place mutation still raises RuntimeError even after a disjoint graph replay
        w_eip = torch.ones((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
        loss_eip = sm90.sm90_mxfp8_linear_fn(x_e, w_eip).sum()
        g_e.replay()
        torch.cuda.synchronize()
        x_e.fill_(3.0)
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss_eip.backward()
    finally:
        g_e.reset()
        del g_e

    # P0 #8: FP32 GEMM never mutates process-wide float32_matmul_precision and preserves strict IEEE-754 FP32
    prev_prec = torch.get_float32_matmul_precision()
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("medium")
        # Mantissa bit 2^-22 is truncated by TF32 (10-bit mantissa) but preserved by IEEE FP32!
        a_ie = torch.tensor([[1.0 + 2.0**-22, -1.0]], device=dev, dtype=torch.float32)
        b_ie = torch.tensor([[1.0], [1.0]], device=dev, dtype=torch.float32)
        y_ie = sm90._mm_f32_exact(a_ie, b_ie)
        assert y_ie.item() == 2.0**-22, f"Expected exact IEEE 2^-22, got {y_ie.item()}"
        # NaN / Inf propagation in Triton IEEE FP32 GEMM with unaligned K=1
        y_inf = sm90._mm_f32_exact(
            torch.tensor([[float("inf")]], device=dev, dtype=torch.float32),
            torch.tensor([[1.0]], device=dev, dtype=torch.float32),
        )
        assert torch.isposinf(y_inf).all()
        y_nan = sm90._mm_f32_exact(
            torch.tensor([[float("inf")]], device=dev, dtype=torch.float32),
            torch.tensor([[0.0]], device=dev, dtype=torch.float32),
        )
        assert torch.isnan(y_nan).all()
        assert torch.get_float32_matmul_precision() == "medium"
        assert bool(torch.backends.cuda.matmul.allow_tf32) is True

        # Concurrent precision update by Thread B must never be clobbered by Thread A's FP32 fallback
        torch.set_float32_matmul_precision("high")
        a_f1 = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        w_f1 = torch.full((1, 1), 1.0 + 2.0**-22, device=dev, dtype=torch.float32, requires_grad=True)
        ev_start = threading.Event()
        t_errs: list[BaseException] = []

        def _prec_thread_b():
            try:
                assert ev_start.wait(timeout=5.0)
                torch.set_float32_matmul_precision("medium")
            except BaseException as exc:
                t_errs.append(exc)

        tb_p = threading.Thread(target=_prec_thread_b)
        tb_p.start()
        ev_start.set()
        for _ in range(20):
            y_f1 = sm90.sm90_mxfp8_linear_fn(a_f1, w_f1)
            assert y_f1.item() == 1.0 + 2.0**-22
        tb_p.join(timeout=5.0)
        assert t_errs == []
        assert torch.get_float32_matmul_precision() == "medium"
        y_f1.sum().backward()
        assert a_f1.grad is not None and a_f1.grad.item() == 1.0 + 2.0**-22
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        torch.set_float32_matmul_precision(prev_prec)

    # P1 #1 & P1 #6: WGMMA hook mutating kw["out"] + returning out.detach(), AND returning Parameter with untracked out
    if tuple(torch.cuda.get_device_capability(dev)) >= (9, 0):
        old_h = dict(sm90._WGMMA_BACKEND_HOOKS)
        old_c = dict(sm90._WGMMA_BACKEND_CAPS)
        old_r = dict(sm90._WGMMA_BACKEND_REGISTRY)
        try:
            monkeypatch.setenv("XLLM_SM90_MXFP8_GEMM_BACKEND", "wgmma")
            cu_zero = torch.tensor([0, 0], device=dev, dtype=torch.int32)
            param_ws = torch.nn.Parameter(torch.ones((1, 1, 1), device=dev, dtype=torch.float32))

            def _hook_inplace_then_detach(*a, **kw):
                sm90.zero_empty_groups_triton(kw["out"], cu_zero)
                return kw["out"].detach()

            def _hook_wgrad_param(*a, **kw):
                return param_ws

            sm90.register_sm90_wgmma_backend(
                fwd=_hook_inplace_then_detach,
                wgrad=_hook_wgrad_param,
                supports_capability=lambda cap: True,
            )
            cu1 = torch.tensor([0, 1], device=dev, dtype=torch.int32)
            aq1, asf1 = sm90.quantize_varlen_m_packed_sm90(torch.ones((1, 32), device=dev, dtype=torch.bfloat16), cu1)
            w1_z = sm90.quantize_mxfp8_weight_32x32(torch.zeros((1, 32, 32), device=dev, dtype=torch.bfloat16))
            lhs1 = torch.ones((1, 1), device=dev, dtype=torch.bfloat16)
            qa1, sfa1 = sm90.quantize_varlen_k_packed_sm90(lhs1, cu1)
            qb1, sfb1 = sm90.quantize_varlen_k_packed_sm90(lhs1, cu1)
            # P1 #6: Parameter hook return must NEVER attach requires_grad to caller's out or out=None return
            out_untracked = torch.zeros((1, 1, 1), device=dev, dtype=torch.float32)
            r_wg1 = sm90.sm90_mxfp8_grouped_gemm_wgrad(qa1, sfa1, qb1, sfb1, cu1, out=out_untracked)
            assert r_wg1 is out_untracked and not out_untracked.requires_grad and out_untracked.grad_fn is None
            assert out_untracked.item() == 1.0
            r_wg2 = sm90.sm90_mxfp8_grouped_gemm_wgrad(qa1, sfa1, qb1, sfb1, cu1, out=out_untracked)
            assert r_wg2 is out_untracked and not out_untracked.requires_grad and out_untracked.item() == 1.0
            r_wg_none = sm90.sm90_mxfp8_grouped_gemm_wgrad(qa1, sfa1, qb1, sfb1, cu1, out_dtype=torch.float32)
            assert not r_wg_none.requires_grad and r_wg_none.grad_fn is None and r_wg_none.item() == 1.0

            # P1 #1: Hook mutating kw["out"] in-place then returning kw["out"].detach() succeeds on Replay #1 & fails on Replay #2
            with torch.cuda.stream(s_cg):
                _ = sm90.sm90_mxfp8_grouped_gemm_fwd(aq1, asf1, w1_z, cu1, out_dtype=torch.float32)
            torch.cuda.synchronize()
            p_d = torch.ones((1, 32), device=dev, dtype=torch.float32, requires_grad=True)
            g_det = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(g_det, stream=s_cg):
                    r_det = sm90.sm90_mxfp8_grouped_gemm_fwd(aq1, asf1, w1_z, cu1, out_dtype=torch.float32)
                    loss_det = (p_d * r_det).sum()
                g_det.replay()
                torch.cuda.synchronize()
                loss_det.backward()
                assert p_d.grad is not None and (p_d.grad == 0.0).all()
                p_d2 = torch.ones((1, 32), device=dev, dtype=torch.float32, requires_grad=True)
                loss_det2 = (p_d2 * r_det).sum()
                g_det.replay()
                torch.cuda.synchronize()
                with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                    loss_det2.backward()
            finally:
                g_det.reset()
                del g_det
        finally:
            sm90._WGMMA_BACKEND_HOOKS.clear()
            sm90._WGMMA_BACKEND_HOOKS.update(old_h)
            sm90._WGMMA_BACKEND_CAPS.clear()
            sm90._WGMMA_BACKEND_CAPS.update(old_c)
            sm90._WGMMA_BACKEND_REGISTRY.clear()
            sm90._WGMMA_BACKEND_REGISTRY.update(old_r)
            monkeypatch.delenv("XLLM_SM90_MXFP8_GEMM_BACKEND", raising=False)

    # P1 #4: Exact byte-overlap check proves disjoint via pairwise stride differences (11265, 7169, 5121) mod 1024
    buf_p4 = torch.zeros(2_270_526, dtype=torch.uint8, device=dev)
    q_p4 = buf_p4.as_strided((64, 128, 128), (11265, 7169, 5121)).view(torch.float8_e4m3fn)
    off_p4 = (1 << 20) + 512
    flag_p4 = buf_p4[off_p4 : off_p4 + 4].view(torch.int32)
    assert sm90._tensors_overlap_bytes_exact(q_p4, flag_p4) is False
    sc_p4 = torch.full((64, 4, 4), 127, dtype=torch.uint8, device=dev)
    out_p4 = sm90.dequant_weight_32x32_bf16(q_p4, sc_p4, _boundary_flag=flag_p4)
    assert out_p4.shape == (64, 128, 128)
    del buf_p4

    # P1 #5: Internal-overlap check proves injective via multi-k fractional knapsack up to exact collision threshold
    l_p5 = 1025
    for s_ok in (l_p5 * l_p5 - 2, l_p5 * l_p5 - l_p5):
        t_ok = torch.empty_strided((l_p5, l_p5, l_p5), (s_ok, s_ok + 1, s_ok + l_p5), device="meta")
        assert sm90._tensor_has_internal_overlap(t_ok) is False, f"Expected injective for S={s_ok}"
    s_coll = l_p5 * l_p5 - l_p5 - 1
    t_coll = torch.empty_strided((l_p5, l_p5, l_p5), (s_coll, s_coll + 1, s_coll + l_p5), device="meta")
    assert sm90._tensor_has_internal_overlap(t_coll) is True

    # Type hints still resolve cleanly on updated capture/check signatures
    assert "return" in typing.get_type_hints(sm90._capture_replay_guard_state)
    assert "unreg_guard" in typing.get_type_hints(sm90._check_cg_replay_cnts)


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8.9")
def test_r12_p0_p1_hardening_regression_cuda(monkeypatch):
    """Comprehensive regression suite covering all R12 P0 #1-#7 and P1 #1-#13."""
    import gc
    import subprocess
    import sys

    dev = torch.device("cuda:0")
    s_cg = torch.cuda.Stream(device=dev)
    W = sm90.MXFP8Weight32x32

    # P0 #1, P0 #2, P0 #3, P1 #1, P1 #2, P1 #4: Pre-import bound CUDAGraph methods + capture_id isolation
    proc_prebound = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import gc, torch\n"
                "dev = torch.device('cuda:0')\n"
                "gA = torch.cuda.CUDAGraph(); bA, eA, rA, rstA = gA.capture_begin, gA.capture_end, gA.replay, gA.reset\n"
                "gB = torch.cuda.CUDAGraph(); bB, eB, rB, rstB = gB.capture_begin, gB.capture_end, gB.replay, gB.reset\n"
                "gC = torch.cuda.CUDAGraph(); bC, eC, rC, rstC = gC.capture_begin, gC.capture_end, gC.replay, gC.reset\n"
                "gAdd = torch.cuda.CUDAGraph(); bAdd, eAdd = gAdd.capture_begin, gAdd.capture_end\n"
                "gW = torch.cuda.CUDAGraph(); lW = gW.replay\n"
                "from xllm.modules.moe import mxfp8_sm90 as sm90\n"
                "s = torch.cuda.Stream(device=dev)\n"
                "s2 = torch.cuda.Stream(device=dev)\n"
                "# Warmup kernels\n"
                "x1 = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)\n"
                "w_id = torch.eye(32, device=dev, dtype=torch.bfloat16)\n"
                "xf = torch.ones((1, 1), device=dev, dtype=torch.float32)\n"
                "wf = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)\n"
                "with torch.cuda.stream(s):\n"
                "    _ = sm90.quant_dequant_1x32_row_bf16(x1)\n"
                "    _ = sm90.sm90_mxfp8_linear_fn(xf.clone(), wf)\n"
                "    _ = sm90.sm90_mxfp8_linear_fn(x1, w_id)\n"
                "torch.cuda.synchronize()\n"
                "# P0 #1: Graph A (pre-bound begin+end) must NOT lose ownership to Graph B on same stream\n"
                "with torch.cuda.stream(s):\n"
                "    bA()\n"
                "    qA = sm90.quant_dequant_1x32_row_bf16(x1)\n"
                "    eA()\n"
                "zB = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)\n"
                "with torch.cuda.stream(s):\n"
                "    bB()\n"
                "    zB.zero_()\n"
                "    gB.capture_end()\n"
                "rA(); torch.cuda.synchronize()\n"
                "pA = torch.ones((1, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)\n"
                "lossA = (pA * qA).sum()\n"
                "x1.fill_(2.0); rA(); torch.cuda.synchronize()\n"
                "try:\n"
                "    lossA.backward(); raise SystemExit('P0_1_FAIL')\n"
                "except RuntimeError as e:\n"
                "    assert 'modified by an inplace operation' in str(e), str(e)\n"
                "# P0 #1b: Joined side stream records belong to the same capture_id\n"
                "x1.fill_(1.0)\n"
                "gJ = torch.cuda.CUDAGraph()\n"
                "ev1, ev2 = torch.cuda.Event(), torch.cuda.Event()\n"
                "with torch.cuda.stream(s):\n"
                "    gJ.capture_begin()\n"
                "    q_main = sm90.quant_dequant_1x32_row_bf16(x1)\n"
                "    ev1.record(s)\n"
                "    with torch.cuda.stream(s2):\n"
                "        s2.wait_event(ev1)\n"
                "        q_side = sm90.quant_dequant_1x32_row_bf16(x1)\n"
                "        ev2.record(s2)\n"
                "    s.wait_event(ev2)\n"
                "    gJ.capture_end()\n"
                "gJ.replay(); torch.cuda.synchronize()\n"
                "pS = torch.ones((1, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)\n"
                "lossS = (pS * q_side).sum()\n"
                "x1.fill_(2.0); gJ.replay(); torch.cuda.synchronize()\n"
                "try:\n"
                "    lossS.backward(); raise SystemExit('P0_1_SIDE_FAIL')\n"
                "except RuntimeError as e:\n"
                "    assert 'modified by an inplace operation' in str(e), str(e)\n"
                "gJ.reset()\n"
                "# P0 #2 & P1 #1: Pre-bound begin+end reset after Replay #2 still rejects, and disjoint pre-bound B replayed 2x doesn't reject A\n"
                "with torch.cuda.stream(s):\n"
                "    bC()\n"
                "    yC = sm90.sm90_mxfp8_linear_fn(xf.clone(), wf)\n"
                "    eC()\n"
                "rC(); rB(); rB(); torch.cuda.synchronize()\n"
                "lossC1 = yC.sum()\n"
                "lossC1.backward(retain_graph=True)\n"
                "assert wf.grad is not None and wf.grad.item() == 1.0\n"
                "wf.grad = None\n"
                "xf.fill_(2.0); rC(); torch.cuda.synchronize()\n"
                "rstC()\n"
                "try:\n"
                "    lossC1.backward(); raise SystemExit('P0_2_FAIL')\n"
                "except RuntimeError as e:\n"
                "    assert 'modified by an inplace operation' in str(e), str(e)\n"
                "# P1 #2: Pre-bound capture with fresh q + q.add_(1) + captured mul succeeds on Replay #1\n"
                "x1.fill_(1.0)\n"
                "pAdd = torch.ones((1, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)\n"
                "with torch.cuda.stream(s):\n"
                "    bAdd()\n"
                "    qAdd = sm90.quant_dequant_1x32_row_bf16(x1)\n"
                "    qAdd.add_(1.0)\n"
                "    lossAdd = (pAdd * qAdd).sum()\n"
                "    eAdd()\n"
                "gAdd.replay(); torch.cuda.synchronize()\n"
                "lossAdd.backward()\n"
                "assert pAdd.grad is not None and (pAdd.grad == 2.0).all()\n"
                "gAdd.reset()\n"
                "# P0 #3: Pre-import bound launch = gW.replay still triggers eager snapshot AND dedup cache invalidation\n"
                "x_live = torch.ones((1, 1), device=dev, dtype=torch.float32)\n"
                "twos_f = torch.full((1, 1), 2.0, device=dev, dtype=torch.float32)\n"
                "x_dedup = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)\n"
                "twos_b = torch.full((1, 32), 2.0, device=dev, dtype=torch.bfloat16)\n"
                "with torch.cuda.graph(gW, stream=s):\n"
                "    x_live.copy_(twos_f)\n"
                "    x_dedup.copy_(twos_b)\n"
                "x_live.fill_(1.0); x_dedup.fill_(1.0)\n"
                "w_p3 = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)\n"
                "loss_p3 = sm90.sm90_mxfp8_linear_fn(x_live, w_p3).sum()\n"
                "with sm90.sm90_act_qd_dedup_scope(x_dedup):\n"
                "    y_d1 = sm90.sm90_mxfp8_linear_fn(x_dedup, w_id)\n"
                "    assert (y_d1 == 1.0).all()\n"
                "    lW(); torch.cuda.synchronize()\n"
                "    y_d2 = sm90.sm90_mxfp8_linear_fn(x_dedup, w_id)\n"
                "    assert (y_d2 == 2.0).all(), f'P0_3 dedup stale: {y_d2[0, 0].item()}'\n"
                "loss_p3.backward()\n"
                "assert w_p3.grad is not None and w_p3.grad.item() == 1.0, f'P0_3 grad stale: {w_p3.grad.item()}'\n"
                "# P1 #4: Resetting pre-bound graph leaves 0 retained entries\n"
                "rstA(); rstB(); gW.reset()\n"
                "del qA, qAdd, lossA, lossAdd, lossS\n"
                "gc.collect()\n"
                "assert len(sm90._CG_REPLAY_STATE['unreg_bump_views']) == 0\n"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_prebound.returncode == 0, f"Pre-bound CUDAGraph tests failed: {proc_prebound.stdout} {proc_prebound.stderr}"

    # P0 #4: saved_tensors_hooks(clone) preserved value must NOT be overwritten by later replay snapshot
    g_unrel = torch.cuda.CUDAGraph()
    z_unrel = torch.zeros((1,), device=dev, dtype=torch.float32)
    try:
        with torch.cuda.graph(g_unrel, stream=s_cg):
            z_unrel.add_(1.0)
        x_h4 = torch.ones((1, 1), device=dev, dtype=torch.float32)
        w_h4 = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach().clone(), lambda t: t):
            loss_h4 = sm90.sm90_mxfp8_linear_fn(x_h4, w_h4).sum()
        # Mutate x_h4 via independent set_ storage alias (version unchanged) then replay unrelated graph
        alias_h4 = torch.empty((0,), device=dev, dtype=torch.float32).set_(x_h4.untyped_storage(), 0, (1, 1), (1, 1))
        alias_h4.fill_(2.0)
        g_unrel.replay()
        torch.cuda.synchronize()
        loss_h4.backward()
        assert w_h4.grad is not None and w_h4.grad.item() == 1.0, f"P0 #4 hook copy overwritten: {w_h4.grad.item()}"

        # P1 #5: Already-consumed eager autograd node (retain_graph=False) must NOT allocate/retain snaps on later replay
        x_p5 = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)
        w_p5 = torch.ones((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
        y_p5 = sm90.sm90_mxfp8_linear_fn(x_p5, w_p5)
        y_p5.sum().backward()
        g_unrel.replay()
        torch.cuda.synchronize()
        h_p5 = getattr(y_p5.grad_fn, "_cg_eager_holder", None)
        assert h_p5 is not None and h_p5.snaps is None and h_p5.tensors is None, "P1 #5 retained snaps/tensors after backward"
    finally:
        g_unrel.reset()
        del g_unrel

    # P0 #5: Two wrapped replays on different streams (slow stream + fast writer stream) must NOT race snapshot copy
    s_slow = torch.cuda.Stream(device=dev)
    s_fast = torch.cuda.Stream(device=dev)
    g_noop = torch.cuda.CUDAGraph()
    g_wr5 = torch.cuda.CUDAGraph()
    x_r5 = torch.ones((1, 1), device=dev, dtype=torch.float32)
    twos_r5 = torch.full((1, 1), 2.0, device=dev, dtype=torch.float32)
    z_noop = torch.zeros((1,), device=dev, dtype=torch.float32)
    try:
        with torch.cuda.graph(g_noop, stream=s_slow):
            z_noop.add_(1.0)
        with torch.cuda.graph(g_wr5, stream=s_fast):
            x_r5.copy_(twos_r5)
        x_r5.fill_(1.0)
        w_r5 = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        loss_r5 = sm90.sm90_mxfp8_linear_fn(x_r5, w_r5).sum()
        torch.cuda.synchronize()
        with torch.cuda.stream(s_slow):
            if hasattr(torch.cuda, "_sleep"):
                torch.cuda._sleep(50_000_000)
            g_noop.replay()
        with torch.cuda.stream(s_fast):
            g_wr5.replay()
        torch.cuda.synchronize()
        loss_r5.backward()
        assert w_r5.grad is not None and w_r5.grad.item() == 1.0, f"P0 #5 stream race: got {w_r5.grad.item()}"
    finally:
        g_noop.reset()
        g_wr5.reset()
        del g_noop, g_wr5

    # P0 #6: Captured forward overwritten by a different registered writer graph preserves exact grad=1.0
    x_c6 = torch.ones((1, 1), device=dev, dtype=torch.float32)
    twos_c6 = torch.full((1, 1), 2.0, device=dev, dtype=torch.float32)
    w_c6 = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
    g_w6 = torch.cuda.CUDAGraph()
    g_f6 = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(s_cg):
            _ = sm90.sm90_mxfp8_linear_fn(x_c6, w_c6)
        torch.cuda.synchronize()
        with torch.cuda.graph(g_w6, stream=s_cg):
            x_c6.copy_(twos_c6)
        x_c6.fill_(1.0)
        with torch.cuda.graph(g_f6, stream=s_cg):
            y_c6 = sm90.sm90_mxfp8_linear_fn(x_c6, w_c6)
        g_f6.replay()
        torch.cuda.synchronize()
        loss_c6 = y_c6.sum()
        g_w6.replay()
        torch.cuda.synchronize()
        loss_c6.backward()
        assert w_c6.grad is not None and w_c6.grad.item() == 1.0, f"P0 #6 cross-graph overwrite: got {w_c6.grad.item()}"
    finally:
        g_w6.reset()
        g_f6.reset()
        del g_w6, g_f6

    # P0 #7: Re-entrant eager_lock prevents deadlock when weakref eviction fires inside replay
    with sm90._CG_EAGER_LOCK:
        with sm90._CG_EAGER_LOCK:
            pass
    g_dl = torch.cuda.CUDAGraph()
    z_dl = torch.zeros((1,), device=dev, dtype=torch.float32)
    try:
        with torch.cuda.graph(g_dl, stream=s_cg):
            z_dl.add_(1.0)
        box = [sm90.sm90_mxfp8_linear_fn(torch.ones((1, 1), device=dev), torch.ones((1, 1), device=dev, requires_grad=True))]
        fired = [False]

        def _tracer(frame, event, arg):
            if not fired[0] and frame.f_code.co_name == "_snapshot_live_eager_holders" and event == "line":
                if box:
                    box.clear()
                    gc.collect()
                    fired[0] = True
            return _tracer

        sys.settrace(_tracer)
        try:
            g_dl.replay()
        finally:
            sys.settrace(None)
        torch.cuda.synchronize()
    finally:
        g_dl.reset()
        del g_dl

    # P1 #3: Eager dense linear on module-captured q succeeds with exact grad=1.0 after producer graph Replay #2
    x_p3 = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)
    g_p3 = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(s_cg):
            _ = sm90.quant_dequant_1x32_row_bf16(x_p3)
        torch.cuda.synchronize()
        with torch.cuda.graph(g_p3, stream=s_cg):
            q_p3 = sm90.quant_dequant_1x32_row_bf16(x_p3)
        g_p3.replay()
        torch.cuda.synchronize()
        w_p3_d = torch.ones((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
        loss_p3_d = sm90.sm90_mxfp8_linear_fn(q_p3, w_p3_d).sum()
        x_p3.fill_(2.0)
        g_p3.replay()
        torch.cuda.synchronize()
        loss_p3_d.backward(retain_graph=True)
        assert w_p3_d.grad is not None and (w_p3_d.grad == 1.0).all(), f"P1 #3 bad grad: {w_p3_d.grad[0, :4]}"
        # Retain-graph Replay #3 must NOT discard snapshot; 2nd backward accumulates to 2.0, then Replay #4 releases
        x_p3.fill_(3.0)
        g_p3.replay()
        torch.cuda.synchronize()
        loss_p3_d.backward()
        assert (w_p3_d.grad == 2.0).all(), f"P1 #3 retain_graph bad grad: {w_p3_d.grad[0, :4]}"
        g_p3.replay()
        torch.cuda.synchronize()
    finally:
        g_p3.reset()
        del g_p3

    # Always-fresh activation quant-dequant inside sm90_act_qd_dedup_scope (zero stale cross-thread alias risk)
    x_dd = torch.randn((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    wq_dd = torch.randn((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    wk_dd = torch.randn((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    qd_calls = [0]
    orig_qd_row = sm90.quant_dequant_1x32_row_bf16

    def _counting_qd_row(*args, **kwargs):
        qd_calls[0] += 1
        return orig_qd_row(*args, **kwargs)

    monkeypatch.setattr(sm90, "quant_dequant_1x32_row_bf16", _counting_qd_row)
    try:
        with sm90.sm90_act_qd_dedup_scope(x_dd):
            _ = sm90.sm90_mxfp8_linear_fn(x_dd, wq_dd)
            _ = sm90.sm90_mxfp8_linear_fn(x_dd, wk_dd)
        assert qd_calls[0] == 2, f"Expected 2 fresh quant_dequant_1x32_row_bf16 calls, got {qd_calls[0]}"
    finally:
        monkeypatch.setattr(sm90, "quant_dequant_1x32_row_bf16", orig_qd_row)

    # P1 #6: Higher-order differentiation (create_graph=True) on unquantized FP32 fallback without mutating precision
    prev_prec = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("medium")
        x_ho = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        w_ho = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        dx_ho = torch.autograd.grad(sm90.sm90_mxfp8_linear_fn(x_ho, w_ho).sum(), x_ho, create_graph=True)[0]
        assert dx_ho.requires_grad
        d2_w = torch.autograd.grad(dx_ho.sum(), w_ho)[0]
        assert d2_w.item() == 1.0, f"Expected mixed derivative 1.0, got {d2_w.item()}"
        assert torch.get_float32_matmul_precision() == "medium"
    finally:
        torch.set_float32_matmul_precision(prev_prec)

    # P1 #7: Inference-mode activation with frozen weight & trainable bias succeeds (does not save unneeded inference x)
    with torch.inference_mode():
        x_inf = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)
    w_frz = torch.ones((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=False)
    b_trn = torch.zeros((32,), device=dev, dtype=torch.bfloat16, requires_grad=True)
    y_inf = sm90.sm90_mxfp8_linear_fn(x_inf, w_frz, b_trn)
    y_inf.sum().backward()
    assert b_trn.grad is not None and (b_trn.grad == 1.0).all()

    # P1 #8, #9, #10: WGMMA hook grad-tracking isolation, Parameter out under no_grad, and Parameter version preservation
    if tuple(torch.cuda.get_device_capability(dev)) >= (9, 0):
        old_h = dict(sm90._WGMMA_BACKEND_HOOKS)
        old_c = dict(sm90._WGMMA_BACKEND_CAPS)
        old_r = dict(sm90._WGMMA_BACKEND_REGISTRY)
        try:
            monkeypatch.setenv("XLLM_SM90_MXFP8_GEMM_BACKEND", "wgmma")
            cu1 = torch.tensor([0, 1], device=dev, dtype=torch.int32)
            lhs1 = torch.ones((1, 1), device=dev, dtype=torch.bfloat16)
            qa1, sfa1 = sm90.quantize_varlen_k_packed_sm90(lhs1, cu1)
            qb1, sfb1 = sm90.quantize_varlen_k_packed_sm90(lhs1, cu1)

            p_ws = torch.nn.Parameter(torch.ones((1, 1, 1), device=dev, dtype=torch.float32))
            loss_p10 = p_ws.square().sum()

            # P1 #8 & #10: Hook executes kw["out"].copy_(p) and returns p under ordinary grad mode
            def _hook_copy_and_ret_param(*a, **kw):
                if kw.get("out") is not None:
                    kw["out"].copy_(p_ws)
                return p_ws

            sm90.register_sm90_wgmma_backend(wgrad=_hook_copy_and_ret_param, supports_capability=lambda cap: True)
            out_u8 = torch.zeros((1, 1, 1), device=dev, dtype=torch.float32)
            r8 = sm90.sm90_mxfp8_grouped_gemm_wgrad(qa1, sfa1, qb1, sfb1, cu1, out=out_u8)
            assert r8 is out_u8 and not out_u8.requires_grad and out_u8.grad_fn is None and out_u8.item() == 1.0
            r10_none = sm90.sm90_mxfp8_grouped_gemm_wgrad(qa1, sfa1, qb1, sfb1, cu1, out_dtype=torch.float32)
            assert not r10_none.requires_grad and r10_none.item() == 1.0
            # Unrelated loss on p_ws must still backprop cleanly (p_ws._version untouched!)
            loss_p10.backward()
            assert p_ws.grad is not None and p_ws.grad.item() == 2.0

            # P1 #9: Existing Parameter passed as `out` inside torch.no_grad() succeeds
            def _hook_fill_out(*a, **kw):
                kw["out"].fill_(3.0)
                return kw["out"]

            sm90.register_sm90_wgmma_backend(wgrad=_hook_fill_out, supports_capability=lambda cap: True)
            p_out = torch.nn.Parameter(torch.zeros((1, 1, 1), device=dev, dtype=torch.float32))
            with torch.no_grad():
                r9 = sm90.sm90_mxfp8_grouped_gemm_wgrad(qa1, sfa1, qb1, sfb1, cu1, out=p_out)
            assert r9 is p_out and p_out.item() == 3.0
        finally:
            sm90._WGMMA_BACKEND_HOOKS.clear()
            sm90._WGMMA_BACKEND_HOOKS.update(old_h)
            sm90._WGMMA_BACKEND_CAPS.clear()
            sm90._WGMMA_BACKEND_CAPS.update(old_c)
            sm90._WGMMA_BACKEND_REGISTRY.clear()
            sm90._WGMMA_BACKEND_REGISTRY.update(old_r)
            monkeypatch.delenv("XLLM_SM90_MXFP8_GEMM_BACKEND", raising=False)

    # P1 #11: Direct scale accessors & dequantize validate BOTH supplied packed SF fields
    q_v11 = torch.full((32, 32), 0x38, dtype=torch.uint8, device=dev)
    ts_v11 = torch.full((1, 1), 127, dtype=torch.uint8, device=dev)
    bad_sf = torch.zeros((1,), dtype=torch.uint8, device=dev)
    with pytest.raises(ValueError, match="dgrad_sf_packed"):
        W(q_v11, ts_v11, dgrad_sf_packed=bad_sf).fprop_scale()
    with pytest.raises(ValueError, match="dgrad_sf_packed"):
        W(q_v11, ts_v11, dgrad_sf_packed=bad_sf).dequantize()
    with pytest.raises(ValueError, match="fprop_sf_packed"):
        W(q_v11, ts_v11, fprop_sf_packed=bad_sf).dgrad_scale()

    # P1 #12: Continued-fraction modulus recovery proves (19457, 23554, 29699) disjoint from flag at (1<<22)+800
    buf_p12 = torch.zeros(7_988_923, dtype=torch.uint8, device=dev)
    q_p12 = buf_p12.as_strided((64, 128, 128), (19457, 23554, 29699)).view(torch.float8_e4m3fn)
    off_p12 = (1 << 22) + 800
    flag_p12 = buf_p12[off_p12 : off_p12 + 4].view(torch.int32)
    assert sm90._tensors_overlap_bytes_exact(q_p12, flag_p12) is False
    sc_p12 = torch.full((64, 4, 4), 127, dtype=torch.uint8, device=dev)
    out_p12 = sm90.dequant_weight_32x32_bf16(q_p12, sc_p12, _boundary_flag=flag_p12)
    assert out_p12.shape == (64, 128, 128)
    del buf_p12

    # P1 #13: Coprime remainder-GCD reduction proves (S, S+128, S+128*L) for L=1025, S=L^2+2 injective in O(1)
    l_p13 = 1025
    s_p13 = l_p13 * l_p13 + 2
    t_p13 = torch.empty_strided((l_p13, l_p13, l_p13), (s_p13, s_p13 + 128, s_p13 + 128 * l_p13), device="meta")
    assert sm90._tensor_has_internal_overlap(t_p13) is False


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8.9")
def test_r13_p0_p1_hardening_regression_cuda(monkeypatch):
    """Comprehensive regression suite covering all R13 P0 #1-#7 and P1 #1-#12."""
    import gc
    import subprocess
    import sys
    import threading

    dev = torch.device("cuda:0")
    s_cg = torch.cuda.Stream(device=dev)

    # P0 #1: Unrelated replay on stream R must wait for eager forward producer stream S before cloning
    s_prod = torch.cuda.Stream(device=dev)
    s_rep = torch.cuda.Stream(device=dev)
    g_unrel = torch.cuda.CUDAGraph()
    z_unrel = torch.zeros((1,), device=dev, dtype=torch.float32)
    try:
        with torch.cuda.graph(g_unrel, stream=s_rep):
            z_unrel.add_(1.0)
        x1 = torch.zeros((1, 1), device=dev, dtype=torch.float32)
        w1 = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        torch.cuda.synchronize()
        with torch.cuda.stream(s_prod):
            if hasattr(torch.cuda, "_sleep"):
                torch.cuda._sleep(50_000_000)
            x1.fill_(1.0)
            loss1 = sm90.sm90_mxfp8_linear_fn(x1, w1).sum()
        with torch.cuda.stream(s_rep):
            g_unrel.replay()
        torch.cuda.synchronize()
        loss1.backward()
        assert w1.grad is not None and w1.grad.item() == 1.0, f"P0 #1 producer race: got {w1.grad.item()}"

        # P0 #6: Delayed non-retained backward on S + immediate 2nd replay & allocation on R must not recycle snapshot early
        x6 = torch.ones((128, 128), device=dev, dtype=torch.bfloat16)
        w6 = torch.ones((128, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
        y6 = sm90.sm90_mxfp8_linear_fn(x6, w6)
        torch.cuda.synchronize()
        with torch.cuda.stream(s_rep):
            g_unrel.replay()
        with torch.cuda.stream(s_prod):
            if hasattr(torch.cuda, "_sleep"):
                torch.cuda._sleep(30_000_000)
            y6.sum().backward()
        with torch.cuda.stream(s_rep):
            g_unrel.replay()
            junk = [torch.full((128, 128), 7.0, device=dev, dtype=torch.bfloat16) for _ in range(16)]
            del junk
        torch.cuda.synchronize()
        assert w6.grad is not None and (w6.grad == 128.0).all(), f"P0 #6 snapshot recycled early: {w6.grad[0, 0].item()}"

        # P0 #5: saved_tensors_hooks unpack restoring into set_ alias of x must NOT be overwritten by stale snapshot
        x5 = torch.ones((1, 1), device=dev, dtype=torch.float32)
        w5 = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        alias5 = torch.empty((0,), device=dev, dtype=torch.float32).set_(x5.untyped_storage(), 0, (1, 1), (1, 1))

        def _pk5(t):
            return t.detach().clone()

        def _up5(c):
            if c.shape == x5.shape and c.dtype == x5.dtype:
                alias5.copy_(c)
                return alias5
            return c

        with torch.autograd.graph.saved_tensors_hooks(_pk5, _up5):
            loss5 = sm90.sm90_mxfp8_linear_fn(x5, w5).sum()
        alias5.fill_(2.0)
        g_unrel.replay()
        torch.cuda.synchronize()
        loss5.backward()
        assert w5.grad is not None and w5.grad.item() == 1.0, f"P0 #5 alias restore overwritten: {w5.grad.item()}"

        # P0 #5b: Pass-through saved_tensors_hooks(detach, identity) + native writer graph STILL gets pre-replay 1.0!
        x5b = torch.ones((1, 1), device=dev, dtype=torch.float32)
        twos5b = torch.full((1, 1), 2.0, device=dev, dtype=torch.float32)
        w5b = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        g_w5b = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g_w5b, stream=s_cg):
                x5b.copy_(twos5b)
            x5b.fill_(1.0)
            with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach(), lambda t: t):
                loss5b = sm90.sm90_mxfp8_linear_fn(x5b, w5b).sum()
            g_w5b.replay()
            torch.cuda.synchronize()
            loss5b.backward()
            assert w5b.grad is not None and w5b.grad.item() == 1.0, f"P0 #5b pass-through hook: {w5b.grad.item()}"
        finally:
            g_w5b.reset()
            del g_w5b

        # P0 #7: Unrelated replay must NEVER call user unpack_hook (zero deadlock with non-reentrant threading.Lock!)
        u_lock = threading.Lock()
        u_calls = [0]

        def _pk7(t):
            return t.detach().clone()

        def _up7(c):
            with u_lock:
                u_calls[0] += 1
                return c

        x7 = torch.ones((1, 1), device=dev, dtype=torch.float32)
        w7 = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        with torch.autograd.graph.saved_tensors_hooks(_pk7, _up7):
            loss7 = sm90.sm90_mxfp8_linear_fn(x7, w7).sum()
        loss7.backward(retain_graph=True)
        c_after_bwd = u_calls[0]
        with u_lock:
            g_unrel.replay()
            torch.cuda.synchronize()
        assert u_calls[0] == c_after_bwd, f"P0 #7 replay invoked unpack_hook: {u_calls[0]} vs {c_after_bwd}"
        loss7.backward()

        # P1 #6: Higher-order AD on noncontiguous leaf x AND across unrelated replay on w
        x_nc = torch.ones((2, 2), device=dev, dtype=torch.float32).t().detach().requires_grad_(True)
        assert not x_nc.is_contiguous()
        w_nc = torch.ones((1, 2), device=dev, dtype=torch.float32, requires_grad=True)
        dw_nc = torch.autograd.grad(sm90.sm90_mxfp8_linear_fn(x_nc, w_nc).sum(), w_nc, create_graph=True)[0]
        d2x_nc = torch.autograd.grad(dw_nc.sum(), x_nc)[0]
        assert (d2x_nc == 1.0).all(), f"P1 #6 noncontig leaf edge lost: {d2x_nc}"

        x_ho2 = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        w_ho2 = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        loss_ho2 = sm90.sm90_mxfp8_linear_fn(x_ho2, w_ho2).sum()
        g_unrel.replay()
        torch.cuda.synchronize()
        dx_ho2 = torch.autograd.grad(loss_ho2, x_ho2, create_graph=True)[0]
        d2w_ho2 = torch.autograd.grad(dx_ho2.sum(), w_ho2)[0]
        assert d2w_ho2.item() == 1.0, f"P1 #6 replay broke higher-order edge: {d2w_ho2.item()}"
    finally:
        g_unrel.reset()
        del g_unrel

    # P0 #2 & P0 #3: Concurrent host threads racing eager linear + writer replay produce 100% consistent gradients
    x_mt = torch.ones((1, 1), device=dev, dtype=torch.float32)
    twos_mt = torch.full((1, 1), 2.0, device=dev, dtype=torch.float32)
    g_wmt = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g_wmt, stream=s_cg):
            x_mt.copy_(twos_mt)
        errs_mt: list[str] = []
        for _ in range(15):
            x_mt.fill_(1.0)
            w_mt = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
            torch.cuda.synchronize()
            bar = threading.Barrier(2)
            out_box: list[object] = [None]

            def _t_fwd():
                bar.wait()
                with torch.cuda.stream(s_cg):
                    out_box[0] = sm90.sm90_mxfp8_linear_fn(x_mt, w_mt).sum()

            def _t_rep():
                bar.wait()
                with torch.cuda.stream(s_cg):
                    g_wmt.replay()

            th1 = threading.Thread(target=_t_fwd)
            th2 = threading.Thread(target=_t_rep)
            th1.start()
            th2.start()
            th1.join()
            th2.join()
            torch.cuda.synchronize()
            y_val = float(out_box[0].item())
            out_box[0].backward()
            g_val = float(w_mt.grad.item())
            if y_val != g_val:
                errs_mt.append(f"fwd={y_val} != grad={g_val}")
        assert not errs_mt, f"P0 #2/#3 multithreaded consistency failure: {errs_mt}"
    finally:
        g_wmt.reset()
        del g_wmt

    # P0 #4: Write issued inside trace callback right after orig_begin in capture_begin still gets graph owner
    x4 = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)
    with torch.cuda.stream(s_cg):
        _ = sm90.quant_dequant_1x32_row_bf16(x4)
    torch.cuda.synchronize()
    g_p4 = torch.cuda.CUDAGraph()
    q4_box: list[object] = [None]
    fired4 = [False]
    try:
        def _trace_p4(frame, event, arg):
            if (
                not fired4[0]
                and frame.f_code.co_name == "_wrapped_capture_begin"
                and event == "line"
                and "ret" in frame.f_locals
                and "cap_id" not in frame.f_locals
            ):
                fired4[0] = True
                q4_box[0] = sm90.quant_dequant_1x32_row_bf16(x4)
            return _trace_p4

        with torch.cuda.stream(s_cg):
            sys.settrace(_trace_p4)
            try:
                g_p4.capture_begin()
            finally:
                sys.settrace(None)
            g_p4.capture_end()
        assert q4_box[0] is not None
        g_p4.replay()
        torch.cuda.synchronize()
        p4 = torch.ones((1, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
        loss4 = (p4 * q4_box[0]).sum()
        x4.fill_(2.0)
        g_p4.replay()
        torch.cuda.synchronize()
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss4.backward()
    finally:
        g_p4.reset()
        del g_p4

    # P1 #1: Genuine unpack_hook RuntimeError must NOT be swallowed by snapshot recovery
    x_p1 = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)
    g_p1 = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g_p1, stream=s_cg):
            q_p1 = sm90.quant_dequant_1x32_row_bf16(x_p1)
        g_p1.replay()
        torch.cuda.synchronize()
        w_p1 = torch.ones((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)

        def _fail_unpack(_packed):
            raise RuntimeError("offload restore failed")

        with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach(), _fail_unpack):
            loss_p1 = sm90.sm90_mxfp8_linear_fn(q_p1, w_p1).sum()
        x_p1.fill_(2.0)
        g_p1.replay()
        torch.cuda.synchronize()
        with pytest.raises(RuntimeError, match="offload restore failed"):
            loss_p1.backward()
    finally:
        g_p1.reset()
        del g_p1

    # P1 #2: Graph bumping q must NOT credit an unrelated eager x.add_(1) on a different tensor x
    x_p2_q = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)
    x_p2_other = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)
    w_p2_other = torch.ones((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    g_p2 = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g_p2, stream=s_cg):
            _ = sm90.quant_dequant_1x32_row_bf16(x_p2_q)
        g_p2.replay()
        torch.cuda.synchronize()
        loss_p2 = sm90.sm90_mxfp8_linear_fn(x_p2_other, w_p2_other).sum()
        mutated_p2 = [False]

        def _trace_p2(frame, event, arg):
            if not mutated_p2[0] and frame.f_code.co_name == "_bump_and_attribute_graph_targets" and event == "return":
                mutated_p2[0] = True
                x_p2_other.add_(1.0)
            return _trace_p2

        sys.settrace(_trace_p2)
        try:
            g_p2.replay()
        finally:
            sys.settrace(None)
        torch.cuda.synchronize()
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss_p2.backward()
    finally:
        g_p2.reset()
        del g_p2

    # P1 #3: Caller-owned x written by zero_empty_groups_triton BEFORE captured linear succeeds on Replay #1 with dw=0
    x_p3c = torch.ones((1, 1), device=dev, dtype=torch.float32)
    cu_p3c = torch.tensor([0, 0], device=dev, dtype=torch.int32)
    w_p3c = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
    with torch.cuda.stream(s_cg):
        _ = sm90.zero_empty_groups_triton(x_p3c.clone(), cu_p3c)
        _ = sm90.sm90_mxfp8_linear_fn(x_p3c.clone(), w_p3c)
    torch.cuda.synchronize()
    g_p3c = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g_p3c, stream=s_cg):
            sm90.zero_empty_groups_triton(x_p3c, cu_p3c)
            y_p3c = sm90.sm90_mxfp8_linear_fn(x_p3c, w_p3c)
        g_p3c.replay()
        torch.cuda.synchronize()
        y_p3c.sum().backward(retain_graph=True)
        assert w_p3c.grad is not None and w_p3c.grad.item() == 0.0, f"P1 #3 bad dw: {w_p3c.grad.item()}"
        g_p3c.replay()
        torch.cuda.synchronize()
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            y_p3c.sum().backward()
    finally:
        g_p3c.reset()
        del g_p3c

    # P1 #4: Immediate GPU storage release after non-retained backward (NO further replay!) AND under save_on_cpu()
    gc.collect()
    torch.cuda.synchronize()
    w_p4m = torch.ones((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w_p4m.grad = torch.zeros_like(w_p4m)
    big_x = torch.ones((16384, 32), device=dev, dtype=torch.bfloat16)
    big_nbytes = big_x.numel() * big_x.element_size()
    y_p4m = sm90.sm90_mxfp8_linear_fn(big_x, w_p4m)
    del big_x
    gc.collect()
    mem_before_bwd = torch.cuda.memory_allocated(dev)
    y_p4m.sum().backward()
    gc.collect()
    mem_after_bwd = torch.cuda.memory_allocated(dev)
    h_p4m = getattr(y_p4m.grad_fn, "_cg_eager_holder", None)
    assert h_p4m is not None and h_p4m.tensors is None and h_p4m.is_ctx_released(), "P1 #4 holder not released after backward"
    assert (mem_before_bwd - mem_after_bwd) >= big_nbytes, (
        f"P1 #4 GPU storage stayed pinned after backward: delta={mem_before_bwd - mem_after_bwd} < {big_nbytes}"
    )
    del y_p4m

    # P1 #4c: Eager forward + intervening replay (creating snap_bundle) + non-retained backward frees BOTH big_x and snap!
    g_p4c = torch.cuda.CUDAGraph()
    z_p4c = torch.zeros((1,), device=dev, dtype=torch.float32)
    try:
        with torch.cuda.graph(g_p4c, stream=s_cg):
            z_p4c.add_(1.0)
        gc.collect()
        big_x_snap = torch.ones((16384, 32), device=dev, dtype=torch.bfloat16)
        y_snap = sm90.sm90_mxfp8_linear_fn(big_x_snap, w_p4m)
        del big_x_snap
        g_p4c.replay()
        torch.cuda.synchronize()
        gc.collect()
        mem_before_snap_bwd = torch.cuda.memory_allocated(dev)
        y_snap.sum().backward()
        gc.collect()
        mem_after_snap_bwd = torch.cuda.memory_allocated(dev)
        h_snap = getattr(y_snap.grad_fn, "_cg_eager_holder", None)
        assert h_snap is not None and h_snap.snap_bundle is None and h_snap.evicted
        assert (mem_before_snap_bwd - mem_after_snap_bwd) >= 2 * big_nbytes, (
            f"P1 #4c snapshot stayed pinned: delta={mem_before_snap_bwd - mem_after_snap_bwd} < {2 * big_nbytes}"
        )
        del y_snap
    finally:
        g_p4c.reset()
        del g_p4c

    # P0 #1b: Eager forward on s_prod followed by capture_begin on s_prod + unrelated replay on s_rep
    s_p1b_prod = torch.cuda.Stream(device=dev)
    s_p1b_rep = torch.cuda.Stream(device=dev)
    g_p1b_rep = torch.cuda.CUDAGraph()
    g_p1b_cap = torch.cuda.CUDAGraph()
    z_p1b = torch.zeros((1,), device=dev, dtype=torch.float32)
    try:
        with torch.cuda.graph(g_p1b_rep, stream=s_p1b_rep):
            z_p1b.add_(1.0)
        x_p1b = torch.zeros((1, 1), device=dev, dtype=torch.float32)
        w_p1b = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        torch.cuda.synchronize()
        with torch.cuda.stream(s_p1b_prod):
            if hasattr(torch.cuda, "_sleep"):
                torch.cuda._sleep(20_000_000)
            x_p1b.fill_(1.0)
            loss_p1b = sm90.sm90_mxfp8_linear_fn(x_p1b, w_p1b).sum()
            g_p1b_cap.capture_begin(capture_error_mode="relaxed")
            z_p1b_c = z_p1b + 1.0
        with torch.cuda.stream(s_p1b_rep):
            g_p1b_rep.replay()
        with torch.cuda.stream(s_p1b_prod):
            g_p1b_cap.capture_end()
        torch.cuda.synchronize()
        loss_p1b.backward()
        assert w_p1b.grad is not None and w_p1b.grad.item() == 1.0, f"P0 #1b capture_begin pre-event: {w_p1b.grad.item()}"
        del z_p1b_c
    finally:
        g_p1b_cap.reset()
        g_p1b_rep.reset()
        del g_p1b_cap, g_p1b_rep

    # P1 #4b: save_on_cpu() frees GPU activation immediately upon del x (before backward!)
    gc.collect()
    mem_base_cpu = torch.cuda.memory_allocated(dev)
    big_x2 = torch.ones((16384, 32), device=dev, dtype=torch.bfloat16)
    with torch.autograd.graph.save_on_cpu():
        y_cpu = sm90.sm90_mxfp8_linear_fn(big_x2, w_p4m)
    del big_x2
    gc.collect()
    mem_after_offload = torch.cuda.memory_allocated(dev)
    # Only y_cpu (same size as big_x2) should remain on GPU, NOT both big_x2 and y_cpu!
    assert (mem_after_offload - mem_base_cpu) < int(big_nbytes * 1.5), (
        f"P1 #4 save_on_cpu pinned GPU activation: delta={mem_after_offload - mem_base_cpu} vs {big_nbytes}"
    )
    y_cpu.sum().backward()
    del y_cpu

    # P1 #5: Mid-capture first import detaches discarded pack_sf_128x4 temporaries onto 0-byte storage at capture_end
    proc_mid = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import gc, torch\n"
                "dev = torch.device('cuda:0')\n"
                "s = torch.cuda.Stream(device=dev)\n"
                "sc = torch.full((4096, 128), 127, device=dev, dtype=torch.uint8)\n"
                "with torch.cuda.stream(s):\n"
                "    _ = sc.clone()\n"
                "torch.cuda.synchronize()\n"
                "g = torch.cuda.CUDAGraph()\n"
                "with torch.cuda.stream(s):\n"
                "    g.capture_begin()\n"
                "    from xllm.modules.moe import mxfp8_sm90 as sm90\n"
                "    tmp = sm90.pack_sf_128x4(sc)\n"
                "    del tmp\n"
                "    g.capture_end()\n"
                "gc.collect(); torch.cuda.synchronize()\n"
                "entry = sm90._CG_REPLAY_STATE['graph_records'].get(id(g))\n"
                "assert entry is not None\n"
                "for item in entry[1]:\n"
                "    assert int(item[0].untyped_storage().nbytes()) == 0, f'Pinned bytes: {item[0].untyped_storage().nbytes()}'\n"
                "g.reset()\n"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_mid.returncode == 0, f"P1 #5 mid-capture detach failed: {proc_mid.stdout} {proc_mid.stderr}"

    # P1 #7: create_graph=True on mixed FP32 x=0.5, FP16 w=1, FP32 dy=65536 returns exact finite FP16 dw=32768
    x_p7 = torch.full((1, 1), 0.5, device=dev, dtype=torch.float32, requires_grad=True)
    w_p7 = torch.ones((1, 1), device=dev, dtype=torch.float16, requires_grad=True)
    dy_p7 = torch.full((1, 1), 65536.0, device=dev, dtype=torch.float32)
    y_p7 = sm90.sm90_mxfp8_linear_fn(x_p7, w_p7)
    dw_p7 = torch.autograd.grad(y_p7, w_p7, grad_outputs=dy_p7, create_graph=True)[0]
    assert dw_p7.dtype == torch.float16 and torch.isfinite(dw_p7).all() and dw_p7.item() == 32768.0, f"P1 #7: {dw_p7}"

    # P1 #8: Read-only WGMMA hook returning p.detach() never mutates p's version counter (both out=None and out=buf)
    if tuple(torch.cuda.get_device_capability(dev)) >= (9, 0):
        old_h = dict(sm90._WGMMA_BACKEND_HOOKS)
        old_c = dict(sm90._WGMMA_BACKEND_CAPS)
        old_r = dict(sm90._WGMMA_BACKEND_REGISTRY)
        try:
            monkeypatch.setenv("XLLM_SM90_MXFP8_GEMM_BACKEND", "wgmma")
            cu1 = torch.tensor([0, 1], device=dev, dtype=torch.int32)
            lhs1 = torch.ones((1, 1), device=dev, dtype=torch.bfloat16)
            qa1, sfa1 = sm90.quantize_varlen_k_packed_sm90(lhs1, cu1)
            qb1, sfb1 = sm90.quantize_varlen_k_packed_sm90(lhs1, cu1)
            p_det = torch.nn.Parameter(torch.ones((1, 1, 1), device=dev, dtype=torch.float32))
            loss_p8 = p_det.square().sum()
            sm90.register_sm90_wgmma_backend(wgrad=lambda *a, **kw: p_det.detach(), supports_capability=lambda cap: True)
            r_none = sm90.sm90_mxfp8_grouped_gemm_wgrad(qa1, sfa1, qb1, sfb1, cu1, out_dtype=torch.float32)
            out_buf = torch.zeros((1, 1, 1), device=dev, dtype=torch.float32)
            r_out = sm90.sm90_mxfp8_grouped_gemm_wgrad(qa1, sfa1, qb1, sfb1, cu1, out=out_buf)
            assert r_none.item() == 1.0 and r_out is out_buf and out_buf.item() == 1.0
            loss_p8.backward()
            assert p_det.grad is not None and p_det.grad.item() == 2.0
        finally:
            sm90._WGMMA_BACKEND_HOOKS.clear()
            sm90._WGMMA_BACKEND_HOOKS.update(old_h)
            sm90._WGMMA_BACKEND_CAPS.clear()
            sm90._WGMMA_BACKEND_CAPS.update(old_c)
            sm90._WGMMA_BACKEND_REGISTRY.clear()
            sm90._WGMMA_BACKEND_REGISTRY.update(old_r)
            monkeypatch.delenv("XLLM_SM90_MXFP8_GEMM_BACKEND", raising=False)

    # P1 #9: Tanh-GELU MLP with frozen x, w0 and trainable w1 does NOT save w1 (mutating w1 under no_grad succeeds)
    x_mlp = torch.ones((32, 32), device=dev, dtype=torch.bfloat16)
    w0_mlp = torch.ones((32, 32), device=dev, dtype=torch.bfloat16)
    w1_mlp = torch.ones((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
    y_mlp = sm90.sm90_mxfp8_tanh_gelu_mlp_fn(x_mlp, w0_mlp, w1_mlp)
    with torch.no_grad():
        w1_mlp.add_(1.0)
    y_mlp.sum().backward()
    assert w1_mlp.grad is not None and torch.isfinite(w1_mlp.grad).all()

    # P1 #10: Scoped dedup invalidates immediately on eager set_ storage-alias write between sibling calls
    x_d10 = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)
    w_id10 = torch.eye(32, device=dev, dtype=torch.bfloat16)
    alias_d10 = torch.empty((0,), device=dev, dtype=torch.bfloat16).set_(x_d10.untyped_storage(), 0, (1, 32), (32, 1))
    with sm90.sm90_act_qd_dedup_scope(x_d10):
        y_a = sm90.sm90_mxfp8_linear_fn(x_d10, w_id10)
        assert (y_a == 1.0).all()
        alias_d10.fill_(2.0)
        y_b = sm90.sm90_mxfp8_linear_fn(x_d10, w_id10)
        assert (y_b == 2.0).all(), f"P1 #10 stale dedup after alias write: {y_b[0, 0].item()}"

    # P1 #10b: Out-of-order TorchDispatchMode exit unwinds cleanly with zero leaked modes on stack
    from torch.utils._python_dispatch import TorchDispatchMode as _TorchDispatchModeBase

    if callable(sm90._LEN_TORCH_DISPATCH_STACK):
        class _UserDummyMode(_TorchDispatchModeBase):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                return func(*args, **(kwargs or {}))

        assert sm90._LEN_TORCH_DISPATCH_STACK() == 0
        sc_ooo = sm90.sm90_act_qd_dedup_scope(x_d10)
        sc_ooo.__enter__()
        _ = sm90.sm90_mxfp8_linear_fn(x_d10, w_id10)
        um = _UserDummyMode()
        um.__enter__()
        sc_ooo.__exit__(None, None, None)
        assert sm90._LEN_TORCH_DISPATCH_STACK() == 1
        um.__exit__(None, None, None)
        assert sm90._LEN_TORCH_DISPATCH_STACK() == 0

    # P1 #11: Exact LLL+Fincke-Pohst / MITM proves (64,128,128) strides (19471,23563,29683) disjoint from flag at 3,994,472
    buf_p11 = torch.zeros(7_990_000, dtype=torch.uint8, device=dev)
    q_p11 = buf_p11.as_strided((64, 128, 128), (19471, 23563, 29683)).view(torch.float8_e4m3fn)
    flag_ok = buf_p11[3_994_472 : 3_994_476].view(torch.int32)
    # 19468 is 4-byte aligned and covers byte 19471 == 1*19471 + 0*23563 + 0*29683
    flag_hit = buf_p11[19_468:19_472].view(torch.int32)
    assert sm90._tensors_overlap_bytes_exact(q_p11, flag_ok) is False
    assert sm90._tensors_overlap_bytes_exact(q_p11, flag_hit) is True
    sc_p11 = torch.full((64, 4, 4), 127, dtype=torch.uint8, device=dev)
    out_p11 = sm90.dequant_weight_32x32_bf16(q_p11, sc_p11, _boundary_flag=flag_ok)
    assert out_p11.shape == (64, 128, 128)
    del buf_p11

    # P1 #12: Exact LLL+Fincke-Pohst kernel lattice proves (1025,1025,1025) strides (1073473,2749229,3332437) injective
    t_p12m = torch.empty_strided((1025, 1025, 1025), (1073473, 2749229, 3332437), device="meta")
    assert sm90._tensor_has_internal_overlap(t_p12m) is False

    # R14 pre-hardening regressions:
    # (a) Higher-order AD captured inside CUDA Graph registers replay guard on nested _LinearFallbackMatmulFunc
    x_ho_cg = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
    w_ho_cg = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
    with torch.cuda.stream(s_cg):
        _y_w = sm90.sm90_mxfp8_linear_fn(x_ho_cg, w_ho_cg).sum()
        _ = torch.autograd.grad(_y_w, x_ho_cg, create_graph=True)[0]
    torch.cuda.synchronize()
    g_ho_cg = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g_ho_cg, stream=s_cg):
            y_ho_cg = sm90.sm90_mxfp8_linear_fn(x_ho_cg, w_ho_cg).sum()
            dx_ho_cg = torch.autograd.grad(y_ho_cg, x_ho_cg, create_graph=True)[0]
        g_ho_cg.replay()
        torch.cuda.synchronize()
        d2w_1 = torch.autograd.grad(dx_ho_cg.sum(), w_ho_cg, retain_graph=True)[0]
        assert d2w_1.item() == 1.0
        g_ho_cg.replay()
        torch.cuda.synchronize()
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            torch.autograd.grad(dx_ho_cg.sum(), w_ho_cg)
    finally:
        g_ho_cg.reset()
        del g_ho_cg

    # (b) Pass-through saved_tensors_hooks(detach, identity) + `del x` BOTH before AND after native writer replay
    for del_before_replay in (True, False):
        x_del = torch.ones((1, 1), device=dev, dtype=torch.float32)
        alias_del = torch.empty((0,), device=dev, dtype=torch.float32).set_(x_del.untyped_storage(), 0, (1, 1), (1, 1))
        twos_del = torch.full((1, 1), 2.0, device=dev, dtype=torch.float32)
        w_del = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        g_wdel = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g_wdel, stream=s_cg):
                alias_del.copy_(twos_del)
            x_del.fill_(1.0)
            with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach(), lambda t: t):
                loss_del = sm90.sm90_mxfp8_linear_fn(x_del, w_del).sum()
            if del_before_replay:
                del x_del
                gc.collect()
                g_wdel.replay()
            else:
                g_wdel.replay()
                del x_del
                gc.collect()
            torch.cuda.synchronize()
            loss_del.backward()
            assert w_del.grad is not None and w_del.grad.item() == 1.0, (
                f"Pass-through hook del_before={del_before_replay} got stale grad {w_del.grad.item()}"
            )
        finally:
            g_wdel.reset()
            del g_wdel

    # (c) Multi-GPU CUDAGraph captured on cuda:1 and replayed while current_device() == cuda:0
    if torch.cuda.device_count() >= 2:
        dev1 = torch.device("cuda:1")
        s_d1 = torch.cuda.Stream(device=dev1)
        x_d1 = torch.ones((1, 1), device=dev1, dtype=torch.float32)
        twos_d1 = torch.full((1, 1), 2.0, device=dev1, dtype=torch.float32)
        w_d1 = torch.ones((1, 1), device=dev1, dtype=torch.float32, requires_grad=True)
        g_d1 = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.device(dev1), torch.cuda.graph(g_d1, stream=s_d1):
                x_d1.copy_(twos_d1)
            x_d1.fill_(1.0)
            with torch.cuda.device(dev1):
                loss_d1 = sm90.sm90_mxfp8_linear_fn(x_d1, w_d1).sum()
            torch.cuda.set_device(dev)
            g_d1.replay()
            torch.cuda.synchronize(dev1)
            with torch.cuda.device(dev1):
                loss_d1.backward()
            assert w_d1.grad is not None and w_d1.grad.item() == 1.0, f"Multi-GPU replay grad: {w_d1.grad.item()}"
        finally:
            g_d1.reset()
            del g_d1


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8.9")
def test_r14_p0_p1_hardening_regression_cuda(monkeypatch):
    """Comprehensive regression suite covering all R14 P0 #1-#15 and P1 #1-#7 findings."""
    import concurrent.futures
    import gc
    import subprocess
    import sys
    import threading
    from torch.utils._python_dispatch import TorchDispatchMode

    dev = torch.device("cuda:0")
    s_cg = torch.cuda.Stream(device=dev)

    g_unrel = torch.cuda.CUDAGraph()
    z_unrel = torch.zeros((1,), device=dev, dtype=torch.float32)
    with torch.cuda.graph(g_unrel, stream=s_cg):
        z_unrel.add_(1.0)
    torch.cuda.synchronize()

    try:
        # P0 #1: Same-thread replay on backward thread right before backward GEMM / quant (both fallback FP32 and aligned BF16)
        for is_aligned in (False, True):
            if is_aligned:
                x1 = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)
                twos1 = torch.full((1, 32), 2.0, device=dev, dtype=torch.bfloat16)
                w1 = torch.ones((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
                attr_name = "quant_dequant_1x32_col_bf16"
            else:
                x1 = torch.ones((1, 1), device=dev, dtype=torch.float32)
                twos1 = torch.full((1, 1), 2.0, device=dev, dtype=torch.float32)
                w1 = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
                attr_name = "_mm_f32_exact"
            g_w1 = torch.cuda.CUDAGraph()
            orig_fn1 = getattr(sm90, attr_name)
            try:
                with torch.cuda.graph(g_w1, stream=s_cg):
                    x1.copy_(twos1)
                x1.fill_(1.0)
                torch.cuda.synchronize()
                with torch.cuda.stream(s_cg):
                    y1 = sm90.sm90_mxfp8_linear_fn(x1, w1)
                assert float(y1.float().mean()) == (32.0 if is_aligned else 1.0)
                fired1 = [False]

                def _wrap_p1(*args, _orig=orig_fn1, _xptr=x1.data_ptr(), _g=g_w1, _fired=fired1, **kwargs):
                    if not _fired[0] and any(isinstance(a, torch.Tensor) and a.is_cuda and a.data_ptr() == _xptr for a in args):
                        _fired[0] = True
                        _g.replay()
                    return _orig(*args, **kwargs)

                monkeypatch.setattr(sm90, attr_name, _wrap_p1)
                try:
                    with torch.cuda.stream(s_cg):
                        y1.sum().backward()
                finally:
                    monkeypatch.setattr(sm90, attr_name, orig_fn1)
                torch.cuda.synchronize()
                assert fired1[0], f"P0 #1 backward wrapper did not fire for aligned={is_aligned}"
                assert w1.grad is not None and (w1.grad.float() == 1.0).all(), (
                    f"P0 #1 backward replay race (aligned={is_aligned}): got {w1.grad.flatten()[:4]}"
                )
            finally:
                g_w1.reset()
                del g_w1

        # P0 #2: Captured graph `alias.fill_(1); y = linear(x, w); alias.fill_(2)` preserves exact dw=1 on Replay #1
        for req_x_grad in (False, True):
            x2 = torch.zeros((1, 1), device=dev, dtype=torch.float32, requires_grad=req_x_grad)
            alias2 = torch.empty((0,), device=dev, dtype=torch.float32).set_(
                x2.untyped_storage(), 0, (1, 1), (1, 1)
            )
            w2 = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
            with torch.cuda.stream(s_cg):
                _ = sm90.sm90_mxfp8_linear_fn(x2, w2)
            torch.cuda.synchronize()
            g_p2 = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(g_p2, stream=s_cg):
                    alias2.fill_(1.0)
                    y2 = sm90.sm90_mxfp8_linear_fn(x2, w2)
                    alias2.fill_(2.0)
                g_p2.replay()
                torch.cuda.synchronize()
                assert y2.item() == 1.0
                if req_x_grad:
                    dw2 = torch.autograd.grad(y2.sum(), w2, create_graph=True, retain_graph=True)[0]
                    assert dw2.item() == 1.0, f"P0 #2 (req_x=True) bad dw: {dw2.item()}"
                    d2x2 = torch.autograd.grad(dw2.sum(), x2, retain_graph=True)[0]
                    assert d2x2.item() == 1.0, f"P0 #2 (req_x=True) bad d2x: {d2x2.item()}"
                else:
                    y2.sum().backward(retain_graph=True)
                    assert w2.grad is not None and w2.grad.item() == 1.0, f"P0 #2 bad dw: {w2.grad.item()}"
                g_p2.replay()
                torch.cuda.synchronize()
                with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                    y2.sum().backward()
            finally:
                g_p2.reset()
                del g_p2

        # P0 #2b: Same mid-graph overwrite test on aligned BF16 linear
        x2b = torch.zeros((1, 32), device=dev, dtype=torch.bfloat16)
        alias2b = torch.empty((0,), device=dev, dtype=torch.bfloat16).set_(
            x2b.untyped_storage(), 0, (1, 32), (32, 1)
        )
        w2b = torch.ones((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
        with torch.cuda.stream(s_cg):
            _ = sm90.sm90_mxfp8_linear_fn(x2b, w2b)
        torch.cuda.synchronize()
        g_p2b = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g_p2b, stream=s_cg):
                alias2b.fill_(1.0)
                y2b = sm90.sm90_mxfp8_linear_fn(x2b, w2b)
                alias2b.fill_(2.0)
            g_p2b.replay()
            torch.cuda.synchronize()
            assert (y2b == 32.0).all()
            y2b.sum().backward()
            assert w2b.grad is not None and (w2b.grad == 1.0).all(), f"P0 #2b aligned bad dw: {w2b.grad[0, :4]}"
        finally:
            g_p2b.reset()
            del g_p2b

        # P0 #3: Same-thread replay inside forward() AFTER forward GEMM and BEFORE ctx.save_for_backward
        x3 = torch.ones((1, 1), device=dev, dtype=torch.float32)
        twos3 = torch.full((1, 1), 2.0, device=dev, dtype=torch.float32)
        w3 = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        g_w3 = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g_w3, stream=s_cg):
                x3.copy_(twos3)
            x3.fill_(1.0)
            torch.cuda.synchronize()
            fired3 = [False]

            def _tr_p3(frame, event, arg):
                if (
                    not fired3[0]
                    and event == "line"
                    and frame.f_code.co_name == "forward"
                    and "out" in frame.f_locals
                    and "_cg_replay_cnts" not in frame.f_locals.get("ctx", object()).__dict__
                ):
                    fired3[0] = True
                    g_w3.replay()
                return _tr_p3

            with torch.cuda.stream(s_cg):
                sys.settrace(_tr_p3)
                try:
                    y3 = sm90.sm90_mxfp8_linear_fn(x3, w3)
                finally:
                    sys.settrace(None)
            torch.cuda.synchronize()
            assert fired3[0], "P0 #3 tracer did not fire inside forward()"
            y3.sum().backward()
            assert y3.item() == 1.0 and w3.grad is not None and w3.grad.item() == 1.0, (
                f"P0 #3 forward re-entry race: fwd={y3.item()}, dw={w3.grad.item()}"
            )
        finally:
            g_w3.reset()
            del g_w3

        # P0 #4: Nested higher-order .apply() pack_hook racing with worker replay w <- 2
        x4 = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        d4 = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        w4 = torch.ones((1, 1), device=dev, dtype=torch.float32)
        twos4 = torch.full((1, 1), 2.0, device=dev, dtype=torch.float32)
        g_w4 = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g_w4, stream=s_cg):
                w4.copy_(twos4)
            w4.fill_(1.0)
            torch.cuda.synchronize()
            with torch.cuda.stream(s_cg):
                y4 = sm90.sm90_mxfp8_linear_fn(x4, w4)
            replayed4 = [False]

            def _pk4(t):
                if not replayed4[0] and t.is_cuda and t.data_ptr() == w4.data_ptr():
                    replayed4[0] = True

                    def _worker():
                        with torch.cuda.stream(s_cg):
                            g_w4.replay()

                    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                        ex.submit(_worker).result(timeout=5.0)
                return t.detach().clone()

            with torch.cuda.stream(s_cg), torch.autograd.graph.saved_tensors_hooks(_pk4, lambda c: c):
                dx4 = torch.autograd.grad(y4, x4, d4, create_graph=True)[0]
            assert replayed4[0], "P0 #4 nested weight pack_hook did not fire"
            torch.cuda.synchronize()
            dd4 = torch.autograd.grad(dx4, d4)[0]
            assert dd4.item() == 1.0, f"P0 #4 nested pack_hook stale clone: got {dd4.item()}"
        finally:
            g_w4.reset()
            del g_w4

        # P0 #5: Legal pack_hook submitting unrelated_graph.replay() to worker and waiting MUST NOT deadlock
        for shape_p5, dtype_p5 in (((1, 1), torch.float32), ((1, 32), torch.bfloat16)):
            x5 = torch.ones(shape_p5, device=dev, dtype=dtype_p5)
            w5 = torch.ones((shape_p5[1], shape_p5[1]), device=dev, dtype=dtype_p5, requires_grad=True)
            ran5 = [False]

            def _pk5(t):
                if not ran5[0]:
                    ran5[0] = True
                    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                        fut = ex.submit(g_unrel.replay)
                        fut.result(timeout=5.0)
                return t.detach().clone()

            with torch.autograd.graph.saved_tensors_hooks(_pk5, lambda c: c):
                y5 = sm90.sm90_mxfp8_linear_fn(x5, w5)
            assert ran5[0]
            torch.cuda.synchronize()
            y5.sum().backward()
            assert w5.grad is not None and (w5.grad.float() == 1.0).all()

        # P0 #6: Eager forward on stream S injected right after ev_by_stream scan and right before orig_begin (relaxed)
        s6_prod = torch.cuda.Stream(device=dev)
        s6_rep = torch.cuda.Stream(device=dev)
        g6_cap = torch.cuda.CUDAGraph()
        x6 = torch.zeros((1, 1), device=dev, dtype=torch.float32)
        w6 = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        loss6_box: list[object] = [None]
        injected6 = [False]
        try:
            # Ensure live_eager_holders is non-empty so ev_by_stream scan runs before our injection point
            _seed6 = sm90.sm90_mxfp8_linear_fn(torch.ones((1, 1), device=dev), torch.ones((1, 1), device=dev, requires_grad=True))
            torch.cuda.synchronize()

            def _tr_p6(frame, event, arg):
                if (
                    not injected6[0]
                    and event == "line"
                    and frame.f_code.co_name == "_wrapped_capture_begin"
                    and "ev_by_stream" in frame.f_locals
                    and "ret" not in frame.f_locals
                ):
                    injected6[0] = True
                    if hasattr(torch.cuda, "_sleep"):
                        torch.cuda._sleep(30_000_000)
                    x6.fill_(1.0)
                    loss6_box[0] = sm90.sm90_mxfp8_linear_fn(x6, w6).sum()
                return _tr_p6

            with torch.cuda.stream(s6_prod):
                sys.settrace(_tr_p6)
                try:
                    g6_cap.capture_begin(capture_error_mode="relaxed")
                finally:
                    sys.settrace(None)
                z6_c = z_unrel + 1.0
            with torch.cuda.stream(s6_rep):
                g_unrel.replay()
            with torch.cuda.stream(s6_prod):
                g6_cap.capture_end()
            torch.cuda.synchronize()
            assert injected6[0] and loss6_box[0] is not None
            loss6_box[0].backward()
            assert w6.grad is not None and w6.grad.item() == 1.0, f"P0 #6 capture_begin gap: got {w6.grad.item()}"
            del z6_c, _seed6
        finally:
            g6_cap.reset()
            del g6_cap

        # P0 #7: Nested _cuda_stream_capture_id during initial driver probe must never strand capture write (subprocess)
        proc_p7 = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, torch\n"
                    "from xllm.modules.moe import mxfp8_sm90 as sm90\n"
                    "dev = torch.device('cuda:0')\n"
                    "s = torch.cuda.Stream(device=dev)\n"
                    "x = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)\n"
                    "with torch.cuda.stream(s):\n"
                    "    _ = sm90.quant_dequant_1x32_row_bf16(x)\n"
                    "torch.cuda.synchronize()\n"
                    "assert not sm90._CUDA_DRIVER_PROBED\n"
                    "g = torch.cuda.CUDAGraph()\n"
                    "q_box = [None]; fired = [False]\n"
                    "def _tr(frame, event, arg):\n"
                    "    if not fired[0] and event == 'line' and frame.f_code.co_name == '_cuda_stream_capture_id' and 'found_fn' in frame.f_locals:\n"
                    "        fired[0] = True\n"
                    "        q_box[0] = sm90.quant_dequant_1x32_row_bf16(x)\n"
                    "    return _tr\n"
                    "with torch.cuda.stream(s):\n"
                    "    sys.settrace(_tr)\n"
                    "    try:\n"
                    "        g.capture_begin()\n"
                    "    finally:\n"
                    "        sys.settrace(None)\n"
                    "    g.capture_end()\n"
                    "assert fired[0] and q_box[0] is not None\n"
                    "g.replay(); torch.cuda.synchronize()\n"
                    "p = torch.ones((1, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)\n"
                    "loss = (p * q_box[0]).sum()\n"
                    "x.fill_(2.0)\n"
                    "g.replay(); torch.cuda.synchronize()\n"
                    "try:\n"
                    "    loss.backward()\n"
                    "    raise SystemExit('UNEXPECTED_SUCCESS')\n"
                    "except RuntimeError as e:\n"
                    "    if 'modified by an inplace operation' not in str(e):\n"
                    "        raise SystemExit(str(e))\n"
                    "finally:\n"
                    "    g.reset()\n"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_p7.returncode == 0, f"P0 #7 probe race failed: {proc_p7.stdout} {proc_p7.stderr}"

        # P0 #8: Async snapshot clone calls t.record_stream(cur_s_t) so dropping x & reusing storage on S cannot corrupt snap
        s8_prod = torch.cuda.Stream(device=dev)
        s8_rep = torch.cuda.Stream(device=dev)
        w8 = torch.ones((128, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
        with torch.cuda.stream(s8_prod):
            x8 = torch.ones((128, 128), device=dev, dtype=torch.bfloat16)
            y8 = sm90.sm90_mxfp8_linear_fn(x8, w8)
        h8 = getattr(y8.grad_fn, "_cg_eager_holder", None)
        assert h8 is not None
        torch.cuda.synchronize()
        with torch.cuda.stream(s8_rep):
            if hasattr(torch.cuda, "_sleep"):
                torch.cuda._sleep(30_000_000)
            g_unrel.replay()
        snap8 = h8.snap_bundle[0][0]
        assert snap8 is not None
        del x8, y8
        gc.collect()
        with torch.cuda.stream(s8_prod):
            junk8 = [torch.full((128, 128), 7.0, device=dev, dtype=torch.bfloat16) for _ in range(16)]
            del junk8
        torch.cuda.synchronize()
        assert (snap8 == 1.0).all(), f"P0 #8 source reused before async clone: {snap8.flatten()[:4]}"
        del snap8

        # P0 #9: Captured non-retained backward pins eager snapshot for graph lifetime (not overwritten by 7.0 reuse!)
        s9 = torch.cuda.Stream(device=dev)
        x9 = torch.ones((128, 128), device=dev, dtype=torch.bfloat16)
        w9 = torch.ones((128, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
        with torch.cuda.stream(s9):
            sm90.sm90_mxfp8_linear_fn(x9, w9).sum().backward()
            w9.grad.zero_()
            y9 = sm90.sm90_mxfp8_linear_fn(x9, w9)
            g_unrel.replay()
        torch.cuda.synchronize()
        g9_bwd = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g9_bwd, stream=s9):
                y9.sum().backward()
            torch.cuda.synchronize()
            # Keep x9, w9, y9 alive and churn allocator with 7.0 tensors of the same shape!
            junk9 = [torch.full((128, 128), 7.0, device=dev, dtype=torch.bfloat16) for _ in range(32)]
            w9.grad.zero_()
            g9_bwd.replay()
            torch.cuda.synchronize()
            assert (w9.grad == 128.0).all(), f"P0 #9 captured bwd snapshot recycled: got {w9.grad[0, 0].item()}"
            del junk9
        finally:
            g9_bwd.reset()
            del g9_bwd

        # P0 #10: Hook packing a clone and unpacking via `alias.copy_(packed); return x` preserves exact 1.0
        x10 = torch.ones((1, 1), device=dev, dtype=torch.float32)
        alias10 = torch.empty((0,), device=dev, dtype=torch.float32).set_(
            x10.untyped_storage(), 0, (1, 1), (1, 1)
        )
        ones10 = torch.ones((1, 1), device=dev, dtype=torch.float32)
        w10 = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        g_w10 = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g_w10, stream=s_cg):
                alias10.copy_(ones10)

            def _up10(c):
                if c.shape == x10.shape and c.dtype == x10.dtype:
                    alias10.copy_(c)
                    return x10
                return c

            with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach().clone(), _up10):
                y10 = sm90.sm90_mxfp8_linear_fn(x10, w10)
            alias10.fill_(2.0)
            g_w10.replay()
            torch.cuda.synchronize()
            y10.sum().backward()
            assert w10.grad is not None and w10.grad.item() == 1.0, f"P0 #10 hook restore discarded: {w10.grad.item()}"
        finally:
            g_w10.reset()
            del g_w10

        # P0 #11: Deleting a saved view while keeping its bumped base preserves snapshotting under detach/identity hooks
        base11 = torch.ones((1, 1), device=dev, dtype=torch.float32)
        base11.add_(0.0)
        base11.add_(0.0)
        alias11 = torch.empty((0,), device=dev, dtype=torch.float32).set_(
            base11.untyped_storage(), 0, (1, 1), (1, 1)
        )
        twos11 = torch.full((1, 1), 2.0, device=dev, dtype=torch.float32)
        w11 = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        g_w11 = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g_w11, stream=s_cg):
                alias11.copy_(twos11)
            base11.fill_(1.0)
            x11 = base11.view(1, 1)
            with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach(), lambda t: t):
                y11 = sm90.sm90_mxfp8_linear_fn(x11, w11)
            del x11
            gc.collect()
            g_w11.replay()
            torch.cuda.synchronize()
            y11.sum().backward()
            assert w11.grad is not None and w11.grad.item() == 1.0, f"P0 #11 deleted view with base: {w11.grad.item()}"
        finally:
            g_w11.reset()
            del g_w11

        # P0 #12: Mid-capture-import never rewinds a user mutation (zero _unsafe_set_version_counter!)
        proc_p12 = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import gc, torch\n"
                    "dev = torch.device('cuda:0')\n"
                    "s = torch.cuda.Stream(device=dev)\n"
                    "sc = torch.full((128, 32), 127, device=dev, dtype=torch.uint8)\n"
                    "with torch.cuda.stream(s):\n"
                    "    _ = sc.clone()\n"
                    "torch.cuda.synchronize()\n"
                    "g = torch.cuda.CUDAGraph()\n"
                    "with torch.cuda.stream(s):\n"
                    "    g.capture_begin()\n"
                    "    from xllm.modules.moe import mxfp8_sm90 as sm90\n"
                    "    tmp = sm90.pack_sf_128x4(sc)\n"
                    "    g.capture_end()\n"
                    "assert not hasattr(sm90, '_UNSAFE_SET_VER_COUNTER')\n"
                    "entry = sm90._CG_REPLAY_STATE['graph_records'].get(id(g))\n"
                    "assert entry is not None and len(entry[1]) >= 1\n"
                    "for item in entry[1]:\n"
                    "    assert int(item[0].untyped_storage().nbytes()) == 0\n"
                    "g.replay(); torch.cuda.synchronize()\n"
                    "class _SaveTmp(torch.autograd.Function):\n"
                    "    @staticmethod\n"
                    "    def forward(ctx, p, t):\n"
                    "        ctx.save_for_backward(t)\n"
                    "        return p * 2.0\n"
                    "    @staticmethod\n"
                    "    def backward(ctx, dy):\n"
                    "        _ = ctx.saved_tensors\n"
                    "        return dy * 2.0, None\n"
                    "p = torch.ones((1,), device=dev, dtype=torch.float32, requires_grad=True)\n"
                    "loss = _SaveTmp.apply(p, tmp).sum()\n"
                    "v_before = tmp._version\n"
                    "tmp.view(torch.uint8).add_(1)\n"
                    "assert tmp._version == v_before + 1\n"
                    "try:\n"
                    "    loss.backward()\n"
                    "    raise SystemExit('UNEXPECTED_SUCCESS')\n"
                    "except RuntimeError as e:\n"
                    "    if 'modified by an inplace operation' not in str(e):\n"
                    "        raise SystemExit(str(e))\n"
                    "finally:\n"
                    "    g.reset()\n"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_p12.returncode == 0, f"P0 #12 mid-capture version rewind failed: {proc_p12.stdout} {proc_p12.stderr}"

        # P0 #13: Ordered cross-thread set_ alias write on same stream never yields stale projection inside dedup scope
        x13 = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)
        w13 = torch.eye(32, device=dev, dtype=torch.bfloat16)
        alias13 = torch.empty((0,), device=dev, dtype=torch.bfloat16).set_(
            x13.untyped_storage(), 0, (1, 32), (32, 1)
        )
        with torch.cuda.stream(s_cg), sm90.sm90_act_qd_dedup_scope(x13):
            y13_a = sm90.sm90_mxfp8_linear_fn(x13, w13)
            assert (y13_a == 1.0).all()

            def _tb13():
                torch.cuda.set_device(dev)
                with torch.cuda.stream(s_cg):
                    alias13.fill_(2.0)

            th13 = threading.Thread(target=_tb13)
            th13.start()
            th13.join(timeout=5.0)
            y13_b = sm90.sm90_mxfp8_linear_fn(x13, w13)
            assert (y13_b == 2.0).all(), f"P0 #13 cross-thread alias write stale: {y13_b[0, 0].item()}"

        # P0 #14: WGMMA hook rebinding `out.set_(p.untyped_storage(), ...)` and returning `p.detach()` or `out` is isolated
        if tuple(torch.cuda.get_device_capability(dev)) >= (9, 0):
            old_h = dict(sm90._WGMMA_BACKEND_HOOKS)
            old_c = dict(sm90._WGMMA_BACKEND_CAPS)
            old_r = dict(sm90._WGMMA_BACKEND_REGISTRY)
            try:
                monkeypatch.setenv("XLLM_SM90_MXFP8_GEMM_BACKEND", "wgmma")
                cu14 = torch.tensor([0, 1], device=dev, dtype=torch.int32)
                aq14, asf14 = sm90.quantize_varlen_m_packed_sm90(torch.ones((1, 32), device=dev, dtype=torch.bfloat16), cu14)
                w14 = sm90.quantize_mxfp8_weight_32x32(torch.ones((1, 32, 32), device=dev, dtype=torch.bfloat16))
                for ret_out_self in (False, True):
                    p14 = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)

                    def _rebind_hook(*a, _p=p14, _ret_self=ret_out_self, **kw):
                        kw["out"].set_(_p.untyped_storage(), 0, _p.shape, _p.stride())
                        return kw["out"] if _ret_self else _p.detach()

                    sm90.register_sm90_wgmma_backend(fwd=_rebind_hook, supports_capability=lambda cap: True)
                    r14 = sm90.sm90_mxfp8_grouped_gemm_fwd(aq14, asf14, w14, cu14, out_dtype=torch.bfloat16)
                    assert (r14 == 1.0).all()
                    p14.fill_(9.0)
                    assert (r14 == 1.0).all(), f"P0 #14 rebind leaked persistent buffer (ret_self={ret_out_self}): {r14[0, 0].item()}"
            finally:
                sm90._WGMMA_BACKEND_HOOKS.clear()
                sm90._WGMMA_BACKEND_HOOKS.update(old_h)
                sm90._WGMMA_BACKEND_CAPS.clear()
                sm90._WGMMA_BACKEND_CAPS.update(old_c)
                sm90._WGMMA_BACKEND_REGISTRY.clear()
                sm90._WGMMA_BACKEND_REGISTRY.update(old_r)
                monkeypatch.delenv("XLLM_SM90_MXFP8_GEMM_BACKEND", raising=False)

        # P0 #15: Flag-slab registry does NOT leak dead weakref entries across thread churn
        gc.collect()
        base_slab_cnt = len(sm90._FLAG_SLAB_HOLDERS)

        def _churn_worker():
            torch.cuda.set_device(dev)
            _ = sm90._alloc_boundary_flag(dev, 1)

        for _ in range(30):
            th15 = threading.Thread(target=_churn_worker)
            th15.start()
            th15.join(timeout=5.0)
        gc.collect()
        sm90.clear_sm90_act_qd_cache()
        assert len(sm90._FLAG_SLAB_HOLDERS) <= base_slab_cnt + 1, (
            f"P0 #15 flag-slab registry leaked entries across thread churn: {len(sm90._FLAG_SLAB_HOLDERS)} vs {base_slab_cnt}"
        )

        # P1 #1: User unpack_hook raising RuntimeError containing "modified by an inplace operation" MUST NOT be swallowed
        x_u1 = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)
        g_u1 = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g_u1, stream=s_cg):
                q_u1 = sm90.quant_dequant_1x32_row_bf16(x_u1)
            g_u1.replay()
            torch.cuda.synchronize()
            for exc_msg in (
                "offload tensor modified by an inplace operation",
                "One of the variables needed for gradient computation has been modified by an inplace operation",
            ):
                w_u1 = torch.ones((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)

                def _bad_unpack(_p, _m=exc_msg):
                    raise RuntimeError(_m)

                with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach(), _bad_unpack):
                    loss_u1 = sm90.sm90_mxfp8_linear_fn(q_u1, w_u1).sum()
                x_u1.fill_(2.0)
                g_u1.replay()
                torch.cuda.synchronize()
                with pytest.raises(RuntimeError, match=exc_msg):
                    loss_u1.backward()
        finally:
            g_u1.reset()
            del g_u1

        # P1 #2 (Half 1): Injected eager q.add_(1) mid-attribution (before pv_now check AND before return) is NEVER absorbed
        for inject_stage in ("mid", "return"):
            x_a2 = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)
            w_a2 = torch.ones((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
            g_a2 = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(g_a2, stream=s_cg):
                    q_a2 = sm90.quant_dequant_1x32_row_bf16(x_a2)
                g_a2.replay()
                torch.cuda.synchronize()
                loss_a2 = sm90.sm90_mxfp8_linear_fn(q_a2, w_a2).sum()
                mutated_a2 = [False]

                def _tr_a2(frame, event, arg, _stage=inject_stage, _q=q_a2, _m=mutated_a2):
                    if not _m[0]:
                        if _stage == "mid" and frame.f_code.co_name == "_flush_pending_bumps" and event == "line":
                            _m[0] = True
                            _q.add_(1.0)
                        elif _stage == "return" and frame.f_code.co_name == "_bump_and_attribute_graph_targets" and event == "return":
                            _m[0] = True
                            _q.add_(1.0)
                    return _tr_a2

                sys.settrace(_tr_a2)
                try:
                    g_a2.replay()
                finally:
                    sys.settrace(None)
                torch.cuda.synchronize()
                assert mutated_a2[0], f"P1 #2 tracer did not fire for stage={inject_stage}"
                with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                    loss_a2.backward()
            finally:
                g_a2.reset()
                del g_a2

        # P1 #2 (Half 2): Two shared-counter zero_empty_groups_triton writes through distinct detach aliases before linear
        for req_x_a2b in (False, True):
            x_a2b = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=req_x_a2b)
            a_det = x_a2b.detach()
            b_det = x_a2b.detach()
            cu_z2 = torch.tensor([0, 0], device=dev, dtype=torch.int32)
            w_a2b = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
            with torch.cuda.stream(s_cg):
                _ = sm90.zero_empty_groups_triton(x_a2b.detach().clone(), cu_z2)
                _ = sm90.sm90_mxfp8_linear_fn(x_a2b.detach().clone(), w_a2b)
            torch.cuda.synchronize()
            g_a2b = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(g_a2b, stream=s_cg):
                    sm90.zero_empty_groups_triton(a_det, cu_z2)
                    sm90.zero_empty_groups_triton(b_det, cu_z2)
                    y_a2b = sm90.sm90_mxfp8_linear_fn(x_a2b, w_a2b)
                g_a2b.replay()
                torch.cuda.synchronize()
                y_a2b.sum().backward(retain_graph=True)
                assert w_a2b.grad is not None and w_a2b.grad.item() == 0.0, (
                    f"P1 #2 two-write captured (req_x={req_x_a2b}): got {w_a2b.grad.item()}"
                )
                g_a2b.replay()
                torch.cuda.synchronize()
                with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                    y_a2b.sum().backward()
            finally:
                g_a2b.reset()
                del g_a2b

        # P1 #3: Intervening replay BEFORE del big_x under save_on_cpu() must pin 0 GPU snapshot bytes
        gc.collect()
        torch.cuda.synchronize()
        w_off = torch.ones((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
        w_off.grad = torch.zeros_like(w_off)
        mem_off_base = torch.cuda.memory_allocated(dev)
        big_x_off = torch.ones((16384, 32), device=dev, dtype=torch.bfloat16)
        big_off_nb = big_x_off.numel() * big_x_off.element_size()
        with torch.autograd.graph.save_on_cpu():
            y_off = sm90.sm90_mxfp8_linear_fn(big_x_off, w_off)
        g_unrel.replay()
        torch.cuda.synchronize()
        del big_x_off
        gc.collect()
        mem_off_after = torch.cuda.memory_allocated(dev)
        h_off = getattr(y_off.grad_fn, "_cg_eager_holder", None)
        assert h_off is None or h_off.snap_bundle is None, "P1 #3 save_on_cpu created unnecessary GPU snapshot!"
        assert (mem_off_after - mem_off_base) < int(big_off_nb * 1.5), (
            f"P1 #3 save_on_cpu pinned GPU bytes after replay: delta={mem_off_after - mem_off_base} vs {big_off_nb}"
        )
        y_off.sum().backward()
        assert (w_off.grad == 16384.0).all()
        del y_off

        # P1 #4: Node post-hook on y.grad_fn replaying an unrelated graph still frees late snapshot before backward returns
        gc.collect()
        big_x_ph = torch.ones((16384, 32), device=dev, dtype=torch.bfloat16)
        w_ph = torch.ones((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
        w_ph.grad = torch.zeros_like(w_ph)
        y_ph = sm90.sm90_mxfp8_linear_fn(big_x_ph, w_ph)
        del big_x_ph
        gc.collect()
        mem_ph_before = torch.cuda.memory_allocated(dev)
        hook_ran = [False]

        def _post_hook_replay(_gi, _go):
            hook_ran[0] = True
            g_unrel.replay()
            return None

        y_ph.grad_fn.register_hook(_post_hook_replay)
        y_ph.sum().backward()
        gc.collect()
        torch.cuda.synchronize()
        mem_ph_after = torch.cuda.memory_allocated(dev)
        h_ph = getattr(y_ph.grad_fn, "_cg_eager_holder", None)
        assert hook_ran[0]
        assert h_ph is not None and h_ph.snap_bundle is None and h_ph.evicted, "P1 #4 late post-hook snapshot leaked!"
        assert (mem_ph_before - mem_ph_after) >= big_off_nb, (
            f"P1 #4 GPU memory not freed after post-hook replay: delta={mem_ph_before - mem_ph_after}"
        )
        del y_ph

        # P1 #5: Version recovery keeps valid empty (0, 1) saved tensor (does NOT turn it into None!)
        x_emp = torch.empty((0, 1), device=dev, dtype=torch.float32, requires_grad=True)
        w_emp = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        cu_emp = torch.tensor([0, 0], device=dev, dtype=torch.int32)
        g_emp = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g_emp, stream=s_cg):
                sm90.zero_empty_groups_triton(w_emp.detach(), cu_emp)
            w_emp.data.fill_(1.0)
            y_emp = sm90.sm90_mxfp8_linear_fn(x_emp, w_emp)
            g_emp.replay()
            torch.cuda.synchronize()
            y_emp.sum().backward()
            assert x_emp.grad is not None and tuple(x_emp.grad.shape) == (0, 1)
            assert w_emp.grad is not None and w_emp.grad.item() == 0.0
        finally:
            g_emp.reset()
            del g_emp

        # P1 #6: Higher-order AD on empty torch._neg_view(empty((0, 1))) preserves autograd edge (matching native mm)
        x_neg0 = torch._neg_view(torch.empty((0, 1), device=dev, dtype=torch.float32)).requires_grad_()
        w_neg0 = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        dw_neg0 = torch.autograd.grad(sm90.sm90_mxfp8_linear_fn(x_neg0, w_neg0).sum(), w_neg0, create_graph=True)[0]
        d2x_neg0 = torch.autograd.grad(dw_neg0.sum(), x_neg0)[0]
        assert tuple(d2x_neg0.shape) == (0, 1)

        # P1 #7: Ordinary lexical nesting `with scope(x): with UserMode(): linear(x, I)` leaves 0 modes on dispatch stack
        if callable(sm90._LEN_TORCH_DISPATCH_STACK):
            class _PlainPassMode(TorchDispatchMode):
                def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                    return func(*args, **(kwargs or {}))

            x_dm = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)
            w_dm = torch.eye(32, device=dev, dtype=torch.bfloat16)
            assert sm90._LEN_TORCH_DISPATCH_STACK() == 0
            with sm90.sm90_act_qd_dedup_scope(x_dm):
                with _PlainPassMode():
                    y_dm = sm90.sm90_mxfp8_linear_fn(x_dm, w_dm)
                    assert (y_dm == 1.0).all()
            assert sm90._LEN_TORCH_DISPATCH_STACK() == 0, (
                f"P1 #7 leaked TorchDispatchMode: stack len={sm90._LEN_TORCH_DISPATCH_STACK()}"
            )
    finally:
        g_unrel.reset()
        del g_unrel


@pytest.mark.skipif(not _is_supported_cuda_gpu(), reason="requires CUDA GPU with CC >= 8.9")
def test_r15_p0_p1_hardening_regression_cuda(monkeypatch):
    """Round-15 P0 (#1-#19) and P1 (#1-#7) regression suite."""
    from concurrent.futures import ThreadPoolExecutor
    import gc
    import linecache
    import subprocess
    import sys
    import threading
    import torch.nn.functional as F

    dev = torch.device("cuda:0")
    s_cg = torch.cuda.Stream(device=dev)
    s_other = torch.cuda.Stream(device=dev)
    s_third = torch.cuda.Stream(device=dev)

    # Shared unrelated graph for replay triggers
    z_unrel = torch.zeros((1, 1), device=dev, dtype=torch.float32)
    with torch.cuda.stream(s_cg):
        z_unrel.zero_()
    torch.cuda.synchronize()
    g_unrel = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_unrel, stream=s_cg):
        z_unrel.zero_()

    try:
        # ------------------------------------------------------------------
        # P0 #1: Owner graph replayed AFTER backward entry check & unpack
        # (inside retry loop) MUST raise the required second-replay error!
        # ------------------------------------------------------------------
        for shape_p1, dtype_p1 in (((1, 1), torch.float32), ((1, 32), torch.bfloat16)):
            x1 = torch.ones(shape_p1, device=dev, dtype=dtype_p1)
            w1 = torch.ones((shape_p1[1], shape_p1[1]), device=dev, dtype=dtype_p1, requires_grad=True)
            with torch.cuda.stream(s_cg):
                _ = sm90.sm90_mxfp8_linear_fn(x1, w1)
            torch.cuda.synchronize()
            g_own1 = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(g_own1, stream=s_cg):
                    y_own1 = sm90.sm90_mxfp8_linear_fn(x1, w1)
                g_own1.replay()
                torch.cuda.synchronize()
                x1.fill_(2.0)
                orig_upg = sm90._upgrade_bwd_operands_from_holder
                replayed_1 = [False]

                def _upg_inject_owner(holder, vals, d, bwd_cap, **kw):
                    if not replayed_1[0]:
                        replayed_1[0] = True
                        with torch.cuda.stream(s_cg):
                            g_own1.replay()
                    return orig_upg(holder, vals, d, bwd_cap, **kw)

                monkeypatch.setattr(sm90, "_upgrade_bwd_operands_from_holder", _upg_inject_owner)
                try:
                    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                        y_own1.sum().backward()
                finally:
                    monkeypatch.setattr(sm90, "_upgrade_bwd_operands_from_holder", orig_upg)
                assert replayed_1[0], "P0 #1 owner-replay injection did not fire"
            finally:
                g_own1.reset()
                del g_own1

        # ------------------------------------------------------------------
        # P0 #2: Concurrent (cross-thread) AND same-thread unpack immediately
        # after bv.zero_() MUST observe published attribution & return dw=1!
        # ------------------------------------------------------------------
        x2 = torch.ones((1, 1), device=dev, dtype=torch.float32)
        w2 = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        cu2 = torch.tensor([0, 0], device=dev, dtype=torch.int32)
        with torch.cuda.stream(s_cg):
            sm90.zero_empty_groups_triton(x2.clone(), cu2)
        torch.cuda.synchronize()
        g_w2 = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g_w2, stream=s_cg):
                sm90.zero_empty_groups_triton(x2.detach(), cu2)
            # Cross-thread: pause replay thread right at entry to _flush_pending_bumps (AFTER bv.zero_() ran!)
            x2.fill_(1.0)
            y2 = sm90.sm90_mxfp8_linear_fn(x2, w2)
            hit_ev = threading.Event()
            release_ev = threading.Event()
            bwd_err: list[Optional[BaseException]] = [None]

            def _bwd_worker():
                try:
                    hit_ev.wait(timeout=5.0)
                    y2.sum().backward()
                except BaseException as exc:
                    bwd_err[0] = exc

            t_bwd2 = threading.Thread(target=_bwd_worker)
            t_bwd2.start()
            fired2 = [False]

            def _tr_p0_2(frame, event, arg):
                if not fired2[0] and frame.f_code.co_name == "_flush_pending_bumps" and event == "call":
                    fired2[0] = True
                    hit_ev.set()
                    release_ev.wait(timeout=0.15)
                return _tr_p0_2

            sys.settrace(_tr_p0_2)
            try:
                g_w2.replay()
            finally:
                sys.settrace(None)
                release_ev.set()
            t_bwd2.join(timeout=5.0)
            torch.cuda.synchronize()
            assert fired2[0], "P0 #2 cross-thread tracer did not fire"
            assert not t_bwd2.is_alive(), "P0 #2 backward thread deadlocked"
            assert bwd_err[0] is None, f"P0 #2 concurrent unpack raised: {bwd_err[0]}"
            assert w2.grad is not None and w2.grad.item() == 1.0, f"P0 #2 expected dw=1, got {w2.grad}"

            # Same-thread re-entrant unpack immediately after bv.zero_() (at entry to _flush_pending_bumps)
            x2.fill_(1.0)
            w2.grad = None
            y2s = sm90.sm90_mxfp8_linear_fn(x2, w2)
            fired2s = [False]
            rec_x2s: list[Optional[torch.Tensor]] = [None]

            def _tr_p0_2s(frame, event, arg):
                if not fired2s[0] and frame.f_code.co_name == "_flush_pending_bumps" and event == "call":
                    fired2s[0] = True
                    sys.settrace(None)
                    h2s = getattr(y2s.grad_fn, "_cg_eager_holder", None)
                    rec_tup = sm90._unpack_saved_with_holder(y2s.grad_fn, h2s, dev)
                    rec_x2s[0] = rec_tup[0]
                    return None
                return _tr_p0_2s

            sys.settrace(_tr_p0_2s)
            try:
                g_w2.replay()
            finally:
                sys.settrace(None)
            torch.cuda.synchronize()
            assert fired2s[0], "P0 #2 same-thread tracer did not fire"
            assert rec_x2s[0] is not None and rec_x2s[0].item() == 1.0, (
                f"P0 #2 same-thread expected recovered x=1.0, got {rec_x2s[0]}"
            )
            y2s.sum().backward()
            assert w2.grad is not None and w2.grad.item() == 1.0, f"P0 #2 same-thread expected dw=1, got {w2.grad}"
        finally:
            g_w2.reset()
            del g_w2

        # ------------------------------------------------------------------
        # P0 #3: Re-entrant eager forward executed AFTER holder scan, right
        # before orig_replay, MUST be snapshotted before writer runs!
        # ------------------------------------------------------------------
        x3 = torch.ones((1, 1), device=dev, dtype=torch.float32)
        w3 = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        src3 = torch.full((1, 1), 2.0, device=dev, dtype=torch.float32)
        with torch.cuda.stream(s_cg):
            x3.copy_(src3)
        torch.cuda.synchronize()
        g_w3 = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g_w3, stream=s_cg):
                x3.copy_(src3)
            x3.fill_(1.0)
            torch.cuda.synchronize()
            y3_box: list[Optional[torch.Tensor]] = [None]
            fired3 = [False]

            def _tr_p0_3(frame, event, arg):
                if not fired3[0] and frame.f_code.co_name == "_wrapped_replay" and event == "line":
                    if "ext_pin_storages" in frame.f_locals and frame.f_locals.get("ext_pin_storages") is not None:
                        # Check exact source line for `ret = orig_replay(`
                        src_line = linecache.getline(frame.f_code.co_filename, frame.f_lineno)
                        if "orig_replay(" in src_line:
                            fired3[0] = True
                            sys.settrace(None)
                            y3_box[0] = sm90.sm90_mxfp8_linear_fn(x3, w3)
                            return None
                return _tr_p0_3

            sys.settrace(_tr_p0_3)
            try:
                with torch.cuda.stream(s_cg):
                    g_w3.replay()
            finally:
                sys.settrace(None)
            torch.cuda.synchronize()
            assert fired3[0] and y3_box[0] is not None, "P0 #3 re-entrant forward trigger did not fire"
            assert y3_box[0].item() == 1.0
            y3_box[0].sum().backward()
            assert w3.grad is not None and w3.grad.item() == 1.0, f"P0 #3 expected dw=1, got {w3.grad}"
        finally:
            g_w3.reset()
            del g_w3

        # ------------------------------------------------------------------
        # P0 #4: Outer replay MUST NOT overwrite inner nested replay's
        # pre-write snapshot when nested writer replay fires before t.clone()!
        # ------------------------------------------------------------------
        x4 = torch.ones((1, 1), device=dev, dtype=torch.float32)
        w4 = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        src4 = torch.full((1, 1), 2.0, device=dev, dtype=torch.float32)
        g_w4 = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g_w4, stream=s_cg):
                x4.copy_(src4)
            x4.fill_(1.0)
            torch.cuda.synchronize()
            y4 = sm90.sm90_mxfp8_linear_fn(x4, w4)
            torch.cuda.synchronize()
            fired4 = [False]

            def _tr_p0_4(frame, event, arg):
                if not fired4[0] and frame.f_code.co_name == "_snapshot_single_holder" and event == "line":
                    src_line = linecache.getline(frame.f_code.co_filename, frame.f_lineno)
                    if "t_snap = " in src_line and ".clone()" in src_line:
                        fired4[0] = True
                        sys.settrace(None)
                        with torch.cuda.stream(s_cg):
                            g_w4.replay()
                        return None
                return _tr_p0_4

            sys.settrace(_tr_p0_4)
            try:
                with torch.cuda.stream(s_cg):
                    g_unrel.replay()
            finally:
                sys.settrace(None)
            torch.cuda.synchronize()
            assert fired4[0], "P0 #4 nested replay injection did not fire"
            y4.sum().backward()
            assert w4.grad is not None and w4.grad.item() == 1.0, f"P0 #4 outer overwrote snapshot: dw={w4.grad}"
        finally:
            g_w4.reset()
            del g_w4

        # ------------------------------------------------------------------
        # P0 #5: Aligned forward MUST register holder BEFORE normalizing
        # non-contiguous weights so y and grad(y.sum(), x) stay consistent!
        # ------------------------------------------------------------------
        w5_base = torch.eye(32, device=dev, dtype=torch.bfloat16)
        w5 = w5_base.t()
        assert not w5.is_contiguous()
        x5 = torch.ones((1, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
        src5 = (2.0 * torch.eye(32, device=dev, dtype=torch.bfloat16))
        with torch.cuda.stream(s_cg):
            w5_base.copy_(src5)
        torch.cuda.synchronize()
        g_w5 = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g_w5, stream=s_cg):
                w5_base.copy_(src5)
            w5_base.copy_(torch.eye(32, device=dev, dtype=torch.bfloat16))
            torch.cuda.synchronize()
            orig_tcr = sm90._to_contiguous_resolved
            fired5 = [False]
            calls5 = [0]

            def _tcr_inject_5(t):
                out_t = orig_tcr(t)
                calls5[0] += 1
                if not fired5[0] and t is w5:
                    fired5[0] = True
                    with torch.cuda.stream(s_cg):
                        g_w5.replay()
                return out_t

            monkeypatch.setattr(sm90, "_to_contiguous_resolved", _tcr_inject_5)
            try:
                with torch.cuda.stream(s_cg):
                    y5 = sm90.sm90_mxfp8_linear_fn(x5, w5)
            finally:
                monkeypatch.setattr(sm90, "_to_contiguous_resolved", orig_tcr)
            torch.cuda.synchronize()
            assert fired5[0], "P0 #5 normalization replay injection did not fire"
            dx5 = torch.autograd.grad(y5.sum(), x5)[0]
            assert (y5 == 1.0).all() and (dx5 == 1.0).all(), f"P0 #5 mismatch: y={y5[0,0]}, dx={dx5[0,0]}"
        finally:
            g_w5.reset()
            del g_w5

        # ------------------------------------------------------------------
        # P0 #6: Forward retry MUST snapshot ALL operands (not just saved ones)
        # in BOTH top-level forward AND higher-order nested backward!
        # ------------------------------------------------------------------
        x6 = torch.ones((1, 1), device=dev, dtype=torch.float32)
        w6 = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        twos6 = torch.full((1, 1), 2.0, device=dev, dtype=torch.float32)
        g_w6 = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g_w6, stream=s_cg):
                x6.copy_(twos6)
                w6.detach().copy_(twos6)
            x6.fill_(1.0)
            w6.data.fill_(1.0)
            torch.cuda.synchronize()
            orig_mm = sm90._mm_f32_exact
            fired6 = [False]

            def _mm_inject_6(a, b, **kw):
                if not fired6[0]:
                    fired6[0] = True
                    with torch.cuda.stream(s_cg):
                        g_w6.replay()
                return orig_mm(a, b, **kw)

            monkeypatch.setattr(sm90, "_mm_f32_exact", _mm_inject_6)
            try:
                with torch.cuda.stream(s_cg):
                    y6 = sm90.sm90_mxfp8_linear_fn(x6, w6)
            finally:
                monkeypatch.setattr(sm90, "_mm_f32_exact", orig_mm)
            torch.cuda.synchronize()
            assert fired6[0]
            assert y6.item() == 1.0, f"P0 #6a torn forward retry: y={y6.item()}"
            y6.sum().backward()
            assert w6.grad is not None and w6.grad.item() == 1.0, f"P0 #6a dw={w6.grad}"
        finally:
            g_w6.reset()
            del g_w6

        # P0 #6b: Higher-order backward nested forward where d is frozen and w is trainable
        x6b = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        w6b = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        d6b = torch.ones((1, 1), device=dev, dtype=torch.float32)
        g_w6b = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g_w6b, stream=s_cg):
                w6b.detach().copy_(twos6)
            w6b.data.fill_(1.0)
            torch.cuda.synchronize()
            with torch.cuda.stream(s_cg):
                y6b = sm90.sm90_mxfp8_linear_fn(x6b, w6b)
            fired6b = [False]

            def _mm_inject_6b(a, b, **kw):
                if not fired6b[0]:
                    fired6b[0] = True
                    with torch.cuda.stream(s_cg):
                        g_w6b.replay()
                return orig_mm(a, b, **kw)

            monkeypatch.setattr(sm90, "_mm_f32_exact", _mm_inject_6b)
            try:
                with torch.cuda.stream(s_cg):
                    dx6b = torch.autograd.grad(y6b, x6b, d6b, create_graph=True)[0]
            finally:
                monkeypatch.setattr(sm90, "_mm_f32_exact", orig_mm)
            torch.cuda.synchronize()
            assert fired6b[0]
            assert dx6b.item() == 1.0, f"P0 #6b torn higher-order backward: dx={dx6b.item()}"
        finally:
            g_w6b.reset()
            del g_w6b

        # ------------------------------------------------------------------
        # P0 #7: Mixed-dtype higher-order backward MUST NOT livelock when
        # nested pack_hook replays an unrelated graph!
        # ------------------------------------------------------------------
        x7 = torch.ones((1, 1), device=dev, dtype=torch.float16, requires_grad=True)
        w7 = torch.ones((1, 1), device=dev, dtype=torch.float32)
        d7 = torch.ones((1, 1), device=dev, dtype=torch.float16, requires_grad=True)
        y7 = sm90.sm90_mxfp8_linear_fn(x7, w7)
        pack_cnt7 = [0]

        def _pack7(t):
            pack_cnt7[0] += 1
            if pack_cnt7[0] > 3:
                raise AssertionError(f"P0 #7 infinite retry loop detected (pack_cnt={pack_cnt7[0]})")
            g_unrel.replay()
            return t.detach().clone()

        with torch.autograd.graph.saved_tensors_hooks(_pack7, lambda p: p):
            dx7 = torch.autograd.grad(y7, x7, d7, create_graph=True)[0]
        torch.cuda.synchronize()
        assert dx7.dtype == torch.float16 and dx7.item() == 1.0
        assert pack_cnt7[0] <= 2, f"P0 #7 unexpected retries: pack_cnt={pack_cnt7[0]}"

        # ------------------------------------------------------------------
        # P0 #8: (a) (t.detach(), t.detach().clone()) hook + alias.fill_(2)
        # + writer restoring 1 -> dw=1; (b) string registry key -> dw=1!
        # ------------------------------------------------------------------
        x8a = torch.ones((1, 1), device=dev, dtype=torch.float32)
        w8a = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        ones8 = torch.ones((1, 1), device=dev, dtype=torch.float32)
        twos8 = torch.full((1, 1), 2.0, device=dev, dtype=torch.float32)
        g_r8a = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g_r8a, stream=s_cg):
                x8a.copy_(ones8)
            x8a.fill_(1.0)
            with torch.autograd.graph.saved_tensors_hooks(
                lambda t: (t.detach(), t.detach().clone()),
                lambda p: p[0] if torch.equal(p[0], p[1]) else p[1],
            ):
                y8a = sm90.sm90_mxfp8_linear_fn(x8a, w8a)
            alias8a = torch.empty((0,), device=dev, dtype=torch.float32).set_(
                x8a.untyped_storage(), 0, (1, 1), (1, 1)
            )
            alias8a.fill_(2.0)
            g_r8a.replay()
            torch.cuda.synchronize()
            y8a.sum().backward()
            assert w8a.grad is not None and w8a.grad.item() == 1.0, f"P0 #8a expected dw=1, got {w8a.grad}"
        finally:
            g_r8a.reset()
            del g_r8a

        # P0 #8b: String-key registry of detached aliases
        x8b = torch.ones((1, 1), device=dev, dtype=torch.float32)
        w8b = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        g_w8b = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g_w8b, stream=s_cg):
                x8b.copy_(twos8)
            x8b.fill_(1.0)
            reg8b: dict[str, torch.Tensor] = {}

            def _pack8b(t):
                k = f"k_{len(reg8b)}"
                reg8b[k] = t.detach()
                return k

            with torch.autograd.graph.saved_tensors_hooks(_pack8b, lambda k: reg8b[k]):
                y8b = sm90.sm90_mxfp8_linear_fn(x8b, w8b)
            g_w8b.replay()
            torch.cuda.synchronize()
            y8b.sum().backward()
            assert w8b.grad is not None and w8b.grad.item() == 1.0, f"P0 #8b expected dw=1, got {w8b.grad}"
        finally:
            g_w8b.reset()
            del g_w8b

        # ------------------------------------------------------------------
        # P0 #9: Deleted view with bumped live base + set_() packed alias
        # MUST reconstruct from base (shared counter) and snapshot -> dw=1!
        # ------------------------------------------------------------------
        base9 = torch.ones((1,), device=dev, dtype=torch.float32)
        for _ in range(3):
            base9.add_(0.0)
        alias9 = torch.empty((0,), device=dev, dtype=torch.float32).set_(
            base9.untyped_storage(), 0, (1, 1), (1, 1)
        )
        g_w9 = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g_w9, stream=s_cg):
                alias9.copy_(twos8)
            base9.fill_(1.0)
            x9 = base9.view(1, 1)
            w9 = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)

            def _pack9(t):
                return torch.empty((0,), device=t.device, dtype=t.dtype).set_(
                    t.untyped_storage(), t.storage_offset(), t.shape, t.stride()
                )

            with torch.autograd.graph.saved_tensors_hooks(_pack9, lambda p: p):
                y9 = sm90.sm90_mxfp8_linear_fn(x9, w9)
            del x9
            gc.collect()
            g_w9.replay()
            torch.cuda.synchronize()
            y9.sum().backward()
            assert w9.grad is not None and w9.grad.item() == 1.0, f"P0 #9 expected dw=1, got {w9.grad}"
        finally:
            g_w9.reset()
            del g_w9

        # ------------------------------------------------------------------
        # P0 #10: Replay MUST NEVER invoke user-defined __iter__ on a list
        # subclass packed object while holding snap_lock (no deadlock!).
        # ------------------------------------------------------------------
        exec10 = ThreadPoolExecutor(max_workers=1)
        try:
            iter_called10 = [False]

            class _DeadlockBox(list):
                def __iter__(self):
                    if not iter_called10[0]:
                        iter_called10[0] = True
                        fut = exec10.submit(g_unrel.replay)
                        fut.result(timeout=3.0)
                    return super().__iter__()

            x10 = torch.ones((1, 1), device=dev, dtype=torch.float32)
            w10 = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
            with torch.autograd.graph.saved_tensors_hooks(
                lambda t: _DeadlockBox([t.detach().clone()]),
                lambda box: box[0],
            ):
                y10 = sm90.sm90_mxfp8_linear_fn(x10, w10)
            g_unrel.replay()
            torch.cuda.synchronize()
            assert not iter_called10[0], "P0 #10 replay invoked user __iter__ under snap_lock!"
            y10.sum().backward()
            assert w10.grad is not None and w10.grad.item() == 1.0
        finally:
            exec10.shutdown(wait=True)

        # ------------------------------------------------------------------
        # P0 #11: Stale local driver pointer during first probe on joined
        # side stream MUST NOT strand pack_sf_128x4 write!
        # ------------------------------------------------------------------
        p11_code = r"""
import sys, torch
import xllm.modules.moe.mxfp8_sm90 as sm90
dev = torch.device("cuda:0")
s_root = torch.cuda.Stream(device=dev)
s_side = torch.cuda.Stream(device=dev)
x_sf = torch.full((128, 4), 127, device=dev, dtype=torch.uint8)
x_q = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)
with torch.cuda.stream(s_root):
    _ = sm90.pack_sf_128x4(x_sf)
    _ = sm90.quant_dequant_1x32_row_bf16(x_q)
torch.cuda.synchronize()

# Reset driver probe state to reproduce first-probe re-entry!
sm90._CUDA_DRIVER_GET_CAP_INFO = None
sm90._CUDA_DRIVER_PROBED = False
nested_done = [False]
def _tr(frame, event, arg):
    if not nested_done[0] and frame.f_code.co_name == "_cuda_stream_capture_id" and event == "line":
        if "fn" in frame.f_locals and frame.f_locals["fn"] is None and not sm90._CUDA_DRIVER_PROBED:
            nested_done[0] = True
            sys.settrace(None)
            _ = sm90._cuda_stream_capture_id(int(s_side.cuda_stream))
            return None
    return _tr

orig_begin = torch.cuda.CUDAGraph.capture_begin.__wrapped__
g = torch.cuda.CUDAGraph()
ev_fork = torch.cuda.Event()
ev_join = torch.cuda.Event()
try:
    with torch.cuda.stream(s_root):
        orig_begin(g)
        ev_fork.record(s_root)
    with torch.cuda.stream(s_side):
        s_side.wait_event(ev_fork)
        sys.settrace(_tr)
        try:
            q_side = sm90.pack_sf_128x4(x_sf)
        finally:
            sys.settrace(None)
        ev_join.record(s_side)
    with torch.cuda.stream(s_root):
        s_root.wait_event(ev_join)
        _q_root = sm90.quant_dequant_1x32_row_bf16(x_q)
        g.capture_end()
    assert nested_done[0], "P0 #11 nested driver probe did not fire"
    g.replay()
    torch.cuda.synchronize()
    v_after_first = int(q_side._version)
    p = torch.ones((128,), device=dev, dtype=torch.float32, requires_grad=True)
    loss = (p * q_side.view(torch.float32).reshape(-1)).sum()
    x_sf.fill_(128)
    torch.cuda.synchronize()
    g.replay()
    torch.cuda.synchronize()
    assert int(q_side._version) > v_after_first, "P0 #11 q_side._version did not advance on second replay!"
    raised = False
    try:
        loss.backward()
    except RuntimeError as e:
        if "modified by an inplace operation" in str(e).lower():
            raised = True
    assert raised, "P0 #11 side-stream packed write was stranded and missed version bump!"
finally:
    g.reset()
print("P0_11_OK")
"""
        proc11 = subprocess.run([sys.executable, "-c", p11_code], capture_output=True, text=True, timeout=60)
        assert proc11.returncode == 0 and "P0_11_OK" in proc11.stdout, (
            f"P0 #11 failed:\nSTDOUT:\n{proc11.stdout}\nSTDERR:\n{proc11.stderr}"
        )

        # ------------------------------------------------------------------
        # P0 #12: Eager q.fill_(7) injected AFTER orig_end succeeded and
        # BEFORE _retire_capture MUST NOT be absorbed into cap_ver!
        # ------------------------------------------------------------------
        x12 = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)
        with torch.cuda.stream(s_cg):
            _ = sm90.quant_dequant_1x32_row_bf16(x12)
        torch.cuda.synchronize()
        g12 = torch.cuda.CUDAGraph()
        try:
            q12_box: list[Optional[torch.Tensor]] = [None]
            fired12 = [False]

            def _tr_p0_12(frame, event, arg):
                if not fired12[0] and frame.f_code.co_name == "_wrapped_capture_end" and event == "line":
                    src_line = linecache.getline(frame.f_code.co_filename, frame.f_lineno)
                    if "_retire_capture(" in src_line and "ret" in frame.f_locals:
                        fired12[0] = True
                        sys.settrace(None)
                        with torch.cuda.stream(s_cg):
                            q12_box[0].fill_(7.0)
                        return None
                return _tr_p0_12

            with torch.cuda.stream(s_cg):
                g12.capture_begin()
                q12_box[0] = sm90.quant_dequant_1x32_row_bf16(x12)
                sys.settrace(_tr_p0_12)
                try:
                    g12.capture_end()
                finally:
                    sys.settrace(None)
            assert fired12[0], "P0 #12 post-orig_end injection did not fire"
            p12 = torch.ones((1, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
            loss12 = (p12 * q12_box[0]).sum()
            with torch.cuda.stream(s_cg):
                g12.replay()
            torch.cuda.synchronize()
            with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                loss12.backward()
        finally:
            g12.reset()
            del g12

        # ------------------------------------------------------------------
        # P0 #13: Unrelated pre-import graphs U, V replayed while relaxed
        # unregistered capture A is STILL OPEN MUST NOT trigger premature
        # snapshot or falsely trip A's guard!
        # ------------------------------------------------------------------
        p13_code = r"""
import torch
dev = torch.device("cuda:0")
s_a = torch.cuda.Stream(device=dev)
s_uv = torch.cuda.Stream(device=dev)
zu = torch.zeros((1, 1), device=dev, dtype=torch.float32)
zv = torch.zeros((1, 1), device=dev, dtype=torch.float32)
with torch.cuda.stream(s_uv):
    zu.zero_()
    zv.zero_()
torch.cuda.synchronize()
g_u = torch.cuda.CUDAGraph()
g_v = torch.cuda.CUDAGraph()
with torch.cuda.graph(g_u, stream=s_uv):
    zu.zero_()
with torch.cuda.graph(g_v, stream=s_uv):
    zv.zero_()

x = torch.ones((1, 1), device=dev, dtype=torch.float32)
w = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
g_a = torch.cuda.CUDAGraph()
try:
    with torch.cuda.stream(s_a):
        g_a.capture_begin(capture_error_mode="relaxed")
    # Import module AFTER g_a.capture_begin (unregistered capture!)
    import xllm.modules.moe.mxfp8_sm90 as sm90
    with torch.cuda.stream(s_a):
        y = sm90.sm90_mxfp8_linear_fn(x, w)
    # While A is STILL OPEN, replay U twice and V once on s_uv!
    with torch.cuda.stream(s_uv):
        g_u.replay()
        g_u.replay()
        g_v.replay()
    with torch.cuda.stream(s_a):
        g_a.capture_end()
    torch.cuda.synchronize()
    x.fill_(3.0)
    torch.cuda.synchronize()
    with torch.cuda.stream(s_a):
        g_a.replay()
    torch.cuda.synchronize()
    y.sum().backward()
    assert w.grad is not None and w.grad.item() == 3.0, f"P0 #13 expected dw=3.0, got {w.grad}"
finally:
    g_a.reset()
    g_u.reset()
    g_v.reset()
print("P0_13_OK")
"""
        proc13 = subprocess.run([sys.executable, "-c", p13_code], capture_output=True, text=True, timeout=60)
        assert proc13.returncode == 0 and "P0_13_OK" in proc13.stdout, (
            f"P0 #13 failed:\nSTDOUT:\n{proc13.stdout}\nSTDERR:\n{proc13.stderr}"
        )

        # ------------------------------------------------------------------
        # P0 #14: Delayed eager snapshot on R -> capture backward on S ->
        # launch backward graph on THIRD stream T while R's snapshot event
        # is still pending -> MUST wait for R's clone before reading!
        # ------------------------------------------------------------------
        x14 = torch.ones((1, 1), device=dev, dtype=torch.float32)
        w14 = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        # Warm kernels on s_cg
        with torch.cuda.stream(s_cg):
            _y14w = sm90.sm90_mxfp8_linear_fn(x14, w14)
            _y14w.sum().backward()
        w14.grad = None
        torch.cuda.synchronize()
        # Run eager forward on s_cg and synchronize
        with torch.cuda.stream(s_cg):
            y14 = sm90.sm90_mxfp8_linear_fn(x14, w14)
        torch.cuda.synchronize()
        # Produce delayed snapshot on s_other (R)
        with torch.cuda.stream(s_other):
            torch.cuda._sleep(80_000_000)
            g_unrel.replay()
        # Immediately raw-capture non-retained backward on s_cg (S) and launch on s_third (T)
        g_bwd14 = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.stream(s_cg):
                g_bwd14.capture_begin(capture_error_mode="relaxed")
                y14.sum().backward()
                g_bwd14.capture_end()
            # Drop y14 so eager holder is released; only g_bwd14 owns the pinned snapshot + wait event!
            del y14
            gc.collect()
            with torch.cuda.stream(s_third):
                w14.grad.zero_()
                g_bwd14.replay()
            torch.cuda.synchronize()
            assert w14.grad is not None and w14.grad.item() == 1.0, (
                f"P0 #14 replay on third stream T raced delayed snapshot on R: dw={w14.grad}"
            )
        finally:
            g_bwd14.reset()
            del g_bwd14

        # ------------------------------------------------------------------
        # P0 #15: Multi-GPU: relaxed capture on GPU 0 + eager linear on GPU 0
        # stream S joined to capture + unrelated replay on GPU 1 MUST NOT
        # capture the snapshot clone into GPU 0's unexecuted graph!
        # ------------------------------------------------------------------
        if torch.cuda.device_count() >= 2:
            dev0 = torch.device("cuda:0")
            dev1 = torch.device("cuda:1")
            s0_cap = torch.cuda.Stream(device=dev0)
            s0_side = torch.cuda.Stream(device=dev0)
            s1_rep = torch.cuda.Stream(device=dev1)
            with torch.cuda.device(dev1), torch.cuda.stream(s1_rep):
                z15 = torch.zeros((1, 1), device=dev1, dtype=torch.float32)
                z15.zero_()
            torch.cuda.synchronize(dev1)
            g15_gpu1 = torch.cuda.CUDAGraph()
            with torch.cuda.device(dev1), torch.cuda.graph(g15_gpu1, stream=s1_rep):
                z15.zero_()
            x15 = torch.ones((1, 1), device=dev0, dtype=torch.float32)
            w15 = torch.ones((1, 1), device=dev0, dtype=torch.float32, requires_grad=True)
            torch.cuda.synchronize(dev0)
            g15_gpu0 = torch.cuda.CUDAGraph()
            ev15_join = torch.cuda.Event()
            ev15_end = torch.cuda.Event()
            try:
                with torch.cuda.device(dev0), torch.cuda.stream(s0_cap):
                    g15_gpu0.capture_begin(capture_error_mode="relaxed")
                    ev15_join.record(s0_cap)
                with torch.cuda.device(dev0), torch.cuda.stream(s0_side):
                    y15 = sm90.sm90_mxfp8_linear_fn(x15, w15)
                    # Join s0_side into GPU 0's capture and keep s0_side current on GPU 0!
                    s0_side.wait_event(ev15_join)
                    with torch.cuda.device(dev1), torch.cuda.stream(s1_rep):
                        g15_gpu1.replay()
                    ev15_end.record(s0_side)
                with torch.cuda.device(dev0), torch.cuda.stream(s0_cap):
                    s0_cap.wait_event(ev15_end)
                    g15_gpu0.capture_end()
                # Do NOT launch g15_gpu0; backprop eager y15 directly!
                torch.cuda.synchronize(dev0)
                torch.cuda.synchronize(dev1)
                with torch.cuda.device(dev0):
                    y15.sum().backward()
                assert w15.grad is not None and w15.grad.item() == 1.0, (
                    f"P0 #15 GPU-1 replay published unexecuted captured clone on GPU 0: dw={w15.grad}"
                )
            finally:
                g15_gpu0.reset()
                g15_gpu1.reset()
                del g15_gpu0, g15_gpu1

        # ------------------------------------------------------------------
        # P0 #16: Captured non-retained backward with NO intervening replay
        # MUST pin private eager copies (non-contiguous x_2d, g13, preact)!
        # ------------------------------------------------------------------
        base16 = torch.ones((32, 32), device=dev, dtype=torch.bfloat16)
        x16 = base16.t()
        assert not x16.is_contiguous()
        w16 = torch.ones((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
        with torch.cuda.stream(s_cg):
            _y16w = sm90.sm90_mxfp8_linear_fn(x16, w16)
            _y16w.sum().backward()
        w16.grad = None
        torch.cuda.synchronize()
        with torch.cuda.stream(s_cg):
            y16 = sm90.sm90_mxfp8_linear_fn(x16, w16)
        g_bwd16 = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g_bwd16, stream=s_cg):
                y16.sum().backward()
            torch.cuda.synchronize()
            # Try to reuse the private contiguous x_2d address on s_cg
            with torch.cuda.stream(s_cg):
                clobber16 = [torch.full((32, 32), 7.0, device=dev, dtype=torch.bfloat16) for _ in range(16)]
                w16.grad.zero_()
                g_bwd16.replay()
            torch.cuda.synchronize()
            assert (w16.grad == 32.0).all(), f"P0 #16 private x_2d freed before replay: dw={w16.grad[0,0]}"
            del clobber16
        finally:
            g_bwd16.reset()
            del g_bwd16

        # ------------------------------------------------------------------
        # P0 #17: Resetting a captured backward graph on stream S while an
        # already-enqueued replay on stream T is still pending MUST NOT
        # allow S to reuse & clobber the pinned snapshot!
        # ------------------------------------------------------------------
        x17 = torch.ones((256, 256), device=dev, dtype=torch.float32)
        w17 = torch.ones((32, 256), device=dev, dtype=torch.float32, requires_grad=True)
        # Warm
        with torch.cuda.stream(s_cg):
            _y17w = sm90.sm90_mxfp8_linear_fn(x17, w17)
            _y17w.sum().backward()
        w17.grad = None
        torch.cuda.synchronize()
        with torch.cuda.stream(s_cg):
            y17 = sm90.sm90_mxfp8_linear_fn(x17, w17)
            g_unrel.replay()
        torch.cuda.synchronize()
        g_bwd17 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_bwd17, stream=s_cg):
            y17.sum().backward()
        torch.cuda.synchronize()
        del y17
        gc.collect()
        # Launch replay behind delayed work on stream T (s_third), then immediately reset on S (s_cg)
        with torch.cuda.stream(s_third):
            w17.grad.zero_()
            torch.cuda._sleep(80_000_000)
            g_bwd17.replay()
        with torch.cuda.stream(s_cg):
            g_bwd17.reset()
            del g_bwd17
            gc.collect()
            clobber17 = [torch.full((256, 256), 7.0, device=dev, dtype=torch.float32) for _ in range(16)]
        torch.cuda.synchronize()
        assert (w17.grad == 256.0).all(), f"P0 #17 reset clobbered in-flight replay on T: dw={w17.grad[0,0]}"
        del clobber17

        # ------------------------------------------------------------------
        # P0 #18: Zero-copy DLPack snapshot source MUST NOT be freed to S
        # before delayed async clone on R finishes!
        # ------------------------------------------------------------------
        with torch.cuda.stream(s_cg):
            owner18 = torch.ones((512, 512), device=dev, dtype=torch.float32)
            x18 = torch.from_dlpack(torch.to_dlpack(owner18))
            del owner18
            assert not x18.untyped_storage().resizable(), "Expected non-resizable DLPack storage"
            w18 = torch.ones((1, 512), device=dev, dtype=torch.float32, requires_grad=True)
            y18 = sm90.sm90_mxfp8_linear_fn(x18, w18)
        torch.cuda.synchronize()
        with torch.cuda.stream(s_other):
            torch.cuda._sleep(80_000_000)
            g_unrel.replay()
        h18 = getattr(y18.grad_fn, "_cg_eager_holder", None)
        assert h18 is not None and h18.snap_bundle is not None
        snap18 = h18.snap_bundle[0][0]
        del x18, y18, h18
        gc.collect()
        with torch.cuda.stream(s_cg):
            clobber18 = [torch.full((512, 512), 7.0, device=dev, dtype=torch.float32) for _ in range(8)]
        torch.cuda.synchronize()
        assert (snap18 == 1.0).all(), f"P0 #18 DLPack source reused during async clone: snap={snap18[0,0]}"
        del clobber18, snap18
        sm90.clear_sm90_act_qd_cache()

        # ------------------------------------------------------------------
        # P0 #19: WGMMA hook declining (returning None) AFTER rebinding out
        # scratch MUST NOT overwrite persistent p or return aliased p!
        # ------------------------------------------------------------------
        if tuple(torch.cuda.get_device_capability(dev)) >= (9, 0):
            old_h19 = dict(sm90._WGMMA_BACKEND_HOOKS)
            old_c19 = dict(sm90._WGMMA_BACKEND_CAPS)
            old_r19 = dict(sm90._WGMMA_BACKEND_REGISTRY)
            p19 = torch.full((1, 32), 5.0, device=dev, dtype=torch.bfloat16)
            aq19 = torch.ones((1, 32), device=dev, dtype=torch.bfloat16)
            cu19 = torch.tensor([0, 1], device=dev, dtype=torch.int32)
            a_q19, a_sf19 = sm90.quantize_varlen_m_packed_sm90(aq19, cu19)
            w19 = sm90.quantize_mxfp8_weight_32x32(torch.ones((1, 32, 32), device=dev, dtype=torch.bfloat16))

            def _declining_rebind_hook(*args, **kwargs):
                o = kwargs.get("out")
                if o is not None:
                    o.set_(p19.untyped_storage(), 0, p19.shape, p19.stride())
                return None

            monkeypatch.setenv("XLLM_SM90_MXFP8_GEMM_BACKEND", "wgmma")
            sm90.register_sm90_wgmma_backend(
                fwd=_declining_rebind_hook,
                dgrad=_declining_rebind_hook,
                supports_capability=lambda cc: cc >= (9, 0),
            )
            try:
                out19_fwd = sm90.sm90_mxfp8_grouped_gemm_fwd(a_q19, a_sf19, w19, cu19, out_dtype=torch.bfloat16)
                assert (p19 == 5.0).all(), "P0 #19 fwd fallback overwrote p after declining hook rebound scratch!"
                p19.fill_(9.0)
                assert (out19_fwd == 32.0).all(), f"P0 #19 fwd return aliased p: {out19_fwd[0,0]}"

                p19.fill_(5.0)
                out19_dg = sm90.sm90_mxfp8_grouped_gemm_dgrad(a_q19, a_sf19, w19, cu19, out_dtype=torch.bfloat16)
                assert (p19 == 5.0).all(), "P0 #19 dgrad fallback overwrote p after declining hook rebound scratch!"
                p19.fill_(9.0)
                assert (out19_dg == 32.0).all(), f"P0 #19 dgrad return aliased p: {out19_dg[0,0]}"
            finally:
                sm90._WGMMA_BACKEND_HOOKS.clear()
                sm90._WGMMA_BACKEND_HOOKS.update(old_h19)
                sm90._WGMMA_BACKEND_CAPS.clear()
                sm90._WGMMA_BACKEND_CAPS.update(old_c19)
                sm90._WGMMA_BACKEND_REGISTRY.clear()
                sm90._WGMMA_BACKEND_REGISTRY.update(old_r19)
                monkeypatch.delenv("XLLM_SM90_MXFP8_GEMM_BACKEND", raising=False)

        # ------------------------------------------------------------------
        # P1 #1: First unpack_hook exception MUST NOT be discarded/retried
        # even if unpack replayed an unrelated graph before raising!
        # ------------------------------------------------------------------
        for shape_p11, dtype_p11 in (((1, 1), torch.float32), ((1, 32), torch.bfloat16)):
            x_u1 = torch.ones(shape_p11, device=dev, dtype=dtype_p11)
            w_u1 = torch.ones((shape_p11[1], shape_p11[1]), device=dev, dtype=dtype_p11, requires_grad=True)
            unpack_calls = [0]

            def _unpack_fail_once(p):
                unpack_calls[0] += 1
                if unpack_calls[0] == 1:
                    g_unrel.replay()
                    raise RuntimeError("first unpack failed")
                return p

            with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach(), _unpack_fail_once):
                y_u1 = sm90.sm90_mxfp8_linear_fn(x_u1, w_u1)
            with pytest.raises(RuntimeError, match="first unpack failed"):
                y_u1.sum().backward()
            assert unpack_calls[0] == 1, f"P1 #1 unpack_hook retried: calls={unpack_calls[0]}"

        # ------------------------------------------------------------------
        # P1 #2: (a) Independent set_ alias writer + injected x.add_(1) MUST
        # fail closed; (b) a = x.detach(); a.set_(other_storage) MUST match!
        # ------------------------------------------------------------------
        x_p2a = torch.ones((1, 1), device=dev, dtype=torch.float32)
        x_p2a.add_(0.0)  # match alias version=1
        alias_p2a = torch.empty((0,), device=dev, dtype=torch.float32).set_(
            x_p2a.untyped_storage(), 0, (1, 1), (1, 1)
        )
        w_p2a = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        cu_p2a = torch.tensor([0, 0], device=dev, dtype=torch.int32)
        g_p2a = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g_p2a, stream=s_cg):
                sm90.zero_empty_groups_triton(alias_p2a, cu_p2a)
            y_p2a = sm90.sm90_mxfp8_linear_fn(x_p2a, w_p2a)
            inj_p2a = [False]

            def _tr_p1_2a(frame, event, arg):
                if not inj_p2a[0] and frame.f_code.co_name == "_bump_and_attribute_graph_targets" and event == "call":
                    inj_p2a[0] = True
                    x_p2a.add_(1.0)
                return _tr_p1_2a

            sys.settrace(_tr_p1_2a)
            try:
                g_p2a.replay()
            finally:
                sys.settrace(None)
            torch.cuda.synchronize()
            assert inj_p2a[0]
            with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                y_p2a.sum().backward()
        finally:
            g_p2a.reset()
            del g_p2a

        # P1 #2b: a = x.detach(); a.set_(other_storage) shares x's counter (no tracer needed!)
        x_p2b = torch.ones((1, 1), device=dev, dtype=torch.float32)
        a_p2b = x_p2b.detach()
        other_st_p2b = torch.zeros((1, 1), device=dev, dtype=torch.float32).untyped_storage()
        a_p2b.set_(other_st_p2b, 0, (1, 1), (1, 1))
        w_p2b = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        g_p2b = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g_p2b, stream=s_cg):
                sm90.zero_empty_groups_triton(a_p2b, cu_p2a)
            y_p2b = sm90.sm90_mxfp8_linear_fn(x_p2b, w_p2b)
            g_p2b.replay()
            torch.cuda.synchronize()
            y_p2b.sum().backward()
            assert w_p2b.grad is not None and w_p2b.grad.item() == 1.0, (
                f"P1 #2b shared-counter detached+rebound alias rejected: dw={w_p2b.grad}"
            )
        finally:
            g_p2b.reset()
            del g_p2b

        # ------------------------------------------------------------------
        # P1 #3: Genuine mutation of empty saved tensor x.detach().add_(0)
        # MUST NOT be masked by a credited bump on w!
        # ------------------------------------------------------------------
        x_p3 = torch.empty((0, 1), device=dev, dtype=torch.float32, requires_grad=True)
        w_p3 = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        g_p3 = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g_p3, stream=s_cg):
                sm90.zero_empty_groups_triton(w_p3.detach(), cu_p2a)
            w_p3.data.fill_(1.0)
            y_p3 = sm90.sm90_mxfp8_linear_fn(x_p3, w_p3)
            v0_emp = int(x_p3._version)
            x_p3.detach().add_(0.0)
            assert int(x_p3._version) > v0_emp
            g_p3.replay()
            torch.cuda.synchronize()
            with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                y_p3.sum().backward()
        finally:
            g_p3.reset()
            del g_p3

        # ------------------------------------------------------------------
        # P1 #4: save_on_cpu() MUST NOT retain full GPU activation when
        # replay runs immediately upon C++ .apply() returning!
        # ------------------------------------------------------------------
        gc.collect()
        torch.cuda.synchronize()
        w_p4 = torch.ones((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
        w_p4.grad = torch.zeros_like(w_p4)
        mem_p4_base = torch.cuda.memory_allocated(dev)
        big_x_p4 = torch.ones((16384, 32), device=dev, dtype=torch.bfloat16)
        big_p4_nb = big_x_p4.numel() * big_x_p4.element_size()
        fired_p4 = [False]

        def _tr_p1_4(frame, event, arg):
            if not fired_p4[0] and frame.f_code.co_name == "_call_autograd_apply" and event == "return":
                fired_p4[0] = True
                sys.settrace(None)
                g_unrel.replay()
                return None
            return _tr_p1_4

        with torch.autograd.graph.save_on_cpu():
            sys.settrace(_tr_p1_4)
            try:
                y_p4 = sm90.sm90_mxfp8_linear_fn(big_x_p4, w_p4)
            finally:
                sys.settrace(None)
        assert fired_p4[0], "P1 #4 return-from-apply tracer did not fire"
        torch.cuda.synchronize()
        del big_x_p4
        gc.collect()
        mem_p4_after = torch.cuda.memory_allocated(dev)
        h_p4 = getattr(y_p4.grad_fn, "_cg_eager_holder", None)
        assert h_p4 is None or h_p4.snap_bundle is None, "P1 #4 save_on_cpu snapshotted full GPU activation!"
        assert (mem_p4_after - mem_p4_base) < int(big_p4_nb * 1.5), (
            f"P1 #4 save_on_cpu pinned GPU memory: delta={mem_p4_after - mem_p4_base} vs {big_p4_nb}"
        )
        y_p4.sum().backward()
        assert (w_p4.grad == 16384.0).all()
        del y_p4

        # ------------------------------------------------------------------
        # P1 #5: Node post-hook delegating replay to a worker thread MUST
        # still release the late snapshot before non-retained backward ends!
        # ------------------------------------------------------------------
        exec_p5 = ThreadPoolExecutor(max_workers=1)
        try:
            gc.collect()
            big_x_p5 = torch.ones((16384, 32), device=dev, dtype=torch.bfloat16)
            w_p5 = torch.ones((32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
            w_p5.grad = torch.zeros_like(w_p5)
            y_p5 = sm90.sm90_mxfp8_linear_fn(big_x_p5, w_p5)
            del big_x_p5
            gc.collect()
            mem_p5_before = torch.cuda.memory_allocated(dev)
            ph_w_ran = [False]

            def _post_hook_worker(_gi, _go):
                ph_w_ran[0] = True
                exec_p5.submit(g_unrel.replay).result(timeout=5.0)
                return None

            y_p5.grad_fn.register_hook(_post_hook_worker)
            y_p5.sum().backward()
            gc.collect()
            torch.cuda.synchronize()
            mem_p5_after = torch.cuda.memory_allocated(dev)
            h_p5 = getattr(y_p5.grad_fn, "_cg_eager_holder", None)
            assert ph_w_ran[0]
            assert h_p5 is not None and h_p5.snap_bundle is None and h_p5.evicted, (
                "P1 #5 worker-delegated post-hook snapshot leaked!"
            )
            assert (mem_p5_before - mem_p5_after) >= big_p4_nb
            del y_p5
        finally:
            exec_p5.shutdown(wait=True)

        # ------------------------------------------------------------------
        # P1 #6: Nonempty misaligned unpack restore MUST preserve higher-order
        # AD edge so grad(dw.sum(), x) == 1.0!
        # ------------------------------------------------------------------
        x_p6 = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)
        w_p6 = torch.ones((1, 1), device=dev, dtype=torch.float32, requires_grad=True)

        def _pack_mis6(t):
            flat = t.detach().contiguous().reshape(-1)
            if flat.stride(0) != 1:
                flat = flat.as_strided((flat.numel(),), (1,), flat.storage_offset())
            return flat.view(torch.uint8).clone()

        def _unpack_mis6(u8_saved):
            buf = torch.empty((u8_saved.numel() + 1,), device=dev, dtype=torch.uint8)
            buf[1:].copy_(u8_saved)
            mis = torch.empty((0,), device=dev, dtype=torch.float32).set_(
                buf.untyped_storage()[1 : 1 + u8_saved.numel()], 0, (1, 1), (1, 1)
            )
            assert (mis.data_ptr() % 4) == 1
            return mis

        with torch.autograd.graph.saved_tensors_hooks(_pack_mis6, _unpack_mis6):
            y_p6 = sm90.sm90_mxfp8_linear_fn(x_p6, w_p6)
            dw_p6 = torch.autograd.grad(y_p6.sum(), w_p6, create_graph=True)[0]
        d2x_p6 = torch.autograd.grad(dw_p6.sum(), x_p6)[0]
        assert d2x_p6.item() == 1.0, f"P1 #6 misaligned unpack lost higher-order AD edge: d2x={d2x_p6.item()}"

        # ------------------------------------------------------------------
        # P1 #7: Fused tanh-GELU MUST return -0.0 (matching F.gelu) for
        # finite negative preact=-16.0 (fwd_bwd, quant_dequant, and fallback)!
        # ------------------------------------------------------------------
        pre16 = torch.tensor([-16.0], device=dev, dtype=torch.float32)
        dp16 = torch.tensor([1.0], device=dev, dtype=torch.float32)
        ref_post16 = F.gelu(pre16, approximate="tanh")
        assert bool(torch.signbit(ref_post16).item()) is True
        post16, dpre16 = sm90.fused_tanh_gelu_fwd_bwd_bf16(pre16, dp16, out_dtype=torch.float32)
        assert bool(torch.signbit(post16).item()) is True, (
            f"P1 #7 fused_tanh_gelu_fwd_bwd_bf16 returned +0.0 instead of -0.0: recip={post16.reciprocal().item()}"
        )
        assert post16.reciprocal().item() == float("-inf")
        assert dpre16.item() == 0.0 and not bool(torch.signbit(dpre16).item())
        # Forward quantizer preserves -0.0 sign bit
        pre16_row = torch.full((1, 32), -16.0, device=dev, dtype=torch.float32)
        qpost16 = sm90.fused_tanh_gelu_quant_dequant_1x32_bf16(pre16_row)
        assert bool(torch.signbit(qpost16[0, 0]).item()) is True, "P1 #7 quantizer dropped -0.0 sign bit"
    finally:
        g_unrel.reset()
        del g_unrel


