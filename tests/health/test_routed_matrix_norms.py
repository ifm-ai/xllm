"""Weight and gradient norms of MoE / MoVA layers: one norm per routed expert, shared expert and value.

Ported from xllm-lab #262. The first tests check the packed-slice reductions directly; the synthetic
FSDP1 test checks expert ownership across tensor-parallel ranks; the real-model tests check every logged
norm of tiny MoE and MoVA Transformers, sharded with FSDP1 and FSDP2, against the unsharded matrices.
"""
import copy
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

import tests.health.helpers  # noqa: F401  (installs the CPU stubs before any xllm import)
import xllm.distributed.initialize as parallel_state
import xllm.metrics.health as health
from tests.health.helpers import MODEL_MATRICES, TOKENS, logged_metrics, shard, tiny_transformer
from xllm.metrics.health import HealthMetricCollector, _matrix_metric_path, _matrix_parameter_paths
from xllm.metrics.matrix_norms import (
    MatrixSlice, _partition_offsets, flat_slice_squared_l2, matrix_slices, packed_squared_l2,
)


# --------------------------------------------------------------------------------------------------
# Packed-slice reductions

def partitioned_squared_l2(local, selections, offsets):
    """One packed matrix through the reduction the collector runs on all of them together."""
    boundaries = torch.tensor(_partition_offsets(local, selections, offsets))
    return packed_squared_l2([local], [selections[0].dim], boundaries)


@pytest.mark.parametrize("dim", [0, 1])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_packed_norms_match_individual_slices_for_every_shard_boundary(dim, dtype):
    matrix = (torch.arange(35).reshape(5, 7) / 11).to(dtype)
    width = matrix.shape[dim]
    selections = [MatrixSlice(str(i), dim, i, i + 1) for i in range(width)]
    # Empty global expert IDs can precede/follow this TP rank's owned experts.
    selections = [MatrixSlice("unowned_before", dim, 0, 0), *selections,
                  MatrixSlice("unowned_after", dim, 0, 0)]
    for start in range(width + 1):
        for stop in range(start, width + 1):
            local = matrix.narrow(dim, start, stop - start)
            offsets = (start, 0) if dim == 0 else (0, start)
            actual = partitioned_squared_l2(local, selections, offsets)
            expected = []
            for selection in selections:
                left = min(max(selection.start - start, 0), local.shape[dim])
                right = min(max(selection.stop - start, 0), local.shape[dim])
                values = local.narrow(dim, left, right - left)
                expected.append(values.float().square().sum())
            torch.testing.assert_close(actual, torch.stack(expected), rtol=1e-5, atol=1e-6)


def test_packed_norms_reject_overlapping_or_incomplete_partitions():
    matrix = torch.ones(4, 3)
    for bounds in ([(0, 3), (2, 4)], [(0, 1), (2, 4)], [(0, 3)]):
        selections = [MatrixSlice(str(i), 0, start, stop) for i, (start, stop) in enumerate(bounds)]
        with pytest.raises(RuntimeError, match="partition|cover"):
            partitioned_squared_l2(matrix, selections, (0, 0))


@pytest.mark.parametrize("dim", [0, 1])
def test_flat_fragments_intersect_rows_and_columns(dim):
    matrix = torch.arange(35, dtype=torch.float32).view(5, 7)
    selection = MatrixSlice("test", dim, 1, 3)
    expected = matrix[1:3] if dim == 0 else matrix[:, 1:3]
    # Every possible split includes cuts inside rows and empty end shards.
    for split in range(matrix.numel() + 1):
        flat = matrix.flatten()
        actual = flat_slice_squared_l2(flat[:split], 0, matrix.shape, selection)
        actual += flat_slice_squared_l2(flat[split:], split, matrix.shape, selection)
        torch.testing.assert_close(actual, expected.square().sum())


# --------------------------------------------------------------------------------------------------
# Synthetic FSDP1 shards over tensor-parallel, context-parallel and replicated ranks


def routed_layer(tp_rank, mova):
    moe = SimpleNamespace(n_experts=4, n_local_experts=2, expert_start_idx=2 * tp_rank, n_shared_experts=2)
    layer = SimpleNamespace(layer_id=0, moe=moe)
    attention_name = "mova" if mova else "attention"
    setattr(layer, attention_name, SimpleNamespace(wr=object(), **({"n_values": 3} if mova else {})))
    shapes = {f"{attention_name}.w{letter}.weight": (4, 4) for letter in "qko"}
    shapes.update({
        f"{attention_name}.wv.weight": (6, 4) if mova else (4, 4),
        f"{attention_name}.wr.weight": (4, 4),
        "moe.router.weight": (4, 4),
        "moe.experts.weight1": (6, 4),
        "moe.experts.weight2": (8, 3),
        "moe.experts.weight3": (6, 4),
        "moe.fc1.weight": (6, 4),
        "moe.fc2.weight": (4, 6),
        "moe.fc3.weight": (6, 4),
    })
    if mova:
        shapes["mova.router.weight"] = (3, 4)
    weights = {
        name: torch.arange(1, 1 + rows * columns, dtype=torch.float32).reshape(rows, columns) + tp_rank
        for name, (rows, columns) in shapes.items()
    }
    return layer, weights


def flat_handle(layer, weights, shard_rank, shards):
    full = torch.cat([weight.flatten() for weight in weights.values()])
    width = (full.numel() + shards - 1) // shards
    start, end = shard_rank * width, min((shard_rank + 1) * width, full.numel())
    local = full[start:end]
    infos, offset = [], 0
    for weight in weights.values():
        left, right = max(start, offset), min(end, offset + weight.numel())
        infos.append(SimpleNamespace(
            in_shard=right > left, offset_in_shard=max(left - start, 0),
            numel_in_shard=max(right - left, 0), intra_param_start_idx=max(left - offset, 0),
        ))
        offset += weight.numel()
    return SimpleNamespace(_fully_sharded_module=layer, flat_param=SimpleNamespace(
        _fqns=list(weights), _shapes=[weight.shape for weight in weights.values()],
        _shard_param_infos=infos, _local_shard=local, grad=2 * local,
    ))


@pytest.mark.parametrize("mova", [False, True])
def test_expert_ids_and_norms_survive_fsdp_tp_cp_and_replication(mova):
    actual, expected = {}, {}
    for tp_rank in range(2):
        layer, weights = routed_layer(tp_rank, mova)
        paths = _matrix_parameter_paths(layer, list(weights))
        for name, weight in weights.items():
            dense_path = _matrix_metric_path(0, name, paths)
            for selection in matrix_slices(layer, 0, name, weight.shape, dense_path):
                selected = weight if selection.dim is None else weight.narrow(
                    selection.dim, selection.start, selection.stop - selection.start)
                expected[selection.path] = expected.get(selection.path, 0) + selected.square().sum()
        # The LM head shares its flat parameter with the final norm gain, which is not logged.
        embedding = {"weight": torch.arange(1., 23.).reshape(11, 2) + tp_rank}
        head = {"final_norm.weight": torch.ones(14), "output.weight": torch.arange(1., 25.).reshape(6, 4) - 3 * tp_rank}
        for path, matrix in (("embedding", embedding["weight"]), ("lm_head", head["output.weight"])):
            expected[path] = expected.get(path, 0) + matrix.square().sum()
        for shard_rank in range(3):
            for replica in range(4):
                units = ((None, embedding), (layer, weights), (None, head))
                handles = [flat_handle(module, matrices, shard_rank, 3) for module, matrices in units]
                model = SimpleNamespace(
                    _all_handles=handles,
                    embed=SimpleNamespace(_handle=handles[0]), output=SimpleNamespace(_handle=handles[2]),
                    world_size=3, data_parallel_world_size=6, context_parallel_world_size=2,
                )
                collector = HealthMetricCollector(True, 1, 1, enable_weight_norms=True, enable_gradient_norms=True)
                collector.begin_step(1)
                collector.record_matrix_norms(model, gradient_scale=2)
                for names, squares, _ in collector.matrix_norm_blocks:
                    for name, value in zip(names, squares):
                        actual[name] = actual.get(name, 0) + value
    for family in ("weight_norms", "gradient_norms"):
        for path, value in expected.items():
            torch.testing.assert_close(actual[f"{family}/{path}/l2"], value)
        # Expert 2 belongs to TP rank 1, not rank 0's local expert 0.
        _, tp1_weights = routed_layer(1, mova)
        torch.testing.assert_close(
            actual[f"{family}/layer_000/moe/experts/expert_002/gate_proj/l2"],
            tp1_weights["moe.experts.weight1"][:3].square().sum(),
        )
    assert len(actual) == 2 * len(expected)


def test_a_parameter_is_logged_only_under_its_whole_name():
    # A name that only ends like a logged one is another parameter: a second weight, a norm inside the embedding.
    paths = (("weight", "embedding"),)
    assert [_matrix_metric_path("embed", fqn, paths) for fqn in ("weight", "pos_weight", "norm.weight")] == [
        "embedding", None, None,
    ]
    layer, gate = SimpleNamespace(attention=SimpleNamespace()), ("attention.wr.weight", "attention/output_gate")
    assert gate in _matrix_parameter_paths(layer, ["attention.wr.weight"])
    assert gate not in _matrix_parameter_paths(layer, ["cross_attention.wr.weight"])


@pytest.mark.parametrize("name", ["embed", "output"])
@pytest.mark.parametrize("unit", [None, SimpleNamespace(), SimpleNamespace(_handle=None)],
                         ids=["no such attribute", "not wrapped", "wrapped without parameters"])
def test_fsdp1_refuses_an_embedding_or_lm_head_that_is_not_a_unit_of_its_own(name, unit):
    model = SimpleNamespace(
        _all_handles=[], embed=SimpleNamespace(_handle=object()), output=SimpleNamespace(_handle=object()),
        world_size=1, data_parallel_world_size=1, context_parallel_world_size=1,
    )
    if unit is None:
        delattr(model, name)
    else:
        setattr(model, name, unit)
    collector = HealthMetricCollector(True, 1, 1, enable_weight_norms=True)
    collector.begin_step(1)

    with pytest.raises(RuntimeError, match=f"FSDP1 handle of model.{name} is unavailable for matrix norms"):
        collector.record_matrix_norms(model)


# --------------------------------------------------------------------------------------------------
# Real tiny MoE / MoVA Transformers, sharded with FSDP1 and FSDP2

MOE = dict(num_experts=4, num_activated_experts=2, expert_inter_dim=8, num_dense_layers=1)
CONFIGS = {
    "moe": MOE,
    "moe_shared": MOE | dict(num_shared_experts=2),
    "moe_gate": MOE | dict(apply_attn_gate=True),
    "mova": MOE | dict(num_values=4, num_activated_values=2),
    "mova_shared_gate": MOE | dict(num_values=4, num_activated_values=2, num_shared_experts=1,
                                   apply_attn_gate=True),
}


@pytest.fixture
def routed_group(single_process_group, monkeypatch):
    # The router's backward all-reduces its loads over this group.
    monkeypatch.setattr(parallel_state, "_HYBRID_SHARD_DATA_PARALLEL_GROUP", dist.group.WORLD)
    monkeypatch.setattr(parallel_state, "_HYBRID_SHARD_DATA_PARALLEL_WORLD_SIZE", 1)


def reference_matrices(layer, layer_idx, use_grad):
    """Every logged matrix of one unsharded layer, sliced by hand (independently of matrix_slices)."""
    get = (lambda p: p.grad) if use_grad else (lambda p: p.detach())
    prefix = f"layer_{layer_idx:03d}"
    out = {}
    attention = getattr(layer, "mova", None) or layer.attention
    for letter, name in zip("qko", ("q_proj", "k_proj", "o_proj")):
        out[f"{prefix}/attention/{name}"] = get(getattr(attention, f"w{letter}").weight)
    if attention.wr is not None:
        out[f"{prefix}/attention/output_gate"] = get(attention.wr.weight)
    if hasattr(layer, "mova"):
        for i, value in enumerate(get(attention.wv.weight).chunk(attention.n_values, 0)):
            out[f"{prefix}/mova/values/value_{i:03d}/v_proj"] = value
        out[f"{prefix}/mova/router"] = get(attention.router.weight)
    else:
        out[f"{prefix}/attention/v_proj"] = get(attention.wv.weight)
    moe = getattr(layer, "moe", None)
    if moe is None:
        for fc, name in (("fc1", "gate_proj"), ("fc3", "up_proj"), ("fc2", "down_proj")):
            out[f"{prefix}/mlp/{name}"] = get(getattr(layer.nffn, fc).weight)
        return out
    out[f"{prefix}/moe/router"] = get(moe.router.weight)
    for weight, name in (("weight1", "gate_proj"), ("weight2", "down_proj"), ("weight3", "up_proj")):
        packed = get(getattr(moe.experts, weight))
        for e, expert in enumerate(packed.chunk(moe.n_experts, 0)):
            out[f"{prefix}/moe/experts/expert_{e:03d}/{name}"] = expert
    if moe.n_shared_experts:
        for fc, name, dim in (("fc1", "gate_proj", 0), ("fc3", "up_proj", 0), ("fc2", "down_proj", 1)):
            packed = get(getattr(moe, fc).weight)
            for e, expert in enumerate(packed.chunk(moe.n_shared_experts, dim)):
                out[f"{prefix}/moe/shared_experts/expert_{e:03d}/{name}"] = expert
    return out


def expected_norms(model, family, use_grad, scale=1.0):
    return {
        f"{family}/{path}/l2": matrix.float().norm().item() * scale
        for i, layer in enumerate(model.layers)
        for path, matrix in reference_matrices(layer, i, use_grad).items()
    } | {
        f"{family}/{path}/l2": (matrix.grad if use_grad else matrix.detach()).norm().item() * scale
        for path, matrix in ((path, model.get_parameter(fqn)) for path, fqn in MODEL_MATRICES.items())
    }


def only(metrics, family):
    return {name: value for name, value in metrics.items() if name.startswith(f"{family}/")}


@pytest.mark.usefixtures("routed_group")
@pytest.mark.parametrize("backend", ["fsdp1", "fsdp2"])
@pytest.mark.parametrize("config", CONFIGS)
def test_routed_weight_norms_match_unsharded_matrices(backend, config):
    model = tiny_transformer(3, ddp_backend=backend, **CONFIGS[config])
    with torch.no_grad():
        # Distinct values per expert, so a swapped or mis-sliced expert changes the norm.
        for i, p in enumerate(model.parameters()):
            p.copy_(torch.randn_like(p) * (1 + 0.1 * i))
    expected = expected_norms(model, "weight_norms", use_grad=False)

    logged = only(logged_metrics(shard(model, backend), enable_weight_norms=True), "weight_norms")

    # approx on a dict also requires the same keys: exactly the embedding, the LM head and the decoder-layer matrices.
    assert logged == pytest.approx(expected, rel=1e-5)


SCALES = {"unscaled": (1.0, 1.0), "loss_scaled_and_unscaled": (4.0, 4.0), "fraction": (1.0, 0.5)}
# Every config unscaled; the scale handling is shared code (also covered by test_gradient_norms.py), so the
# other scales run on one config.
CONFIG_SCALES = [(config, "unscaled") for config in CONFIGS] + [
    ("mova_shared_gate", scales) for scales in SCALES if scales != "unscaled"
]


@pytest.mark.usefixtures("routed_group")
@pytest.mark.parametrize("backend", ["fsdp1", "fsdp2"])
@pytest.mark.parametrize("config,scales", CONFIG_SCALES)
def test_routed_gradient_norms_match_unsharded_gradients(backend, config, scales):
    loss_scale, gradient_scale = SCALES[scales]
    model = tiny_transformer(3, ddp_backend=backend, **CONFIGS[config])
    reference = copy.deepcopy(model)
    logits, _, _ = reference.eval()(TOKENS, multi_segments=False)
    logits.float().square().mean().backward()
    expected = expected_norms(reference, "gradient_norms", use_grad=True, scale=loss_scale / gradient_scale)
    assert any(value > 0 for name, value in expected.items() if "/experts/" in name)

    logged = only(logged_metrics(
        shard(model, backend), loss_scale=loss_scale, gradient_scale=gradient_scale,
        enable_gradient_norms=True,
    ), "gradient_norms")

    assert logged == pytest.approx(expected, rel=1e-4, abs=1e-7)


@pytest.mark.usefixtures("routed_group")
@pytest.mark.parametrize("backend", ["fsdp1", "fsdp2"])
def test_routed_weight_and_gradient_norms_together_log_what_each_logs_alone(backend):
    def run(**flags):
        model = tiny_transformer(3, ddp_backend=backend, **CONFIGS["mova_shared_gate"])
        return logged_metrics(shard(model, backend), loss_scale=2.0, **flags)

    both = run(enable_weight_norms=True, enable_gradient_norms=True)
    weights = only(run(enable_weight_norms=True), "weight_norms")
    gradients = only(run(enable_gradient_norms=True), "gradient_norms")

    assert only(both, "weight_norms") == pytest.approx(weights, rel=1e-6)
    assert only(both, "gradient_norms") == pytest.approx(gradients, rel=1e-6)
    # The embedding and the LM head, then 3 layers: 1 dense (4 attention + gate + 3 MLP), 2 MoVA (3 attention + gate
    # + 4 values + value router + MoE router + 3 x (4 routed + 1 shared) experts).
    assert len(weights) == len(gradients) == 2 + 8 + 2 * (3 + 1 + 4 + 1 + 1 + 3 * 5)


@pytest.mark.usefixtures("routed_group")
def test_a_later_step_logs_the_weights_and_gradients_of_that_step():
    # FSDP2 resolves how its parameters reduce together on the first sampled step, and reuses that afterwards.
    flags = dict(enable_weight_norms=True, enable_gradient_norms=True)
    model = shard(tiny_transformer(3, ddp_backend="fsdp2", **CONFIGS["mova_shared_gate"]), "fsdp2")
    collector = HealthMetricCollector(enabled=True, freq=1, num_layers=3, **flags)
    first = logged_metrics(model, loss_scale=1.0, collector=collector)
    with torch.no_grad():
        for i, p in enumerate(model.parameters()):
            p.mul_(1.5 + 0.1 * i)
    model.zero_grad()

    later = logged_metrics(model, loss_scale=3.0, gradient_scale=2.0, collector=collector)

    model.zero_grad()
    resolved_again = logged_metrics(model, loss_scale=3.0, gradient_scale=2.0, **flags)
    for family in ("weight_norms", "gradient_norms"):
        assert only(later, family) == only(resolved_again, family)
        assert all(later[name] != value for name, value in only(first, family).items() if value > 0)


@pytest.mark.usefixtures("routed_group")
def test_fsdp2_refuses_a_packed_shard_whose_length_changed_after_the_first_sampled_step():
    model = shard(tiny_transformer(3, ddp_backend="fsdp2", **CONFIGS["mova_shared_gate"]), "fsdp2")
    collector = HealthMetricCollector(enabled=True, freq=1, num_layers=3, enable_weight_norms=True)
    logged_metrics(model, loss_scale=1.0, collector=collector)
    plan = collector.fsdp2_matrix_norms
    lengths = plan.packed_lengths[:-2] + [plan.packed_lengths[-2] + 1, plan.packed_lengths[-1] - 1]  # same total
    collector.fsdp2_matrix_norms = plan._replace(packed_lengths=lengths)

    with pytest.raises(RuntimeError, match="FSDP2 shards changed"):
        logged_metrics(model, loss_scale=1.0, collector=collector)


@pytest.mark.usefixtures("routed_group")
def test_fsdp2_values_that_several_ranks_hold_count_once(monkeypatch):
    # A mesh dimension that replicates a parameter makes every replica add the same squared l2. One process cannot
    # build such a mesh, so each DTensor here claims its holders: three if it packs experts or values, else two.
    def run():
        model = shard(tiny_transformer(3, ddp_backend="fsdp2", **CONFIGS["mova_shared_gate"]), "fsdp2")
        return logged_metrics(model, loss_scale=1.0, enable_weight_norms=True, enable_gradient_norms=True)

    counted_once = run()
    monkeypatch.setattr(health, "_dtensor_replica_count", lambda x, packed: 3 if packed else 2)

    shared = run()

    for family in ("weight_norms", "gradient_norms"):
        assert only(shared, family) == pytest.approx({
            name: value / (3 if "/expert_" in name or "/value_" in name else 2) ** 0.5
            for name, value in only(counted_once, family).items()
        }, rel=1e-6)
        assert any(value > 0 for value in only(shared, family).values())


def test_replicating_mesh_dimensions_multiply_the_holders_of_a_dtensor():
    from torch.distributed.tensor import Replicate, Shard

    def dtensor(*placements):
        return SimpleNamespace(placements=placements, device_mesh=SimpleNamespace(size=lambda dim: (2, 3, 4)[dim]))

    assert health._dtensor_replica_count(dtensor(Shard(0)), packed=True) == 1
    assert health._dtensor_replica_count(dtensor(Replicate(), Shard(0)), packed=True) == 2
    assert health._dtensor_replica_count(dtensor(Replicate(), Shard(0), Replicate()), packed=False) == 8
    with pytest.raises(RuntimeError, match="Unsupported DTensor placement"):
        health._dtensor_replica_count(dtensor(object()), packed=False)
