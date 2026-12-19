"""Fused iHC integration and inversion checks on one GPU."""
from unittest import mock

import pytest
import torch

from tests.test_fused_block_grads import TOK, one_rank  # noqa: F401 (fixture)
from tests.test_ihc import (
    GEKKO, MOE, MOVA, assert_param_grads_close, conf, loss_and_grads, randomize_gates, requires_cuda
)
from xllm.models.build import build_model_fsdp2, get_model_cls
from xllm.models.fused_blocks.residual.hc import ihc
from xllm.modules.fused_ops import ihc_write_bwd
from xllm.modules.residual.hc import IdentityHyperConnectionRead
from xllm.utils import create_on_gpu

pytestmark = [requires_cuda, pytest.mark.usefixtures('one_rank')]


def build(fused_block=True, **kwargs):
    torch.manual_seed(0)
    # Most tests here are about the inversion.
    cfg = conf(**{**dict(fused_block=fused_block, recompute_stream=-1), **kwargs})
    with create_on_gpu():
        model = get_model_cls(cfg.arch)(cfg, TOK)
    model.cuda().bfloat16().train()
    for module in model.modules():
        if isinstance(module, IdentityHyperConnectionRead):
            randomize_gates(module)
    return model


def loss(model, tokens):
    lm, aux, _ = model(tokens, multi_segments=False, targets=tokens.roll(-1, 1),
                       moe_router_load_balancing_type='dot')
    lm = lm.float().mean()
    return lm if aux is None else lm + 0.1 * aux.float()


def test_dense_matches_torch_autograd():
    fused = build(recompute_stream=1)
    reference = build(fused_block=False, hc_backend='torch')
    reference.load_state_dict(fused.state_dict())
    tokens = torch.randint(3, 256, (2, 64), device='cuda')
    actual, expected = loss(fused, tokens), loss(reference, tokens)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=0)
    actual.backward()
    expected.backward()
    assert_param_grads_close(*({n: p.grad for n, p in m.named_parameters()} for m in (fused, reference)))


@pytest.mark.parametrize('kwargs', [
    {},
    dict(num_layers=5, recompute_q=True, recompute_v=True, recompute_attention=True,
         recompute_fc1_out=True, recompute_fc3_out=True),
    dict(num_layers=1, apply_rmsnorm=False, qknorm=True, apply_attn_gate=True, dropout=0.1),
    dict(MOE, num_dense_layers=1, num_shared_experts=1),
    dict(MOVA, apply_attn_gate=True),
    GEKKO,
    dict(GEKKO, full_attn_layer_list='1'),
], ids=['dense', 'recompute', 'dropout', 'moe', 'mova', 'gca', 'hybrid'])
def test_inversion_matches_saved_inputs(kwargs):
    """Identical split writes keep routing fixed. The reference saves each actual x and h."""
    model = build(**kwargs)
    tokens = torch.randint(3, 256, (2, 64), device='cuda')
    saved = []
    read_fwd = ihc.ihc_read_fwd

    def save_input(x, *args):
        h, cache = read_fwd(x, *args)
        saved.append((x.clone(), h.clone()))
        return h, cache

    def use_saved_input(go, x, a, b, y, *, lo):
        original, h = saved.pop()
        x.copy_(original)
        db, dy = ihc_write_bwd(go, b, y)
        return h, db, dy

    def run():
        torch.manual_seed(7)
        model.zero_grad(set_to_none=True)
        value = loss(model, tokens)
        value.backward()
        return value.item(), {n: p.grad for n, p in model.named_parameters() if p.grad is not None}

    actual, grads = run()
    with mock.patch.object(ihc, 'ihc_read_fwd', save_input), \
            mock.patch.object(ihc, 'ihc_sublayer_bwd', use_saved_input):
        expected, ref = run()
    assert actual == expected
    assert not saved
    assert grads.keys() == ref.keys() == {n for n, p in model.named_parameters() if p.requires_grad}
    assert sum('.res_read.' in n for n in grads) == 6 * len(model.layers)
    assert_param_grads_close(grads, ref)


@pytest.mark.parametrize('kwargs', [
    dict(num_layers=5), dict(MOE, num_layers=3, num_dense_layers=1), dict(MOVA, num_layers=3, apply_attn_gate=True),
    dict(GEKKO, num_layers=3), dict(GEKKO, num_layers=3, full_attn_layer_list='1')], ids=['dense', 'moe', 'mova', 'gca', 'hybrid'])
def test_replay_is_exact(kwargs):
    """The backward gets the same x and h as the forward, bit for bit, for every interval."""
    reads, read_fwd, sublayer_bwd = [], ihc.ihc_read_fwd, ihc.ihc_sublayer_bwd

    def record(x, *args):
        h, cache = read_fwd(x, *args)
        reads.append((x.clone(), h.clone()))
        return h, cache

    def compare(go, x, *args, **kwargs):
        h, db, dy = sublayer_bwd(go, x, *args, **kwargs)
        ref_x, ref_h = reads.pop()
        assert torch.equal(x, ref_x) and torch.equal(h, ref_h)
        return h, db, dy

    tokens = torch.randint(3, 256, (2, 512), device='cuda')
    expected = loss(build(fused_block=False, **kwargs), tokens).item()
    for interval in (1, 2, 8):
        with mock.patch.object(ihc, 'ihc_read_fwd', record), mock.patch.object(ihc, 'ihc_sublayer_bwd', compare):
            value = loss(build(recompute_stream=interval, **kwargs), tokens)
            value.backward()
        assert not reads
        assert value.item() == expected  # the forward is also the one of the modules


@pytest.mark.parametrize('interval', [-1, 2])
@pytest.mark.parametrize('order', [(0, 1), (1, 0)])
def test_independent_graphs(order, interval):
    model = build(num_layers=3, recompute_stream=interval)
    batches = torch.randint(3, 256, (2, 2, 64), device='cuda')
    params = tuple(model.parameters())
    expected = [torch.autograd.grad(loss(model, x), params) for x in batches]
    pending = [loss(model, x) for x in batches]
    for i in order:
        grads = torch.autograd.grad(pending[i], params)
        torch.testing.assert_close(grads, expected[i], atol=0, rtol=0)


@pytest.mark.parametrize('interval', [-1, 1, 2])
def test_backward_order_and_output(interval):
    model = build(num_layers=3, recompute_stream=interval)
    outputs = []

    def capture(module, args, out):
        outputs.append((out[0], out[0].detach().clone()))

    for layer in model.layers:
        layer.register_forward_hook(capture)
    value = loss(model, torch.randint(3, 256, (2, 64), device='cuda'))
    with pytest.raises(RuntimeError, match='last layer'):
        outputs[0][0].sum().backward(retain_graph=True)
    value.backward(retain_graph=True)
    for output, snapshot in outputs:
        torch.testing.assert_close(output, snapshot, rtol=0, atol=0)
    # Check the block directly. The fused LM head also uses single-use backward buffers.
    with pytest.raises(RuntimeError, match='one backward'):
        outputs[-1][0].sum().backward()


def test_saved_output_version():
    model = build()
    outputs = []
    model.layers[-1].register_forward_hook(lambda module, args, out: outputs.append(out[0]))
    value = loss(model, torch.randint(3, 256, (2, 64), device='cuda'))
    outputs[0].detach().add_(1)
    with pytest.raises(RuntimeError, match='modified by an inplace operation'):
        value.backward()


def test_fused_fsdp2():
    cfg = conf(fused_block=True, num_layers=3)
    _, tokens, expected, grads = loss_and_grads(cfg)
    torch.manual_seed(0)
    model = build_model_fsdp2(cfg, 'bf16', 1, True, True, False, TOK)
    value = loss(model, tokens)
    value.backward()
    assert value.item() == expected
    for name, param in model.named_parameters():
        torch.testing.assert_close(param.grad.to_local(), grads[name].float(), rtol=1e-6, atol=0)


def test_activation_memory_per_layer():
    """Both Base and iHC retain two model-width activations per layer. Only the gates add to the slope."""
    tokens = torch.randint(3, 256, (2, 1024), device='cuda')

    def held_per_layer(**kwargs):
        held = []
        for depth in (2, 6):
            model = build(num_layers=depth, model_dim=512, **kwargs)
            params = {p.untyped_storage().data_ptr() for p in model.parameters()}
            storages = {}
            streams = []
            finished = []

            def pack(tensor):
                storage = tensor.untyped_storage()
                ptr = storage.data_ptr()
                if tensor.is_cuda and ptr not in params:
                    # Saving several views of a tensor retains just one allocation.
                    storages[ptr] = storage.nbytes()
                    if tensor.shape == (*tokens.shape, 4, 512):
                        streams.append((len(finished), tensor.dtype))
                return tensor.detach()

            for layer in model.layers:
                layer.register_forward_hook(lambda module, args, out: finished.append(module.layer_id))
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
                value = loss(model, tokens)
            assert finished == list(range(depth))
            expected = [(depth - 1, torch.bfloat16), (depth - 1, torch.float32)]
            assert streams == (expected if model.residual_func == 'ihc' else [])
            held.append(sum(storages.values()))
            del value
        return (held[1] - held[0]) / 4

    base = held_per_layer(residual_func='base', residual_stream_width=1, residual_heads=None)
    # Two caches per block, each 8 logits, inverse RMS, and 8 gates in FP32 per token.
    gates = 2 * tokens.numel() * 17 * 4
    assert held_per_layer() - base == gates


@pytest.mark.parametrize('replace', [False, True])
def test_intermediate_output_modified(replace):
    model = build()

    def change(module, inputs, result):
        x, aux, cache = result
        if replace:
            return x.clone(), aux, cache
        x.detach().add_(1)

    model.layers[0].register_forward_hook(change)
    with pytest.raises(RuntimeError, match='unmodified output'):
        loss(model, torch.randint(3, 256, (2, 64), device='cuda'))
