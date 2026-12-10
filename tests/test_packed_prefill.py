from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from xllm.config import ModelConf
from xllm.distributed import destroy_model_parallel, initialize_model_parallel
from xllm.models.build import init_cache
from xllm.models.gekko import Gekko
from xllm.models.hybrid import HybridGekko


@pytest.fixture(scope="module")
def gpu():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    dist.init_process_group("nccl", rank=0, world_size=1, store=dist.HashStore())
    initialize_model_parallel(1, 1, 60)
    yield
    destroy_model_parallel()
    dist.destroy_process_group()


@torch.inference_mode()
@pytest.mark.parametrize("arch,model_cls", [("gekko", Gekko), ("hybrid", HybridGekko)])
def test_packed_prefill_continues_until_eos(gpu, arch, model_cls):
    torch.manual_seed(202)
    chunk = 128
    cfg = ModelConf(arch=arch, model_dim=256, num_layers=2, num_heads=4, num_kv_heads=2,
                    full_attn_layer_list="1" if arch == "hybrid" else None, ffn_hidden_dim=512,
                    vocab_size=512, chunk_size=chunk, sca_backend="swift", causal_attn_backend="swift",
                    cema_ndim=4, timenorm_num_groups=16, apply_rmsnorm=True, swiglu=True)
    tokenizer = SimpleNamespace(bos_id=1, eos_id=2, pad_id=0)
    model = model_cls(cfg, tokenizer).cuda().to(torch.bfloat16).eval()
    tokens = torch.randint(3, cfg.vocab_size, (3, 2 * chunk), device="cuda")
    # Row 0 continues across the split. Rows 1 and 2 end a document on either side.
    tokens[1, chunk - 1] = tokenizer.eos_id
    tokens[2, chunk] = tokenizer.eos_id
    tokens[2, -1] = tokenizer.eos_id

    _, _, whole = model(tokens, True, cache=init_cache(model))
    _, _, cache = model(tokens[:, :chunk], True, cache=init_cache(model))
    _, _, split = model(tokens[:, chunk:], True, cache=cache)
    expected = torch.tensor([2 * chunk, chunk, chunk - 1], device="cuda")
    # The first Gekko layer carries the number of tokens since the last document boundary.
    assert torch.equal(whole[0][0][2][0], expected)
    assert torch.equal(split[0][0][2][0], expected)
    for actual, reference in zip(split[2][:2], whole[2][:2]):
        assert torch.equal(actual, reference)

    next_token = torch.full((3, 1), 3, device="cuda")
    _, _, decoded = model(next_token, True, cache=split)
    assert torch.equal(decoded[0][0][2][0], torch.tensor([2 * chunk + 1, chunk + 1, 1], device="cuda"))
