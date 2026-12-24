# Identity hyper-connections (iHC)

## Configuration

Set the following fields on a model with FSDP2.

```python
residual_func = "ihc"
residual_stream_width = 4
residual_heads = 4
hc_backend = "triton"
fused_block = True
recompute_stream = 1
```

`residual_func` selects the algorithm. `hc_backend` selects its operators.
`fused_block` controls training execution. `recompute_stream` controls what a
fused block saves: the streams every k layers, or with -1 none of them.

| Execution | Operators | Saved residual activations |
| --- | --- | --- |
| Ordinary blocks | `torch` or `triton` | Module autograd retains inputs. Optional layerwise checkpointing. |
| Fused, `recompute_stream = k` | `triton` | Per-update outputs and gates, plus the streams every k layers. |
| Fused, `recompute_stream = -1` | `triton` | Per-update outputs and gates, plus one final pair of streams. |

The ordinary path covers all nine existing block types. Fused training covers
MHA + FFN, MHA + MoE, MoVA + MoE, and GCA + FFN. Hybrid models can interleave
dense Gekko and full attention layers. Fused iHC requires softmax attention,
no QKV convolution in full attention, no Gekko AWM gate, and no layerwise
checkpointing. The usual backend restrictions of each block still apply.

`residual_heads` sets the number of independent iHC heads. It must be a
positive divisor of `model_dim` and is independent of attention heads.
Muon updates one projection per head. Each read has `32D + 10H` parameters.

The embedding repeats each vector into four streams. The output layer sums
them. In between, every attention and every FFN or MoE reads its input from the
streams and writes its output to them. Evaluation always uses the ordinary
modules.

```python
h, ctx = self.res_read(streams)
y = f(h)
streams = self.res_write(y, ctx)
```

Base and Ortho use the original streams as `ctx`. For iHC it is the context of
the operators below. It belongs to this call, so an interrupted forward leaves
no pending write on the module.

All three support `self.res_write(y, context=ctx)`. The embedding uses
`self.embed_stream_write(emb)` without a preceding read. Base, Ortho and Repeat
also accept the old `streams=` keyword in place of `context=`.

## Operator contract

For one token, split the last dimension of `X[4, D]` into `H` contiguous
heads of width `d = D / H`. Each head reads all four streams at its own
feature positions. It has a projection `W[4d, 8]`, a bias `bias[8]` and
two scales `scale[2]`. The write owns no parameters.

The read computes the following independently for each head, with `v`
the four slices of that head flattened in stream order.

```text
r = rsqrt(mean(v²) + eps)
p = (v @ W) * r
a = sigmoid(scale[0] * p[:4] + bias[:4])
b = 2 * sigmoid(scale[1] * p[4:] + bias[4:])
h = sum_i a[i] * X_head[i]
```

Concatenate the heads and run the attention, FFN or MoE once on the
`[B, S, D]` input. Each head then writes the corresponding slice of the
output back into the same positions of all four streams.

```text
X_next_head[i] = X_head[i] + b[i] * y_head
```

The projection matrices are stacked by head into one `[4D, 8]` weight.
Bias and scale have shapes `[H, 8]` and `[H, 2]`, and the gates have shape
`[B, S, H, 4]`. For one head the operators also accept `[8]` and `[2]`
and return gates of shape `[B, S, 4]`.

For each head, with upstream gradient
`G`, the write returns `dy = sum_i b[i] * G[i]` and `db[i] = dot(G[i], y)`.
The read backward combines the direct gradient `G` with the derivatives through
`h` and `b`. It returns `dX` and gradients for the weight, bias and both scales.

The public operators in `xllm.modules.fused_ops` form a pair.

```python
h, ctx = ihc_read(streams, weight, bias, scale, eps, backend=hc_backend)
y = f(h)
streams = ihc_write(y, ctx)
```

The public pair accepts strided inputs. Direct Triton calls require contiguous
streams, parameters, gates, saved tensors and write buffers. Materialize a
feature slice before calling a raw kernel. Incoming gradients can be strided
except for `go` with `inplace=True`, which must be contiguous and writable.

`ctx` holds the streams, the write gates `b` and the backend. With Triton its
streams are a view, so the direct gradient reaches the read backward in the same
kernel as the gate contribution. PyTorch keeps the original streams.

## Tensor parallelism

Like Ortho, iHC partitions the hidden width at head boundaries. Set
`residual_heads` to a multiple of `model_parallel_size`. For example, with
`model_dim=4096`, eight residual heads and TP=4, each rank owns two heads
of width 512 across all four streams. A single residual head requires TP=1.

Each rank owns the matching projection rows, biases and scales. The read,
write and their backward passes run locally. Attention and FFN keep their
existing collectives. For per-rank storage estimates below, use the local
width and local head count. The fused Gekko block requires TP=1 for all
residual types. Use ordinary Gekko with TP.

## Residuals of the fused blocks

iHC has no fused block of its own. The four fused blocks of the base model call
two residuals where they used to add: `attn_res` around the attention, `ffn_res`
around the FFN or MoE. `build_fused_residual(cfg, layer_id)` builds them with the
block. They hold no tensors. The block passes each context from call to call and saves
what the writes return. The parameters stay in `res_read` of the ordinary modules,
which evaluation uses. The block passes them by name, `None` for Base.

```python
x, ctx = attn_res.read_fwd(streams, weight, bias, scale, state)
streams, saved = attn_res.write_fwd(attention(x), ctx)

x, ctx = attn_res.recover(saved, state)
dy, ctx = attn_res.write_bwd(d_streams, ctx)
d_streams, dweight, dbias, dscale = attn_res.read_bwd(attention_bwd(dy), ctx)
```

| Operation | Base and current fused Ortho | Fused iHC |
| --- | --- | --- |
| `read_fwd` | Return the streams | Compute the gates and `h` |
| `write_fwd` | Add `y`, save the streams | Add the gated `y`, save it with its gates |
| `recover` | Return the saved streams | Recover the streams, compute `h` from them and the saved `a` |
| `write_bwd` | Return the gradient | Compute dy and db |
| `read_bwd` | Add the skip gradient | Combine both gradient paths, compute the gate gradients |

The backward of a block first recovers the inputs of the FFN and of the attention.
This needs no gradient. From there on every residual has the same order of
computation and communication, the one of the base model.

Each training forward creates its own state. The attention write
allocates the block's output buffer. The FFN write updates it in place. Earlier
block outputs remain unchanged. Nothing may change the streams between two
blocks: the backward would recover other streams, and no check reports it. Each
graph supports one backward, from the last block to the first.
Independent outstanding forwards can be differentiated in either order.

## Replay

With `recompute_stream = k` the last block of every k saves the streams that
the first one read. Its backward repeats the 2k - 1 writes up to the last read
from the saved updates and gates, so every block gets the streams of the forward
bit for bit. For L blocks the streams take `4BSD * (ceil(L/k) + 2k - 1)` elements
at the peak of the backward. A larger k saves memory until the second term
dominates, near k = sqrt(L/2).

## Inversion and storage

With `recompute_stream = -1` the two writes of a block read the rounded stream
value and use FP32 arithmetic for the update and its rounding error.

```text
u = fp32(x) + lo + b * fp32(y)
x = round_to_stream_dtype(u)
lo = u - fp32(x)
```

The reverse update uses the saved b and y with a minus sign. FP32 operations
still round, so inversion is approximate. The final stream pair is saved once
through autograd. The first backward clones the rounded output before writing
to it.

For L blocks, B batches, S tokens, H residual heads and hidden width D,
the retained residual storage is `(2L + 4)BSD` stream-dtype elements and `4BSD + 34LBSH` FP32
elements. Each of the two updates per block retains y and 17 FP32 values
per token and head (8 logits, inverse RMS, 4 read gates and 4 write gates). The final
stream and rounding buffer have shape `[B, S, 4, D]`. This excludes weights,
the attention and feed-forward internals, and transient workspaces.

## Local verification

```bash
PYTHONPATH=. python -m pytest -q tests/test_ihc_ops.py tests/test_ihc.py tests/test_fused_residual.py tests/test_ihc_fused.py
PYTHONPATH=. torchrun --standalone --nproc_per_node=4 -m pytest -q tests/test_ihc_parallel.py
```
