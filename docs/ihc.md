# Identity hyper-connections (iHC)

## Configuration

Set the following fields on a model with FSDP2 and `model_parallel_size=1`.

```python
residual_func = "ihc"
residual_stream_width = 4
residual_heads = 1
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

The embedding repeats each vector into four streams. The output layer sums
them. A sublayer here means an existing attention or feed-forward computation.
The ordinary block calls `res_read(streams)` and `res_write(y, streams)` with
the same input tensor. Evaluation always uses the ordinary modules.

## Operator contract

For one token, let `X` have shape `[4, D]` and let `v` flatten it in stream order.
Each read owns a weight `W[4D, 8]`, a bias `bias[8]` and two scales `scale[2]`.
The write owns no parameters.

```text
r = rsqrt(mean(v²) + eps)
p = (v @ W) * r
a = sigmoid(scale[0] * p[:4] + bias[:4])
b = 2 * sigmoid(scale[1] * p[4:] + bias[4:])
h = sum_i a[i] * X[i]
y = sublayer(h)
X_next[i] = X[i] + b[i] * y
```

The sublayer sees a single `[B, S, D]` tensor. With upstream gradient
`G`, the write returns `dy = sum_i b[i] * G[i]` and `db[i] = dot(G[i], y)`.
The read backward combines the direct gradient `G` with the derivatives through
`h` and `b`. It returns `dX` and gradients for the weight, bias and both scales.

The public operators in `xllm.modules.fused_ops` form a pair.

```python
h, b, write_to = ihc_read(streams, weight, bias, scale, eps, backend=hc_backend)
y = sublayer(h)
streams = ihc_write(write_to, b, y, backend=hc_backend)
```

Use the same backend for both calls and pass the returned `write_to` tensor to
the write. Triton returns a view so the direct gradient reaches the read
backward in the same kernel as the gate contribution. PyTorch returns
the original streams.

## Shared fused residual API

`xllm/models/fused_blocks/residual/build.py` constructs one residual object per
block invocation. The two reads' parameters are explicit tensor arguments to
`autograd.Function.apply`. The residual returns their gradients in input order.
The block handles attention, routing, auxiliary losses, dropout, communication
and the recomputation schedule.

| Operation | Base and current fused Ortho | Fused iHC |
| --- | --- | --- |
| `read_fwd(streams, *params)` | Return streams | Compute the gates and sublayer input |
| `write_fwd(y)` | Add the update and save the input | Add the gated update and save it with its gate cache |
| `write_bwd(dstreams)` | Return the saved input and upstream gradient | Recover the streams and the sublayer input, compute dy and db |
| `read_bwd(dh)` | Add the skip gradient | Combine both gradient paths and compute gate gradients |

`early_input()` lets Base overlap normalization and communication with the
second sublayer's backward. The iHC attention input becomes available after
the FFN or MoE read gradient has consumed its recovered input. The block
then undoes the attention write. Only iHC requires this ordering.

Each training forward creates its own state. The first write in each block
allocates the block's output buffer. The second updates it in place. Earlier
block outputs remain unchanged, and the next block must receive them
unmodified. Each graph supports one backward, from the last block to the first.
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

For L blocks, B batches, S tokens and hidden width D, the retained residual
storage is `(2L + 4)BSD` stream-dtype elements and `4BSD + 34LBS` FP32
elements. Each of the two updates per block retains y and 17 FP32 values
per token (8 logits, inverse RMS, 4 read gates and 4 write gates). The final
stream and rounding buffer have shape `[B, S, 4, D]`. This excludes weights,
the attention and feed-forward internals, and transient workspaces.

## Local verification

```bash
PYTHONPATH=. python -m pytest -q tests/test_ihc.py tests/test_ihc_fused.py
PYTHONPATH=. torchrun --standalone --nproc_per_node=4 -m pytest -q tests/test_ihc_parallel.py
```
