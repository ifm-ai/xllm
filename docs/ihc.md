# Identity hyper-connections (iHC)

## Configuration

Set the following fields on a model with FSDP2 and `model_parallel_size=1`.

```python
residual_func = "ihc"
residual_stream_width = 4
residual_heads = 1
hc_backend = "triton"
fused_block = False
```

The nine ordinary block types support both `hc_backend="torch"` and
`hc_backend="triton"`. The Triton operators require CUDA. Layerwise
checkpointing is optional.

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

## Local verification

```bash
PYTHONPATH=. python -m pytest -q tests/test_ihc_ops.py tests/test_ihc.py tests/test_fused_residual.py
```
