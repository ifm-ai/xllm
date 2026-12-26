# Identity hyper-connections (iHC)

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
PYTHONPATH=. python -m pytest -q tests/test_ihc_ops.py
```
