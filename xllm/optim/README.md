# Optimizers

`--optim.optimizer` selects `adamw` (default) or `muon`.

## Muon on FSDP2

`xllm/optim/muon.py`. Requires `--model.ddp_backend fsdp2`, no MoE (experts are registered, not yet run) and
`--dcp_for_optimizer true` (the optimizer state is sharded like the parameters).

- **Parameters.** A module registers the weights Muon updates in its `__init__` with
  `register_muon`; they use `--optim.muon.lr`. Everything else (embedding, output layer,
  norms, biases, convolutions, the MoE router) uses AdamW with `--optim.adamw.lr`. Both groups
  follow the same LR schedule. AdamW uses `--optim.adamw.weight_decay`; the Muon matrices use
  `--optim.muon.weight_decay` (default 0.1). Attention, the FFN, MoE experts and
  shared experts register their projections; linear layers in the blocks that are not
  registered are listed in a warning when the optimizer is built.
- **Registration API.** Import `register_muon` from `xllm.optim.muon_spec`; model construction does not import the optimizer runtime. Training supports dense and MoE models (one Newton-Schulz block per expert) with any TP / expert parallelism and CP.
- **Blocks.** A registration names the axes of the weight's two dims as the forward
  rearranges them, which axes form the Newton-Schulz matrix, and the sizes of the inner axes:

  ```python
  register_muon(self.wo, tp_dim=1)                           # a linear layer: one matrix
  register_muon(self.wk, layout="(h d) m", fan_out="d", fan_in="m", d=self.head_dim, tp_dim=0, fan_out_override="h d")
  register_muon(self.wv, layout="(n h d) m", fan_out="d", fan_in="m", h=n_kv_heads, d=self.head_dim, tp_dim=1, fan_out_override="h d")
  register_muon(self, "weight2", "(n s) d", fan_out="s", fan_in="d", s=self.model_dim, tp_dim=0)
  ```

  Parentheses flatten several axes into one dim, outer first. The `fan_out` / `fan_in` axes
  (innermost in their dim) are the matrix rows / columns; every other axis indexes separate
  blocks, each orthogonalized and scaled on its own: here one block per head_dim rows of `wk`
  (each of a kv head's two softdelta keys on its own), one per value expert and kv head of the
  MoVA `wv` (a row-parallel weight, so `tp_dim=1`) and one per expert. Each dim's outermost axis is inferred from
  the global shape and cannot be given, so a tensor-parallel local count cannot slip in.
  Putting an axis in `fan_out` / `fan_in` makes it part of the matrix (`fan_out="h d"` on `wq`:
  all heads as one matrix). Setting `--optim.muon.per_head false` (default `true`) replaces
  `fan_out` with `fan_out_override` on specs that define one (merging heads on attention projections
  and MoVA `wv`; weights without an override, such as `wo`, FFN, and MoE experts, stay unchanged).
  `tp_dim` is the dim tensor parallelism splits (0 for a
  column-parallel layer, 1 for a row-parallel one, 0 for experts, None if not split); it is
  required when TP > 1 and ignored otherwise. The spec is kept on the module (FSDP2 replaces the parameter tensors);
  the optimizer resolves it once into boxes and logs one line per weight.
- **Tensor parallelism.** TP is one more way the weight is sharded, independent of the block
  layout. Each TP rank holds its TP-local weights (FSDP2 shards them over its own data-parallel
  group); a weight's `tp_dim`, passed to `register_muon` (0 for column-parallel layers, 1 for row-parallel ones,
  required when TP > 1), says which dim TP splits. Blocks
  are defined on the whole weight and each rank's region is a box of it, so a block may sit inside
  one TP rank (whole heads), be cut by TP (the whole-matrix `wo`, FFN) or straddle a TP boundary.
  The same two all-to-alls run over the plane of the dp mesh x TP group, every block is
  orthogonalized once by its owner, and update scales use the whole weight's shape. Optimizer state
  is per TP rank, like the parameters.
- **Size-free step (`--optim.muon.normed_lr`, default 0 = off).** A weight whose output goes straight into a
  norm is registered with `normed=True` (`wq` and `wk` under `--model.qknorm true`, one block per head, like
  the norm). The loss cannot see the size of such a block, only the direction of its output. With `normed_lr > 0`
  each block's direction loses its part along the block's own weight, the update is `normed_lr` x the block's RMS
  singular value x `U V^T` (a typical output turns by `normed_lr` radians whatever the block's size), and the
  block is put back at the size it had. No weight decay on these weights; `normed_lr` follows the Muon schedule.
  A block of zeros stays zero. Costs two all-reduces of one number per block.
- **Context parallelism and replicas.** Weights are replicated over context-parallel ranks (they sit on the
  replicate dim of the FSDP mesh, with any pure data-parallel replicas), and FSDP2 all-reduces the gradients
  over that dim. Each replica group therefore runs the same Muon step on the same gradients over its own
  shard group (`mesh["dp"]`); the optimizer needs nothing else for CP.
- **Mesh.** The optimizer takes the mesh from the FSDP2 parameters themselves
  (`param.device_mesh`) and works over its shard dimension.
- **Step.**
  1. Each rank updates the momentum of its own shard (`m = mu * m + g`; Nesterov off by default, `--optim.muon.nesterov`)
     and casts the update direction to bf16.
  2. A fixed plan assigns every block to one rank (the one storing most of it, then the least loaded). One
     all-to-all sends each block's pieces to its owner; meanwhile the blocks that lie whole in their owner's
     shard (heads, experts) are orthogonalized without communication, one buffer per block shape at a time.
  3. The owner stacks its blocks by shape and runs one batched
     Newton-Schulz per shape (Polar Express coefficients), then scales each block by its own shape
     (`--optim.muon.scale_shape block`, default) or the whole weight's shape (`whole`):
     `0.2 * sqrt(max(rows, cols))` for `--optim.muon.adjust_lr rms_norm` (default),
     `sqrt(rows / cols)` for `spectral_norm`.
  4. A second all-to-all returns the pieces; each rank applies
     `p = p - lr * (wd * p + update)` to its shard.
- **Checkpoints.** Momentum and AdamW moments are DTensors like the parameters, so DCP
  reshards them if the mesh changes; the block plan is rebuilt from the global shapes.
- **Resume.** `state_dict()` includes momentum, moments and algorithm hyperparameters in
  the parameter groups. `load_state_dict()` restores checkpoint values. The training
  entry point explicitly reapplies the configured hyperparameters via
  `restore_optimizer_config`; the scheduler keeps its position and uses configured base
  LRs, including on the first resumed step. Loading a base model with optimizer state
  uses the new schedule's initial LR. Standalone AdamW without roles retains upstream's resume policy.
- **Missing gradients.** `grad=None` skips momentum, parameter updates and weight decay;
  an actual zero gradient still updates state. The fixed collective sequence is preserved.

```bash
--optim.optimizer muon --optim.muon.lr 1e-3 --optim.adamw.lr 2e-3 \
--dcp_for_optimizer true
```
