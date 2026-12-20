# Reviewing and contributing to xllm

We run distributed pretraining on 100+ GPUs, where silent numerical drift or a mid-run hang burns days of cluster time and reviewer bandwidth is tight. This guide covers how to prepare and review PRs in `xllm`. A PR is most likely to get approved when it clearly improves the codebase, is small enough to read in one sitting, is safe at multi-node scale, and comes with GPU verification. Maintainers make the final call on design trade-offs.

Jump to [Opening a PR](#opening-a-pr), [How we write xllm](#how-we-write-xllm), [Reviewing a PR](#reviewing-a-pr), or [Ownership and getting unstuck](#ownership-and-getting-unstuck).

## Opening a PR

### Before you write code

Check open issues, open PRs, and the team roadmap so you aren't duplicating work already in flight. Keep `xllm` focused on core training infrastructure; experiment scripts and launcher tooling belong in `xllm-ops` or a separate repo. Talk through large feature work in an issue or team thread first. Large PRs that show up without prior discussion tend to sit stale or get closed.

### Using AI tools

You need to understand every line in your PR and be able to explain it without AI help. Write the PR description yourself, and note which AI tools you used and how much they helped. Don't open unattended autonomous-agent PRs or dump bulk AI-generated diffs into review. Maintainer time is the bottleneck, and PRs with AI-written summaries or unreviewed agent output may be moved back to draft or closed.

### Keep PRs small and clean

Aim for 100 to 300 lines so a reviewer can actually read the diff carefully. Don't mix file-wide reformatting, renames, or mechanical cleanup with behavior changes. Put mechanical or tool-generated sweeps in their own PR so reviewers can verify them quickly. If a PR exceeds ~300 lines without prior agreement from an area owner, reviewers may return it unreviewed and ask you to split it.

Break bigger work into self-contained vertical slices (stacked PRs are fine as long as each slice builds and passes tests on their own). For example, when adding a new attention variant, land (1) the standalone unfused module with unit tests, then (2) config and builder wiring, and finally (3) the fused kernel with a parity test against the unfused reference.

Base new work on `main` and rebase onto the latest `main` (or the parent PR branch when stacking PRs) before requesting review. Keep half-ready features in draft, and do messy iteration on a personal branch or fork first. PRs are squash-merged once ready, and feature merges may pause during active training runs or backbone refactors. Include proper license headers when porting or vendoring external code, and keep secrets or API keys out of commits (push protection is enabled).

### What to put in the PR description

1. What problem this solves and what you intentionally left out.
2. How the change works and any non-obvious trade-offs.
3. Verification evidence: paste the `SUMMARY` block from `tests/runner/run_tests.sbatch` (which covers the `pytest` suite—including fused-vs-unfused forward and gradient parity within the suite's RTOL—and the multi-GPU `torchrun` steps), plus GPU run logs for training, kernel, or distributed changes. Add new `torchrun` tests to the runner's `STEP` list so they get run, and if your PR touches code covered by standalone scripts in `tests/runner/pytest_ignore.txt`, state which ones you ran by hand. For training and infrastructure changes, verify that a fixed script matches before and after the PR on loss, grad norm, throughput, and memory with new flags off, and show seed-locked loss parity against the unfused reference when applicable. For kernel PRs, include BF16 tolerance checks (MXFP8 will be added once supported), before-and-after speed numbers against the reference, and deterministic execution (or an opt-in determinism flag with a table showing its speed cost). Say explicitly if a PR is CPU-only.
4. Which bug or regression each new or updated test catches.

## How we write xllm

### Fail at startup

Validate configs at parse, at model build, and at distributed init, and raise right away on unimplemented paths. Finding out a config is bad at step 1,000 is how a multi-node job gets wasted. Running `python -m pytest -q tests/` should catch bad config combinations in the first minute.

### Treat defaults as frozen

Nobody diffs config defaults when comparing two runs, so changing a default silently invalidates comparisons. New features stay off by default. If a default genuinely has to change, call it out explicitly in the PR description as a behavior change. When replacing an older option with a generalized one, remove or migrate the deprecated key cleanly instead of leaving parallel config flags behind. When `None` is not a valid value for a field, distinguish an unset field from an explicit `None`.

### Keep metadata on the module and keep forward() signatures identical

FSDP2 replaces parameter objects when it wraps a module, so keep parameter specs and optimizer roles attached to the module rather than in external maps keyed by parameter object. Keep `forward()` signatures identical across sibling fused and unfused modules so call sites can swap between them. If two siblings really need different signatures, split them instead of adding flags.

### Keep logging, hooks, and registries out of model logic

When disabled, auxiliary hooks and logging must be no-ops with zero overhead and zero changes to autograd state. A hook that touches the autograd graph corrupts the run you were trying to observe. Keep new features modular and self-contained where possible, for example keeping loggers metric-agnostic so model classes push metrics instead of coupling the logger to each architecture.

### Fused vs. unfused code

Fused implementations are checked against the unfused path in parity tests, so keep both straightforward to read. Write out tensor shapes explicitly, keep collectives in one layer, and avoid metaprogramming in fused blocks. For distributed and parallelism changes, do not duplicate parameters or compute across ranks. If a fused kernel needs special tricks to match reference numerics, stop at the unfused version and talk it through with an area owner first.

### Update closed-form counts and docs in the same PR

Because FSDP wraps weights, `num_parameters()` and `tflops_per_token()` are closed-form calculations rather than `state_dict` walks. When you change model structure, update the closed-form counts, config keys, and docs together.

## Reviewing a PR

Expect reviewers to block a merge on these issues:

- Configs or unsupported combinations that fail at runtime instead of startup.
- Unintended changes to defaults, checkpoint formats, module contracts, or closed-form parameter and FLOP accounting.
- Fused-vs-unfused forward or gradient parity regressions beyond the suite's tolerance that aren't recorded in `KNOWN_MISMATCH` in `tests/test_fused_block_grads.py` (a `{case_name: reason}` dict used as a strict `xfail` reason; include the max diff and signing owner in the reason string, e.g. `"dense ortho residual": "fused blocks ignore residual_func='ortho' (max_diff 3e-2, owner: @x)"`).
- Collective mismatches, unhandled signals, or async I/O and logging paths that can hang ranks or kill a healthy training run on an auxiliary error.

Other issues may still block a merge at a reviewer's discretion. For style preferences, naming suggestions, or minor cleanups that don't need to hold up a merge, prefix the comment with `Nit:` so the author knows they can merge without another review round if they prefer. Exact reverts (avoid re-litigating the original change when reviewer time is scarce), deletions of stale tests, and trivial 2-line dependency or formatting fixes usually only need a quick sanity check. When a PR has clean slicing, clear invariants, or solid tests, leave a short note saying so.

## Ownership and getting unstuck

Reviewers are assigned by a maintainer on each PR. Core models, kernels, distributed code, and large refactors need an area owner. Metrics, data, and doc changes go to their respective owners, with both owners checking shared config changes. If you're unsure who owns an area, ask in the team channel rather than guessing.

If a change genuinely cannot be sliced below ~300 lines (for example, a mechanical rename or a cohesive kernel drop), get agreement from an area owner in the issue or PR thread before asking for full review. Intentional fused-vs-unfused differences belong in `KNOWN_MISMATCH` in `tests/test_fused_block_grads.py` with area-owner sign-off.

If a PR stalls on a disagreement or sits unreviewed for more than two business days, bring it up in the team channel so we can settle it directly instead of letting comments pile up.

Last verified: 2026-12-20
