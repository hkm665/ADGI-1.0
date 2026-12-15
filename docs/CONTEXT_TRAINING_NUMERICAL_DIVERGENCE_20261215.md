# Context Training Numerical-Divergence Findings — 2026-12-15

## Scope and evidence

This report records observed failures and cross-runner evidence from PR #8. It does not change model architecture, optimizer, learning rate, training steps, evaluation thresholds, or acceptance gates.

- PR #8 source head analyzed: `9bb20cc875170042c8dfa3d5662be526e96550a4`.
- AMD runner workflow run: `49491548719`, CPU `AMD EPYC 7763`, PyTorch `2.15.0+cpu`, one intra-op/inter-op thread, deterministic algorithms enabled, MKLDNN disabled.
- Intel runner workflow run: `49491555840`, CPU `Intel Xeon 6975P-C`, PyTorch `2.15.0+cpu`, one intra-op/inter-op thread, deterministic algorithms enabled, MKLDNN disabled.
- AMD run artifacts: `adgi-cpu-dispatch-default`, `adgi-cpu-dispatch-avx2`, and `adgi-cpu-dispatch-trace-comparison`.
- Intel run artifact: `adgi-context-factorial-experiment`.

The two runners use the same PyTorch version and experiment source, but different CPU microarchitectures and ATen dispatch capabilities.

## Confirmed experiment outcomes

### Five-seed context-conditioning experiment (AMD)

Both default and forced-AVX2 runs produced the same acceptance outcome:

| Mode | Seeds passing clean accuracy |
|---|---:|
| `content_only` | 4/5 |
| `channel_only` | 5/5 |
| `combined` | 5/5 |
| `robust_combined` | 5/5 |

The failing cell is `content_only / seed=65537`: clean accuracy is 0.50 (chance for this binary task). The other four seeds reach 1.00. The gate `content_channel_learned` and the aggregate `all_seed_clean_accuracy_passes` correctly remain false. Do not lower either gate.

### Two-factor compositional experiment

- AMD default: all five seeds pass the combined clean and counterfactual checks.
- AMD forced AVX2: all five seeds pass the same checks.
- Intel: seed `1729` reaches only 0.75 combined clean accuracy; the other four seeds reach 1.00. The aggregate gates pass, but `all_seed_counterfactual_passes` correctly fails at 4/5.

This is a genuine cross-runner reproducibility failure. It is not a unit-test-only issue.

## Earliest observed numerical divergence

The AMD default, AMD AVX2, and Intel traces for combined-context seed `1729` begin with identical displayed loss and gradient norms. Parameter SHA-256 fingerprints already differ after step 1. The scalar trajectories remain close initially, then separate materially:

| Step | AMD default loss | AMD AVX2 loss | Intel loss |
|---:|---:|---:|---:|
| 1 | 4.210025 | 4.210025 | 4.210025 |
| 10 | 1.363527 | 1.363527 | 1.363526 |
| 100 | 0.693271 | 0.693271 | 0.693271 |
| 200 | 0.010809 | 0.001159 | 0.174011 |
| 400 | 0.0000589 | 0.0000800 | 0.173375 |
| 800 | 0.0000252 | 0.0000290 | 0.173318 |
| 1200 | 0.0000141 | 0.0000149 | 0.173303 |

Interpretation: tiny numerical differences are observable before the optimization trajectories split. The evidence supports CPU/runtime sensitivity as a plausible contributor, but does not yet isolate the exact kernel or operation responsible. It would be inaccurate to claim that ATen's default-vs-AVX2 dispatch alone explains the Intel failure.

## Seed and batch-row-order sensitivity

The Intel seed-orthogonality diagnostic separates initialization seed from data-order seed. For initialization seed `65537`, the native random-order cells pass for data-order seeds `1729` and `42424`, but fail for `65537`. This is an interaction, not evidence that the initialization seed always stalls.

The controlled row-order sweep keeps the same balanced sample multiset and changes only the row ordering of each batch. For initialization seed `65537`, all three tested data-order seeds produced:

| Batch row order | Passing cells |
|---|---:|
| grouped | 0/3 |
| interleaved | 3/3 |
| interleaved reverse | 0/3 |
| block size 2 | 0/3 |
| block size 2, reversed | 3/3 |
| block size 4 | 3/3 |
| block size 4, reversed | 3/3 |
| block size 8 | 0/3 |
| block size 8, reversed | 0/3 |
| balanced shuffle | 0/3 |

A separate local 1,200-step reproduction on PyTorch `2.10.0+cpu` confirmed that seed `65537` changes from 0.50 to 1.00 under interleaved, block-4, and block-2-reversed row orders. A five-initialization-seed local interleaved run also reached 1.00 for all five seeds.

These results establish that the synthetic optimization outcome is unusually sensitive to batch row order. They do **not** prove that interleaving is universally superior, nor do they establish natural-language ability.

## Corrective action taken

Commit `4dedd9a4087e2acc0891cd29386c77f1656edf01` fixes the focused unit-test fixture in `tests/test_context_seed_orthogonality.py`: canonical-order rows now include the `init_seed` field that the production diagnostic output always supplies. The prior failure was a fixture-shape error (`KeyError: 'init_seed'`), not a failure of the diagnostic's runtime calculation.

No training threshold was relaxed, and no production training behavior was silently changed.

## Next engineering decision

Before changing the default training pipeline, run a dedicated, versioned experiment that compares native random order with interleaved and block-4 ordering across the full initialization/data-order matrix on both AMD and Intel runners. Record exact parameter fingerprints, losses, gradient norms, per-seed outcomes, and the unchanged acceptance gates.

If one canonical policy is selected, treat it as an explicit reproducibility policy with its own version and regression tests—not as evidence that the model has become more capable. Keep the original randomized-order results for comparison.


## Cross-report reconciliation note (2026-12-15)

A later follow-up is indexed in `docs/CONTEXT_SEED_STALL_FOLLOWUP_20261215.md`. The repository's corrected context protocol (commit `866422830e93717a6a999f062df216441b48df8a`) reports that none of ten deterministic row-order variants rescued initialization seed `65537`. This report separately records a PyTorch `2.10.0+cpu` local reproduction in which several row-order variants did rescue it.

Do not combine these into one aggregate result or silently choose one as definitive. They are separate reported runs whose source revision, exact seed/generator setup, batch permutations, runtime/backend and raw artifacts have not yet been aligned. The additional follow-up note also records the reported gradient stall near loss `0.3466` after approximately step 20 and the component-transplant outcomes; raw logs and an exact run/source identity remain outstanding. Until a controlled same-source reproduction is available, row-order rescue and its relationship to CPU/runtime sensitivity remain unresolved.
