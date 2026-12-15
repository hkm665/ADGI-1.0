# ADGI 2026-12-15 Experiment Recovery and Evidence Index

## Purpose

This supplement consolidates the recoverable source snapshot, experiment outputs, CI outcomes, local reruns, failures, and corrective actions from the 2026-12-15 work session. It preserves failed runs as evidence. It does not change model behavior, optimizer settings, training order, thresholds, or acceptance gates.

## Source snapshot recovered

- Source snapshot artifacts: `16866852860` (push run `49516080811`) and `16866782234` (pull-request run `49516092693`).
- Both artifacts identify source HEAD `76f12154341e707096be23492db053b07c713017`.
- Recovered archive expands to 788 files, approximately 20 MB.
- The two archives contain the same project source tree; the only post-extraction differences were local pytest/cache bytecode directories.
- This is a recoverable snapshot of the committed PR #8 source tree, not proof of uncommitted files beyond that commit.
- PR #8 currently contains the corresponding implementation and test changes: 26 changed files, 3,072 additions, 32 deletions at the inspected head.

## Exact-head CI and local verification

| Evidence | Source SHA / run | Result |
|---|---|---|
| ADGI test suite, push | `76f1215`, run `49516080811` (#928) | **success** |
| ADGI test suite, PR | `76f1215`, run `49516092693` (#929) | **success** |
| Native Transformer, push | `76f1215`, run `49516080700` (#830) | overall failure; native-transformer-cpu job passed, forced-dispatch diagnostic jobs failed, trace comparison passed |
| Native Transformer, PR merge SHA `0e560da02be5e38b44bbd2f859816d952e0dddd1` | run `49516092829` (#831) | failure: five-seed conditioning and two-factor composition gates failed on Intel; forced-dispatch diagnostic jobs failed; trace comparison passed |
| Native Transformer, recovery branch SHA `73ccb253f964c5a83f0513c299ab2bcf1f59adab` | run `49516104061` (#832) | failure: seed-orthogonality diagnostic unit test failed with fixture `KeyError: 'init_seed'`; dispatch diagnostics failed; trace comparison passed |
| Local focused tests on recovered source | Python 3.13.5 / PyTorch 2.10.0+cpu | **44 passed, 10 subtests passed** |
| Local `compileall` | recovered source | **passed** |
| Local full `pytest -q` | recovered source | attempted, timed out after 300 seconds at approximately 4%; do not report as a local full-suite pass |

The fixture failure in run #832 was corrected in commit `4dedd9a4087e2acc0891cd29386c77f1656edf01`, which is an ancestor of `76f1215`. The focused local rerun after recovery passes. This correction changes the test fixture shape, not the production diagnostic or its acceptance threshold.

## Five-seed context-conditioning experiment

The artifacts below represent distinct runner/dispatch conditions for the same PR #8 source family. They must not be collapsed into one result.

| Artifact | Runner / dispatch | Conditioning gates |
|---|---|---:|
| `16867515730`, run #830 | AMD EPYC 9V45, native AVX512 dispatch | **7/7 pass** |
| `16867510377`, run #831 | AMD EPYC 9V45, forced DEFAULT dispatch | **5/7 pass** |
| `16867550432`, run #831 | AMD EPYC 9V74, forced AVX2 dispatch | **5/7 pass** |
| `16867941163`, run #831 | Intel Xeon Platinum 8370C, native AVX512 dispatch | **5/7 pass** |

For the failing run #831 conditions, the failed gates are `content_channel_learned` and `all_seed_clean_accuracy_passes`. The content-only condition passes 4/5 seeds; the other modes pass 5/5. The failed seed is not to be hidden by averaging or by the passing modes. The run #830 native AMD result passed all seven gates, showing that the same code revision can produce different outcomes across runner/dispatch conditions.

## Two-factor compositional experiment

- Run #830 native AMD artifact `16867515730`: all 7/7 gates pass; combined clean and each counterfactual condition pass 5/5 seeds.
- Run #831 forced DEFAULT artifact `16867510377`: all 7/7 gates pass; all four per-seed counters are 5/5.
- Run #831 forced AVX2 artifact `16867550432`: all 7/7 gates pass; all four per-seed counters are 5/5.
- Run #831 Intel native artifact `16867941163`: 6/7 gates pass; `all_seed_counterfactual_passes` fails. Seed `1729` fails combined clean and the three counterfactual checks; each corresponding count is 4/5.

This is a real cross-runner reproducibility gap in the synthetic experiment, not evidence that the full Transformer has achieved natural-language understanding.

## Additional experiments in artifact `16867941163`

- **Evidence/uncertainty calibration:** 4/4 gates pass; all five seeds pass complete, content-missing, channel-missing, and both-missing conditions. The target uncertainty levels are correctly represented for this synthetic task.
- **Seed orthogonality:** initialization seeds are `1729, 2718, 31415, 42424, 65537`; data-order seeds are `1729, 42424, 65537`. Initialization `65537` passes two data orders and fails one. No initialization seed is classified as universally stalled. The diagnostic reports a mixed interaction: data order changes the outcome, but the tested canonical batch-order sweep did not rescue a stalled native-order cell.
- **Component transplant:** several individual parameter-family interventions (including content rows, context-type row, attention, feed-forward, and non-embedding stack) can rescue the single tested seed; target-row transplant alone does not. This is exploratory evidence of parameter sensitivity, not a uniquely identified root cause.
- **Signal reliance:** ten corruption conditions were evaluated. In the equal-noise tied condition, clean accuracy is 1.0, content swap accuracy 0.0, and channel swap accuracy 1.0. Under stronger mixed corruption, some conditions degrade. This is a synthetic factor-reliance probe, not a language benchmark.
- **Optimizer sweep:** development seeds `101, 202, 303`; learning rates `0.003, 0.006, 0.012`. It is exploratory only and must not replace the fixed five-seed acceptance experiment.
- **Native decode/KV-cache smoke test:** model has 17,824 parameters, vocabulary 260, one layer, width 32, four query heads and two KV heads. Greedy outputs match between full-context and KV-cache paths. For this short 8-token prompt / 5-token generation smoke test, KV cache is slower (full-over-cache speedup ratios approximately 0.85 without context and 0.91 with context); this is a correctness smoke test, not a performance win.

## CPU dispatch trace comparison

Artifact `16867610150` belongs to run #832 and source SHA `73ccb253f964c5a83f0513c299ab2bcf1f59adab`. It contains:
- conditioning comparison: 10 shared trace cells;
- composition comparison: 4 shared trace cells;
- exact parameter fingerprints first diverge at step 1;
- first scalar loss difference appears at step 10 for conditioning and step 5 for composition.

The trace report explicitly limits its conclusion: it is descriptive, does not identify a causal kernel, and does not prove general reproducibility. The AMD default and AVX2 environments also used different AMD EPYC virtual CPU models, so do not attribute every observed difference solely to the dispatch override.

## Artifact inventory and retention

| Artifact ID | Payload | Workflow run | Source |
|---|---|---:|---|
| `16866852860` | full source snapshot | #928 / `49516080811` | `76f1215` |
| `16866782234` | full source snapshot | #929 / `49516092693` | `76f1215` |
| `16867515730` | conditioning, composition, uncertainty, diagnostics, transplant, signal reliance, optimizer sweep, decode smoke | #830 / `49516080700` | `76f1215` |
| `16867510377` | forced-default conditioning and composition | #831 / `49516092829` | PR merge SHA `0e560da` |
| `16867550432` | forced-AVX2 conditioning and composition | #831 / `49516092829` | PR merge SHA `0e560da` |
| `16867941163` | Intel conditioning, composition, uncertainty, seed, transplant, signal, optimizer and decode outputs | #831 / `49516092829` | PR merge SHA `0e560da` |
| `16867610150` | CPU dispatch trace comparisons | #832 / `49516104061` | `73ccb253` |

GitHub Actions artifact files are retained by GitHub according to their artifact expiry dates; this report records their IDs and run provenance so the raw JSON evidence can be retrieved from the linked workflow runs. The source-snapshot artifacts expire earlier than the experiment artifacts. The source code itself remains in the PR branch.

## Engineering conclusion

1. The source snapshot and experiment evidence have been recovered and cross-referenced.
2. The ADGI test suite passed on exact source HEAD `76f1215` in both push and PR workflows; local focused tests also pass.
3. The native synthetic training gates are not uniformly stable across AMD/Intel and CPU dispatch conditions. Keep the failing seeds and gates visible.
4. Batch order and initialization/data-order interaction are material variables in the synthetic task, but current results do not justify selecting a universal default order.
5. The KV-cache smoke test confirms output parity but shows no speed benefit for the tiny benchmark.
6. None of these synthetic experiments demonstrates open-domain language understanding. A held-out natural-language benchmark and larger-scale training evidence remain necessary.

## Reproduction commands

Run from the repository root:

```bash
PYTHONPATH=. pytest -q tests/test_context_init_component_transplant.py tests/test_context_seed_orthogonality.py tests/test_context_seed_orthogonality_diagnostic.py tests/test_context_signal_reliance.py tests/test_context_uncertainty.py tests/test_native_transformer.py tests/test_native_training.py
PYTHONPATH=. python -m compileall -q adgi scripts tests
```

The focused command above produced 44 passed and 10 subtests passed in the recovered environment. The full local suite timed out in this environment; use the exact-head CI results above for the full-suite status.


## Recovery-branch audit

The temporary recovery branch used for CPU trace collection (`chatgpt/recover-pr8-source-20261215`, tested at `73ccb253`) was compared with the common source base `9bb20cc`. Its two unique commits only added and then removed a temporary source-recovery workflow; they contain no ADGI production or test-source changes. The actual project source and diagnostic tests are present in PR #8 source HEAD `76f1215`. The later documentation-only commit in this PR adds this evidence index and does not replace or rewrite the recovered source.
