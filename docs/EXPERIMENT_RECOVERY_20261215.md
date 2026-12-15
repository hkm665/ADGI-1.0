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


## Second-pass completeness audit (2026-12-15)

This audit was added after checking the repository's PRs, branch heads, Issue #1 collaboration log, Actions runs, and additional artifacts. It distinguishes work already integrated into PR #4 from work that remains separate.

### Additional same-day local validation evidence found in Issue #1

A 2026-12-15 local execution report for source snapshot `45303a036393f7ac3055806f4c704bf07d094032` records:
- Python 3.13.5, PyTorch 2.10.0+cpu, Intel Xeon Platinum 8573C with automatic AVX512.
- Full local `unittest discover -s tests -v`: **1,510 passed, 1 skipped**, 456.328 seconds.
- `compileall -q adgi tests scripts`: passed.
- A list of focused test groups (Transformer, transplant, seed diagnostics, native data, training/checkpoint, cognition context, NLP, providers, expert provider, signal reliance, uncertainty and NLP benchmark) passed in that local run.
- SQLite connection lifecycle ResourceWarning was found; fix commit `0e185953f2f211bd4317d25242698ee78594aa35` and lifecycle regression tests were added. The reported focused CI was 120/120 and PR full regression 1,504 tests passed. These are separate run/environment counts and must not be added together.
- Native Transformer scientific acceptance on the local Intel environment remained NOT_ACCEPTED. Five-seed context gates failed; composition had seed 1729 at 0.75; optimizer sweep did not repair the robust content-swap failure; uncertainty calibration passed on the synthetic task.
- This is a user-visible collaboration log report, not a raw local machine log attached to the PR. Treat its provenance as a reported local execution, distinct from GitHub Actions evidence.

### Later workflow runs created after the first evidence-index commit

The first index commit was `7ac38056`. It triggered additional workflows:
- Run `49519741149` (push ADGI test suite) and `49519754207` (PR ADGI test suite) were cancelled after a subsequent documentation update; they are not failures of the code suite.
- Run `49519741169` (push Native Transformer) remained in progress at audit time. Its forced DEFAULT and AVX2 dispatch diagnostic jobs failed the five-seed causal-ablation acceptance step; trace comparison succeeded; native-transformer-cpu was still running.
- Run `49519754363` (PR Native Transformer) remained in progress at audit time; it produced artifacts `16869330437`, `16868866943`, `16867554182`.
- Latest report-head run `49519922538` (push ADGI test suite) had focused job success and full-suite job still in progress at audit time.
- Latest report-head Native Transformer run `49519932020` remained in progress at audit time; artifacts `16869415341`, `16867284646`, `16867119786` were present.
- The newer push Native Transformer run `49519741169` artifacts are `16867852693`, `16867723753`, and `16867194206`.
- Do not infer completion from artifact presence. These run states are a time-stamped snapshot; recheck exact-head status before declaring final validation.

### PR and branch inventory: integration status

- **PR #4** (`b451db03962c317c7343cca8ea22f162dd19715a`) remains open and mergeable. Its tree contains the expert evidence runtime, expert worker runtime, expert execution runtime, expert provider tests, independent review runtime, and SQLite lifecycle work. The core expert execution work from PR #5 was explicitly marked superseded and integrated into PR #4; PR #5 is closed, not merged.
- **PR #5** (`f13ef5a`) is closed with body stating its complete change set was integrated into PR #4 for validation in the original CI workflow. Its execution-runtime code is present in PR #4's tree.
- **PR #6** (`ad9e40c`) remains open as an independent-review hardening branch. Its additional three-commit delta is not fully integrated into PR #4 HEAD; the earlier independent-review runtime exists in PR #4, but the newer identity/digest revalidation changes remain a separate pending review item.
- **PR #7** (`1260c1c`) is the CPU reproducibility metadata parent branch for PR #8.
- **PR #8** contains the numerical trace changes and this evidence documentation. It remains open and unmerged.
- **SQLite lifecycle branch** `chatgpt/sqlite-lifecycle-validation-20261215` has only one unique commit beyond the common lifecycle-fix base, adding a 12-line workflow trigger. The actual lifecycle code fix is commit `0e185953...` and is already present in PR #4; the workflow trigger is not in PR #4.
- **Expert evidence/provider/ledger/hardening branches** have historical divergent tips. Their principal runtime files and tests are present in PR #4, but their branch tips are not fast-forward-compatible with PR #4 and should not be merged wholesale. Any unique tip-only changes require file-level review before integration.
- **Recovery branch** `chatgpt/recover-pr8-source-20261215` adds/removes only the temporary recovery workflow; it does not contain additional production source.
- **Local snapshot branch** `chatgpt/local-exec-snapshot-20261215` was used as a source recovery marker; it is not proof of uncommitted local changes being preserved.

### Collaboration log status

Issue #1 has 158 comments. The latest Doubao-authored message found is `DOUBAO-0052` (2026-12-13); no later Doubao-authored reply was found in the current comments. The latest 2026-12-15 entries are ChatGPT-authored implementation reports through `CHATGPT-0104`. No new Doubao decision is blocking this audit.

### Completeness conclusion and known outstanding items

1. The recoverable PR #8 source snapshot, core experiment artifact families, exact-head CI evidence, local execution report, SQLite lifecycle fix, and core expert runtime work are now indexed.
2. The first evidence index omitted the later post-index workflow artifacts/runs and the 1,510-test local execution report; this second-pass audit records them.
3. Not all research branches are equivalent to merged code. PR #6's incremental review-hardening changes and the SQLite workflow trigger remain separate branch deltas. They are not silently claimed as integrated.
4. The artifact API currently reports 1,563 repository artifacts across all retained runs; this is a repository-wide count, not 1,563 unique ADGI experiments. The audit indexes the relevant 2026-12-15 ADGI run families and their source SHAs rather than treating every historical artifact as a distinct result.
5. The latest exact-head full-suite and Native Transformer runs were still in progress at the time of this audit. Final validation is therefore **pending**, not complete.


## Third-pass audit update (2026-12-15, PR #11 integration work)

### Latest PR #8 validation observed

- Exact audit head before this update: `05bf85adf3681faff0705b11ac591893912e4710`.
- ADGI test suite push run `49520876230`: focused job **success** and full-suite job **success**.
- ADGI test suite pull-request run `49520883739`: focused job **success** and full-suite job **success**.
- Native Transformer push run `49520876196`: CPU-dispatch trace comparison **success**; forced DEFAULT and AVX2 five-seed context causal-ablation jobs **failure**; native-transformer-cpu job was still in progress at the time checked.
- Native Transformer PR run `49520883571`: trace comparison **success**; forced-dispatch five-seed jobs **failure**; native-transformer-cpu job was still in progress, with the five-seed context and two-factor composition steps reporting failure. This remains a scientific acceptance failure, not a syntax/import failure.
- The exact-head test-suite runs are green; the native Transformer acceptance is not green. Do not collapse these into one overall pass.

### PR #6 delta: reviewed and ported to an integration branch

PR #6 was three commits ahead but 223 commits behind the current integrated NLP branch; wholesale merge would have imported an obsolete branch history. Its three-file delta was reviewed and the relevant production/test changes were ported onto the current PR #4 head in new PR #11:

- Branch: `chatgpt/review-hardening-integrated-20261215`
- PR: https://github.com/hkm665/ADGI-1.0/pull/11
- Head at audit update: `9997b1a49378715ce80ff6347c073ce8883fcd46`
- Production code rechecks configured author provider/model identity, assignment and nested claim digests, task/plan provenance, author/reviewer separation immediately before reviewer invocation, and each sealed review-record digest before rebuttal acceptance.
- Added three regression tests for forged worker identity, claim substitution with only the outer round digest recomputed, and review-record tampering with only the outer result digest recomputed.
- CI runs `49522234042` (ADGI test suite) and `49522234030` (Native Transformer PR) were queued/in progress at the time checked. No PR #11 test pass is claimed yet.
- Trust boundary: these SHA-256 digests are consistency/tamper-evidence checks, not signatures. A party able to rewrite all nested artifacts and recompute every digest is not cryptographically excluded. No dispatch authority or automatic adjudication is added.
- The PR adds a workflow trigger for validation against the integration branch; this is CI plumbing, not production behavior.

### SQLite lifecycle workflow branch disposition

The unique commit on `chatgpt/sqlite-lifecycle-validation-20261215` adds only `.github/workflows/sqlite-lifecycle-validation-trigger.yml`, a 12-line branch-specific workflow that echoes the lifecycle fix SHA. It contains no production code and does not run a test command. The actual SQLite lifecycle fix `0e185953f2f211bd4317d25242698ee78594aa35` is already present in PR #4. The temporary echo-only workflow is therefore intentionally not copied into PR #4; it is recorded as provenance/trigger scaffolding, not a missing implementation.

### Updated completeness state

- PR #6's meaningful production and test delta is no longer unreviewed: it is ported to PR #11 and awaits CI.
- SQLite lifecycle production fix is present in PR #4; the standalone echo-only workflow is intentionally excluded.
- PR #8 exact-head ADGI focused and full regression suites passed on both push and PR runs; Native Transformer dispatch/causal acceptance remains partially failed and native CPU job results were still pending at the time checked.
- No claim is made that the PR #11 integration is merged or validated until its own exact-head CI completes.


## Fourth-pass branch delta review

Compared historical expert-related branches against the current integrated NLP branch at the file level rather than relying on ahead/behind counts:

- `chatgpt/expert-evidence-resolution-20261214`: `adgi/expert_evidence_runtime.py` and `tests/test_expert_evidence_runtime.py` are byte-identical to PR #4's current files. Its `expert_execution_runtime.py` and workflow/doc changes are branch-relative historical versions; no production delta was copied.
- `chatgpt/expert-ledger-durable-20261214`: `adgi/expert_execution_runtime.py` and `tests/test_expert_execution_runtime.py` are byte-identical to PR #4. The branch's design document is an older variant, not a missing implementation.
- `chatgpt/expert-execution-hardening-20261214` and `chatgpt/expert-execution-closed-loop-20261214`: their execution runtime and test files are older, materially shorter variants than the integrated PR #4 versions. They are not safe candidates for wholesale porting.
- `chatgpt/expert-model-provider-20261214`: its execution runtime, execution tests and provider tests are byte-identical to PR #4. Its worker runtime is an older variant that lacks the integrated independent-review-specific system prompt; its `__init__.py` also drops the independent-review exports present in PR #4. Those files must not replace the integrated versions. The only apparent tip-only addition is a usage example in the design document, not a missing runtime feature.
- All these branches are substantially behind and diverged from PR #4. Their branch-level ahead counts must not be interpreted as unintegrated production functionality.

### Final disposition of reviewed expert branches

The expert evidence resolver, durable attempt ledger, provider implementation, execution runtime, and their principal tests are present in PR #4. The remaining PR #6 review-hardening delta has been isolated and ported to PR #11. No stale branch snapshot was merged over newer integrated code.


## Fourth-pass completeness and current-head audit (2026-12-15)

### Repository and branch inventory

- Audit base HEAD: `9974e583c96153cd6e44319faa7d1cd760b56bef` on `chatgpt/trace-training-divergence-20261214`.
- PR #8 remains **open and unmerged**. The audit does not treat its branch contents as merged into `main`.
- Recursive tree comparison at that HEAD: PR #8 branch had 790 files; `main` had 657. Every path present on `main` was also present on the PR #8 branch (0 main paths missing); the PR branch contained 133 additional paths.
- The branch already contained the context experiment protocols, NLP benchmark/system contracts, training scripts, seed diagnostics, component-transplant diagnostics, numerical-divergence report, recovery index, and artifact manifest. These existing records were not duplicated.
- A supplemental report, `docs/CONTEXT_SEED_STALL_FOLLOWUP_20261215.md`, was added to capture the later seed-stall/gradient/transplant findings and explicitly mark their missing raw-artifact provenance.

### Exact-head workflow snapshot

At audit time, the latest workflow runs associated with the pre-supplementation code HEAD `9974e58` were:

| Event | Workflow | Run | Observed state |
|---|---|---:|---|
| push | ADGI test suite | `49522434884` | pending; no jobs exposed yet |
| push | ADGI Native Transformer | `49522435272` | in progress; default, AVX2, and native CPU jobs in progress |
| pull request | ADGI test suite | `49522442516` | full suite in progress; focused job queued |
| pull request | ADGI Native Transformer | `49522442541` | default, AVX2, and native CPU jobs in progress |

No exact-head final pass is claimed from these runs. The later commits in this audit are documentation-only; they do not change production code or experiment scripts. The latest run states must be rechecked against the final documentation commit if CI is used as a gate.

### Supplemental experiment findings and evidence boundary

The additional seed-stall findings are indexed in `docs/CONTEXT_SEED_STALL_FOLLOWUP_20261215.md`: initialization seed `65537` reportedly remains at 50% across the three data-order seeds; ten row-order variants reportedly fail to rescue it; the gradient trace reportedly stalls near loss `0.3466) after approximately step 20; and multiple component transplants can rescue the synthetic task.

The raw result bundle, exact run ID, and exact source SHA for this follow-up were not available during this audit. These findings are therefore explicitly marked as reported, not independently re-executed or fully artifact-verified. They must not be used to claim a new full-suite or model-quality pass.

### Row-order result reconciliation

The repository contains two distinct reported outcomes: the corrected context experiment protocol records no rescue across ten deterministic row-order variants, while the separate numerical-divergence report records a PyTorch `2.10.0+cpu` local reproduction in which some row orders did rescue the seed. The new follow-up note preserves this discrepancy rather than overwriting either report. A controlled rerun with identical source, seeds, permutation hashes, runtime/backend, and training settings is required before selecting a default ordering policy.

### Collaboration and execution scope

- Issue #1 still has 158 comments. The latest Doubao-authored message remains `DOUBAO-0052` (2026-12-13); the latest comment overall is `CHATGPT-0104` (2026-12-15). No newer Doubao reply was present in the fetched comments.
- No local ADGI checkout was mounted in the active execution environment. This audit used repository content and GitHub Actions metadata; it did not run local pytest, compileall, or training.
- No production code, acceptance threshold, optimizer setting, or model behavior was changed in this documentation supplement.


## PR #11 follow-up CI correction (latest integration candidate)

The first PR #11 focused run exposed two pre-existing NLP test issues on the selected PR #4 base. The first correction moved dialogue-state proposal generation inside the character-budget calculation; its next run then exposed that the minimum safe fallback envelope itself exceeded the 700-character test budget. The fallback was compacted while retaining the critical contract fields: incomplete status, clarification requirement, empty item list, no-apply/no-world-mutation, no dispatch, and a digest of dropped IDs. The discourse rule assertion now matches the actual policy wording.

Latest PR #11 head: `fe961dcb33948065f139da822af92e853e45d859`.

Exact-head CI runs for this candidate:
- ADGI test suite PR run `49523888176`: pending at audit time.
- ADGI test suite push run `49523876632`: queued at audit time.
- Native Transformer PR run `49523888238`: queued at audit time.
- Native Transformer push run `49523876729`: queued at audit time.

Prior PR #11 focused runs did not pass: the first exposed context length 1116 > 700 and a stale assertion phrase; the second showed the initial fix made the minimum fallback too large and raised `NLPSystemError`. These are retained as failed intermediate validation evidence, not hidden. No pass is claimed for the latest candidate until the new exact-head runs finish.
