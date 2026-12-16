# ADGI 2026-12-15 Work Synchronization Ledger

> Purpose: record the afternoon/evening ADGI work that can be verified from GitHub PRs, commits, CI runs, and the collaboration issue.
>
> Evidence boundary: this is a reconstructed synchronization ledger, **not** a recovered copy of the original temporary `EXPERIMENT_NOTES.md`. The original standalone note was not found in the accessible working files or in PR #13's changed-file list. Do not treat this ledger as the original raw experiment log.

## 1. Cloud repository inventory

Repository: `hkm665/ADGI-1.0`

| Workstream | Cloud location | Contents verified | State at audit |
|---|---|---|---|
| Conversation-aware NLP / Native Transformer integration | PR #4, branch `chatgpt/nlp-system-integrated-20261214` | 97 changed files: NLP system, semantic frames, dialogue state, native Transformer/tokenizer/training/SFT, benchmark/evaluator, TaskCandidate compiler, runtime handlers, tests, workflows and design docs | Open, not merged; subsequent Issue #1 records show continued CSP runtime fixes and v2 trusted-variable-domain contract work after the earlier `b451db0` snapshot. Re-fetch the live PR head and exact-head CI before making a final status claim. |
| Numerical training divergence investigation | PR #8, branch `chatgpt/trace-training-divergence-20261214` | 29 changed files covering experiment tracing and numerical diagnostics | Open, not merged. |
| Unified cognitive fabric research package | PR #10 | Five documents: `ADGI_COGNITIVE_FABRIC_ENGINEERING_SPEC.md`, `ADGI_CONVERSATION_BENCHMARK_PROTOCOL.md`, `ADGI_SEMANTIC_FIELD_INTEGRATION_AUDIT.md`, `ADGI_TRAINING_CORPUS_GOVERNANCE.md`, `research/UNIFIED_COGNITIVE_FABRIC_DESIGN.md` | Open, not merged. |
| Expert review integrity | PR #11 | Five changed files; author identity and review artifact integrity hardening | Open, not merged. |
| Native NLP / SFT CI regression repair | PR #12, branch `chatgpt/ci-regression-repair-20261215` | Nine changed files across workflow, NLP/provider/prompt, evaluator/training scripts and tests | Open, not merged; current audited head `80a9f1e271f6e8008e619ed5d2325a208e9a8391`. Latest push run `49532285600`: focused job passed, full-suite job still running at audit time; Native Transformer run `49532285639` still running. This head includes three fixes for context-loss audit previews, prompt contract wording and V2 evaluator fixture defaults. |
| Dialogue cognition recovery | PR #13, branch `chatgpt/dialogue-cognition-recovery-20261215` | Six files: `dialogue_understanding.py`, `coreference_resolution.py`, `dialogue_cognition_runtime.py`, `induced_language_grounding.py`, focused tests and workflow | Open, not merged; exact PR-head workflow run 49529037683 completed successfully. |

## 2. Dialogue cognition recovery evidence

PR #13 head: `88030463b80d211f5d03b0e91a2fcb8e921c307d`.

The recovered modules are present in the cloud PR. The focused workflow `Dialogue cognition recovery tests` completed with conclusion `success`. The reported implementation also includes the Python 3.11 f-string syntax repair in `induced_language_grounding.py` and correction of Chinese coreference-pronoun filtering. The reported focused result was 10/10 tests, plus compile validation. These are scoped results, not a claim that the entire ADGI repository suite passed.

## 3. Experiment evidence and scientific status

The Issue #1 collaboration record contains the following reported experiment outcomes:

- Five-seed context causal ablation: not accepted; content-only did not pass the all-seed criterion (4/5); channel-only, combined and robust-combined passed 5/5.
- Two-factor context composition: not accepted; counterfactual criterion failed on seed 1729 (4/5).
- Missing-evidence uncertainty calibration: accepted for the synthetic information-boundary experiment (5/5 per-seed gates).
- These synthetic mechanism results do not establish open-domain natural-language understanding or general Transformer training stability.
- PR #4 also records the 30-case Chinese semantic acceptance set and its manifest, but explicitly states that it is author-written, not an independently annotated gold set, and not a live-provider benchmark.
- PR #8 contains substantive experiment recovery and numerical-divergence records (`docs/EXPERIMENT_RECOVERY_20261215.md`, `docs/CONTEXT_TRAINING_NUMERICAL_DIVERGENCE_20261215.md`, `docs/CONTEXT_SEED_STALL_FOLLOWUP_20261215.md`, `docs/ADGI_CONTEXT_CONDITIONING_EXPERIMENT.md`) plus `docs/EXPERIMENT_ARTIFACT_MANIFEST_20261215.json`. Therefore the earlier broad statement that experiment records were not uploaded is corrected: the research records are present, although they are not the original standalone `EXPERIMENT_NOTES.md`.

## 4. Explicit synchronization gaps / caveats

1. The original standalone `EXPERIMENT_NOTES.md` was not located. Its original bytes and any uncommitted raw notes cannot be claimed recovered. However, PR #8's experiment recovery, divergence, follow-up, and artifact-manifest documents are present; do not conflate those recovered research records with the missing original standalone note.
2. PRs #4, #8, #10, #11, #12 and #13 were open and unmerged at the time of this audit. Their contents are on cloud branches/PRs, not yet integrated into `main`.
3. PR #4's latest observed validation was not green. Do not infer success from earlier commits or focused subsets.
4. PR #12 exact-head validation for `80a9f1e` was still running at the time of this audit; its focused job passed, but full-suite and Native Transformer conclusions remain pending.
5. PR #13's successful focused workflow is not a substitute for full-suite validation across the repository.
6. No claim is made here that every transient local file, raw checkpoint, training corpus shard, or untracked experiment output has been uploaded. Those require an actual artifact inventory and checksums; filenames mentioned in conversation alone are not proof of file persistence.

## 5. Required closure criteria

- Recover or explicitly reconstruct missing experiment notes while preserving the distinction from original raw logs.
- For each PR, record exact head SHA and exact-head focused/full-suite/experiment status.
- Preserve failed gates and failed CI runs; do not overwrite them with later summaries.
- Verify artifact presence and SHA-256 for any raw datasets, checkpoints, corpora, reports or logs claimed as uploaded.
- Keep PR merge state separate from cloud synchronization state.


## 6. Artifact retention verification (2026-12-15)

The GitHub Actions artifact API was queried for the PR #8 experiment runs. The ADGI source snapshot artifact `16869119098` was present and unexpired at verification time (2,070,236 bytes; expires 2026-12-22). Native experiment artifacts were also present and unexpired: `16872400157` (`adgi-context-factorial-experiment`, 76,828 bytes), `16871620861` (`adgi-cpu-dispatch-trace-comparison`, 29,947 bytes), `16870713730` (`adgi-cpu-dispatch-avx2`, 24,733 bytes), and `16870013855` (`adgi-cpu-dispatch-default`, 24,713 bytes), each with an observed expiry of 2027-03-15. These are Actions artifacts, not Git-tracked files; they remain subject to retention and should be downloaded and archived with checksums before expiry.


## 7. Experiment artifact download and checksum verification (2026-12-15)

The five Actions artifacts listed in PR #8's manifest were successfully downloaded into the working environment. Their ZIP SHA-256 values and the SHA-256/size inventory of all fourteen contained experiment JSON files were committed on PR #8's branch in:
- `docs/EXPERIMENT_ARTIFACTS_SHA256_20261215.json`
- `docs/EXPERIMENT_ARTIFACT_DOWNLOAD_VERIFICATION_20261215.md`

The downloaded archives were inspected; the source snapshot contains `adgi-source.tar.gz`. The verification commit records hashes and outcome summaries, **not the binary ZIP payloads**. The Actions artifacts remain subject to GitHub retention. The source snapshot must not be mistaken for PR #12's current branch tree.

### Additional scientific finding

The expanded compositional experiment artifact (16872400157) fails its all-seed gate at 4/5, with seed 1729 failing all clean/counterfactual variants, whereas earlier artifacts 16870013855 and 16870713730 passed 5/5. The seed-orthogonality diagnostic shows an interaction: initialization 65537 with data-order 65537 stalls at 0.5 accuracy, while the same initialization with data-order 1729 or 42424 passes; the other four initialization seeds pass all three tested data orders. Canonical batch ordering changes some outcomes but does not rescue the stalled cell. The diagnostic itself calls this mixed/inconclusive. Do not select only the passing artifact or claim a universal initialization cause.

Uncertainty-calibration experiment 16872400157 passes 5/5 for its synthetic information-boundary gate. This does not constitute a natural-language-understanding benchmark.

## 8. Latest PR #12 CI state (rechecked 2026-12-15)

At HEAD `80a9f1e271f6e8008e619ed5d2325a208e9a8391`, both push and pull_request runs were still in progress at the latest check. Focused jobs passed on both events; full-suite jobs and Native Transformer CPU jobs remained in progress. Do not mark the full suite or scientific acceptance as passed until completed logs are available.


## 9. PR #12 exact-head CI completed: two distinct failures (2026-12-15)

At PR #12 HEAD `80a9f1e271f6e8008e619ed5d2325a208e9a8391`, both push and pull_request workflows completed with failure.

### ADGI test suite
- Focused job passed.
- Full-suite job failed: `Ran 1602 tests`, `failures=1`.
- Sole failure: `test_evaluator_reports_per_field_and_per_turn_exact_match` in `tests/test_native_multiturn_evaluation.py:99`; actual `turn_exact_match_rate=0.0`, expected 1.0.
- The previous three regressions (ledger audit previews, prompt contract wording, V2 fixture default) did not appear in the final failure list.
- Follow-up diagnostic commit `670d9dd46ced5851b95056090adb93fb545934fe` modifies the assertion to print per-field mismatches on the next run. This is diagnostic instrumentation, **not a claimed fix**.

### Native Transformer job
- Job failed because the first context-conditioning causal experiment reported `SCIENTIFIC_ACCEPTANCE=NOT_ACCEPTED` and exited code 2.
- Its robust-combined clean accuracy was 5/5, but content-swap accuracy was 0/5 and both-swap accuracy was 0/5; the causal acceptance gate failed. Later compositional and uncertainty runs reported acceptance, but cannot erase the earlier failed experiment.
- The subsequent context-compositional and uncertainty experiment outputs accepted their own synthetic gates. They do not prove general language understanding.
- Preserve the failed conditioning run and investigate why content-swap/both-swap accuracy collapsed despite high robust-combined clean accuracy. Do not remove the experiment, downgrade its gate, or treat later unrelated runs as a rerun of the failed condition.


### Diagnostic instrumentation correction

The first diagnostic assertion edit on PR #12 (commit `670d9dd`) accidentally wrote literal backslash-n sequences and failed the compile step before tests ran. This was an implementation error in the diagnostic edit, not a product-code regression. It was corrected in `7a5fce2cbe842b0afb197d519baa41384eab655c`; the next exact-head CI must confirm compilation and expose the underlying semantic-frame mismatch. Do not treat the failed diagnostic-only run as a test of the underlying evaluator fix.


### PR #4 CSP runtime checkpoint

Commit `fb36f66c531cdac181ea87b16d37f2afff4ce26d` has an exact-head push run where Native Transformer completed successfully, while the ADGI test-suite run was cancelled. This is not a full PR #4 acceptance. The PR metadata endpoint still reports an older head than the latest branch commits discussed in Issue #1; treat the commit-level run above as a checkpoint, not proof that the PR as a whole is current or fully green.


## 10. Follow-up after diagnostic assertion correction (2026-12-15)

PR #12 commit `7a5fce2cbe842b0afb197d519baa41384eab655c` now has fresh push workflows:
- ADGI test suite run `49533692910`: focused and full-suite jobs were both still in progress at the latest poll.
- Native Transformer run `49533692861`: CPU job was still in progress.
No result is claimed until these jobs complete.

The immediately preceding diagnostic-only commit `670d9dd` failed at compile time due literal backslash-n text in the assertion edit. Commit `7a5fce2` corrected that syntax. This correction must be verified by the new CI before interpreting evaluator mismatch diagnostics.

## 11. PR #4 CSP runtime branch: new independent review trail

Issue #1 contains later implementation records beyond the older PR metadata head:
- `25cad69`: CSP compiler registration and fail-closed typed schema; its exact-head ADGI focused and full-suite jobs passed, Native Transformer failed.
- `aa46809`: adds true Runtime registry-handler integration tests for exact latest user turn, stale-turn rejection, unresolved ambiguity, malformed trusted domains / assignment budget, and no dispatch authority.
- `647cef1`: fixes candidate digest corruption caused by adding runtime scope metadata to the digest-protected candidate.
- `16b50d1`: restores the legacy endpoint's scope field via an envelope digest and adds a regression test that the scoped candidate still passes compiler digest validation.
- `5b12710`: adds versioned v2 caller-trusted variable-domain contract and moves Cartesian search-budget rejection into the compiler. A syntax error in a registry tuple was recorded and corrected before this head.
- `fb36f66`: follow-up test corrections and stricter outer v2 schema contract. Its exact-head push Native Transformer passed, while ADGI test suite was cancelled. This is not full-suite acceptance.

The PR metadata endpoint still reports older head `b451db0`, while Issue #1 records the later branch commits above. Therefore do not infer the PR's live head from stale PR metadata alone; branch commit identity must be reconciled before merging. The latest known PR #4 work is not fully accepted: native scientific gate failures remain on later heads and full-suite status is incomplete/cancelled.


## 12. PR #4 NLP-to-CSP semantic consumption audit

Added `docs/ADGI_CSP_RUNTIME_CONSUMPTION_AUDIT_20261215.md` on the PR #4 branch (commit `5c83543c4584d75a09956f16230398b0c727d296`). The audit confirms the bounded path from provider intent draft → persisted turn/interpretation → semantic-graph projection → TaskCandidate → actual Runtime registry handler → v2 trusted-domain contract → CSP compiler.

Important precision: entities, relations, temporal context and coreferences are projected into TaskCandidate, but the CSP compiler currently consumes only supported comparison constraints. Ambiguity/clarification slots act as a compile blocker, not as a resolver. The full semantic graph is not yet a solver reasoning substrate. The report lists the missing entity ontology, temporal semantics, coreference provenance, and end-to-end causal tests required before claiming full semantic integration.

The v2 contract's digest covers normalized contract metadata and domains, but cannot prove caller authority or real-world correctness. The schema validates the outer envelope; nested variable specs are strictly checked in the handler/compiler path. Review-only/no-dispatch remains mandatory.

### Latest PR #12 CI poll

At commit `7a5fce2cbe842b0afb197d519baa41384eab655c`, focused CI completed successfully (18 foundation-corpus tests). Full-suite and Native Transformer CPU jobs remained in progress at the latest poll; focused success does not include the multi-turn evaluator test unless that test is explicitly in the focused selection. No full-suite or Native Transformer conclusion is claimed.


## 13. PR #12 Native Transformer exact-head acceptance update

For commit `7a5fce2cbe842b0afb197d519baa41384eab655c`:
- Native Transformer workflow run `49533692861` completed with conclusion `success`.
- Its CPU job `152504326493` log explicitly reports `SCIENTIFIC_ACCEPTANCE=ACCEPTED`.
- The context-factorial experiment reports all five seeds passing for complete, content-missing, channel-missing, and both-missing conditions; all four acceptance gates are true and `failed_acceptance_gates=[]`.
- The log explicitly limits interpretation to a synthetic information-boundary and uncertainty-calibration experiment; it does not establish natural-language understanding, factuality, or production quality.
- Artifact `16876786834` (`adgi-context-factorial-experiment`, 17,314 bytes) was uploaded successfully. Its ZIP SHA-256 from the workflow log is `2f2bdbfe377cc5609bac75c02c5698a5d68afbd45a0feeeee1a820e2654a2ea6`.

The ADGI test-suite workflow `49533692910` remains in progress: focused job `152504408990` passed, but full-suite job `152504409287` had not completed at the latest poll. No full-suite conclusion or evaluator fix is claimed yet.
