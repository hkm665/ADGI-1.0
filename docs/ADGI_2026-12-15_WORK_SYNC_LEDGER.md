# ADGI 2026-12-15 Work Synchronization Ledger

> Purpose: record the afternoon/evening ADGI work that can be verified from GitHub PRs, commits, CI runs, and the collaboration issue.
>
> Evidence boundary: this is a reconstructed synchronization ledger, **not** a recovered copy of the original temporary `EXPERIMENT_NOTES.md`. The original standalone note was not found in the accessible working files or in PR #13's changed-file list. Do not treat this ledger as the original raw experiment log.

## 1. Cloud repository inventory

Repository: `hkm665/ADGI-1.0`

| Workstream | Cloud location | Contents verified | State at audit |
|---|---|---|---|
| Conversation-aware NLP / Native Transformer integration | PR #4, branch `chatgpt/nlp-system-integrated-20261214` | 97 changed files: NLP system, semantic frames, dialogue state, native Transformer/tokenizer/training/SFT, benchmark/evaluator, TaskCandidate compiler, runtime handlers, tests, workflows and design docs | Open, not merged; latest observed head `b451db03962c317c7343cca8ea22f162dd19715a`; latest observed ADGI focused/full-suite and Native Transformer runs failed. |
| Numerical training divergence investigation | PR #8, branch `chatgpt/trace-training-divergence-20261214` | 29 changed files covering experiment tracing and numerical diagnostics | Open, not merged. |
| Unified cognitive fabric research package | PR #10 | Five documents: `ADGI_COGNITIVE_FABRIC_ENGINEERING_SPEC.md`, `ADGI_CONVERSATION_BENCHMARK_PROTOCOL.md`, `ADGI_SEMANTIC_FIELD_INTEGRATION_AUDIT.md`, `ADGI_TRAINING_CORPUS_GOVERNANCE.md`, `research/UNIFIED_COGNITIVE_FABRIC_DESIGN.md` | Open, not merged. |
| Expert review integrity | PR #11 | Five changed files; author identity and review artifact integrity hardening | Open, not merged. |
| Native NLP / SFT CI regression repair | PR #12, branch `chatgpt/ci-regression-repair-20261215` | Nine changed files across workflow, NLP/provider/prompt, evaluator/training scripts and tests | Open, not merged; latest observed ADGI test suite pending and Native Transformer run in progress. |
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

## 4. Explicit synchronization gaps / caveats

1. The original standalone `EXPERIMENT_NOTES.md` was not located. Its original bytes and any uncommitted raw notes cannot be claimed recovered. This ledger only consolidates verifiable facts from cloud records.
2. PRs #4, #8, #10, #11, #12 and #13 were open and unmerged at the time of this audit. Their contents are on cloud branches/PRs, not yet integrated into `main`.
3. PR #4's latest observed validation was not green. Do not infer success from earlier commits or focused subsets.
4. PR #12 validation was still running/pending at the time of this audit.
5. PR #13's successful focused workflow is not a substitute for full-suite validation across the repository.
6. No claim is made here that every transient local file, raw checkpoint, training corpus shard, or untracked experiment output has been uploaded. Those require an actual artifact inventory and checksums; filenames mentioned in conversation alone are not proof of file persistence.

## 5. Required closure criteria

- Recover or explicitly reconstruct missing experiment notes while preserving the distinction from original raw logs.
- For each PR, record exact head SHA and exact-head focused/full-suite/experiment status.
- Preserve failed gates and failed CI runs; do not overwrite them with later summaries.
- Verify artifact presence and SHA-256 for any raw datasets, checkpoints, corpora, reports or logs claimed as uploaded.
- Keep PR merge state separate from cloud synchronization state.
