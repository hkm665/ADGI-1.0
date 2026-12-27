# ADGI practice-derived experience — readiness audit (2026-12-28)

**Status: NOT READY for a confirmatory practice-feedback experiment. No training was started by this audit.**

This document records repository evidence inspected on branch `adgi/12-layer-attention-diagnostics-20261226` at commit `3f1de4e826693734d0c5bd28990e54ae959b9a14`. It is a readiness audit, not an experimental result.

## Findings

### 1. Existing evaluation assets do not yet provide the required general-dialogue gold benchmark

- `benchmarks/nlp_understanding_cases.json` contains 30 Chinese author-written structured-understanding cases. Its own metadata says assertions are not independently human-annotated gold; it is evaluation-only and forbidden for training.
- `docs/NATIVE_MULTITURN_EVALUATION_V1.md` defines a stronger native-checkpoint evaluation contract: held-out split, human-adjudicated labels, at least two annotators, adjudication, provenance, and ten dialogue phenomena.
- The evaluator implementation exists, but this audit did not find a corresponding approved human-adjudicated held-out dataset in the inspected benchmark assets.
- Therefore neither the 30-case structured suite nor the evaluator code alone can establish broad natural-language conversation ability or serve as the sealed test for the practice experiment.

### 2. Existing dialogue SFT data code is not a practice-feedback episode pipeline

- `adgi/native_dialogue_sft_data.py` builds assistant-only causal SFT windows and ensures each supervised window retains user context.
- It verifies supervised assistant target token coverage exactly once and includes EOS in the target accounting.
- It does not currently represent the experiment's distinct fields for initial attempt, response-contingent feedback, revised answer, evaluator provenance, or per-token loss masks across those segments.
- The current tests cover continuation windows and retained user context. They do not prove that an incorrect initial attempt is fully masked while the corrected response is supervised.
- Thus the addendum's loss-mask rule is a protocol requirement, not an implemented-and-tested capability yet.

### 3. Corpus authorization remains a hard blocker

- `docs/ADGI_COMMUNICATION_CORPUS_AUDIT_DECISION_2026-12-27.md` explicitly records that OASST1, CEDD, and Topical-Chat are not approved for formal pretraining or dialogue SFT.
- Passing audit workflows do not constitute legal approval, full privacy clearance, or training authorization.
- Do not generate practice episodes from these sources for formal training until the source-specific rights/provenance and privacy gates are completed and the final prepared data is approved.

### 4. Reproducible baseline and confirmatory comparison are not ready

The experiment protocol requires a reproducible baseline checkpoint, frozen tokenizer/config/data fingerprints, a sealed independent benchmark, frozen evaluator/rubric, and at least five paired seeds. This audit did not establish that all of those prerequisites currently exist together for the intended general-dialogue task.

## Readiness matrix

| Requirement | Repository evidence | Status |
|---|---|---|
| Preregistered P/PF/YF/PM comparison | Experiment protocol and addendum exist | Present as protocol |
| General dialogue sealed gold set | Evaluator contract exists; 30-case suite is structured Chinese assertions, not human gold | Blocked |
| Practice episode data schema | Existing assistant-only SFT dataset only | Missing |
| Initial-attempt loss masking regression test | No practice-specific implementation/test found | Missing |
| Independent frozen feedback process | Specified in protocol; no frozen operational evaluator package established | Blocked |
| Approved training corpus | Corpus decision says all audited candidates NOT_APPROVED | Blocked |
| Reproducible baseline for this comparison | Not established by this audit | Unverified |
| Five-seed confirmatory execution | Not run; prerequisites incomplete | Not started |

## Required next work (in order)

1. Prepare and independently adjudicate an English general-dialogue held-out benchmark, split by conversation/scenario family and paraphrase cluster. Keep it evaluation-only and seal its content and digest before model comparisons.
2. Complete rights/provenance and privacy approval for the exact training sources and final prepared files. Do not treat dataset-card labels or CI success as approval.
3. Freeze the baseline model, tokenizer, code, data, and configuration fingerprints; verify deterministic initialization and checkpoint reproduction.
4. Implement a typed practice episode schema with separate prompt, initial attempt, feedback, corrected answer, evaluator identity/version, provenance, and token-level supervision mask.
5. Add tests proving every initial-attempt token is ignored by loss, corrected-answer tokens are supervised exactly once, EOS is included exactly once, and truncation cannot accidentally expose incorrect-attempt tokens as targets.
6. Freeze the independent feedback rubric and objective validators. Human-review subjective communication quality; an LLM judge must not be the sole oracle.
7. Run only an engineering smoke with synthetic fixtures first. This validates data flow, not learning benefit.
8. After the preceding gates and explicit authorization, execute paired five-seed P/PF/YF/PM experiments and report per-seed outcomes, uncertainty, token/update/compute matching, and regressions.

## Decision

**Do not start the practice-feedback training experiment yet.** The next productive step is to build and validate the missing benchmark and episode-data/test infrastructure while corpus approval proceeds. No claim is made that practice-derived learning helps or hurts ADGI.
