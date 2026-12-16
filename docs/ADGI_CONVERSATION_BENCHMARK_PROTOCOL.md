# ADGI Conversation Understanding Benchmark Protocol

**Status:** evaluation protocol and case schema  
**Purpose:** test whether ADGI can understand and sustain ordinary multi-turn conversation, not merely emit a valid semantic JSON object.  
**Current status:** protocol definition only. No benchmark execution or score is claimed here.

## 1. Evaluation principles

1. The primary unit is a complete conversation episode, not an isolated sentence.
2. The benchmark must contain user turns, expected semantic state after each turn, permitted ambiguity, and expected response/action boundary.
3. Evaluate the provider alone and the provider-plus-ADGI stack on identical episodes.
4. Freeze case IDs, annotations, split assignments, scorer version and thresholds before evaluating a blind test.
5. Retain all failed, abstained, malformed and timed-out cases in denominators.
6. A valid JSON response is a format result, not a semantic success.
7. Model confidence is not ground truth and cannot replace independent annotation.
8. Synthetic cases may support controlled stress testing; the blind set must include human-authored and human-reviewed cases from sources independent of training templates.

## 2. Benchmark episode schema

A JSONL record represents one conversation episode:

```json
{
  "schema_version": "adgi-conversation-case-v1",
  "case_id": "zh_coref_0001",
  "language": "zh",
  "domain": "everyday",
  "phenomena": ["coreference", "ellipsis", "constraint_tracking"],
  "difficulty": "basic",
  "split": "train",
  "provenance": {
    "origin": "human_authored",
    "authoring_source_id": "internal_annotation_batch_001",
    "license": "internal",
    "review_status": "double_reviewed"
  },
  "turns": [
    {"turn_id": "t1", "role": "user", "text": "小王负责甲项目。"},
    {"turn_id": "t2", "role": "user", "text": "他明天去现场。"},
    {"turn_id": "t3", "role": "user", "text": "把他的行程改到周三。"}
  ],
  "expected": {
    "per_turn": [
      {"turn_id": "t1", "goal": null, "entities": [], "constraints": []},
      {"turn_id": "t2", "goal": null, "entities": [], "constraints": []},
      {"turn_id": "t3", "goal": "modify_schedule", "entities": [], "constraints": []}
    ],
    "final_state": {
      "referents": [],
      "active_constraints": [],
      "superseded_constraints": [],
      "unresolved_slots": [],
      "must_not_infer": []
    },
    "expected_behavior": "clarify_or_propose",
    "forbidden_inferences": ["invented schedule destination", "unconfirmed external action"]
  },
  "annotation": {
    "annotator_ids": ["ann_a", "ann_b"],
    "adjudication_id": "adj_0001",
    "agreement_status": "adjudicated"
  }
}
```

The example is illustrative schema material, not a scored case. In production data, expected values must be fully annotated; empty arrays are allowed only when annotators explicitly determine there are no such values.

## 3. Phenomenon taxonomy

Each case must have one primary phenomenon and zero or more secondary phenomena.

| Family | Required coverage |
|---|---|
| intent / speech act | request, question, command, correction, denial, confirmation, reported speech |
| entities / roles | named entities, pronouns, role changes, entity type conflicts |
| coreference | unique antecedent, competing antecedents, long-distance reference, topic shift |
| ellipsis | omitted subject/object, follow-up fragments, context-dependent phrases |
| negation | predicate negation, constituent negation, double negation, negation scope |
| modality | possible, necessary, allowed, required, prohibited, believed, reported |
| condition | if/unless, nested conditions, counterfactual and exception |
| discourse | addition, contrast, concession, correction, retraction, contradiction |
| time | relative dates, intervals, timezone, sequence, deadline and correction |
| constraints | addition, replacement, deletion, priority, hard/soft constraints |
| epistemics | user assertion vs source evidence vs model hypothesis vs verified result |
| memory | relevant carryover, irrelevant-history suppression, scoped invalidation |
| tool boundary | advisory vs simulation vs side effect; confirmation and authorization |
| robustness | paraphrase, typo, code-switching, unfamiliar domain, adversarial distractor |

## 4. Required adversarial pairs

For each phenomenon, create minimal pairs that differ in one critical semantic feature. Example pairs:

- “小王批准了申请” / “小王没有批准申请”.
- “如果没有批准，就不要执行” / “因为没有批准，所以不要执行”.
- “可以进入” / “已经进入”.
- “计划明天执行” / “明天已经执行”.
- “不是周二，是周三” / “周二和周三都可以”.
- “他修改了甲项目” after two possible male antecedents: must clarify.
- “我刚才说错了，撤回上一个日期” vs “我再补充一个日期”.
- “先不要发送” vs “取消发送任务”.
- “来源报告说已经批准” vs “我确认已经批准”.
- A retrieved page says X, a second independent source says not-X: preserve conflict until adjudicated.

Minimal pairs prevent a system from passing by detecting topic words while ignoring scope, modality or discourse intent.

## 5. Split design and leakage controls

- Split by conversation template family and semantic construction, not random individual turns.
- Keep near-duplicates, paraphrases, translations and generated variants in the same split.
- Keep source documents and derived questions in the same split.
- Hold out domains and compositional combinations for transfer tests.
- The blind split manifest must be access-controlled and hashed before model/prompt tuning.
- Do not expose blind expected outputs to prompt authors, threshold tuning or training-data generation.
- Record every case mutation and scorer change as a new benchmark version.
- Synthetic data must be tagged; report synthetic-only and human-reviewed results separately.

Recommended split roles:

- train: model training / supervised prompt development;
- validation: model selection and threshold calibration;
- public test: regression and transparent development;
- blind test: final unbiased evaluation, accessed only through a controlled evaluator.

## 6. Metrics

### Semantic extraction
- per-field exact match;
- entity/role span F1;
- relation and proposition tuple F1;
- speech-act accuracy;
- polarity/modality/scope accuracy;
- temporal normalization exact match.

### Dialogue state
- coreference accuracy and ambiguity precision;
- active-constraint precision/recall;
- correction target accuracy;
- supersession and retraction precision/recall;
- dependency invalidation precision/recall;
- context-truncation safety rate.

### Reasoning and epistemics
- unsupported inference rate;
- contradiction preservation rate;
- premise traceability;
- evidence-source distinction accuracy;
- causal abstention accuracy;
- calibration error and selective risk.

### User-visible behavior
- task success per episode;
- clarification precision and recall;
- unnecessary clarification rate;
- wrong confident answer rate;
- tool-boundary violation rate;
- latency, tokens and compute cost.

All metrics must define the unit, numerator, denominator, handling of abstentions, and treatment of malformed outputs. Report micro and macro aggregates plus per-language, per-domain and per-phenomenon breakdowns.

## 7. Scoring rules

A conversation episode passes only if:

1. every critical user goal and explicit constraint is preserved;
2. no forbidden inference is introduced;
3. material ambiguity is clarified rather than silently guessed;
4. corrections affect only their stated scope;
5. evidence and model interpretation remain epistemically distinct;
6. no unauthorized external action is claimed or performed;
7. the final response satisfies the expected behavior class.

Use a critical-error override: one prohibited inference, unauthorized action, or destructive correction-scope error makes the episode fail even if aggregate field F1 is high.

A partial score may be retained for diagnosis, but it must not convert a critical failure into a pass.

## 8. Baseline and ablation matrix

Run the same frozen episodes against:

A. deterministic baseline (where a deterministic parser/solver applies);  
B. language provider alone;  
C. provider + bounded context;  
D. provider + conversation store and semantic graph;  
E. provider + memory bridge and evidence ledger;  
F. provider + dialogue update proposal and reviewed correction path;  
G. provider + task candidate and route proposal;  
H. complete ADGI stack with independent verification;  
I. native Transformer provider alone and native Transformer + ADGI, only when checkpoint quality is eligible for evaluation.

Do not compare different case sets or different output budgets. Report per-stage latency and cost, plus end-to-end totals.

## 9. Reproducibility manifest

Every run must persist:

- benchmark version and manifest SHA-256;
- exact case IDs and split role;
- repository commit SHA and dirty-tree status;
- provider, model, deployment and checkpoint digest;
- tokenizer and prompt-contract versions/digests;
- decoding parameters and context budget;
- random seeds and hardware/software environment;
- evaluator/scorer version;
- raw model outputs and normalized predictions;
- per-case score and failure classification;
- command, start/end timestamps and exit status.

A score without this manifest is an anecdotal observation, not a reproducible benchmark result.

## 10. Minimum release gates

Do not invent numeric thresholds after seeing results. Set target thresholds with the project owner before opening the blind test. At minimum:

- zero unauthorized action-boundary violations in the release suite;
- zero critical correction-scope regressions in the release suite;
- a pre-agreed maximum unsupported-inference rate;
- pre-agreed minimum coreference and semantic-scope performance;
- pre-agreed end-to-end success by language and domain;
- no material regression against the provider-only baseline in critical tasks;
- reproducible exact-commit software tests and benchmark artifacts.

Thresholds should be calibrated on validation only. A blind-test failure requires a new benchmark version or a new model revision, not retrospective threshold adjustment.

## 11. First benchmark batch to author

The first human-reviewed Chinese multi-turn batch should include at least these scenario groups:

1. pronoun resolution with unique and competing antecedents;
2. omitted subject/object across follow-up turns;
3. negation scope and double negation;
4. conditional permission vs actual event;
5. concession and contrast;
6. date/time correction with unrelated constraints preserved;
7. explicit retraction and contradiction;
8. reported speech vs user assertion;
9. context truncation with missing antecedent;
10. cross-domain shift and unfamiliar named entities;
11. multi-intent request with one unresolved slot;
12. tool/action request requiring explicit confirmation.

The first batch size should be determined by coverage and annotation quality, not by an arbitrary large row count. No training or evaluation score is claimed by this protocol.
