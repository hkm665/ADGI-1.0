# Practice-derived experience experiment — protocol addendum

This addendum tightens the 2026-12-28 preregistration. It does not report results, authorize training, or select a production architecture.

## 1. Operational definition

For this experiment, **practice** means a repeated closed loop:

1. receive a held-out-from-training dialogue scenario;
2. generate an initial response using the current checkpoint;
3. obtain outcome feedback that is explicitly contingent on that response;
4. revise the response;
5. train on the episode under a frozen objective;
6. later test on new scenario families without providing the training-time answer or feedback.

Merely adding more dialogue examples, generating synthetic conversations, or repeating epochs is not practice under this definition. The experiment tests feedback-contingent learning, not a claim that the model experiences human-like understanding.

## 2. Corrected experimental arms

For each seed and training scenario, preserve the exact prompt, initial attempt, feedback, corrected answer, tokenization, and evaluator record.

- **P — passive demonstrations:** prompt plus approved final answer.
- **PF — contingent practice:** prompt plus the model's own attempt, response-specific feedback, and corrected answer.
- **YF — yoked/non-contingent feedback:** prompt plus an attempt and feedback/correction episode from a paired run or matched scenario, deliberately not contingent on this model's own error pattern. Match episode count and approximately match sequence length.
- **PM — passive compute/token matched:** passive demonstrations only, with additional examples/replays sufficient to match PF's successful supervised target tokens, optimizer updates, and approximate compute.

PF versus YF tests whether feedback being contingent on the learner's own attempt matters. PF versus PM tests whether any gain exceeds extra training budget. P remains the ordinary baseline.

## 3. Loss masking and target integrity

Never optimize the model to reproduce its own incorrect initial attempt as a desired answer.

- In PF/YF episodes, the initial attempt is context only and receives zero loss.
- Evaluator feedback may be a supervised target only if it is human-authored/reviewed and the experiment explicitly measures the ability to interpret feedback. Otherwise it is context only.
- The corrected final response is the principal assistant target and is loss-bearing.
- Record prompt tokens, attempt-context tokens, feedback-context tokens, corrected-answer target tokens, padding tokens, and successful optimized target tokens separately.
- Compare target-token counts and optimizer updates exactly; report sequence tokens and FLOPs/elapsed time separately.
- Ensure the loss mask is shifted consistently with causal next-token prediction and EOS is included exactly once in the corrected target.

## 4. Feedback quality and evaluator independence

Feedback must not be generated and judged by the same trainable model.

Use two classes of checks:
- **Objective checks:** deterministic validators for explicit constraints, required content, format, arithmetic or tool-verifiable outcomes where applicable.
- **Communication quality:** blinded human assessment of relevance, correctness, completeness, clarity, and conversational appropriateness. Use at least two raters and adjudicate disagreements under a frozen rubric.

An LLM judge may be logged as an exploratory signal, but cannot be the sole oracle or ground truth. The evaluator, rubric, and feedback templates must be frozen before confirmatory runs.

## 5. Training and evaluation boundaries

- Training scenarios, development scenarios, and sealed test scenarios must be disjoint by scenario family, source lineage, and paraphrase cluster.
- The model may generate attempts only for the training partition. Do not generate feedback on sealed-test cases.
- The sealed test evaluates the final checkpoint with the same fixed inference path for every arm. Do not give PF special evaluator access at test time unless the research question explicitly tests a runtime feedback loop; if such a loop is tested, report it as a separate condition.
- Use a fresh conversation state per test case and freeze decoding.
- Report results both on ordinary dialogue cases and feedback-relevant cases. Do not let a narrow constraint-following gain stand in for general conversation improvement.

## 6. Failure modes and interpretation

Explicitly inspect:
- error imitation from unmasked attempt tokens;
- learning evaluator phrasing instead of improving answers;
- reward hacking or satisfying validators while becoming less helpful;
- feedback leakage between train/dev/test;
- improvements caused only by extra corrected-answer exposure;
- regressions in normal no-feedback dialogue, answer length/completeness, repetition, EOS behavior, and held-out NLL.

If PF beats PM but not YF, the evidence does not establish that feedback contingent on the model's own attempt is the active ingredient. If PF beats YF but not PM, the evidence does not establish a benefit beyond additional training budget. Adoption requires the preregistered primary endpoint and non-regression conditions to pass.

## 7. Readiness gate

Before any confirmatory run, verify:
1. the baseline model and checkpoint are reproducible from the exact code/data/tokenizer/config fingerprints;
2. a human-adjudicated dialogue benchmark and sealed split exist;
3. the feedback rubric and independent objective validators are frozen;
4. a unit test proves initial-attempt labels are fully masked and corrected-answer labels are scored correctly;
5. rights/provenance approval exists for every training record;
6. user authorization for the actual training run is explicit.

Until these gates pass, only protocol design and non-training engineering tests are permitted.
