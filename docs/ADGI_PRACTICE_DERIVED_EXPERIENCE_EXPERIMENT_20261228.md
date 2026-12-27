# ADGI practice-derived experience: preregistered comparison

**Status: protocol only; no experiment has run and no learning-method conclusion is claimed.**

## Research question

Does training from model attempts followed by reliable outcome feedback improve held-out natural-language dialogue ability and transfer, compared with passive learning from successful dialogue examples alone?

The statement that people acquire experience through practice is a motivation for this question, not evidence that the same mechanism will improve ADGI.

## Hypotheses (not findings)

- H1: practice-and-feedback training may improve adaptation to corrections and multi-turn constraint changes.
- H2: any apparent gain may be explained by extra tokens, extra optimization, or exposure to corrected answers rather than practice itself.
- H3: gains may be task-family-specific and fail to transfer to unseen dialogue situations.
- H4: practice may also cause regressions, including verbosity, overfitting to feedback style, repetition, or loss of ordinary language fluency.

All hypotheses remain open.

## Experimental arms

Use the same randomly initialized model architecture, tokenizer, initialization seed, base corpus, optimizer, decoding settings, and held-out evaluation set within each seed.

1. **Passive baseline (P):** train on successful, human-reviewed dialogue demonstrations.
2. **Practice-feedback (PF):** model attempts a dialogue response; an independent, frozen evaluator supplies outcome feedback and a corrected target; the model trains on the attempt-feedback-revision sequence.
3. **Yoked-feedback control (YF):** use the same attempt/feedback/revision records generated for PF, but assign them without allowing the current model's own preceding attempt to determine the next practice case. This controls for extra feedback data and token exposure.
4. **Compute/token-matched passive control (PM):** continue passive training to match PF's successful supervised target tokens and optimizer updates. This controls for additional training budget.

The evaluator/oracle must be independent of the model being trained. Subjective dialogue judgments require blinded human review; an unreviewed model-generated reward is not ground truth.

## Data and leakage controls

- Split by conversation tree and scenario/task family, not by individual utterance or paraphrase.
- Keep training, development, and sealed test families disjoint.
- Freeze all prompts, evaluator versions, scoring rubrics, correction policies, and decoding settings before the sealed test.
- Do not use sealed-test feedback for training, prompt tuning, reward tuning, or checkpoint selection.
- Record dataset/source revisions, licenses, provenance, hashes, preprocessing, and exact token counts.
- Do not begin real-corpus training until the existing rights/provenance gates are satisfied and the user authorizes it.

## Evaluation

Report each metric separately for seen-family development and unseen-family sealed test:

- user-intent and dialogue-act accuracy;
- answer relevance, factual correctness, and completeness (blinded human ratings where needed);
- multi-turn reference and persistent-constraint retention;
- correction uptake and ability to recover after an incorrect attempt;
- transfer to new entities, phrasings, and scenario families;
- repetition, contradiction, premature EOS, missing EOS, and truncation;
- held-out assistant-target NLL and exact supervised-target-token denominator;
- successful target tokens, optimizer updates, wall-clock time, and total compute.

Do not collapse all outcomes into a single score. A practice arm is not better if it improves correction uptake while materially damaging ordinary response quality or answer completeness.

## Replication and analysis

- Start with a small engineering smoke only to verify data flow and evaluator integrity; it is not evidence of learning benefit.
- Run at least five independent seeds for the confirmatory comparison, with paired initialization and matched data/order wherever possible.
- Publish per-seed outcomes, paired differences, uncertainty intervals, failures, and all exclusions.
- Predefine the primary endpoint as the paired difference in unseen-family dialogue task success for PF versus PM. Treat the other measures as secondary and report them even when they disagree.
- Require a positive, practically meaningful effect with uncertainty excluding zero, plus no material regression in completeness, fluency, or held-out NLL, before considering the practice arm a candidate for adoption.
- If PF does not outperform the matched controls, do not attribute any gain to practice-derived experience.

## Execution gate and interpretation

The repository's current general-language baseline, independent held-out benchmark, and corpus rights gates must be ready first. This protocol does not authorize formal training, data acquisition beyond approved sources, or a change to the production learning architecture.

A passing software test proves only that the experiment can execute. Only replicated held-out results can support a claim about learning benefit.
