# BAPL predictive-utility objective: design gate

Date: 2027-01-01
Branch: `research/oasst1-pair-aware-history-20261231`

## Why this gate is required

The corrected candidate-utility experiments show that compression-only phrase selection is not a reliable proxy for predictive usefulness on the current synthetic task. The current greedy objective maximizes exact serialized token-stream savings minus tokenizer metadata cost. It does not estimate whether a newly introduced phrase embedding will be useful to the Transformer.

The existing experiment also has only one held-out validation split. That split must not be repeatedly used to choose utility weights or scoring variants and then be presented as an untouched final result.

## Data roles

The next experiment must make these roles explicit:

1. **Base-model training split**: trains the small diagnostic model from random initialization. It is never used for final reporting.
2. **Candidate mining/scoring split**: proposes candidates and estimates the model-based utility term. This is training-side data, not a final evaluation set.
3. **Embedding-adaptation split**: updates the newly added rows after vocabulary growth. It must be disjoint by source document from the candidate scoring split; otherwise the experiment cannot separate candidate scoring from adaptation exposure.
4. **Final held-out split**: used once after all candidate scoring and adaptation decisions are frozen. No utility weight, candidate policy, or early-stop decision may be selected from this split.

The current synthetic corpus is too small to support a credible four-way split. Expand the synthetic generator with independently sampled templates and held-out lexical combinations, or report the result as a pipeline/mechanism diagnostic only. Do not silently split duplicated strings into nominally independent examples.

## Candidate predictive signal: first probe

Do not add a semantic taxonomy, language-specific ID ranges, or hard-coded phrase classes.

The first model signal should be measured by the frozen base model on candidate-scoring documents:

- Locate exact candidate occurrences in the tokenizer's reversible byte stream.
- Map occurrence boundaries to base-token positions only when both byte boundaries coincide with token boundaries. Count and report skipped occurrences; do not silently approximate offsets.
- Use the model's causal next-token logits to calculate the conditional negative log-likelihood of the candidate continuation, conditioned on its preceding context.
- Aggregate per occurrence and normalize by candidate UTF-8 byte length, then retain dispersion across contexts. This makes candidate lengths comparable and exposes candidates that are predictable in only one duplicated context.
- Keep the signal observational: the base model is frozen during scoring. No gradient update or held-out feedback is allowed in candidate selection.

This first probe is **not yet a proof of new-embedding utility**. Low conditional NLL can mean the continuation is easy to predict, but does not establish that collapsing it into one token improves the Transformer. It is a screening signal whose value must be tested against final held-out BPB after controlled growth and adaptation.

## Objective comparison

Keep three policies separate:

A. Existing exact compression-only marginal gain (unchanged baseline).

B. Repeated-span control matched by exact UTF-8 phrase-byte-length multiset and occurrence frequency (existing negative/alternative control).

C. Hybrid score combining exact compression gain with a normalized predictive signal. Define normalization and coefficient before running the final held-out evaluation. Report both raw components and the final score; never hide a negative predictive contribution behind a composite score.

The hybrid must not alter the production/default tokenizer. The experiment should first test whether it selects a measurably different candidate set, then whether that set improves final held-out BPB after the same initialization and adaptation protocol.

## Required fairness and diagnostics

For each policy and seed, record:

- selected phrases, byte lengths, occurrence counts, exact compression gain, predictive NLL mean and dispersion;
- candidate scoring forward passes, scored/skipped occurrences, model FLOPs proxy or input positions, and wall time;
- identical pre-growth model and optimizer state;
- identical initialization for newly appended rows across compared arms;
- old embedding and optimizer-state prefix preservation, zero new optimizer moments at resize, tied-head preservation;
- optimizer steps, supervised target positions, raw UTF-8 bytes, non-padding input tokens, padded input positions, and wall time;
- final held-out loss and BPB, with no tuning on that split.

A comparison that matches only optimizer steps is not compute-matched. A comparison that matches only target positions is also not compute-matched. Report all exposure measures.

## Stop conditions

Do not proceed to a formal utility claim if:

- candidate byte boundaries cannot be mapped exactly to base-token boundaries;
- scoring and adaptation documents overlap;
- final held-out data influences the utility coefficient or candidate policy;
- the scoring cost is omitted;
- the control and hybrid arms do not start from identical model/optimizer states and identical appended-row initialization;
- the synthetic corpus contains duplicate leakage across nominal splits.

No OASST1 access, download, preparation, or training is part of this design. No production tokenizer change, merge, deployment, or release is authorized.

## Immediate implementation sequence

1. Add a deterministic synthetic corpus generator that can produce disjoint document groups with independently sampled lexical combinations.
2. Add exact byte-to-token boundary mapping tests, including existing phrase-token overlaps and UTF-8 multibyte text.
3. Add a frozen-model candidate continuation NLL scorer with explicit skipped-occurrence accounting.
4. Add the pre-registered hybrid ranking rule and an experiment workflow; keep compression-only and matched-control arms.
5. Run cloud CI on the synthetic-only branch and publish the full per-seed artifact plus a report before drawing conclusions.
