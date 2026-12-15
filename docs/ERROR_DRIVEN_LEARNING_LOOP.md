# ADGI error-driven learning loop: review before learning

## Purpose

Turn measured model failures into reproducible, provenance-bound review work without allowing evaluation labels to leak into training or letting a model grade its own output.

## Current implementation

`scripts/evaluate_native_multiturn_dialogue.py` emits `error_review_queue` entries whenever one or more semantic-frame fields mismatch. Each entry contains:

- deterministic review ID derived from dataset digest, case ID and turn index;
- source dialogue prefix and current utterance;
- predicted semantic frame and names of mismatched fields;
- phenomenon tags and provider/checkpoint/prompt provenance;
- source split, review status and an explicit `training_eligible=false` marker.

The queue deliberately excludes gold semantic-frame labels and expected values. It is an evidence packet for a separate adjudication step, not a training corpus.

## Required lifecycle

1. **Detect:** run a versioned evaluation dataset against an immutable model/checkpoint and prompt contract.
2. **Capture:** preserve the error packet and its source hashes. Do not edit the original report.
3. **Adjudicate:** independent human reviewers inspect the source dialogue and model output. At least two annotators plus adjudication are required for any training label, consistent with the existing heldout dataset contract.
4. **Re-version:** create a new training/development dataset version with provenance to the adjudication record. Never copy sealed test gold labels into training.
5. **Train experimentally:** compare frozen baseline, candidate update and (where relevant) adapter/full fine-tune using the same training budget and seed protocol.
6. **Check retention and transfer:** evaluate both the new target task and previously learned task families. Report acquisition, retention, regressions, and cross-family generalization separately.
7. **Promote only with evidence:** require sealed test results and a documented rollback artifact. No automatic promotion is implemented by this queue.

## Non-goals and safety boundaries

- No automatic training, optimizer step, memory promotion, or checkpoint mutation.
- No gold-label export from the heldout benchmark into the review queue.
- No claim that a lower exact-match error rate alone establishes general intelligence.
- No automatic conversion of model predictions into verified facts.

## Suggested commands

Run the evaluator as usual; the resulting JSON report includes `error_review_queue`. Review packets can be extracted from that field for independent adjudication. Keep the original report, dataset digest, checkpoint digest and prompt version together as one experiment record.

## Next experiment layer

The next layer should be a controlled transfer matrix: train on one task family, test on structurally related but lexically/template-disjoint families, and compare against a no-transfer baseline. Split by normalized semantic skeleton and source/template family, not random rows. Report both target-task acquisition and source-task retention. The current review queue supplies audited failure evidence but does not itself implement that transfer experiment.