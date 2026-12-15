# Native Transformer Evidence-Use Evaluation

The evaluator runs the same Native answerer over three controlled arms:

1. **No evidence**: tests whether the model abstains instead of inventing a fact.
2. **Verified evidence**: tests whether it uses evidence-supported claim IDs.
3. **Conflicting evidence**: tests whether it detects conflict and avoids asserting a disputed claim.

Gold claim IDs and expected abstention/conflict labels remain inside the evaluator and are never passed to the answerer. The answerer receives only the question and evidence snippets.

Report claim precision/recall, unsupported-claim rate, abstention precision/recall, and conflict-detection precision/recall per arm. Preserve per-case outputs. Run the exact same frozen checkpoint and tokenizer across all arms.

This harness evaluates a structured claim interface. It does not yet score free-form answer factuality, citation correctness, reasoning quality, or general language understanding. A real model adapter must map generated answer text to claim IDs using an independently validated claim extractor; do not use gold labels or the evaluator itself to extract claims.
