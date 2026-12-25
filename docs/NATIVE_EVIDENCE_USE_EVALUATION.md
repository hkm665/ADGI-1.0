# Native Transformer Evidence-Use Evaluation

> **Status:** controlled evaluation design. No evidence-use capability gain is claimed until the same checkpoint is tested across all arms on held-out reviewed cases.

The evaluator runs the same Native answerer over three controlled arms:

1. **No evidence**: tests whether the model abstains instead of inventing a fact.
2. **Verified evidence**: tests whether it uses evidence-supported claim IDs.
3. **Conflicting evidence**: tests whether it detects conflict and avoids asserting a disputed claim.

Gold claim IDs and expected abstention/conflict labels remain inside the evaluator and are never passed to the answerer. The answerer receives only the question and evidence snippets.

Report claim precision/recall, unsupported-claim rate, abstention precision/recall, and conflict-detection precision/recall per arm. Preserve per-case outputs. Run the exact same frozen checkpoint and tokenizer across all arms.

The evaluator also accepts free-form model output when an independent `claim_extractor` is supplied. `PatternClaimExtractor` is a deterministic baseline over manually authored regex patterns: unmatched assertion sentences become explicit unmapped claims and are counted as unsupported. These patterns are evaluator-side and are never passed to the answerer.

`NativeTransformerEvidenceAnswerer` invokes the actual Native Transformer `generate()` method. Evidence is encoded as the Native Transformer's cognitive-context prefix with source, trust, version, validity and scope metadata; it is not merely appended to a separate NLPSystem rule path. The adapter rejects a question/evidence prefix that cannot fit in the checkpoint context window rather than silently dropping provenance. Plain string evidence is treated as candidate/unverified; real benchmarks should provide structured evidence records with explicit verification status and source references.

The harness now measures a real model-generation path when configured with a trained checkpoint, but a tiny random-checkpoint smoke test proves only API wiring and evidence-token injection. It does not prove that the model learned to understand evidence. Free-form factuality, citation correctness, broad reasoning quality and general language understanding still require independently adjudicated datasets and held-out comparisons.
