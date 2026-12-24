# ADGI evidence-conditioned answer SFT approval gate

## Scope

`scripts/train_native_evidence_sft.py` is an internal training tool. It trains the separate `native-evidence-conditioned-answer-sft-v1` objective: the model receives a question and provenance-bearing evidence as context, while loss is applied only to the reviewed free-form answer. It is not the semantic-frame JSON objective and is not part of a customer inference package.

This trainer requires both:
- Per-example and per-evidence review fields in the JSONL, validated by `adgi.native_evidence_sft_data`.
- A separate human-approved manifest bound to the exact raw JSONL bytes.

Neither a public URL nor a license label alone establishes permission to train. The approval manifest represents an explicit human decision backed by evidence.

## Required approval manifest

Pass `--approval-manifest path/to/approval.json`. The JSON object must have:

```json
{
  "schema": "adgi-evidence-sft-approval-v1",
  "approval_status": "approved",
  "training_rights_approved": true,
  "approved_by": "named reviewer or approving authority",
  "approval_ref": "stable reference to the signed review record",
  "approved_at": "2026-12-24T00:00:00+00:00",
  "jurisdictions": ["NL"],
  "permitted_uses": ["model_training"],
  "dataset_sha256": "SHA-256 of the exact JSONL file bytes"
}
```

The digest is byte-exact: changing whitespace, line endings, ordering, or any row invalidates the approval. The timestamp must be ISO-8601 with a timezone. The jurisdictions and permitted uses must be explicit.

Each row must independently pass the data loader's checks:
- `review.training_authorized=true`
- `review.license_status=approved` and a non-empty `license_ref`
- `review.expert_review_status=approved` and a non-empty `reviewer_ref`
- `review.independent_verification_status=passed` and a non-empty `verification_ref`
- Every evidence item has approved license evidence, a source reference, domain, and verification status.

The trainer checks the aggregate approval digest before reading the pretrained checkpoint or constructing the model. It validates every row and the leakage-safe train/validation split before seeding the training RNG. Model loading used for token/context preflight restores the caller's Python/Torch RNG state; training seeds are applied only after those checks pass.

## Artifact and phase boundary

The output checkpoint records the exact dataset digest and approval metadata, pretrained checkpoint digest, split identities, and answer-only loss scope. It is a training artifact, not a customer release bundle. Optimizer/training tools, raw source data, review records, and internal evaluation material remain in the private research system.

The existing semantic-frame SFT remains a distinct intermediate-understanding objective. The evidence-conditioned answer SFT does not replace it. A trained checkpoint still requires a separate, blind, human-adjudicated multi-turn natural-language evaluation before any capability claim or release decision.

## Test fixture warning

CI's small evidence-answer examples are synthetic fixtures used to exercise the loader and training lifecycle. Their passing tests prove only that the pipeline and fail-closed approval checks operate; they do not constitute an approved production dataset or evidence of useful dialogue capability.
