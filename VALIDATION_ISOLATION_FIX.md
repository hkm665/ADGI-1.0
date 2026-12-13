# Validation isolation correction (E-01/E-02 partial)

This patch is a narrow correction on top of ChatGPT's search-contract baseline.

## Fixed in this patch

- `structure_competition` preserves the order produced by the training-only candidate generator. Validation/holdout residuals no longer reorder the candidate list.
- The supplied holdout is explicitly labeled `VALIDATION_ONLY_NOT_SEALED_TEST`; it still filters candidates into survivors, so it is a model-selection set and must not be reported as a final untouched test set.
- `model_misspecification` derives candidate feature names exclusively from TRAIN observations. Validation observations must match the training feature schema and cannot introduce validation-only features.
- Output metadata records that feature search is TRAIN-only and validation is used only for candidate evaluation.

## Not solved by this patch

- No immutable TRAIN/VALIDATION/SEALED_TEST package generator or freeze/unseal protocol is added.
- The discovery pipeline still needs a complete call-site audit and a separate sealed-test protocol.
- No-prior structural candidate generation remains OPEN.
- This does not establish independent blinding or external validity.

## Status

Code changes are committed as a reviewable patch, but tests remain `PATCHED_PENDING_TEST` until Doubao runs the focused and full test suites.
