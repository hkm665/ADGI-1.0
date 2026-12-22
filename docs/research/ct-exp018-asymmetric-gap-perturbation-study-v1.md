# CT-EXP-018 §71.16 — Asymmetric external-gap perturbation study

## Scope and status

This is a non-formal, deterministic, finite-matrix sensitivity experiment. It does not modify production SVD canonicalization, CT sampling, or Transformer architecture. It does not infer a model's layer count or capacity.

## Run 207 evidence reviewed

GitHub Actions Run `51072309118` tested workflow commit `8ab37d0a59e4abbc9b1152dc4873b4fbd4b32035` and completed successfully:
- 104 unit tests passed in 8.913 seconds.
- The controlled symmetric perturbation sweep produced 21 rows (7 perturbation/gap ratios × 3 coupling directions).
- The CT engineering smoke produced 30 rows across 6 cells and 5 replicates per cell; the independent validator returned `VALIDATED_COMPLETE_AND_RECOMPUTED`.
- Formal coverage job was skipped. No 30,000-replicate run was performed.
- Artifact ID: `17552159868`.
- ZIP SHA256: `e16683c0614ef263cbc7a4e2a301c73b3de34d1c67913cce62d804a0f0b0db62`.
- `spectral_perturbation_stability_sweep.json` SHA256: `3b20634aaa36075d34f9afad3184efa2f7bd3a3050b3fbcb0aa86dfe06d4bcde`.

The symmetric baseline spectrum was `[1, 2, 2, 3]`, with equal unit external gaps. The maximum overlap-matched principal angle increased monotonically from 0 to approximately 0.50610 radians as epsilon/gap increased from 0 to 0.8. The observed sine of the maximum angle remained below the recorded clipped `epsilon/(gap-epsilon)` envelope in all 21 records. At ratios 0.6 and 0.8, the envelope clipped to 1 and was therefore trivial. Lower-only and upper-only results matched because the baseline is mirror-symmetric; this is not evidence that asymmetric directions are generally equivalent.

## Why an asymmetric follow-up is necessary

A symmetric baseline cannot expose the effect of unequal external spectral gaps. The follow-up fixes the target rank at two but uses spectrum `[1, 2, 2, 2.5]`: lower gap 1.0, upper gap 0.5. Lower-only, upper-only, and two-sided couplings use the same perturbation operator norm `epsilon = fraction × 0.5`. This isolates the directional effect of the unequal gaps while keeping the perturbation norm comparable.

For every row, record:
- requested and actual perturbation operator norms;
- lower, upper, and minimum baseline external gaps;
- both overlap-matched principal angles and their minimum/maximum;
- fixed-rank versus overlap-matched geometry;
- matched external spectral separation and selected spectral components;
- the clipped comparison `min(1, epsilon/(delta-epsilon))`, where `delta=0.5`;
- whether the comparison is nontrivial and whether the observed maximum sine angle is below it.

The expected geometric control is that upper-only coupling (the smaller gap) rotates the target subspace more than lower-only coupling for the same operator norm; two-sided coupling should produce two distinct principal angles. These are deterministic construction checks, not a coverage claim.

## Theorem boundary

The Davis–Kahan-style expression is meaningful only when the target spectral cluster is isolated and the perturbation norm and baseline gap correspond to the theorem's Hermitian subspace setting. The overlap-matching algorithm is a diagnostic continuation rule, not the theorem's definition of the target subspace. A clipped bound of one is mathematically safe but conveys no useful stability information. The finite sweep cannot establish a universal eigensolver backward-error certificate, statistical coverage, causal transportability, or any Transformer layer-growth threshold.

## Implementation and CI

- Runner: `experiments/causal_transportability/asymmetric_gap_perturbation_sweep.py`
- Tests: `tests/test_asymmetric_gap_perturbation_sweep.py`
- Workflow output: `artifacts/ct_exp018/spectral_asymmetric_gap_perturbation_sweep.json`
- This note records the Run 207 evidence and the follow-up design. The asymmetric sweep results remain pending the next GitHub Actions run.
