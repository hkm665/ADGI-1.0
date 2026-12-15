# 2026-12-15 Experiment Artifact Download & Integrity Verification

## Verification
Five GitHub Actions artifacts were downloaded successfully and SHA-256 hashed locally. The source snapshot archive and fourteen experiment/diagnostic JSON files were enumerated. The detailed artifact IDs, file sizes, and hashes are in `EXPERIMENT_ARTIFACTS_SHA256_20261215.json`.

| Artifact ID | ZIP size | SHA-256 | Contents |
|---:|---:|---|---|
| 16869119098 | 2,070,236 B | `5e84817df971ae427fe9ebd7ffc7062787e946ef5ca7513e92ffab467f552e0e` | `adgi-source.tar.gz` |
| 16870013855 | 24,713 B | `e96157bc8273562cd7870c677b3c5f67e3894912748b05003f833bbe3d3de891` | earlier compositional + conditioning results |
| 16870713730 | 24,733 B | `7ab6a36f098dcf158a1b46d5615219bfb7cb739259d776e7dbcd9044be230212` | later compositional + conditioning results |
| 16871620861 | 29,947 B | `e58562a2b3cec0947db2ea2ededeffeb97c71b142528ee5915c1461d578bf97a` | CPU dispatch trace comparisons |
| 16872400157 | 76,828 B | `cf4f99aec4b13d819e0bddff998ed825360cffea39af3d721673ee12c1af8e89` | expanded factorial diagnostics and experiment outputs |

## Findings that must remain visible

1. **Compositional context is not stable across all seeds.** Earlier artifacts 16870013855 and 16870713730 passed all five seeds. The expanded run 16872400157 failed the all-seed gate: 4/5 passed, with seed 1729 failing the clean and counterfactual variants. Do not retain only the earlier passing run.
2. **Content-only conditioning remains below acceptance.** The five-seed factorial experiment repeatedly reports `content_channel_learned=false` and `all_seed_clean_accuracy_passes=false`; content-only passes 4/5 while channel-only, combined, and robust-combined pass 5/5.
3. **Uncertainty calibration passed its synthetic gate 5/5.** This is an information-boundary mechanism result, not evidence of general language understanding.
4. **Seed diagnostic points to an interaction, not a simple one-factor cause.** In artifact 16872400157, initialization 65537 with data-order 65537 stalls at 0.5 accuracy, while that same initialization with data-order 1729 or 42424 passes. The other four tested initialization seeds pass all three tested data orders. Canonical batch ordering changes some outcomes but does not rescue the stalled cell. The diagnostic itself labels the outcome mixed/inconclusive.
5. These are synthetic mechanism/optimization experiments, **not an open-domain NLP benchmark** and not evidence of production-quality natural-language understanding.

## Preservation boundary
The downloaded ZIPs and extracted JSON files were verified in the working environment. This commit preserves their inventory and hashes, not the binary ZIP payloads themselves. The original GitHub Actions artifacts remain subject to GitHub retention. The source snapshot is a separate tarball and must not be confused with the current PR #12 head.
