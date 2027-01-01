# BAPL candidate utility — corrected shared-initialization and target-matched results

Date: 2027-01-01
Branch: `research/oasst1-pair-aware-history-20261231`

## Corrected fixed-raw-byte experiment

Workflow: https://github.com/hkm665/ADGI-1.0/actions/runs/53104890253
Commit: `17e1fdaa4ad56404aa9b8370d76c313cf47f51cc`
Artifact: `bapl-candidate-utility`, ID `18387776294`.

Both arms now use the exact same RNG seed when constructing and resizing the model, so their appended random embedding rows are initialized identically elementwise. They start from the same pre-growth model and AdamW states.

| Seed | Compression-selected BPB | Length-matched control BPB |
|---:|---:|---:|
| 1729 | 4.3272 | 4.2052 |
| 2718 | 4.3583 | 4.0817 |
| 31415 | 4.1608 | 4.1488 |
| 42424 | 4.4250 | 4.2444 |
| 65537 | 4.4287 | 4.0787 |
| **Mean** | **4.3400** | **4.1518** |

Paired difference (selected minus control): **+0.1882 BPB**, sample SD **0.1318**. All five seeds favor the control. At equal raw-byte exposure and optimizer steps, selected candidates produce 52 supervised targets per step, versus 114.4 for controls.

## Target-position-matched experiment

Workflow: https://github.com/hkm665/ADGI-1.0/actions/runs/53104893807
Commit: `f3d926b2860be336b433f05d10e0282080a12ea7`
Artifact: `bapl-candidate-utility-target-matched`, ID `18387049012`.

This regime matches supervised target positions per optimizer step and total optimizer steps. It uses the same selected/control phrase sets and the same shared random initialization. The selected arm repeats growth documents more often to reach the same target budget; exact byte exposure and model input workload are reported rather than hidden.

| Seed | Target budget / step | Selected BPB | Control BPB | Selected raw bytes / step | Control raw bytes / step |
|---:|---:|---:|---:|---:|---:|
| 1729 | 114 | 4.7848 | 4.3356 | 519 | 240 |
| 2718 | 110 | 4.9345 | 4.2094 | 519 | 240 |
| 31415 | 102 | 4.5923 | 4.3299 | 480 | 240 |
| 42424 | 124 | 4.9092 | 4.4024 | 558 | 240 |
| 65537 | 122 | 4.9337 | 4.2446 | 558 | 240 |
| **Mean** | **114.4** | **4.8309** | **4.3044** | **526.8** | **240** |

Paired difference: **+0.5265 BPB**, sample SD **0.1884**. Both arms receive exactly 32 optimizer steps and exactly the same target positions per step. The selected arm nevertheless processes about 2.20× the raw bytes, 1.10× the non-padding input tokens, 1.34× the padded input positions, and takes about 1.13× the wall time on average.

## Interpretation

The corrected results now support a stronger, but still bounded, conclusion:

1. The current compression-gain greedy phrase set is not improving held-out predictive quality in this synthetic task. The length- and frequency-matched repeated-span control performs better on all five seeds in both budget regimes.
2. The gap is not explained simply by fewer supervised targets: when target positions are matched, the compression-selected arm remains worse despite processing more raw bytes and somewhat more model input work.
3. This is not yet proof that the phrase-mining algorithm is generally harmful. The study uses one small synthetic corpus, one two-layer diagnostic Transformer, eight added phrases, and a particular candidate control procedure.
4. The measured objective mismatch is now concrete: optimizing serialized token-stream savings alone can select phrases that compress aggressively without helping the model predict held-out text.
5. Do not enable the current compression-only candidate policy as a default based on these results. Do not add hard-coded semantic classes or language-specific token partitions as a workaround.

## Next algorithmic direction

Test a candidate objective that combines exact serialized-cost gain with a model-based predictive utility term. Keep the compression-only miner as the baseline and the matched repeated-span control as a negative/alternative control. The utility term must be estimated on training-side data only, with independent held-out evaluation, and its compute cost must be reported. First test whether it improves the selected set before changing production tokenizer behavior.

## Scope

All data here are synthetic. No OASST1 access, download, preparation, or training occurred. No default tokenizer change, merge, deployment, or release is authorized.
