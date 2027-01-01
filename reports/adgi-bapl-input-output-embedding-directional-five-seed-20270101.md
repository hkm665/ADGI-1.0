# BAPL input/output embedding adaptation: five-seed directional ablation (2027-01-01)

## Question

When a newly added phrase token is adapted, does its benefit come from its input representation, its output-class weight, or both?

## Experimental design

The experiment uses the same compression-selected eight-phrase set in three arms:

1. **Tied:** input embedding and output classifier share each new row.
2. **Input-only:** the tied matrix is split after expansion; only the input embedding's new rows are trainable. The output matrix is fixed.
3. **Output-only:** the tied matrix is split after expansion; only the output classifier's new rows are trainable. The input embedding is fixed.

For each seed, all three arms start from the same scratch-trained two-layer diagnostic Transformer, the same tokenizer expansion, and byte-identical initial input/output rows. The Transformer and all pre-existing vocabulary rows are frozen. The input-only and output-only arms use the same adaptation examples, sampled in the same order, with the same number of optimizer steps and identical tokenized batches.

### Optimizer-state confound and correction

An initial run exposed an AdamW bias-correction confound: the tied arm inherited the pretraining optimizer step counter, while directional arms initially started at step zero. That comparison was not used.

The corrected study aligns the AdamW step counter at adaptation start across all three arms (64). New-row first and second moments are zero in every arm. The tied arm retains its full migrated optimizer state; the directional arms use fresh zero-moment states with the inherited step age. This isolates the new-row update direction while keeping bias-correction age equal.

### Data and compute controls

- Five seeds: 1729, 2718, 31415, 42424, 65537.
- Synthetic compositional corpus only; no third-party pretrained weights.
- Four document-disjoint roles: base-model training, candidate mining/scoring, embedding adaptation, final held-out evaluation.
- Same phrase set in all three directional arms per seed.
- Exactly matched adaptation target positions and raw UTF-8 bytes across tied/input-only/output-only arms within each seed.
- 32 adaptation steps, batch size 16.
- No OASST1 data.

## Held-out results

Lower bits-per-byte (BPB) is better.

| Seed | Tied | Input-only | Output-only |
|---:|---:|---:|---:|
| 1729 | **2.1877** | 2.2063 | 2.2090 |
| 2718 | **2.0097** | 2.0225 | 2.0523 |
| 31415 | **2.0789** | 2.0971 | 2.1334 |
| 42424 | **2.1980** | 2.2080 | 2.2412 |
| 65537 | **2.1200** | 2.1271 | 2.1605 |
| **Mean** | **2.1189** | **2.1322** | **2.1593** |
| **Sample SD** | **0.0783** | **0.0783** | **0.0730** |

Paired differences (second arm minus first; positive means the first arm is better):

- Output-only minus input-only: mean +0.0271 BPB, sample SD 0.0137; input-only wins 5/5 seeds.
- Input-only minus tied: mean +0.0133 BPB, sample SD 0.0050; tied wins 5/5 seeds.
- Output-only minus tied: mean +0.0404 BPB, sample SD 0.0120; tied wins 5/5 seeds.

Prediction-target counts were exactly identical across the three arms within each seed: 12,346; 11,897; 12,143; 12,769; and 11,805 respectively. All arms also used identical raw-byte exposure within each seed. Old input and output prefixes remained unchanged in all results.

## Interpretation

1. In this narrow synthetic task, learning the new token as an **input representation** is more useful than learning it only as an output class: input-only beats output-only in all five seeds.
2. The **tied input/output representation** is best of the three in all five seeds. This suggests complementary value from allowing the same new row to participate in both roles, rather than either role alone.
3. The effect is modest in absolute BPB, and the five seeds are not independent natural-language replications. This does not establish that tied embeddings are universally optimal.
4. The Transformer is frozen. The experiment isolates local new-row adaptation; it does not test whether the full model can co-adapt its attention/MLP layers to new tokens.
5. The output-only arm still uses fixed random input embeddings for the new token. The input-only arm still has fixed random output-class rows. These are intentional directional interventions, but they may make the isolated arms harder than a jointly trained system.

## Decision

For the current BAPL prototype, retain tied input/output embedding growth as the baseline. Do not change the production tokenizer or model architecture based on this synthetic-only result.

The next useful experiment is to unfreeze a small, explicitly controlled subset of the Transformer around the new rows, then test whether the input-only versus tied gap persists. It should preserve the same data-role separation and report both target-position and compute matching.

## Cloud validation

- Five-seed study completed successfully: [GitHub Actions run 53108901793](https://github.com/hkm665/ADGI-1.0/actions/runs/53108901793).
- Artifact: [bapl-three-policy-five-seed-results](https://github.com/hkm665/ADGI-1.0/actions/runs/53108901793/artifacts/18389039521).
- The latest smoke run after optimizer-state alignment passed: [run 53108915266](https://github.com/hkm665/ADGI-1.0/actions/runs/53108915266).
- Directional mechanism tests also verify identical target positions and optimizer step age across the three modes.
- Synthetic-only, two-layer diagnostic model; not a natural-language capability claim.
