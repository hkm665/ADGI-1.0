# BAPL new-row-only adaptation: five-seed results (2027-01-01)

## Research question

Does compression-based candidate selection remain useful when adaptation is restricted to the newly added embedding rows, rather than allowing the whole Transformer to adapt?

This is a mechanism probe for the BAPL open-growth tokenizer. It does not establish natural-language performance.

## Method change

The three-policy experiment now isolates adaptation to the new embedding rows:

- All Transformer parameters are frozen during the adaptation phase.
- Existing embedding rows are frozen by a gradient mask and explicitly restored after every AdamW step.
- The old rows' AdamW first- and second-moment prefixes are restored after every step, preventing momentum or decoupled weight decay from changing the old representation.
- Newly added rows remain trainable.
- The model retains tied input/output embeddings. Therefore each new row receives both input-embedding and output-class gradients; this is an intentional part of the tested mechanism.
- Each policy starts from the same pretrained model and optimizer state. The new-row initialization RNG is reset to the same seed for each arm.
- Data roles remain pairwise document-disjoint: base-model training, candidate mining/scoring, embedding adaptation, and final held-out evaluation. Synthetic lexical combinations are also split across roles.
- No third-party pretrained weights or OASST1 data are used.

The code asserts preservation of old embedding rows and their optimizer moment prefixes at resize and after adaptation.

## Five-seed results

GitHub Actions run: [53108354677](https://github.com/hkm665/ADGI-1.0/actions/runs/53108354677)

Artifact: [bapl-three-policy-five-seed-results](https://github.com/hkm665/ADGI-1.0/actions/runs/53108354677/artifacts/18389695157)

Lower held-out bits-per-byte (BPB) is better.

| Seed | Compression-only | Length/frequency-matched control | Hybrid rank-sum |
|---:|---:|---:|---:|
| 1729 | 2.1877 | 2.6279 | 2.6438 |
| 2718 | 2.0097 | 2.4578 | 2.3329 |
| 31415 | 2.0789 | 2.5021 | 2.6345 |
| 42424 | 2.1980 | 2.6606 | 2.6694 |
| 65537 | 2.1200 | 2.4089 | 2.3616 |
| **Mean** | **2.1189** | **2.5315** | **2.5284** |
| **Sample SD** | **0.0783** | **0.1087** | **0.1662** |

Paired held-out differences (control/hybrid minus compression-only):

- Length/frequency-matched control: mean +0.4126 BPB, sample SD 0.0706; compression-only was better in 5/5 seeds.
- Hybrid rank-sum: mean +0.4096 BPB, sample SD 0.1255; compression-only was better in 5/5 seeds.

All five runs reported preserved old embedding rows and optimizer moment prefixes for all three arms. New embedding rows had nonzero updates.

## Compute and exposure audit

All arms use 32 adaptation steps and identical raw UTF-8 byte exposure per seed (mean 24,047.4 bytes). However, tokenization changes the number of prediction targets:

| Policy | Mean target positions across five seeds | Mean adaptation seconds |
|---|---:|---:|
| Compression-only | 12,192.0 | 0.2001 |
| Length/frequency-matched control | 14,597.8 | 0.2134 |
| Hybrid rank-sum | 14,635.4 | 0.2169 |

Thus this is matched on raw-byte exposure and optimizer steps, but not on target-position count or wall-clock compute. The difference in target positions is itself partly caused by the candidate tokenizer. It remains a limitation when interpreting the BPB gap.

## Interpretation

1. The compression-only policy still wins all five seeds when the adaptation signal is restricted to new embedding rows. This strengthens the earlier narrow synthetic result: in this setup, the compression-selected phrase set is more useful for downstream held-out prediction than the selected matched controls and the low-NLL hybrid set.
2. The result does **not** show that compression gain is a general measure of semantic or predictive utility. It shows only that this particular compression-based selection policy performs better on this synthetic compositional corpus under this training/evaluation protocol.
3. The hybrid policy does not show an advantage. Frozen-model continuation NLL remains a weak screening signal here, not a validated candidate-utility estimator.
4. This test isolates new-row adaptation from Transformer adaptation, but because the output head is tied, it does not isolate input-side embedding use from output-class use.
5. Candidate policy arms have unequal target-position exposure. A stricter follow-up should normalize or match target positions (while separately reporting raw-byte exposure and optimizer updates) before treating the effect size as compute-controlled.

## Decision

Keep compression-only as the current BAPL baseline. Do not promote the frozen-model NLL hybrid. Do not change the production tokenizer based on this synthetic study.

The next core experiment should compare input-only versus tied input/output new-row adaptation, with target-position exposure controlled, to determine whether the observed gain comes from new token representations as inputs, as output classes, or both.

## Validation

- Five-seed GitHub Actions study completed successfully.
- Latest smoke workflow, including the new-row-only adaptation invariant test: [53108393172](https://github.com/hkm665/ADGI-1.0/actions/runs/53108393172) — success.
- Synthetic-only; two-layer diagnostic Transformer; not a natural-language baseline or generalization claim.
