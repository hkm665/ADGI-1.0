# BAPL local Transformer co-adaptation: five-seed cloud results (2027-01-01)

## Question

After the directional embedding study, does adapting the final Transformer block's attention, FFN, or both improve new phrase-token adaptation relative to adapting only the new tied embedding rows?

## Cloud execution and provenance

- Branch: `research/oasst1-pair-aware-history-20261231`
- Tested commit: `3c5a8bad54d99b4f7ba33fa733da91426d6b0fc9`
- GitHub Actions run: [53109928325](https://github.com/hkm665/ADGI-1.0/actions/runs/53109928325) — completed successfully.
- Artifact: `bapl-local-transformer-coadaptation`, ID `18390166119`.
- Seeds: 1729, 2718, 31415, 42424, 65537.
- Synthetic-only; scratch-initialized two-layer Transformer; no third-party pretrained weights; no OASST1 access.
- Four document-disjoint roles: base training, candidate mining/scoring, adaptation, and final held-out.
- Same compression-selected phrase set per seed and identical batch schedule, target positions, raw UTF-8 exposure, and inherited optimizer step age across all four arms.

## Interventions

- **Embedding:** new tied input/output rows only.
- **Attention:** new tied rows + final block Q/K/V/O projections.
- **FFN:** new tied rows + final block SwiGLU gate/up/down projections.
- **Joint:** new tied rows + final block attention and FFN projections.
- All other Transformer parameters frozen. Old embedding rows and their AdamW moments restored and checked. Excluded parameter tensors verified bitwise unchanged.

## Held-out new-token task

Lower BPB is better.

| Arm | Mean BPB | Sample SD |
|---|---:|---:|
| Embedding | 2.11888 | 0.07701 |
| Attention | 2.06330 | 0.07705 |
| FFN | 1.99988 | 0.07845 |
| Joint | **1.95586** | 0.08554 |

Paired BPB difference (first arm minus second; positive means second arm is better):

| Comparison | Mean gain | Sample SD | Seeds favoring second |
|---|---:|---:|---:|
| Attention vs Embedding | 0.05558 | 0.00492 | 5/5 |
| FFN vs Embedding | 0.11900 | 0.00949 | 5/5 |
| Joint vs Embedding | 0.16302 | 0.01382 | 5/5 |
| FFN vs Attention | 0.06342 | 0.00623 | 5/5 |
| Joint vs Attention | 0.10744 | 0.01132 | 5/5 |
| Joint vs FFN | 0.04402 | 0.00725 | 5/5 |

Target positions and raw UTF-8 exposure were exactly matched among arms within each seed:
- 1729: 12,022 target positions; 23,994 raw bytes.
- 2718: 12,086; 24,147 bytes.
- 31415: 12,039; 24,540 bytes.
- 42424: 12,622; 23,607 bytes.
- 65537: 11,993; 23,760 bytes.

## Old-vocabulary retention check

To avoid hiding forgetting behind the expanded output vocabulary, the old-vocabulary check re-encodes the same held-out documents with the pre-growth tokenizer and computes next-token loss only over the original output classes. Lower BPB is better. The baseline is measured before adaptation on each arm's identical checkpoint.

Mean paired change (after minus before; positive means regression):

| Arm | Mean old-vocab BPB change | Sample SD | Seeds with regression |
|---|---:|---:|---:|
| Embedding | 0.00000 | 0.00000 | 0/5 |
| Attention | **-0.01784** | 0.00532 | 0/5 |
| FFN | +0.03813 | 0.02210 | 5/5 |
| Joint | +0.00818 | 0.02058 | 4/5 |

This is an old-class restricted next-token loss check, not a broad capability-retention benchmark. It does, however, expose a clear tradeoff in this task: FFN co-adaptation improves the new-token held-out score more than attention-only, but consistently worsens old-vocabulary loss. Attention-only improves both measured objectives in all five seeds. Joint gives the best new-token BPB, while mildly worsening old-vocabulary BPB on average.

## Compute and update scope

Mean adaptation wall time per seed:
- Embedding: 0.218 s
- Attention: 0.229 s
- FFN: 0.230 s
- Joint: 0.240 s

All arms completed 32 optimizer steps per seed. Intended trainable tensors changed; excluded tensors were bitwise unchanged. Old embedding prefixes and old-row optimizer moments were preserved. Mean new-row update L2 was 0.7265, 0.6780, 0.7233, and 0.7074 for embedding, attention, FFN, and joint respectively.

## Interpretation

1. In this controlled synthetic setting, local Transformer plasticity materially improves new phrase adaptation over embedding-only adaptation.
2. FFN adaptation supplies the largest single-subsystem gain on the new-token task, but it also creates a consistent old-vocabulary loss regression.
3. Attention-only is the strongest measured tradeoff: it improves new-token BPB and old-vocabulary restricted BPB in all five seeds.
4. Joint adaptation achieves the best new-token BPB, but it does not dominate attention-only across both objectives. Its old-vocabulary retention is weaker.
5. This does **not** justify unfreezing the FFN or changing the production model. Five seeds, a tiny two-layer diagnostic model, synthetic compositional text, and a restricted retention metric are insufficient for a natural-language or scale claim.

## Next core experiment

Do not select joint adaptation just because its new-token BPB is lowest. The next experiment should test whether FFN forgetting can be controlled while preserving its new-token gain: compare attention-only against joint adaptation with a small, preregistered FFN learning-rate multiplier / update-norm constraint, and score both old-vocabulary restricted loss and new-token held-out BPB. Keep the same data-role separation and exposure matching. No OASST1, production change, merge, or deployment.
