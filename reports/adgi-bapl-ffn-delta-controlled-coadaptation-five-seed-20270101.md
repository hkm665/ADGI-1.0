# BAPL FFN delta-controlled local co-adaptation: five-seed results (2027-01-01)

## Question

Can a smaller FFN parameter update preserve old-vocabulary behavior while retaining the new-phrase adaptation gain of local Transformer co-adaptation?

## Execution and provenance

- Branch: `research/oasst1-pair-aware-history-20261231`
- Workflow run: [53110326472](https://github.com/hkm665/ADGI-1.0/actions/runs/53110326472) — **success**
- Tested workflow/script commit: `75f13a1d1c2bc0d950e87c6fb34819bb09ce4391`
- Artifact: `bapl-local-transformer-coadaptation`, ID `18390192074`
- Five seeds: 1729, 2718, 31415, 42424, 65537
- Scratch-initialized two-layer Transformer; synthetic-only; no third-party pretrained weights; no OASST1.
- Five arms, 32 pretraining steps and 32 adaptation steps per arm; all arms use the same seed-specific compression-selected phrase set and same checkpoint, initialization, batch schedule, optimizer age and evaluation documents.

## Controlled intervention

The fifth arm `joint_ffn_delta_025` has the same trainable parameter set as the unconstrained joint arm. Immediately after each AdamW step, each last-block FFN parameter is projected to:

`W_after = W_before + 0.25 * (W_adamw - W_before)`

This scales the actual FFN parameter delta, not the gradient. AdamW moments are still updated normally and are not scaled. Attention and new embedding updates remain unscaled. This is a parameter-update intervention, not a claim that it is equivalent to a 0.25 learning rate.

## New-phrase held-out BPB

Lower is better. Values are mean ± sample SD across five seeds.

| Arm | Mean BPB | Sample SD |
|---|---:|---:|
| Embedding only | 2.11888 | 0.07701 |
| Attention | 2.06330 | 0.07705 |
| FFN | 1.99988 | 0.07845 |
| Joint | **1.95586** | 0.08554 |
| Joint, FFN delta ×0.25 | 2.02211 | 0.08039 |

Per-seed BPB:

| Seed | Embedding | Attention | FFN | Joint | Joint FFN ×0.25 |
|---:|---:|---:|---:|---:|---:|
| 1729 | 2.18793 | 2.13241 | 2.06164 | 2.02135 | 2.09282 |
| 2718 | 2.01154 | 1.95709 | 1.89244 | 1.83771 | 1.91333 |
| 31415 | 2.08013 | 2.02861 | 1.96664 | 1.92189 | 1.98459 |
| 42424 | 2.19588 | 2.14339 | 2.08954 | 2.05446 | 2.10863 |
| 65537 | 2.11892 | 2.05501 | 1.98913 | 1.94388 | 2.01115 |

Paired differences are reported as first arm minus second arm; positive means the second arm has lower BPB.

- Attention vs embedding: +0.05558 ± 0.00492; attention wins 5/5.
- FFN vs embedding: +0.11900 ± 0.00949; FFN wins 5/5.
- Joint vs embedding: +0.16302 ± 0.01382; joint wins 5/5.
- Joint FFN ×0.25 vs attention: attention-minus-controlled = -0.04119 ± 0.00405; controlled wins 5/5.
- Joint FFN ×0.25 vs unconstrained joint: controlled-minus-joint = +0.06625 ± 0.00828; unconstrained joint wins 5/5.

## Old-vocabulary retention

Old-vocabulary-only BPB is evaluated with the pre-growth tokenizer and logits restricted to the original output classes. Change is after minus before adaptation; negative means improvement.

| Arm | Mean change | Sample SD | Seeds regressing |
|---|---:|---:|---:|
| Embedding only | 0.00000 | 0.00000 | 0/5 |
| Attention | -0.01784 | 0.00532 | 0/5 |
| FFN | +0.03813 | 0.02210 | 5/5 |
| Joint | +0.00817 | 0.02058 | 4/5 |
| Joint, FFN delta ×0.25 | **-0.02049** | 0.00590 | **0/5** |

The controlled arm improves old-vocabulary-only BPB in all five seeds. Compared with attention-only, it improves new-phrase BPB by 0.04119 on average (controlled wins 5/5) and its old-vocabulary change is 0.00266 better on average; the old-vocabulary paired advantage over attention is less uniform (3/5 seeds).

## Exposure and parameter-scope checks

Within each seed, all five arms had exactly equal target positions, raw UTF-8 bytes, and inherited optimizer step age:

| Seed | Target positions | Raw UTF-8 bytes | Optimizer step age |
|---:|---:|---:|---:|
| 1729 | 12,022 | 23,994 | 32 |
| 2718 | 12,086 | 24,147 | 32 |
| 31415 | 12,039 | 24,540 | 32 |
| 42424 | 12,622 | 23,607 | 32 |
| 65537 | 11,993 | 23,760 | 32 |

All arms passed the checks for bitwise-unchanged excluded tensors, preserved old embedding rows and old-row optimizer moments, and zero moments for newly added embedding rows. The controlled arm's mean cumulative unscaled FFN step-delta L2 sum was 7.52023; after the 0.25 multiplier, the corresponding cumulative effective delta norm-sum was 1.88006. Its mean cumulative attention step-delta L2 sum was 5.51288. These are sums of per-step/per-parameter delta norms, not a single global parameter norm.

## Interpretation

1. Unconstrained joint adaptation gives the best new-phrase BPB, but old-vocabulary loss regresses in 4/5 seeds.
2. FFN-only adaptation has a larger new-phrase gain than attention-only, but old-vocabulary loss regresses in all five seeds.
3. The FFN-delta-controlled joint arm is a promising measured tradeoff: it beats attention-only on new-phrase BPB in all five seeds and improves old-vocabulary BPB in all five seeds.
4. The controlled arm does not match unconstrained joint on new-phrase BPB. Its result is a Pareto compromise, not a universal optimum.
5. The 0.25 multiplier is a single tested point, not an established optimal coefficient. A follow-up should sweep a small preregistered range around this value and test stability across a larger, more diverse task set.

## Limitations and exclusions

This remains an exploratory mechanism result on synthetic data, a two-layer diagnostic model, a small held-out set and five seeds. The old-vocabulary metric is restricted-class BPB, not a full capability-retention benchmark. No natural-language generalization claim, production architecture change, merge, or deployment follows. OASST1 was not accessed.
