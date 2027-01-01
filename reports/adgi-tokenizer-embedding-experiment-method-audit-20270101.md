# Audit: what the tokenizer–embedding integration experiment does and does not validate

Date: 2027-01-01
Branch: `research/oasst1-pair-aware-history-20261231`
Source: `scripts/experiment_tokenizer_embedding_transformer.py`
Validated run: https://github.com/hkm665/ADGI-1.0/actions/runs/53103271103

## Important correction to interpretation

The previous cloud experiment validates the mechanical ability to append vocabulary rows while preserving existing embedding rows, tied embedding/LM-head identity, and optimizer-state shape. It does **not** measure whether the newly added embeddings improve or harm held-out language modeling after they have been learned.

The source order is:

1. Train the original tokenizer/model for the configured 32 steps.
2. Compute `trained_validation_metrics`.
3. Extend the tokenizer and resize the model embeddings.
4. Run exactly one gradient/update step on the separate growth examples.
5. Record `post_growth_training_loss` on those same growth examples.
6. Return the already-computed pre-growth `trained_validation_metrics`.

Therefore:
- The BPB table in the prior report measures the pre-growth tokenizer/model training phase, not post-growth adaptation.
- The single post-growth gradient check proves only that new rows receive finite, nonzero gradients.
- The post-growth training loss is evaluated on the growth examples used for the update and is not an independent generalization metric.
- The 120 result records establish shape/identity/state invariants, but not embedding adaptation quality.

The previous report's broad statement that the embedding expansion chain itself was validated remains true only for mechanical invariants. Any implication that the BPB degradation is caused by embedding growth is unsupported. The degradation is observed in the initial tokenization/training phase before vocabulary growth.

## Direct source-level observations

- New rows are initialized by `NativeTransformer.resize_token_embeddings` with `nn.init.normal_(mean=0, std=0.02)`.
- Existing rows are copied exactly.
- For tied embeddings, the new LM head points to the new embedding parameter.
- AdamW row-shaped state tensors are expanded with zeros for new rows.
- The experiment performs no post-growth held-out evaluation.

## Correct next experiment

Run a controlled post-growth adaptation ablation, using identical pre-growth model weights and fixed candidate phrases:
1. Random initialization (current behavior).
2. Compositional initialization: initialize each new phrase row from the mean of its constituent IDs under the pre-growth tokenizer, while preserving every old row.
3. For each arm, continue training on the same growth examples with identical optimizer steps and raw-byte exposure.
4. Evaluate on a held-out corpus after growth using the grown tokenizer; report BPB, loss, token count, new-row update norm, and old-row drift.
5. Include a no-growth baseline and at least five seeds.
6. Keep candidate mining fixed so this experiment isolates embedding initialization/adaptation.

The compositional initialization is a hypothesis, not an assumed improvement. It may blur order and context-dependent composition; a negative result is informative.

## Scope

Synthetic-only. No OASST1 access, download, preparation, or training. No default tokenizer switch, merge, deployment, or release is authorized.
