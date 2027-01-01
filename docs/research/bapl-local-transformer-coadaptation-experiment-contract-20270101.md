# BAPL local Transformer co-adaptation experiment contract (2027-01-01)

## Research question

The five-seed input/output directional ablation found that tied new-token rows outperform input-only and output-only adaptation on the current synthetic task. The Transformer was frozen in that study. This follow-up tests whether a small amount of local Transformer plasticity improves adaptation of the same newly added phrase tokens, and whether attention and FFN updates contribute differently.

This is a mechanism experiment, not a natural-language capability test and not a production architecture change.

## Five preregistered arms

All four arms use the exact same compression-selected phrase set, tokenizer extension, initial model checkpoint, initial new embedding rows, adaptation examples in the same sampled order, optimizer-step count, batch size, and held-out documents.

| Arm | Trainable parameters | Frozen parameters |
|---|---|---|
| A — embedding | New tied input/output embedding rows only | All Transformer parameters and all old vocabulary rows |
| B — embedding + attention | New tied rows + last block attention Q/K/V/O projection weights | All other blocks, last-block FFN and norms, all old vocabulary rows |
| C — embedding + FFN | New tied rows + last block SwiGLU gate/up/down projection weights | All other blocks, last-block attention and norms, all old vocabulary rows |
| D — joint local | New tied rows + last block attention Q/K/V/O and SwiGLU gate/up/down weights | All other blocks, last-block norms, all old vocabulary rows |
| E — joint, FFN delta ×0.25 | Same trainable set as D, but each post-AdamW FFN parameter delta is multiplied by 0.25 before continuing | Same as D |

The local scope is deliberately restricted to the final Transformer block. Attention means exactly `layers[-1].attention.{q_proj,k_proj,v_proj,o_proj}.weight`. FFN means exactly `layers[-1].feed_forward.{gate_proj,up_proj,down_proj}.weight`. The experiment must reject non-SwiGLU/other FFN layouts rather than silently broadening the trainable scope.

## Controls and optimizer policy

1. Train one scratch-initialized diagnostic Transformer per seed. No external/pretrained weights.
2. Use the same four document-disjoint roles as the existing BAPL study: base-model training, candidate mining/scoring, embedding adaptation, and final held-out evaluation. Never reuse a document across roles.
3. Select the compression phrase set once per seed, before constructing arms. No arm-specific candidate mining.
4. Expand the vocabulary once from the same checkpoint and clone that expanded state into each arm. The tied embedding/output head remains tied in all arms.
5. Use one shared adaptation batch schedule and the same tokenized batches in all arms. Assert exact equality of target-position counts and raw UTF-8 byte exposure per seed.
6. Keep AdamW optimizer step age aligned across arms. Existing selected Transformer parameters inherit their corresponding pretraining moments; excluded parameters remain frozen. New embedding rows receive zero first/second moments at the inherited step age. Do not initialize an arm's local parameters with fresh moments while another arm inherits moments.
7. Apply a row gradient mask to the embedding matrix and restore old embedding rows and their optimizer moments after every step. This prevents AdamW weight decay or stale moments from changing old vocabulary rows.
8. Snapshot the complete state dict before adaptation. At the end, prove that only the arm's declared parameter names and new embedding rows changed. Also assert that all four arms started from byte-identical model tensors and matching optimizer step ages.
9. For arm E, snapshot FFN parameters immediately before each optimizer step and apply `W_after = W_before + 0.25 * (W_adamw - W_before)` after AdamW. This scales the actual FFN parameter delta, not the gradient; AdamW moments are updated normally and are deliberately not scaled. Attention and new embedding updates remain unscaled. Log the unscaled FFN step-delta L2 sum and attention step-delta L2 sum.
10. Report held-out BPB, old-vocabulary-only BPB before and after adaptation, paired per-seed deltas, sample SD, parameter update L2 by module, target positions, raw bytes, optimizer steps, and wall time. Include old-vocabulary retention checks, not only new-token held-out loss.

## Interpretation gates

- If B beats A, attention adaptation has incremental utility in this setup; it does not prove attention should always be unfrozen.
- If C beats A, FFN adaptation has incremental utility in this setup.
- If D beats B and C, the two local subsystems may be complementary; if D underperforms, possible interference must be examined.
- Compare E against D and B. If E recovers old-vocabulary retention while keeping most of D's new-token gain, this supports a controlled local-plasticity tradeoff. It does not establish the 0.25 multiplier as optimal.
- A lower BPB is not sufficient if old-vocabulary retention regresses materially or parameter-scope invariants fail.
- Five seeds on a small synthetic corpus remain exploratory evidence. No natural-language generalization claim and no production model change may follow directly.

## Explicit exclusions

- No OASST1 access, download, preparation, or training.
- No full-model unfreezing, no 12–16 layer scale claim, and no third-party pretrained weights.
- No tokenizer or production Transformer changes.
- No merge, deployment, or release.

## Implementation acceptance checklist

- [ ] Exact trainable-name allowlists for all five arms.
- [ ] Exact equality of initial model state and new-row initialization across arms.
- [ ] Inherited AdamW step age and consistent optimizer-state initialization.
- [ ] Old embedding prefix and old optimizer moments unchanged after each update.
- [ ] Excluded parameter tensors bitwise unchanged.
- [ ] Intended attention/FFN tensors change only in their designated arms.
- [ ] Exact target-position and raw-byte matching within each seed.
- [ ] Four data roles remain pairwise document-disjoint.
- [ ] Five-seed cloud results and machine-readable artifacts are saved to this branch.


## Post-hoc multiplier sensitivity follow-up (not preregistered)

After inspecting the five-seed 0.25-delta results, two additional joint arms were added to characterize sensitivity at FFN parameter-delta multipliers 0.10 and 0.50. These conditions are explicitly exploratory and post hoc; they must not be described as preregistered or treated as confirmatory evidence. The existing 0.25 arm and the original four arms are rerun in the same five-seed workflow so all seven conditions share identical per-seed base training, phrase selection, exposure schedule, optimizer age, and held-out evaluation.
