# Per-token language exposure attribution (2026-12-31)

## Purpose

The previous sampler assigned every target token in a block to one majority-language label. That proxy can misstate bilingual exposure when a block contains both Chinese and English, and replacement decoding at a UTF-8 boundary can hide the language of a partial character.

This change records a fractional language contribution for each target token using the bytes represented by that token.

## Measurement rule

1. Encode the complete source document once and reconstruct its UTF-8 byte stream from tokenizer pieces.
2. Label each source character's bytes as:
   - `zh`: CJK Unified Ideograph ranges recognized by `_is_cjk_ideograph`;
   - `en`: ASCII alphabetic characters;
   - `other`: punctuation, digits, whitespace, emoji, and all other scripts/symbols.
3. For each target token, divide its unit mass among `zh`, `en`, and `other` in proportion to the byte labels represented by that token's piece.
4. BOS contributes zero language mass. EOS and UNK contribute one unit to `other`. PAD contributes zero.
5. Aggregate token contributions over the exact causal target positions in each block. The one-token overlap is a context prefix in the next block and is not counted twice.

This operates on the complete document byte stream, so a UTF-8 character split across token or block boundaries is classified consistently. For a BPE token spanning multiple characters or languages, its one-token mass is fractional rather than assigned wholesale to a majority label.

## What this does and does not prove

- The per-epoch `sampled_actual_language_token_contributions` field measures the realized fractional target-token exposure under this explicit byte-attribution convention.
- `zh_en_actual_token_contribution_balance_ratio` is recomputed from those measured contributions by the verifier.
- Majority-block-label counts remain available only as proxy diagnostics; they are not used as evidence of actual language balance.
- This is not a semantic classifier. It does not identify language in non-CJK scripts beyond the explicit coarse buckets, and byte-proportional attribution is a reproducible convention for mixed BPE pieces, not a claim that every mixed piece has a single natural-language identity.
- The full-coverage sampler now replays blocks using their measured net zh/en contribution (binary-searched candidate deltas), not their majority labels. It targets at least 0.95 measured balance and fails closed if the target cannot be reached within a bounded replay budget. Majority labels remain only for coverage diagnostics and the separate fixed-size weighted mode.
- Replay selection now prioritizes eligible blocks with the fewest prior replays, then chooses among those that most reduce the current gap. A per-block replay ceiling is estimated from the initial imbalance and candidate diversity; tiny datasets can still reuse a small pool, while larger corpora must distribute replay across many blocks. The cloud simulation hard-gates replay diversity: at least 25% of unique zh-contributing blocks must be replayed, and no block may exceed `max(16, ceil(4 * sampled_draws / dataset_blocks))` total draws. This is a sampler-plan safeguard, not proof of semantic or topic diversity.
- No model training is performed by the attribution contract workflow.

## Regression coverage

The targeted cloud workflow tests byte-token attribution, merged BPE tokens, mixed-language blocks, cognitive-context blocks, and rejection of legacy proxy-only reports. It also checks that per-block language contributions sum to the number of causal target positions, including EOS.
