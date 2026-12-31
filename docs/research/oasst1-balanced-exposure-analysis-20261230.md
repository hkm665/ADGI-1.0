# OASST1 balanced-exposure pilot: result analysis (2026-12-30)

## Scope and provenance

- Workflow run: `52717832489`
- Source commit: `142c88895ea1f35e1bbb6956f37c3c8f49868267`
- Artifact: `18232558006` (`oasst1-balanced-run-52717832489.zip`)
- Source archive SHA-256: `2a9a8fd343e9b28e04a895a669d3253f82d93e9c174d440199ae19d5fafbdff7`
- Corpus: 3,000 selected conversation trees; 2,700 train documents and 300 validation documents.
- Eligibility remains `INTERNAL_RESEARCH_PILOT_ONLY`; production training remains `NOT_APPROVED`.

This report records the first completed balanced-exposure run. It does not promote the model or approve this corpus for production.

## Training and exposure evidence

- 12 Transformer layers, d_model=128, d_ff=352, vocab=1,024, max sequence length=128.
- 2,346,880 parameters; 9 epochs; 40,146 optimizer steps.
- Each epoch realized a Chinese/English **block-attributed target-token proxy** ratio between 0.99994 and 1.00000, and sampled every unique language-labelled training block. This is not a verified count of actual Chinese versus English tokens.
- Epoch 1 training/validation loss: 4.0447 / 3.2520.
- Best validation loss: 3.1265 at epoch 2.
- Epoch 9 training/validation loss: 1.3480 / 3.1883.

Validation loss improved through epoch 2, then deteriorated while training loss continued falling. This is direct evidence of overfitting after the second epoch under this setup. The workflow generated from the saved best checkpoint (`.pt.best`), not the final epoch checkpoint.

### Important limitation of token balancing

The selected corpus contains 373 Chinese-containing trees and 2,627 English-containing trees. The training split has 1,798 Chinese-labelled blocks versus 17,655 English-labelled blocks. The corpus-preparation script ranks eligible trees by a seeded SHA-256 key, attempts language-stratified selection, then fills remaining capacity from the ranked pool. It retains only one longest valid root-to-leaf path per tree, so sibling reply branches are deliberately discarded. The 373 figure describes this selected corpus output; it should not be generalized to all possible Chinese material in OASST1 without a separate full-source count. To equalize the sampler's **block-attributed target-token proxy**, each epoch sampled 18,032 Chinese-labelled blocks from only 1,798 unique Chinese-labelled blocks (about 10.03 draws per unique block on average), while the 17,655 English-labelled blocks were sampled once.

**Newly confirmed measurement limitation:** `TokenBlockDataset` classifies each target block as `zh` or `en` using a majority comparison of CJK ideographs versus ASCII letters, then assigns the entire block's `len(block)-1` target-token count to that one label. A mixed-language block therefore has all of its target tokens attributed to its majority label. `TokenBalancedLanguageSampler` balances these attributed counts, not token-by-token language counts. Consequently, the 1:1 figure proves balance of the current block-label proxy only; it does not prove actual Chinese/English token parity. The current verifier also checks the proxy field and does not detect this distinction.

Thus the experiment balanced the current language-labelled block proxy, but independent content diversity was not balanced. The sampler replays minority-labelled blocks; it does not create new Chinese examples. The measurement limitation must be fixed before claiming true bilingual token balance.

The tokenizer was trained from a 200 KB byte sample, stratified to 100 KB per language, with a 1,024-token vocabulary. This is a small diagnostic tokenizer budget, not evidence that the vocabulary is adequate for broad Chinese and English language modelling.

## Held-out generation gate

The generation step failed its quality gate. Its own log reports:
- 12 held-out prompts: 6 Chinese and 6 English.
- 2 sampled outputs with invalid UTF-8 (both Chinese).
- 1 empty greedy continuation (Chinese; immediate EOS).
- Greedy output-valid fraction: 11/12.
- Sampled output-valid fraction: 10/12.
- Mean greedy repeated n-gram ratio: 0.17308 (the evaluator's aggregate summary).
- Mean sampled repeated n-gram ratio: 0.00855 (the evaluator's aggregate summary).
- Correction to the prior draft: an earlier manual recomputation recorded 0.15976 / 0.00789, but the evaluator source computes each summary as the arithmetic mean of the per-row `greedy_metrics` / `sampled_metrics` values. The earlier manual values are not sufficiently traceable to the artifact records and are withdrawn; do not treat them as a second valid measurement. Reconcile only against the archived per-row JSONL before changing these figures.
- Human readability review remained explicitly required.

The low sampled repetition ratio does not imply readable or coherent text. Inspection of the actual continuations shows substantial semantic incoherence in both languages; English greedy outputs repeatedly drift into finance-related phrases, and Chinese outputs contain malformed or semantically disconnected text.

Language-specific metrics from the 6 prompts per language:
- Chinese: greedy valid 5/6 (one empty), sampled valid 4/6 (two invalid UTF-8).
- English: greedy valid 6/6, sampled valid 6/6; mean greedy repeated n-gram ratio 0.3397.

The training job succeeded, but the held-out generation step failed. This run is therefore not a successful model-quality acceptance.

A second overlapping run of the same commit (`52717826674`, artifact `18232904329`) later completed the same training recipe and also failed the generation gate: 2 sampled invalid-UTF-8 outputs and 1 empty greedy output. Its evaluator summary again reported 0.17308 / 0.00855. Because it used the same commit, seed, corpus selection and recipe, this was a duplicate execution—not an independent replication or a new controlled experiment. It confirms the failure is reproducible under the same setup, but does not isolate the cause.

## Findings: confirmed vs. hypotheses

### Confirmed

1. The previous English-heavy **block-attributed exposure proxy** was balanced in this run; actual per-language token parity was not measured.
2. Balancing the proxy did not yield usable bilingual generation.
3. Validation loss began worsening after epoch 2 while training loss continued to fall.
4. Balancing the proxy depended on roughly 10x replay of the available Chinese-labelled blocks.
5. The generation quality gate correctly failed on invalid UTF-8 sampled outputs and an empty greedy output.

### Plausible causes requiring controlled tests

1. Insufficient independent Chinese data diversity, compounded by repeated replay.
2. A 1,024-token byte-BPE vocabulary and 200 KB tokenizer sample may be inadequate for the intended bilingual coverage.
3. The 2.35M-parameter model and short 128-token context are diagnostic-scale; the present result cannot tell us which capacity limit dominates.
4. Training for nine epochs despite validation deterioration is inefficient. Best-checkpoint selection prevented the final epoch from being used for generation, but an early-stopping policy could save compute.

These causes are not individually proven by this one run. Do not claim that simply enlarging the model, vocabulary, or corpus will fix generation.

## Next experiment design

Do not launch another identical run. First preserve this result as the exposure-control baseline. The next useful experiment should increase *independent* Chinese conversation-tree coverage rather than merely increase replay, while holding architecture, tokenizer, optimizer, and training budget fixed where feasible. Record per-language unique-tree and unique-block exposure, replay counts, per-language validation loss, and human-reviewed generation. First revise the exposure measurement so mixed-language blocks contribute actual per-language target-byte/token evidence rather than assigning the whole block to a majority label; update the verifier and regression tests to reject proxy-only balance claims.

Separately, test tokenizer vocabulary/sample budget as its own controlled variable. Do not change corpus diversity, vocabulary, model width, and optimizer simultaneously.

## Workflow trigger safety

The dedicated workflow file on the pilot branch still contains `push`, `pull_request`, and `workflow_dispatch` triggers. The proposed single-trigger correction is isolated in Draft PR #369 and is not active until that change is authorized and integrated into the pilot branch. The two same-commit runs above demonstrate that the current concurrency group did not deduplicate the overlapping event paths. Do not start another run while the trigger correction remains unapplied; a future push plus pull-request event could again launch duplicate long CPU jobs.

The OASST1 source remains research-pilot-only. Any broader or production corpus needs its own rights, provenance, privacy, and eligibility review.
