# ADGI general-language learning gates and current scratch-run audit

## Decision

Do not increase model depth yet. Separate these claims:

1. **Framework learnability:** the implementation can consume examples, produce finite gradients, update parameters, save/restore state, and reproduce a controlled training result.
2. **Task-specific acquisition:** a model can memorize or generalize within a narrow synthetic/canary task family.
3. **General language learning:** the model improves on held-out, source/tree-disjoint Chinese and English language tasks and produces complete, non-looping free responses.

Passing (1) or (2) does not establish (3). Canary PPL near 1 on a tiny memory task is evidence of that task being solved, not broad language ability.

## Four sequential gates

### Scratch trainer accounting and end-to-end smoke status (2026-12-27)

- `scratch-token-accounting.yml` passed on commit `5fc35975b9efa1c57eba268ab51206dacf27c33e`: 16 focused accounting/checkpoint tests passed, including zero-target batches and GradScaler scale-drop accounting.
- The workflow passed on commit `945f59959f7ff892f6137253c18f5948e315d137`: 17 accounting/checkpoint tests (including sampler cursor and next-epoch restoration) plus a CPU end-to-end one-step scratch-trainer smoke passed.
- The latest workflow passed on commit `9ef1fbcb1e5dec556a6d46ff84e94c06607e949c`: 19 accounting tests plus the end-to-end CPU smoke. The smoke trained a tiny model from random initialization on a temporary synthetic English fixture, reached the exact one-target-token budget, and verified an accounting-v2 checkpoint with optimizer, sampler, scaler, and RNG state. This validates execution, exact budget capping, and checkpoint plumbing only; it is not a language-quality experiment, GPU/FP16 overflow test, corpus approval, or full training regression.
- An initial smoke attempt used an undersized context window and failed at dataset preflight; the fixture was corrected to a 64-token context and the rerun passed. No production training data or model weights were used.

## Gate 1 — Freeze an evaluation contract before further model changes

Build a versioned bilingual benchmark with immutable case IDs and source/tree/document-family separation. Keep development and final test partitions separate; do not tune decoding or prompts on the final test.

Minimum coverage:
- Chinese and English evaluated separately, with several hundred independent cases per language as an initial floor.
- Short and long turns, multi-turn reference, paraphrase, clarification, common knowledge with verifiable answers, instruction following, constraint retention, safe refusal, and open-ended conversation.
- Include ordinary and adversarially confusing examples; prevent near-duplicate templates from crossing splits.

Report separately:
- assistant-target token NLL and perplexity, with exact supervised-token denominator;
- teacher-forced token accuracy and EOS precision/recall;
- free-generation EOS stop rate, max-length truncation, empty output, repeated n-gram/loop rate, and first-divergence position;
- structured slot/exact-match accuracy where applicable;
- blinded human readability, relevance, completeness, and consistency ratings.

Run greedy and one frozen sampling configuration. Any repetition penalty/top-p change is a separate decoder ablation, not a substitute for model evaluation. An EOS gain is rejected if it increases premature stops or reduces answer completeness.

#### Gate 1 benchmark file contract

The validator is `scripts/validate_general_language_gate1.py`. Each JSONL case must carry a stable `case_id`, `language` (`zh`/`en`), one of the ten Gate 1 categories, `split` (`dev`/`test`), `tree_id`, alternating `prompt_turns` beginning and ending in a user turn, `expected_behavior`, source dataset/source ID/rights status, and a human-review status. Sources must explicitly say `approved_for_evaluation`; final acceptance requires human-review status `approved`. A conversation tree cannot cross dev/test, and both partitions must contain Chinese and English cases. Defaults require at least 300 cases per language and at least 10 cases in every category/language cell. Small fixtures may lower thresholds in unit tests, but that does not weaken the real Gate 1 acceptance threshold. The validator is a contract checker, not a benchmark: no production-sized case set is claimed to exist yet.

### Gate 2 — Establish the data and tokenizer budget

Keep general causal pretraining (CPT) and dialogue supervised fine-tuning (SFT) as distinct datasets and objectives. Record raw/normalized bytes, document/tree counts, unique normalized documents, near-duplicate clusters, language/domain/source distributions, unique token counts, total non-padding input tokens, supervised target tokens, and per-record rights/provenance/split-family identity.

Do not assume a public download is training-authorized. The file train-oasst-coig-zh-v1.jsonl must be located, fingerprinted, checked for provenance/rights, and reviewed before use; its name alone proves neither existence in the active branch nor approval.

A 32K BPE is a candidate, not a fixed conclusion. Compare 4K/8K/32K using the same held-out corpus, reporting fertility, sequence-length distribution, vocabulary coverage, training memory, and encode throughput. Grow tokenizer samples in measured stages; do not blindly feed 1 GB to an in-memory BPE trainer on a 4 GB device.

### Gate 3 — Make the 8-layer baseline earn the right to scale

Hold architecture, tokenizer, data, seed, optimizer, and decoding fixed while testing learning curves by epoch and by supervised target tokens for SFT (or non-padding prediction tokens for CPT); train/validation gap; per-language/per-domain held-out NLL; free-generation metrics; skipped updates; non-finite gradients; gradient norm; effective supervised tokens per update; and wall-clock throughput.

Do not use a universal 20 tokens/parameter rule as an automatic stop/go threshold. It is a rough planning ratio, not a guarantee of sufficient coverage or convergence. Diagnose data reuse, diversity, validation gap, and free-generation behavior directly.

### Gate 4 — Only then compare depth

Compare 8 vs 12 vs 16 layers first, with identical width, tokenizer, corpus, train/validation split, target-token budget, optimizer policy, decoding, and preferably multiple seeds. Report both quality and compute cost. Advance to 24/48 only if the deeper model consistently improves per-language/per-domain held-out NLL and free-generation quality without regressions in older capabilities.

Do not infer that more layers are harmful solely from a lower tokens/parameter ratio. Equally, do not infer that more layers help from parameter count or a lower training loss.

## Code audit: build/continuous_scratch.py

The repository implementation contains several important details:

1. **Fixed in the current branch:** `select_training_examples()` now performs deterministic seeded sampling across the entire source JSONL rather than taking its prefix. Startup logs report source and selected example counts by language. The selection strategy and seed are included in the dataset/tokenizer contracts so resume and tokenizer reuse cannot silently mix sampling policies.
2. `select_tokenizer_examples()` allocates a proportional quota by language and midpoint-samples each language bucket. It now receives the globally sampled training subset, so it no longer inherits a prefix-only selection bias. The actual language distribution still needs inspection on the target corpus.
3. The trainer pads each batch to max_seq_len before the forward pass. This can waste query-side compute on padded positions.
4. **Fixed in the current branch (accounting v2):** `count_sft_batch_tokens()` reports non-padding input tokens and assistant target tokens separately. The assistant-target count is taken from `labels[:, 1:]`, exactly matching the causal cross-entropy pairing `logits[:, :-1]` with `labels[:, 1:]`; the unscored label at position zero is excluded. The optimization token budget, tokens/parameter ratio, throughput numerator, ETA, and LR decay use successful assistant-target tokens only. Input tokens remain a separate statistic. Focused regression tests cover prompt masking, padding exclusion, and the shifted-loss boundary.
5. The learning-rate expression remains linear with a 10% floor: `lr = base_lr * warmup * (0.1 + 0.9 * (1 - tokens / token_budget))`. In accounting v2, `tokens` is successful assistant-target tokens, not all input tokens. It is not cosine decay. The schedule still needs tuning against measured heldout learning curves; no schedule is declared optimal.
6. **Fixed in the current branch (accounting v2):** non-finite loss/gradient batches are counted in separate skipped input/target counters and do not advance the successful target-token budget or LR decay. Batches with zero scored assistant targets are skipped before forward/backward/optimizer work; a consecutive-skip guard stops a run that cannot make progress rather than cycling forever. Checkpoints persist the new counters and `token_accounting_version=2`; legacy input-token-budget checkpoints are explicitly rejected for resume because their `tokens` field has incompatible semantics. Focused CI covers the zero-target predicate, shifted-loss target boundary, padding exclusion, and checkpoint/RNG helpers.
7. **Fixed in the current branch:** checkpoints now also persist Python, Torch CPU, and available CUDA RNG states; startup seeds the process RNG streams before tokenizer/model construction, and resume restores them after model/optimizer/scaler/sampler state. The precision contract also binds a checkpoint to its device type, AMP dtype, and scaler setting so a CPU checkpoint cannot silently resume on CUDA under a superficially matching `--amp none` setting. Regression tests check that Python/Torch random streams replay exactly after restore. Legacy checkpoints without RNG state still resume with an explicit warning and are not RNG-exact. The current model config defaults dropout to zero, but preserving RNG state prevents future stochastic features from silently breaking resume reproducibility.
The checkpoint writer uses a temporary file, fsyncs the file contents, atomically replaces the last known-good checkpoint, and fsyncs the containing directory so the rename is durably recorded. A focused regression test reloads the resulting checkpoint and verifies no temporary file remains.

8. `build/eval_checkpoint.py` remains an eight-prompt smoke probe. The separate `scripts/evaluate_native_dialogue_sft.py` reports teacher-forced assistant-target NLL/PPL/top-1 accuracy, EOS precision/recall and first-divergence position, plus greedy/seeded-sampling EOS stop, truncation, empty-output, and repeated-3-gram metrics, overall and by language. The report now records SHA-256 fingerprints for the checkpoint and validation JSONL, full/selected language counts, and an optional training JSONL check that rejects any conversation-tree overlap. If `--training-jsonl` is omitted, split isolation is explicitly marked unverified. The evaluator defaults to 12 samples for smoke testing; a larger independently curated bilingual benchmark and human review are still required.

The above are source-code findings. The claimed GTX 1650 throughput, step-30k/55k curves, exact 47,795/25.4M corpus counts, 22 non-finite-gradient events, Canary PPL 1.0057, and EOS probe AUROC values require the original run log, checkpoint/evaluation artifacts, and exact command/configuration to independently reproduce. They are not present in this branch's tracked files and are not certified by this audit.

## Immediate execution order

1. Preserve the current checkpoint and its exact command/configuration; do not expand depth.
2. Add a frozen Gate 1 benchmark schema and evaluator before further tuning.
3. Recompute the data report from the actual training JSONL, including language distribution before and after max_examples, unique tokens, input tokens, and supervised target tokens.
4. Validate accounting v2, RNG checkpoint restoration, and evaluation provenance/tree-isolation checks with focused CI.
5. Run a checkpoint evaluation at the proposed step boundary only if the checkpoint and run are still available. Compare with the same benchmark and decoding settings; do not use the eight-prompt smoke probe as the acceptance test.
6. Use the results to decide whether to continue the current 8-layer run, adjust data/LR/batching, or restart with a clean data contract.

## Scope and limitations

This document changes the evaluation and scaling decision rule. It does not declare the current 8-layer model generally capable, does not authorize use of any unapproved corpus, and does not start or claim a new training run.