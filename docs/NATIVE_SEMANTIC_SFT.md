# Native semantic instruction training

This is the supervised semantic-frame stage for ADGI's native decoder-only Transformer. It is separate from ordinary next-token pretraining and does not, by itself, establish language understanding.

## 1. Pretrain on licensed Chinese text

```bash
python -m adgi.native_pretrain \
  --data ./licensed-chinese-corpus \
  --output ./artifacts/adgi-pretrained.pt \
  --epochs 3 --batch-size 8 --max-seq-len 512 \
  --tokenizer-vocab-size 2048 --tokenizer-sample-bytes 2000000
```

The pretraining command trains a deterministic byte-level BPE tokenizer from the training partition only, records its merge table in the checkpoint, and uses the same tokenizer for all train/validation batches. The checkpoint loader restores that exact tokenizer. Resume requires the same corpus/split/context manifest and restores optimizer state.

## 2. Build semantic-frame instruction data

One JSONL row per example:

```json
{"id":"case-001","group_id":"employee-department-query","text":"查询员工 E-100 的当前部门","context":{"recent_turns":[]},"target":{"operation_hint":"查询","arguments":{"employee_id":"E-100"},"speech_act":"request","entities":[{"type":"employee","value":"E-100"}],"relations":[],"constraints":[],"temporal_context":[],"coreferences":[],"ambiguities":[],"clarification_questions":[]}}
```

- id must be unique.
- group_id identifies the scenario/template family, not the individual wording. All paraphrases and compositional variants of one scenario must share the same group.
- target is validated against the same candidate-only semantic-frame contract used at inference. Execution authority fields are rejected.
- Training/validation are split by group_id, not by row, to prevent paraphrase leakage.
- Loss is applied only to target semantic-frame tokens; prompt tokens and padding are masked.

### Synthetic pipeline fixture (not production labels)

A deterministic fixture generator is available for testing the data contract and group-level split:

```bash
python scripts/generate_native_semantic_sft_corpus.py \
  --output-dir ./artifacts/semantic-sft-fixture \
  --seed 17
```

It writes:
- `train_validation_pool.jsonl`: eleven scenario families; the SFT trainer then splits these families into train and validation groups.
- `test_holdout.jsonl`: two entirely separate scenario families (ambiguity clarification and unsupported premises). Never pass this file to the trainer or tokenizer fitting.
- `manifest.json`: seed, family split, synthetic-label provenance, file SHA-256 digests, and explicit benchmark-separation/limitation statements.

The fixture labels are generated from templates and are **not human annotated**. Use it to test the pipeline, not to claim language understanding. Replace or supplement it with independently reviewed semantic annotations before any capability claim.

The fixture now includes field-scoped correction that preserves unrelated fields, retraction of an earlier claim, and conditional branch interpretation. The explicit-correction family includes a provenance-bound `discourse_updates` target that points to the exact prior `user_input` turn, field scope, previous value, and replacement value. This closes a train-target gap: correction examples must not teach the V2 prompt to emit an empty update ledger. These remain synthetic labels and do not establish correction accuracy.

SFT and live inference now call the same shared prompt builder (`adgi/native_semantic_prompt.py`): identical serialized input envelope, field list, and instruction bytes. This prevents a training/inference prompt-format mismatch. The semantic-frame output contract is candidate-only; it does not authorize tool selection or execution.

## 3. Train semantic SFT

```bash
python scripts/train_native_semantic_sft.py \
  --data ./semantic-frames.jsonl \
  --pretrained ./artifacts/adgi-pretrained.pt \
  --output ./artifacts/adgi-semantic-sft.pt \
  --epochs 3 --batch-size 4 --max-seq-len 512
```

The --pretrained option loads model weights and the exact checkpoint tokenizer before SFT. Without it, the command deliberately labels the run as random initialization; that path is only a pipeline smoke test, not a usable language model.

## 4. Evaluate the live native model

```bash
export ADGI_NATIVE_CHECKPOINT="./artifacts/adgi-semantic-sft.pt"
python scripts/evaluate_nlp_model.py \
  --cases benchmarks/nlp_understanding_cases.json \
  --minimum-pass-rate 0.85
```

The same ten Chinese scenarios evaluate either the configured native checkpoint or an external provider through NLPSystem. Do not tune against the benchmark cases: they are acceptance holdouts, not training labels.

### Exact semantic-frame holdout evaluation

For an SFT checkpoint, the untouched generated holdout can be evaluated with strict field-level and whole-frame exact match:

```bash
python scripts/evaluate_native_semantic_holdout.py \
  --checkpoint ./artifacts/adgi-semantic-sft.pt \
  --data ./artifacts/semantic-sft-fixture/test_holdout.jsonl \
  --output ./artifacts/native-semantic-holdout-report.json \
  --minimum-exact-match 0.85
```

The evaluator verifies that holdout example IDs and scenario groups do not overlap the checkpoint's recorded SFT train/validation partitions. When a generator manifest is present, it also verifies the declared holdout-exclusion flag and test-family membership. Reports include checkpoint/data digests, exact-frame accuracy, per-field accuracy, per-family accuracy, and generation/parse errors. It fails closed when checkpoint split provenance is absent or overlapping.

## Scientific acceptance

A falling training loss is necessary but insufficient. Report per-case results for entity binding, negation scope, multi-turn coreference, correction, time, compound constraints, ambiguity, multi-intent, unsupported premises, and cross-turn revision. Add untouched scenario families and paraphrase families before making any generalization claim. A checkpoint that fails the live benchmark must not be enabled as the production language-understanding provider.

The current native model is a research-scale decoder-only Transformer. This pipeline does not provide distributed pretraining, corpus-wide near-duplicate detection, optimizer/sampler RNG-state replay, or proof of human-level reasoning.
