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

## Scientific acceptance

A falling training loss is necessary but insufficient. Report per-case results for entity binding, negation scope, multi-turn coreference, correction, time, compound constraints, ambiguity, multi-intent, unsupported premises, and cross-turn revision. Add untouched scenario families and paraphrase families before making any generalization claim. A checkpoint that fails the live benchmark must not be enabled as the production language-understanding provider.

The current native model is a research-scale decoder-only Transformer. This pipeline does not provide distributed pretraining, corpus-wide near-duplicate detection, optimizer/sampler RNG-state replay, or proof of human-level reasoning.
