# ADGI model-output experiments

These PyTorch experiments and native model components consume stable ADGI codebook values directly. They do not invoke a conventional tokenizer or convert conventional Token IDs. The native Transformer path lives in `adgi/native_code_transformer.py`. A baseline in-memory corpus trainer and checkpoint lifecycle are available, but this is not yet a sharded or streaming large-corpus pretraining system.

## Experiments

1. `adgi_tied_factorized.py`: low-rank expression identities with group-specific projections, tied between input embeddings and full output logits.
2. `adgi_hierarchical_head.py`: exact hierarchical probabilities with a supplied expression-to-group assignment; includes offline k-means initialization.
3. `adgi_factorized_hierarchical_head.py`: combines tied low-rank expression identities with exact hierarchical output probabilities.
4. `adgi_joint_code_objective.py`: compatibility re-export of the production objective in `adgi/native_code_objective.py`, which computes exact per-code joint NLL for special, dictionary and Unicode fallback code families.\n5. `adgi/native_code_transformer.py`: native Transformer encoder and next-code language-model wrapper over ADGI code values, with original-character offset preservation for context-vector export.

## Reproduce correctness checks

```bash
python run_all.py
```

The joint-code objective test additionally checks total probability normalization across all valid code families, padding invariance, finite gradients for each branch, and rejection of invalid/unregistered codes.

## Native context-vector extraction\n\n`ADGINativeContextEncoder.encode_texts(codec, texts)` returns native hidden states and codec character offsets. `pool_character_span(...)` provides a mean-pooled baseline for an annotated source span. The helper is inference-only; trainable forward passes use the model's regular `forward` method.\n\n`ADGINativeCodeLanguageModel` accepts shifted `input_codes` and `target_codes` and returns the joint next-code loss. A full data loader, training loop, checkpoint lifecycle and corpus evaluation integration remain future work.\n\n## Reproduce microbenchmarks

```bash
python benchmark_adgi_tied_factorized.py
python benchmark_adgi_hierarchical_head.py
python benchmark_adgi_factorized_hierarchical_head.py
```

Benchmarks are CPU microbenchmarks, not end-to-end training results. Target-only hierarchical NLL is compared with a dense full-distribution reference; those paths intentionally perform different amounts of work. No language-quality, compression, or production-performance claim is made.


## Export vectors for the real-context evaluator

`export_native_context_vectors.py` provides
`export_native_context_vectors(records, model, codec)`. Supply annotated
records with `document_id`, original `text`, `expression`, Unicode
code-point offsets `start_char`/`end_char`, stable ADGI `code`, and
human-reviewed `sense_id`. Optional `language` and `split` are preserved.
The output contains the native model's pooled hidden vector and can be passed
to `evaluate_context_prototypes_jsonl.py`.

The model and codebook checkpoint must be constructed/validated by the caller.
The exporter refuses a span that is not exactly one registered code unit.


## Native ADGI corpus training

Run from the repository root:

```bash
python -m experiments.adgi_model_output.train_native_code_lm \
  --corpus corpus.jsonl \
  --codebook codebook.json \
  --output-dir runs/native-adgi
```

The corpus is UTF-8 JSONL with unique `document_id` and original `text`. The training entry point defaults to a 12-layer natural-language prototype (with explicit CLI overrides available); low-layer settings should be used only for pipeline/debug checks.
The codebook is the JSON output of `codec.to_metadata()`. The runner creates
document-disjoint train/validation/test splits, encodes raw text directly into
ADGI code values, trains the causal native model with AdamW, selects the best
validation checkpoint, and reports held-out test NLL/perplexity per ADGI code.
It writes `best.pt`, `last.pt`, and `training_report.json`. Resume with
`--resume-from runs/native-adgi/last.pt` in the same output directory and with
the identical codebook/model/training configuration.

Chunk boundaries reset context with BOS/EOS. Corpus provenance, source
duplicate audits, and large-scale convergence remain separate validation
requirements; this baseline does not claim semantic understanding or reduced
storage/bit cost.


## Compact one-/two-character wire symbols

`adgi/compact_symbol_codec.py` provides a separate wire representation for
original text. Construct it with an explicit mapping from stable ADGI
dictionary code values to literal one- or two-character printable-ASCII
symbols. It uses width-declared blocks rather than prefix parsing; unmapped
information units use reversible UTF-8 fallback. The full symbol-codebook
digest is included in each stream header.

This prototype does not replace internal integer identities consumed by the
Transformer. Use `measure(text)` to include stream and block framing overhead;
do not infer compression from symbol length alone.


A corpus-frequency mapping can be created with
`build_frequency_symbol_mapping(codec, code_frequencies)`. The helper assigns
one-character strings to the most frequent entries, then two-character
strings; pass `existing_mapping` to extend without changing earlier
assignments. The remaining entries use UTF-8 fallback. This assignment helper
does not change the native Transformer's internal integer code identities.


For corpus-level byte accounting, call `compact_codec.measure_corpus(texts)`.
It charges every per-document frame header, the lexical codebook metadata and
the compact symbol-table metadata once, and compares the result with both raw
UTF-8 text and the existing four-byte fixed-width ADGI code stream. This is
the relevant measurement; per-symbol character counts alone are insufficient.


To run the corpus benchmark, use
`python -m experiments.adgi_model_output.benchmark_compact_symbol_codec
--corpus corpus.jsonl --codebook codebook.json --output report.json`.
It builds a frequency-ranked symbol mapping and compares raw UTF-8, four-byte
fixed-width ADGI codes, and compact framed symbols with both codebooks charged.


By default, frequency allocation includes only codes observed in the supplied
frequency map, so unused dictionary entries do not inflate symbol-table
metadata. Use `include_unseen=True` only when intentionally preallocating
symbols for the entire codebook.


For an out-of-sample estimate, pass a separate
`--frequency-corpus calibration.jsonl`. Document IDs and normalized text
must be disjoint from the measured corpus. Without it, symbol frequencies are
fitted on the measured corpus, so the result is in-sample.


The benchmark report includes the reusable `symbol_codebook_metadata` object;
pass it with the matching lexical codec to
`ADGICompactSymbolCodec.from_metadata(codec, metadata)` to reconstruct the
exact wire symbol mapping.


Use `adgi.native_code_checkpoint.load_native_code_checkpoint(path, codec)`
to load either `best.pt` or `last.pt` for inference/export. It validates the
exact codebook metadata and dictionary-code identity buffers before returning
an evaluation-mode native model.


To export vectors directly from a validated checkpoint:

```bash
python -m experiments.adgi_model_output.export_native_context_vectors \
  --annotations annotated-occurrences.jsonl \
  --codebook codebook.json \
  --checkpoint runs/native-adgi/best.pt \
  --output native-context-vectors.jsonl
```

This command uses the strict checkpoint loader before generating vectors.


## Disk-backed corpus split preparation

For corpora too large to hold as Python document objects during split preparation,
run:

```bash
python -m experiments.adgi_model_output.prepare_native_corpus_shards \
  --corpus corpus.jsonl \
  --output-dir prepared-corpus
```

The two-pass preparer stores normalized full-document identities and unique
document IDs in a temporary SQLite database, then streams original JSONL
records into deterministic train/validation/test shards. NFC and whitespace
normalized exact duplicates are kept in the same partition. It writes a
manifest with shard hashes and split policy. The temporary database is removed
after completion.

This is a streaming, disk-backed **preparation** stage only. The existing
`train_native_code_lm.py` still loads documents and encoded examples into
memory. Sharded streaming training, resumable shard cursors, near-duplicate
detection, provenance auditing, and large-corpus throughput measurements are
not yet implemented.


## Bounded-memory shard example iteration

Prepared shards can now be encoded lazily:

```python
from experiments.adgi_model_output.iter_native_corpus_examples import (
    iter_shard_examples, iter_batches,
)

examples = iter_shard_examples(
    "prepared-corpus/train.jsonl",
    codec,
    max_input_length=256,
    shuffle_buffer_size=2048,
    seed=20261220,
)
for batch in iter_batches(examples, batch_size=16):
    # Pass this bounded batch to the native model training step.
    ...
```

Only the current JSONL record, its encoded chunks, and the optional bounded
shuffle buffer are held by the iterator. It does not retain a corpus-sized
document-ID set. The shard preparer is responsible for unique document IDs.
This iterator and batching helper are ready for integration, but the existing
trainer has not yet been converted to consume them; no claim of end-to-end
streaming training is made.


## Formal compact-symbol benchmark protocol

The CLI now requires a separate `--frequency-corpus calibration.jsonl` for
formal evaluation. Calibration and evaluation document IDs and normalized
exact text must be disjoint. The report records SHA-256, byte size, record
count, and filename for the evaluation corpus, calibration corpus, and
lexical codebook. It also marks `formal_comparison_eligible=true` only for
held-out calibration.

For a deliberately exploratory in-sample run, pass `--allow-in-sample`
explicitly. Such a report is labeled `in_sample_exploratory` and
`formal_comparison_eligible=false`; it must not be used as evidence of
generalization or as a headline compression result.

Example formal command:

```bash
python -m experiments.adgi_model_output.benchmark_compact_symbol_codec \
  --corpus evaluation.jsonl \
  --frequency-corpus calibration.jsonl \
  --codebook codebook.json \
  --output report.json
```


## Three separate measurement axes — do not conflate them

1. **Native model sequence length:** count the ADGI code units actually passed
   to `ADGINativeCodeLanguageModel`. This is not a byte count.
2. **Serialized storage:** compare UTF-8 bytes, 32-bit ADGI code bytes, and
   compact one-/two-character stream bytes, charging framing and both
   codebooks. The compact-symbol benchmark measures this axis.
3. **Conventional tokenizer baseline:** count tokens from a named,
   version-pinned tokenizer on exactly the same raw text. No conventional
   tokenizer baseline is currently declared in this research path, so no
   claim that ADGI uses fewer model tokens than a conventional tokenizer is
   supported yet.

A formal end-to-end report must contain all available axes separately, use
identical document IDs and raw-text content, and record tokenizer package,
model/tokenizer version, normalization policy, and configuration. Never
infer model token reduction from compact serialized byte savings.


## End-to-end bounded-memory native training

After preparing the three shards, train directly from them without loading all
documents or encoded examples into Python lists:

```bash
python -m experiments.adgi_model_output.train_native_code_lm_streaming \
  --shard-dir prepared-corpus \
  --codebook codebook.json \
  --output-dir runs/native-adgi-streaming \
  --epochs 20 \
  --batch-size 16 \
  --shuffle-buffer-size 2048
```

The trainer verifies every shard against the preparation manifest before
training, streams examples into bounded batches, accumulates validation loss
weighted by active target-code count, and writes the standard strict-loadable
`best.pt` plus an optimizer/scheduler/RNG-bearing `last_stream.pt` checkpoint.
Resume from a completed epoch with:

```bash
python -m experiments.adgi_model_output.train_native_code_lm_streaming \
  --shard-dir prepared-corpus \
  --codebook codebook.json \
  --output-dir runs/native-adgi-streaming \
  --epochs 20 \
  --resume-from runs/native-adgi-streaming/last_stream.pt
```

Resume is deterministic at epoch boundaries for an unchanged shard manifest,
codec, model/training configuration, and software environment. It does not
resume in the middle of an epoch. Within each prepared shard, JSONL is now read through a fixed-size character
buffer. The required `text` string is decoded directly into a temporary
UTF-32LE spool, including JSON escapes and surrogate-pair validation; it is
never materialized as a Python string. Exact global dynamic-programming
segmentation reads that spool through a memory map, keeps a bounded suffix-cost
ring sized by the longest codebook surface, and spools per-character decisions
to a temporary file. The original source-to-shard preparation step still uses
the standard JSON parser and therefore materializes one source record at a
time; that separate ingestion path remains to be converted if source files
contain exceptionally large records. This pipeline is
an experimental training path; it does not by itself establish language
understanding, cross-language transfer, or net compression gains.
