# ADGI model-output experiments

These PyTorch experiments and native model components consume stable ADGI codebook values directly. They do not invoke a conventional tokenizer or convert conventional Token IDs. The native Transformer path now lives in `adgi/native_code_transformer.py`; it is not yet connected to a corpus-scale pretraining runner.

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
