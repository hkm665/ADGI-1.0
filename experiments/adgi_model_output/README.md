# ADGI model-output experiments

These are isolated PyTorch experiments that consume indices from an ADGI codebook. They do not invoke a conventional tokenizer and are not integrated into ADGINativeTransformer or native pretraining.

## Experiments

1. `adgi_tied_factorized.py`: low-rank expression identities with group-specific projections, tied between input embeddings and full output logits.
2. `adgi_hierarchical_head.py`: exact hierarchical probabilities with a supplied expression-to-group assignment; includes offline k-means initialization.
3. `adgi_factorized_hierarchical_head.py`: combines tied low-rank expression identities with exact hierarchical output probabilities. This is the current combined candidate.

## Reproduce correctness checks

```bash
python run_all.py
```

## Reproduce microbenchmarks

```bash
python benchmark_adgi_tied_factorized.py
python benchmark_adgi_hierarchical_head.py
python benchmark_adgi_factorized_hierarchical_head.py
```

Benchmarks are CPU microbenchmarks, not end-to-end training results. Target-only hierarchical NLL is compared with a dense full-distribution reference; those paths intentionally perform different amounts of work. No language-quality, compression, or production-performance claim is made.
