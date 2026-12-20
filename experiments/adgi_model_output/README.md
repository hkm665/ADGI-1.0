# ADGI model-output experiments

These are isolated PyTorch experiments that consume stable ADGI codebook values directly. They do not invoke a conventional tokenizer or convert conventional Token IDs. They are not integrated into ADGINativeTransformer or native pretraining.

## Experiments

1. `adgi_tied_factorized.py`: low-rank expression identities with group-specific projections, tied between input embeddings and full output logits.
2. `adgi_hierarchical_head.py`: exact hierarchical probabilities with a supplied expression-to-group assignment; includes offline k-means initialization.
3. `adgi_factorized_hierarchical_head.py`: combines tied low-rank expression identities with exact hierarchical output probabilities.
4. `adgi_joint_code_objective.py`: exact per-code joint NLL for special, dictionary and Unicode fallback code families. Unlike summing separately averaged family losses, it averages the gathered joint log-probability over active target positions.

## Reproduce correctness checks

```bash
python run_all.py
```

The joint-code objective test additionally checks total probability normalization across all valid code families, padding invariance, finite gradients for each branch, and rejection of invalid/unregistered codes.

## Reproduce microbenchmarks

```bash
python benchmark_adgi_tied_factorized.py
python benchmark_adgi_hierarchical_head.py
python benchmark_adgi_factorized_hierarchical_head.py
```

Benchmarks are CPU microbenchmarks, not end-to-end training results. Target-only hierarchical NLL is compared with a dense full-distribution reference; those paths intentionally perform different amounts of work. No language-quality, compression, or production-performance claim is made.
