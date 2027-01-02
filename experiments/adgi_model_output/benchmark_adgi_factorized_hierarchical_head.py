import statistics
import time
import torch
from adgi_factorized_hierarchical_head import ADGIFactorizedHierarchicalHead


def median_ms(fn, warmup=5, repeats=21):
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000)
    return statistics.median(samples)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(20261220)
    vocab, d_model, rank, groups_n = 8192, 512, 64, 64
    group_ids = torch.arange(vocab) % groups_n
    model = ADGIFactorizedHierarchicalHead(vocab, d_model, rank, groups_n, group_ids)
    results = []
    for batch in (1, 16, 64, 256):
        hidden = torch.randn(batch, d_model)
        targets = torch.randint(0, vocab, (batch,))
        dense = lambda: -model.full_log_probs(hidden).gather(1, targets[:, None]).mean()
        target_only = lambda: -model.target_log_prob(hidden, targets).mean()
        dense_ms = median_ms(dense)
        target_ms = median_ms(target_only)
        results.append({
            "batch": batch,
            "dense_reference_ms": round(dense_ms, 3),
            "target_group_exact_nll_ms": round(target_ms, 3),
            "ratio_dense_over_target": round(dense_ms / target_ms, 2),
        })
    return {
        "device": "CPU",
        "threads": torch.get_num_threads(),
        "vocab": vocab,
        "d_model": d_model,
        "rank": rank,
        "groups": groups_n,
        "parameter_count": model.parameter_count(),
        "results": results,
        "warning": "Target-only NLL and dense full-distribution reference perform different amounts of work; this is a kernel microbenchmark, not end-to-end training speedup.",
    }


if __name__ == "__main__":
    print(main())
