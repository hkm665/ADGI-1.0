import statistics
import time
import torch
from adgi_hierarchical_head import ADGIHierarchicalHead


def median_ms(fn, warmup=5, repeats=15):
    for _ in range(warmup):
        fn()
    values = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        values.append((time.perf_counter() - start) * 1000)
    return statistics.median(values)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(3)
    vocab, width, groups_n = 8192, 512, 64
    groups = torch.arange(vocab) % groups_n
    model = ADGIHierarchicalHead(vocab, width, groups_n, groups)
    for batch in (1, 16, 64, 256):
        hidden = torch.randn(batch, width)
        targets = torch.randint(0, vocab, (batch,))
        dense = lambda: -model.full_log_probs(hidden).gather(1, targets[:, None]).mean()
        target_only = lambda: model.target_nll(hidden, targets)
        dense_ms = median_ms(dense)
        target_ms = median_ms(target_only)
        print({
            "batch": batch,
            "dense_reference_ms": round(dense_ms, 3),
            "target_only_ms": round(target_ms, 3),
            "ratio": round(dense_ms / target_ms, 2),
        })


if __name__ == "__main__":
    main()
