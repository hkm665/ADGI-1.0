import statistics
import time
import torch
from adgi_tied_factorized import TiedFactorizedADGI


def median_ms(fn, warmup=5, repeats=20):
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
    torch.manual_seed(11)
    vocab, width, rank, groups_n = 4096, 1024, 64, 16
    groups = torch.arange(vocab) % groups_n
    model = TiedFactorizedADGI(vocab, width, rank, groups_n, groups)
    with torch.no_grad():
        embeddings = model.all_embeddings()
        print("params", {
            "full_tied": vocab * width,
            "factorized": vocab * rank + groups_n * width * rank,
            "reduction_pct": round((1 - (vocab * rank + groups_n * width * rank) / (vocab * width)) * 100, 2),
        })
        for batch in (1, 8, 32, 128):
            hidden = torch.randn(batch, width)
            full = lambda: hidden @ embeddings.T
            factorized = lambda: model(hidden)
            error = (full() - factorized()).abs().max().item()
            full_ms = median_ms(full)
            factorized_ms = median_ms(factorized)
            print({
                "batch": batch,
                "max_abs_error": error,
                "full_ms": round(full_ms, 4),
                "factorized_ms": round(factorized_ms, 4),
                "speedup": round(full_ms / factorized_ms, 3),
            })


if __name__ == "__main__":
    main()
