"""Controlled geometric benchmark for ADGI context prototypes.

This is a synthetic mechanism benchmark, not a natural-language accuracy claim.
It compares K prototype slots and dot-product/cosine retrieval while holding
training occurrences, held-out queries, and the code identity fixed.
Run from the repository root:
    python experiments/adgi_model_output/benchmark_context_prototypes.py
"""
from __future__ import annotations

import json
import math
from typing import Dict, Iterable, List

import torch
import torch.nn.functional as F

from adgi.natural_language_codec import DICTIONARY_CODE_BASE
from adgi.natural_language_model_interface import ContextPrototypeBank


def _make_data(seed: int, d_model: int = 12, train_per_sense: int = 48,
               test_per_sense: int = 128):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    # Three orthogonal directions represent three synthetic senses. Different
    # magnitudes deliberately test whether raw dot products over-favor scale.
    centers = torch.zeros(3, d_model)
    centers[0, 0] = 1.0
    centers[1, 1] = 1.0
    centers[2, 2] = 1.0
    scales = torch.tensor([0.55, 1.0, 1.8]).unsqueeze(-1)

    train_noise = torch.randn(3, train_per_sense, d_model, generator=generator) * 0.10
    test_noise = torch.randn(3, test_per_sense, d_model, generator=generator) * 0.10
    train = (centers[:, None, :] + train_noise) * scales[:, None, :]
    test = (centers[:, None, :] + test_noise) * scales[:, None, :]
    labels = torch.arange(3).repeat_interleave(test_per_sense)
    return train.reshape(-1, d_model), test.reshape(-1, d_model), labels


def _score(query: torch.Tensor, prototypes: torch.Tensor, metric: str):
    if metric == "dot":
        return query @ prototypes.T
    if metric == "cosine":
        return F.normalize(query, dim=-1) @ F.normalize(prototypes, dim=-1).T
    raise ValueError(f"unsupported metric: {metric}")


def run_benchmark(seeds: Iterable[int] = range(10), d_model: int = 12,
                  train_per_sense: int = 48, test_per_sense: int = 128,
                  prototype_counts: Iterable[int] = (1, 2, 4)):
    seeds = list(seeds)
    prototype_counts = list(prototype_counts)
    rows: List[Dict[str, object]] = []
    code = DICTIONARY_CODE_BASE + 10

    for seed in seeds:
        train, test, labels = _make_data(seed, d_model, train_per_sense, test_per_sense)
        for k in prototype_counts:
            bank = ContextPrototypeBank([code], d_model=d_model, max_prototypes=k)
            bank.set_code_prototypes(code, train)
            prototypes = bank.prototypes[0, bank.prototype_mask[0]].detach().cpu()
            if prototypes.numel() == 0:
                raise RuntimeError("prototype selection unexpectedly returned no vectors")

            # Assign each selected representative its known synthetic sense.
            # This label is available only to the evaluator, never to the bank.
            train_centers = torch.stack([
                train[i * train_per_sense:(i + 1) * train_per_sense].mean(0)
                for i in range(3)
            ])
            prototype_labels = _score(prototypes, train_centers, "cosine").argmax(-1)

            for metric in ("dot", "cosine"):
                scores = _score(test, prototypes, metric)
                predicted_prototype = scores.argmax(-1)
                predicted_sense = prototype_labels[predicted_prototype]
                accuracy = (predicted_sense == labels).float().mean().item()
                rows.append({
                    "seed": int(seed),
                    "K_requested": int(k),
                    "K_stored": int(prototypes.shape[0]),
                    "metric": metric,
                    "accuracy": accuracy,
                    "prototype_vector_storage_bytes_fp32": int(prototypes.numel() * 4),
                    "similarity_multiply_accumulates_per_query": int(prototypes.numel()),
                })

    grouped: Dict[str, List[float]] = {}
    for row in rows:
        key = f"K={row['K_requested']},metric={row['metric']}"
        grouped.setdefault(key, []).append(float(row["accuracy"]))
    summary = []
    for key, values in grouped.items():
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / len(values)
        summary.append({"setting": key, "mean_accuracy": mean,
                        "std_accuracy": math.sqrt(variance), "runs": len(values)})
    return {"benchmark": "synthetic_polysemy_geometry_only",
            "d_model": d_model, "seeds": len(seeds),
            "summary": summary, "runs": rows}


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), ensure_ascii=False, indent=2))
