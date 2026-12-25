import torch
from adgi_factorized_hierarchical_head import ADGIFactorizedHierarchicalHead


def run():
    torch.manual_seed(20261220)
    vocab, width, rank, groups_n = 113, 48, 12, 4
    groups = torch.arange(vocab) % groups_n
    model = ADGIFactorizedHierarchicalHead(vocab, width, rank, groups_n, groups).double()
    hidden = torch.randn(5, 4, width, dtype=torch.double, requires_grad=True)
    targets = torch.randint(0, vocab, (5, 4))

    selected = torch.tensor([[0, 3, 18], [41, 72, 112]])
    assert torch.allclose(model.embed(selected), model.all_embeddings()[selected], atol=1e-10, rtol=1e-10)

    full = model.full_log_probs(hidden)
    target_full = full.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    target_only = model.target_log_prob(hidden, targets)
    assert torch.allclose(target_only, target_full, atol=1e-10, rtol=1e-10)
    probs = full.exp().sum(-1)
    assert torch.allclose(probs, torch.ones_like(probs), atol=1e-10, rtol=1e-10)

    params = [hidden, model.identity, model.projection, model.group_weight, model.group_bias, model.local_bias]
    grad_full = torch.autograd.grad(-target_full.mean(), params, retain_graph=True)
    grad_target = torch.autograd.grad(-target_only.mean(), params)
    for a, b in zip(grad_full, grad_target):
        assert torch.allclose(a, b, atol=1e-9, rtol=1e-9)

    sampled = model.sample(hidden.detach())
    assert sampled.shape == targets.shape
    assert bool(((sampled >= 0) & (sampled < vocab)).all())

    full_tied_params = vocab * width + groups_n * width + groups_n + vocab
    factorized_params = vocab * rank + groups_n * width * rank + groups_n * width + groups_n + vocab
    assert factorized_params < full_tied_params
    return {
        "input_embedding_equivalence": "PASS",
        "target_log_probability_equivalence": "PASS",
        "full_distribution_normalization": "PASS",
        "gradient_equivalence": "PASS",
        "ancestral_sampling_range": "PASS",
        "full_tied_reference_parameters": full_tied_params,
        "factorized_hierarchical_parameters": factorized_params,
        "parameter_reduction_pct": round((1 - factorized_params / full_tied_params) * 100, 2),
        "max_normalization_error": float((probs - 1).abs().max().detach()),
    }


if __name__ == "__main__":
    print(run())
