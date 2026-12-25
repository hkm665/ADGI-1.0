import torch
from adgi_hierarchical_head import ADGIHierarchicalHead, cluster_expression_vectors


def run():
    torch.manual_seed(19)
    vocab, width, groups_n = 97, 32, 7
    groups = torch.arange(vocab) % groups_n
    model = ADGIHierarchicalHead(vocab, width, groups_n, groups).double()
    hidden = torch.randn(4, 3, width, dtype=torch.double, requires_grad=True)
    targets = torch.randint(0, vocab, (4, 3))
    full = model.full_log_probs(hidden)
    target_full = full.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    target_only = model.target_log_prob(hidden, targets)
    assert torch.allclose(target_only, target_full, atol=1e-10, rtol=1e-10)
    probs = full.exp().sum(-1)
    assert torch.allclose(probs, torch.ones_like(probs), atol=1e-10, rtol=1e-10)
    grads = torch.autograd.grad(-target_only.mean(), [hidden, model.group_weight, model.local_weight])
    assert all(torch.isfinite(grad).all() for grad in grads)
    sampled = model.sample(hidden.detach())
    assert sampled.shape == targets.shape and bool(((sampled >= 0) & (sampled < vocab)).all())
    clustered = cluster_expression_vectors(torch.randn(vocab, 12), groups_n)
    assert clustered.shape == (vocab,) and clustered.min() == 0
    assert clustered.max() < groups_n and torch.unique(clustered).numel() == groups_n
    return {
        "target_probability_matches_full_distribution": "PASS",
        "full_vocabulary_normalization": "PASS",
        "gradient_finiteness": "PASS",
        "ancestral_sampling_range": "PASS",
        "embedding_driven_group_clustering": "PASS",
        "vocab": vocab,
        "groups": groups_n,
        "max_normalization_error": float((probs - 1).abs().max().detach()),
    }


if __name__ == "__main__":
    print(run())
