import torch
from adgi_tied_factorized import TiedFactorizedADGI


def run():
    torch.manual_seed(7)
    vocab, width, rank, groups_n = 127, 64, 11, 5
    groups = torch.arange(vocab) % groups_n
    model = TiedFactorizedADGI(vocab, width, rank, groups_n, groups).double()
    hidden = torch.randn(3, 4, width, dtype=torch.double, requires_grad=True)
    ids = torch.tensor([[0, 1, 7], [20, 33, 126]])
    assert torch.allclose(model.embed(ids), model.all_embeddings()[ids], atol=1e-10, rtol=1e-10)
    y1 = model(hidden)
    y2 = hidden @ model.all_embeddings().T
    assert torch.allclose(y1, y2, atol=1e-10, rtol=1e-10)
    params = [hidden, model.z, model.proj]
    grads1 = torch.autograd.grad(y1.square().sum(), params, retain_graph=True)
    grads2 = torch.autograd.grad(y2.square().sum(), params)
    for a, b in zip(grads1, grads2):
        assert torch.allclose(a, b, atol=1e-8, rtol=1e-8)
    full_params = vocab * width
    factorized_params = vocab * rank + groups_n * width * rank
    return {
        "embedding_equivalence": "PASS",
        "logit_equivalence": "PASS",
        "gradient_equivalence": "PASS",
        "full_tied_parameters": full_params,
        "factorized_parameters": factorized_params,
        "parameter_reduction_pct": round((1 - factorized_params / full_params) * 100, 2),
    }


if __name__ == "__main__":
    print(run())
