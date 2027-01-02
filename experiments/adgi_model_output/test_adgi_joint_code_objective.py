import torch
from adgi.natural_language_codec import DICTIONARY_CODE_BASE, RAW_UNICODE_BASE
from adgi_joint_code_objective import ADGIJointCodeObjective


def run():
    torch.manual_seed(20261220)
    codes = [DICTIONARY_CODE_BASE + 4, DICTIONARY_CODE_BASE + 9]
    model = ADGIJointCodeObjective(codes, 24).double()
    hidden = torch.randn(2, 4, 24, dtype=torch.double, requires_grad=True)
    targets = torch.tensor([
        [1, codes[0], RAW_UNICODE_BASE + ord("中"), 2],
        [0, codes[1], RAW_UNICODE_BASE + ord("🙂"), RAW_UNICODE_BASE + ord("A")],
    ])
    result = model(hidden, targets)
    assert torch.isfinite(result["loss"])
    assert result["active_count"].item() == 7
    active = targets.ne(0)
    manual = -result["token_log_prob"][active].mean()
    assert torch.allclose(result["loss"], manual, atol=1e-12, rtol=1e-12)
    result["loss"].backward()
    assert hidden.grad is not None and torch.isfinite(hidden.grad).all()
    for layer in (model.kind, model.special, model.dictionary, model.high, model.middle, model.low):
        assert layer.weight.grad is not None
        assert torch.isfinite(layer.weight.grad).all()

    # Sum probability mass over special, dictionary and Unicode branches.
    with torch.no_grad():
        h = hidden.detach()[0, 0:1]
        kind_p = torch.softmax(model.kind(h), -1)[0]
        special_logits = model.special(h).clone()
        special_logits[:, 0] = float("-inf")
        special_mass = torch.softmax(special_logits, -1).sum()
        dictionary_mass = torch.softmax(model.dictionary(h)[:, :len(codes)], -1).sum()
        high_p = torch.softmax(model.high(h), -1)[0]
        mid_logits = model.middle(h).clone()
        mid_total = h.new_tensor(0.0)
        for high_value in range(17):
            row = mid_logits.clone()
            if high_value == 0:
                row[:, 0xD8:0xE0] = float("-inf")
            mid_total += high_p[high_value] * torch.softmax(row, -1).sum()
        unicode_mass = mid_total * torch.softmax(model.low(h), -1).sum()
        total_mass = kind_p[0] * special_mass + kind_p[1] * dictionary_mass + kind_p[2] * unicode_mass
        assert torch.allclose(total_mass, torch.tensor(1.0, dtype=torch.double), atol=1e-12, rtol=1e-12)

    # Adding ignored PAD positions must not change token-average NLL.
    padded_hidden = torch.cat([hidden.detach(), torch.randn(2, 3, 24, dtype=torch.double)], dim=1)
    padded_targets = torch.cat([targets, torch.zeros(2, 3, dtype=torch.long)], dim=1)
    padded_loss = model(padded_hidden, padded_targets)["loss"]
    assert torch.allclose(result["loss"].detach(), padded_loss, atol=1e-12, rtol=1e-12)

    for bad in (RAW_UNICODE_BASE + 0xD800, DICTIONARY_CODE_BASE + 99):
        try:
            model(hidden.detach()[:, :1], torch.tensor([[bad], [bad]]))
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted invalid code {bad}")
    return {
        "joint_per_token_nll": "PASS",
        "joint_distribution_normalization": "PASS",
        "padding_invariance": "PASS",
        "all_code_family_gradients": "PASS",
        "invalid_code_rejection": "PASS",
        "active_targets": int(result["active_count"]),
        "loss": float(result["loss"].detach()),
    }


if __name__ == "__main__":
    print(run())
