import copy
import hashlib
import tempfile
import unittest
from pathlib import Path

import torch

from adgi.native_lcsi import (
    configure_lcsi_trainability, inject_lcsi, load_lcsi_adapter, save_lcsi_adapter,
)
from adgi.native_transformer import NativeTransformerConfig, build_model


class NativeLCSITests(unittest.TestCase):
    def config(self):
        return NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=2, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=64, dropout=0.0,
        )

    def state(self, batch=1):
        ids = torch.tensor([[[1, 10, 11], [1, 12, 13]]] * batch, dtype=torch.long)
        token_mask = torch.ones_like(ids, dtype=torch.bool)
        type_ids = torch.tensor([[0, 1]] * batch, dtype=torch.long)
        state_mask = torch.tensor([[True, True]] * batch, dtype=torch.bool)
        return {
            "cognitive_state_input_ids": ids,
            "cognitive_state_token_mask": token_mask,
            "cognitive_state_type_ids": type_ids,
            "cognitive_state_mask": state_mask,
        }

    def test_zero_initialized_lcsi_preserves_base_logits(self):
        torch.manual_seed(11)
        baseline = build_model(self.config()).eval()
        model = copy.deepcopy(baseline)
        inject_lcsi(model, layers=(0, 1), n_heads=4)
        inputs = torch.tensor([[1, 20, 21, 22]], dtype=torch.long)
        with torch.no_grad():
            expected = baseline(input_ids=inputs)["logits"]
            without_state = model(input_ids=inputs)["logits"]
            with_state = model(input_ids=inputs, **self.state())["logits"]
        self.assertTrue(torch.equal(expected, without_state))
        self.assertTrue(torch.equal(expected, with_state))

    def test_active_state_changes_logits_after_gate_training_signal(self):
        torch.manual_seed(12)
        baseline = build_model(self.config()).eval()
        model = copy.deepcopy(baseline)
        inject_lcsi(model, layers=(1,), n_heads=4)
        with torch.no_grad():
            model.lcsi.readers["1"].gate.fill_(0.7)
        inputs = torch.tensor([[1, 20, 21, 22]], dtype=torch.long)
        with torch.no_grad():
            expected = baseline(input_ids=inputs)["logits"]
            actual = model(input_ids=inputs, **self.state())["logits"]
        self.assertFalse(torch.allclose(expected, actual))

    def test_masked_padding_cannot_change_lcsi_output(self):
        torch.manual_seed(13)
        model = build_model(self.config()).eval()
        inject_lcsi(model, layers=(1,), n_heads=4)
        with torch.no_grad():
            model.lcsi.readers["1"].gate.fill_(0.5)
        first = self.state()
        first["cognitive_state_token_mask"][:, 1, :] = False
        first["cognitive_state_mask"][:, 1] = False
        second = {key: value.clone() for key, value in first.items()}
        second["cognitive_state_input_ids"][:, 1, :] = torch.tensor([[99, 98, 97]])
        inputs = torch.tensor([[1, 20, 21]], dtype=torch.long)
        with torch.no_grad():
            left = model(input_ids=inputs, **first)["logits"]
            right = model(input_ids=inputs, **second)["logits"]
        self.assertTrue(torch.equal(left, right))

    def test_empty_state_rows_in_mixed_batch_are_finite_and_baseline_equivalent(self):
        torch.manual_seed(14)
        baseline = build_model(self.config()).eval()
        model = copy.deepcopy(baseline)
        inject_lcsi(model, layers=(1,), n_heads=4)
        with torch.no_grad():
            model.lcsi.readers["1"].gate.fill_(0.8)
        state = self.state(batch=2)
        state["cognitive_state_mask"][1, :] = False
        state["cognitive_state_token_mask"][1, :, :] = False
        inputs = torch.tensor([[1, 20, 21], [1, 22, 23]], dtype=torch.long)
        with torch.no_grad():
            expected = baseline(input_ids=inputs)["logits"]
            actual = model(input_ids=inputs, **state)["logits"]
        self.assertTrue(torch.isfinite(actual).all())
        self.assertTrue(torch.equal(expected[1], actual[1]))

    def test_state_encoder_preserves_token_order_within_a_record(self):
        model = build_model(self.config())
        inject_lcsi(model, layers=(1,), n_heads=4)
        ids_a = torch.tensor([[[1, 50, 51]]], dtype=torch.long)
        ids_b = torch.tensor([[[1, 51, 50]]], dtype=torch.long)
        token_mask = torch.ones_like(ids_a, dtype=torch.bool)
        type_ids = torch.tensor([[0]], dtype=torch.long)
        state_mask = torch.tensor([[True]], dtype=torch.bool)
        with torch.no_grad():
            a = model.lcsi.encode(model.token_embedding, ids_a, token_mask, type_ids, state_mask)
            b = model.lcsi.encode(model.token_embedding, ids_b, token_mask, type_ids, state_mask)
        self.assertFalse(torch.allclose(a, b))

    def test_all_empty_state_batch_is_exact_baseline_even_with_open_gate(self):
        torch.manual_seed(18)
        baseline = build_model(self.config()).eval()
        model = copy.deepcopy(baseline)
        inject_lcsi(model, layers=(0, 1), n_heads=4)
        with torch.no_grad():
            for reader in model.lcsi.readers.values():
                reader.gate.fill_(1.0)
        state = self.state()
        state["cognitive_state_mask"][:] = False
        state["cognitive_state_token_mask"][:] = False
        inputs = torch.tensor([[1, 60, 61]], dtype=torch.long)
        with torch.no_grad():
            expected = baseline(input_ids=inputs)["logits"]
            actual = model(input_ids=inputs, **state)["logits"]
        self.assertTrue(torch.equal(expected, actual))
        self.assertTrue(torch.isfinite(actual).all())

    def test_invalid_state_shapes_ids_and_budgets_fail_closed(self):
        model = build_model(self.config()).eval()
        with self.assertRaises(TypeError):
            inject_lcsi(model, layers=(0,), n_heads=4, max_state_records=1.5)
        with self.assertRaises(TypeError):
            inject_lcsi(model, layers=(0,), n_heads=4, num_state_types=True)
        inject_lcsi(model, layers=(0,), n_heads=4, max_state_records=1)
        inputs = torch.tensor([[1, 20]], dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "record count"):
            model(input_ids=inputs, **self.state())
        model2 = build_model(self.config()).eval()
        inject_lcsi(model2, layers=(0,), n_heads=4)
        bad = self.state()
        bad["cognitive_state_type_ids"][0, 0] = 99
        with self.assertRaisesRegex(ValueError, "type ID"):
            model2(input_ids=inputs, **bad)
        with self.assertRaisesRegex(ValueError, "all four cognitive state tensors"):
            model2(input_ids=inputs, cognitive_state_input_ids=self.state()["cognitive_state_input_ids"])

    def test_lcsi_works_with_kv_cache_decode(self):
        torch.manual_seed(15)
        model = build_model(self.config()).eval()
        inject_lcsi(model, layers=(0, 1), n_heads=4)
        with torch.no_grad():
            for reader in model.lcsi.readers.values():
                reader.gate.fill_(0.25)
        inputs = torch.tensor([[1, 30, 31]], dtype=torch.long)
        state = self.state()
        with torch.no_grad():
            prefill = model(input_ids=inputs, use_cache=True, **state)
            next_token = torch.tensor([[32]], dtype=torch.long)
            mask = torch.ones((1, inputs.shape[1] + 1), dtype=torch.long)
            decoded = model(
                input_ids=next_token,
                past_key_values=prefill["past_key_values"],
                attention_mask=mask,
                use_cache=True,
                **state,
            )
            generated = model.generate(
                inputs, max_new_tokens=2, **state,
            )
        self.assertEqual(decoded["logits"].shape[:2], (1, 1))
        self.assertEqual(generated.shape, (1, inputs.shape[1] + 2))

    def test_lcsi_learns_through_gate_then_read_parameters_without_base_updates(self):
        torch.manual_seed(17)
        model = build_model(self.config())
        inject_lcsi(model, layers=(1,), n_heads=4)
        base_before = {
            key: value.detach().clone()
            for key, value in model.state_dict().items()
            if not key.startswith("lcsi.")
        }
        optimizer = torch.optim.AdamW(model.lcsi.parameters(), lr=1e-2, weight_decay=0.0)
        inputs = torch.tensor([[1, 40, 41, 42]], dtype=torch.long)
        batch = self.state()
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            loss = model(input_ids=inputs, labels=inputs, **batch)["loss"]
            loss.backward()
            optimizer.step()
        reader = model.lcsi.readers["1"]
        self.assertNotEqual(float(reader.gate.detach().item()), 0.0)
        self.assertTrue(any(
            parameter.grad is not None and torch.isfinite(parameter.grad).all().item()
            for name, parameter in reader.named_parameters()
            if name != "gate"
        ))
        self.assertTrue(all(
            torch.equal(value, model.state_dict()[key])
            for key, value in base_before.items()
        ))


    def test_adapter_only_training_freezes_shared_base_and_updates_lcsi(self):
        torch.manual_seed(19)
        model = build_model(self.config())
        inject_lcsi(model, layers=(1,), n_heads=4)
        counts = configure_lcsi_trainability(model)
        self.assertEqual(counts["base_frozen"], 1)
        self.assertGreater(counts["adapter_parameters"], 0)
        self.assertTrue(all(
            not parameter.requires_grad
            for name, parameter in model.named_parameters()
            if not name.startswith("lcsi.")
        ))
        self.assertTrue(all(parameter.requires_grad for parameter in model.lcsi.parameters()))
        optimizer = torch.optim.AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=1e-2, weight_decay=0.0,
        )
        base_before = {
            name: value.detach().clone()
            for name, value in model.state_dict().items()
            if not name.startswith("lcsi.")
        }
        inputs = torch.tensor([[1, 45, 46, 47]], dtype=torch.long)
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            loss = model(input_ids=inputs, labels=inputs, **self.state())["loss"]
            loss.backward()
            optimizer.step()
        self.assertTrue(all(
            parameter.grad is None
            for name, parameter in model.named_parameters()
            if not name.startswith("lcsi.")
        ))
        self.assertTrue(any(
            parameter.grad is not None and torch.isfinite(parameter.grad).all().item()
            for parameter in model.lcsi.parameters()
        ))
        self.assertTrue(all(
            torch.equal(value, model.state_dict()[name])
            for name, value in base_before.items()
        ))

    def test_lcsi_joint_finetuning_requires_explicit_opt_in(self):
        model = build_model(self.config())
        inject_lcsi(model, layers=(1,), n_heads=4)
        counts = configure_lcsi_trainability(model, train_base=True)
        self.assertEqual(counts["base_frozen"], 0)
        self.assertTrue(all(parameter.requires_grad for parameter in model.parameters()))
        with self.assertRaises(TypeError):
            configure_lcsi_trainability(model, train_base=1)

    def test_lcsi_adapter_round_trip_is_separate_from_base_checkpoint(self):
        torch.manual_seed(16)
        model = build_model(self.config()).eval()
        base = build_model(self.config()).eval()
        base.load_state_dict(model.state_dict())
        base_sha = hashlib.sha256(b"exact-base-checkpoint-fixture").hexdigest()
        metadata = {"tokenizer": "utf8-byte-v1"}
        inject_lcsi(model, layers=(1,), n_heads=4, num_state_types=8)
        with torch.no_grad():
            model.lcsi.readers["1"].gate.fill_(0.3)
            model.lcsi.state_encoder.type_embedding.weight.add_(0.01)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lcsi.pt"
            save_lcsi_adapter(
                path, model, base_checkpoint_sha256=base_sha,
                model_config=self.config().to_dict(), tokenizer_metadata=metadata,
            )
            restored = build_model(self.config()).eval()
            restored.load_state_dict(base.state_dict())
            inject_lcsi(restored, layers=(1,), n_heads=4, num_state_types=8)
            load_lcsi_adapter(
                path, restored, expected_base_checkpoint_sha256=base_sha,
                expected_model_config=self.config().to_dict(),
                expected_tokenizer_metadata=metadata,
            )
            for key, value in model.lcsi.state_dict().items():
                self.assertTrue(torch.equal(value, restored.lcsi.state_dict()[key]))
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_lcsi_adapter(
                    path, restored, expected_base_checkpoint_sha256="0" * 64,
                    expected_model_config=self.config().to_dict(),
                    expected_tokenizer_metadata=metadata,
                )


if __name__ == "__main__":
    unittest.main()
