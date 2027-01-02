"""Native Transformer integration tests for the opt-in CPU-paged SwiGLU adapter."""
import unittest
import tempfile
from pathlib import Path

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

from adgi.native_transformer import ADGINativeTransformer, NativeTransformerConfig
from adgi.native_training import (
    NativeTrainingConfig, train_native_transformer,
    save_native_checkpoint, load_native_checkpoint,
)
from adgi.native_cpu_paged_swiglu import (
    CPUPagedDynamicCapacitySwiGLU,
    replace_native_swiglu_with_cpu_paged,
    autotune_native_cpu_paged_swiglu,
)


@unittest.skipIf(torch is None, "PyTorch is required")
class NativeCPUPagedSwiGLUTests(unittest.TestCase):
    def _model(self):
        config = NativeTransformerConfig(
            vocab_size=32, d_model=8, n_layers=2, n_heads=2,
            n_kv_heads=1, d_ff=12, max_seq_len=8,
        )
        return ADGINativeTransformer(config)

    def test_explicit_replacement_preserves_cpu_masters_after_model_to(self):
        model = self._model()
        report = replace_native_swiglu_with_cpu_paged(model, hidden_chunk_size=3)
        self.assertEqual(report["replaced_layer_indices"], [0, 1])
        for layer in model.layers:
            module = layer.feed_forward
            self.assertIsInstance(module, CPUPagedDynamicCapacitySwiGLU)
            for parameter in (module.gate_weight, module.up_weight, module.down_weight):
                self.assertEqual(parameter.device.type, "cpu")
        model.to(dtype=torch.float64)
        for layer in model.layers:
            module = layer.feed_forward
            self.assertEqual(module.router.weight.dtype, torch.float64)
            for parameter in (module.gate_weight, module.up_weight, module.down_weight):
                self.assertEqual(parameter.device.type, "cpu")
                self.assertEqual(parameter.dtype, torch.float64)

    def test_forward_backward_and_optimizer_keep_ffn_state_on_cpu(self):
        torch.manual_seed(203)
        model = self._model()
        replace_native_swiglu_with_cpu_paged(model, hidden_chunk_size=4)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        tokens = torch.randint(0, model.config.vocab_size, (2, 6))
        output = model(input_ids=tokens, labels=tokens)
        loss = output["loss"]
        loss.backward()
        optimizer.step()
        for layer in model.layers:
            module = layer.feed_forward
            for parameter in (module.gate_weight, module.up_weight, module.down_weight):
                self.assertEqual(parameter.device.type, "cpu")
                self.assertIsNotNone(parameter.grad)
                self.assertEqual(optimizer.state[parameter]["exp_avg"].device.type, "cpu")
                self.assertEqual(optimizer.state[parameter]["exp_avg_sq"].device.type, "cpu")

    def test_native_training_loop_accepts_mixed_cpu_ffn_parameters(self):
        torch.manual_seed(204)
        model = self._model()
        replace_native_swiglu_with_cpu_paged(model, hidden_chunk_size=4)
        tokens = torch.randint(0, model.config.vocab_size, (2, 6))
        batches = [{"input_ids": tokens, "labels": tokens}]
        result = train_native_transformer(
            model,
            batches,
            config=NativeTrainingConfig(epochs=1, max_steps=1),
            device=torch.device("cpu"),
        )
        self.assertEqual(result["global_step"], 1)
        for layer in model.layers:
            module = layer.feed_forward
            for parameter in (module.gate_weight, module.up_weight, module.down_weight):
                self.assertEqual(parameter.device.type, "cpu")
                # The training loop clears gradients after optimizer.step().
                self.assertIsNone(parameter.grad)
                self.assertIn(parameter, result["optimizer"].state)
                self.assertEqual(
                    result["optimizer"].state[parameter]["exp_avg"].device.type, "cpu"
                )

    def test_checkpoint_roundtrip_preserves_paged_parameters_and_optimizer(self):
        torch.manual_seed(205)
        model = self._model()
        replace_native_swiglu_with_cpu_paged(model, hidden_chunk_size=4)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        tokens = torch.randint(0, model.config.vocab_size, (2, 6))
        model(input_ids=tokens, labels=tokens)["loss"].backward()
        optimizer.step()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "paged-native.pt"
            save_native_checkpoint(checkpoint, model, optimizer=optimizer)
            restored = self._model()
            replace_native_swiglu_with_cpu_paged(restored, hidden_chunk_size=4)
            restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
            load_native_checkpoint(
                checkpoint, restored, optimizer=restored_optimizer, map_location="cpu"
            )
            for layer in restored.layers:
                module = layer.feed_forward
                for parameter in (module.gate_weight, module.up_weight, module.down_weight):
                    self.assertEqual(parameter.device.type, "cpu")
                    self.assertIn(parameter, restored_optimizer.state)
                    self.assertEqual(
                        restored_optimizer.state[parameter]["exp_avg"].device.type, "cpu"
                    )

    def test_runtime_scheduler_selects_and_applies_paged_window(self):
        model = self._model()
        replace_native_swiglu_with_cpu_paged(model, hidden_chunk_size=2)
        observed = []

        def trial(candidate_model, chunk_size):
            observed.append(chunk_size)
            self.assertTrue(all(
                layer.feed_forward.hidden_chunk_size == chunk_size
                for layer in candidate_model.layers
            ))

        result = autotune_native_cpu_paged_swiglu(
            model,
            trial,
            base_window_size=2,
            candidates=(1, 2, 3),
            device="cpu",
            warmup=0,
            repeats=1,
            minimum_free_bytes=0,
        )
        self.assertEqual(sorted(set(observed)), [2, 4, 6])
        self.assertIn(result["selected_hidden_chunk_size"], (2, 4, 6))
        self.assertTrue(all(
            layer.feed_forward.hidden_chunk_size == result["selected_hidden_chunk_size"]
            for layer in model.layers
        ))

    def test_padding_is_supported(self):
        model = self._model()
        replace_native_swiglu_with_cpu_paged(model, hidden_chunk_size=4)
        tokens = torch.randint(0, model.config.vocab_size, (2, 5))
        mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.long)
        captured = []
        handle = model.layers[0].feed_forward.register_forward_hook(
            lambda module, inputs, result: captured.append(result.detach())
        )
        output = model(input_ids=tokens, attention_mask=mask)
        handle.remove()
        self.assertTrue(torch.isfinite(output["logits"]).all().item())
        self.assertEqual(len(captured), 1)
        self.assertTrue(torch.equal(captured[0][0, 3:], torch.zeros_like(captured[0][0, 3:])))


if __name__ == "__main__":
    unittest.main()
