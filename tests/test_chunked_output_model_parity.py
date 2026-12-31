import unittest

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None
    F = None

from adgi.chunked_output_loss import chunked_linear_cross_entropy
from adgi.native_transformer import NativeTransformerConfig, build_model


@unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
class ChunkedOutputModelParityTests(unittest.TestCase):



    def test_native_transformer_bf16_autocast_with_fp32_master_weights(self):
        config = NativeTransformerConfig(
            vocab_size=29,
            d_model=16,
            n_layers=1,
            n_heads=2,
            n_kv_heads=1,
            d_ff=32,
            max_seq_len=12,
            dropout=0.0,
            tie_embeddings=True,
        )
        input_ids = torch.tensor([[1, 3, 4, 5, 6], [1, 7, 8, 9, 10]], dtype=torch.long)
        labels = input_ids.clone()
        attention_mask = torch.ones_like(input_ids)
        torch.manual_seed(141421)
        dense_model = build_model(config).eval()
        chunked_model = build_model(config).eval()
        chunked_model.load_state_dict(dense_model.state_dict())
        dense_optimizer = torch.optim.AdamW(
            dense_model.parameters(), lr=1e-3, foreach=False
        )
        chunked_optimizer = torch.optim.AdamW(
            chunked_model.parameters(), lr=1e-3, foreach=False
        )

        for step_index in range(3):
            dense_optimizer.zero_grad(set_to_none=True)
            chunked_optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                dense_output = dense_model(
                    input_ids, labels=labels, attention_mask=attention_mask
                )
                dense_loss = dense_output["language_model_loss"]
            dense_loss.backward()

            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                hidden_output = chunked_model(
                    input_ids,
                    compute_logits=False,
                    return_hidden_states=True,
                    attention_mask=attention_mask,
                )
                hidden = hidden_output["hidden_states"]
                shifted_targets = labels[:, 1:].contiguous().view(-1)
                chunked_loss = chunked_linear_cross_entropy(
                    hidden[:, :-1, :].reshape(-1, config.d_model),
                    chunked_model.lm_head.weight,
                    shifted_targets,
                    chunk_size=3,
                )
            chunked_loss.backward()

            self.assertTrue(torch.allclose(
                dense_loss.float(), chunked_loss.float(), atol=2e-2, rtol=2e-2
            ), msg=f"autocast loss mismatch at step {step_index}")
            dense_optimizer.step()
            chunked_optimizer.step()

        for (dense_name, dense_parameter), (chunked_name, chunked_parameter) in zip(
            dense_model.named_parameters(), chunked_model.named_parameters()
        ):
            self.assertEqual(dense_name, chunked_name)
            self.assertTrue(torch.allclose(
                dense_parameter, chunked_parameter, atol=2e-2, rtol=2e-2
            ), msg=f"autocast parameter mismatch: {dense_name}")

    def test_native_transformer_fp16_autocast_grad_scaler_updates_match_dense(self):
        if not hasattr(torch, "amp") or not hasattr(torch.amp, "GradScaler"):
            self.skipTest("torch.amp.GradScaler is unavailable")
        config = NativeTransformerConfig(
            vocab_size=29,
            d_model=16,
            n_layers=1,
            n_heads=2,
            n_kv_heads=1,
            d_ff=32,
            max_seq_len=12,
            dropout=0.0,
            tie_embeddings=True,
        )
        input_ids = torch.tensor(
            [[1, 3, 4, 5, 6], [1, 7, 8, 9, 10]], dtype=torch.long
        )
        labels = input_ids.clone()
        attention_mask = torch.ones_like(input_ids)
        torch.manual_seed(173205)
        dense_model = build_model(config).eval()
        chunked_model = build_model(config).eval()
        chunked_model.load_state_dict(dense_model.state_dict())
        dense_optimizer = torch.optim.AdamW(
            dense_model.parameters(), lr=1e-3, foreach=False
        )
        chunked_optimizer = torch.optim.AdamW(
            chunked_model.parameters(), lr=1e-3, foreach=False
        )
        dense_scaler = torch.amp.GradScaler("cpu", init_scale=128.0)
        chunked_scaler = torch.amp.GradScaler("cpu", init_scale=128.0)

        for step_index in range(3):
            dense_optimizer.zero_grad(set_to_none=True)
            chunked_optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type="cpu", dtype=torch.float16):
                dense_output = dense_model(
                    input_ids, labels=labels, attention_mask=attention_mask
                )
                dense_loss = dense_output["language_model_loss"]
            dense_scaler.scale(dense_loss).backward()

            with torch.autocast(device_type="cpu", dtype=torch.float16):
                hidden_output = chunked_model(
                    input_ids,
                    compute_logits=False,
                    return_hidden_states=True,
                    attention_mask=attention_mask,
                )
                hidden = hidden_output["hidden_states"]
                shifted_targets = labels[:, 1:].contiguous().view(-1)
                chunked_loss = chunked_linear_cross_entropy(
                    hidden[:, :-1, :].reshape(-1, config.d_model),
                    chunked_model.lm_head.weight,
                    shifted_targets,
                    chunk_size=3,
                )
            chunked_scaler.scale(chunked_loss).backward()

            dense_scaler.unscale_(dense_optimizer)
            chunked_scaler.unscale_(chunked_optimizer)
            self.assertTrue(torch.allclose(
                dense_loss.float(), chunked_loss.float(), atol=2e-2, rtol=2e-2
            ), msg=f"FP16 autocast loss mismatch at step {step_index}")
            for (dense_name, dense_parameter), (chunked_name, chunked_parameter) in zip(
                dense_model.named_parameters(), chunked_model.named_parameters()
            ):
                self.assertEqual(dense_name, chunked_name)
                if dense_parameter.grad is not None:
                    self.assertTrue(torch.allclose(
                        dense_parameter.grad.float(),
                        chunked_parameter.grad.float(),
                        atol=3e-2,
                        rtol=3e-2,
                    ), msg=f"unscaled gradient mismatch: {dense_name}, step {step_index}")

            dense_scaler.step(dense_optimizer)
            chunked_scaler.step(chunked_optimizer)
            dense_scaler.update()
            chunked_scaler.update()
            self.assertEqual(dense_scaler.get_scale(), chunked_scaler.get_scale())

        for (dense_name, dense_parameter), (chunked_name, chunked_parameter) in zip(
            dense_model.named_parameters(), chunked_model.named_parameters()
        ):
            self.assertEqual(dense_name, chunked_name)
            self.assertTrue(torch.allclose(
                dense_parameter, chunked_parameter, atol=3e-2, rtol=3e-2
            ), msg=f"FP16 parameter mismatch: {dense_name}")

    def test_native_transformer_chunked_optimizer_updates_match_dense_for_multiple_steps(self):
        config = NativeTransformerConfig(
            vocab_size=29,
            d_model=16,
            n_layers=1,
            n_heads=2,
            n_kv_heads=1,
            d_ff=32,
            max_seq_len=12,
            dropout=0.0,
            tie_embeddings=True,
        )
        input_ids = torch.tensor([[1, 3, 4, 5, 6], [1, 7, 8, 9, 10]], dtype=torch.long)
        labels = input_ids.clone()
        attention_mask = torch.ones_like(input_ids)

        for dtype, atol, rtol in (
            (torch.float32, 2e-6, 2e-5),
            (torch.bfloat16, 3e-2, 3e-2),
        ):
            with self.subTest(dtype=dtype):
                torch.manual_seed(161803)
                dense_model = build_model(config).to(dtype=dtype).eval()
                chunked_model = build_model(config).to(dtype=dtype).eval()
                chunked_model.load_state_dict(dense_model.state_dict())
                dense_optimizer = torch.optim.AdamW(
                    dense_model.parameters(), lr=1e-3, foreach=False
                )
                chunked_optimizer = torch.optim.AdamW(
                    chunked_model.parameters(), lr=1e-3, foreach=False
                )

                for step_index in range(3):
                    dense_optimizer.zero_grad(set_to_none=True)
                    chunked_optimizer.zero_grad(set_to_none=True)

                    dense_output = dense_model(
                        input_ids, labels=labels, attention_mask=attention_mask
                    )
                    dense_loss = dense_output["language_model_loss"]
                    dense_loss.backward()

                    hidden_output = chunked_model(
                        input_ids,
                        compute_logits=False,
                        return_hidden_states=True,
                        attention_mask=attention_mask,
                    )
                    hidden = hidden_output["hidden_states"]
                    shifted_targets = labels[:, 1:].contiguous().view(-1)
                    chunked_loss = chunked_linear_cross_entropy(
                        hidden[:, :-1, :].reshape(-1, config.d_model),
                        chunked_model.lm_head.weight,
                        shifted_targets,
                        chunk_size=3,
                    )
                    chunked_loss.backward()

                    self.assertTrue(torch.allclose(
                        dense_loss.float(), chunked_loss.float(),
                        atol=atol, rtol=rtol
                    ), msg=f"loss mismatch at {dtype} step {step_index}")
                    dense_optimizer.step()
                    chunked_optimizer.step()

                for (dense_name, dense_parameter), (chunked_name, chunked_parameter) in zip(
                    dense_model.named_parameters(), chunked_model.named_parameters()
                ):
                    self.assertEqual(dense_name, chunked_name)
                    self.assertTrue(torch.allclose(
                        dense_parameter.float(), chunked_parameter.float(),
                        atol=atol, rtol=rtol
                    ), msg=f"parameter mismatch for {dtype}: {dense_name}")

    def test_native_transformer_low_precision_loss_and_gradients_match(self):
        config = NativeTransformerConfig(
            vocab_size=31,
            d_model=16,
            n_layers=1,
            n_heads=2,
            n_kv_heads=1,
            d_ff=32,
            max_seq_len=12,
            dropout=0.0,
            tie_embeddings=True,
        )
        input_ids = torch.tensor([[1, 4, 5, 6], [1, 7, 8, 9]], dtype=torch.long)
        labels = input_ids.clone()
        attention_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.long)

        for dtype, atol, rtol in (
            (torch.bfloat16, 2e-2, 2e-2),
            (torch.float16, 5e-3, 5e-3),
        ):
            with self.subTest(dtype=dtype):
                torch.manual_seed(271828)
                dense_model = build_model(config).to(dtype=dtype).eval()
                chunked_model = build_model(config).to(dtype=dtype).eval()
                chunked_model.load_state_dict(dense_model.state_dict())

                dense_output = dense_model(
                    input_ids, labels=labels, attention_mask=attention_mask
                )
                dense_loss = dense_output["language_model_loss"]
                dense_loss.backward()

                hidden_output = chunked_model(
                    input_ids,
                    compute_logits=False,
                    return_hidden_states=True,
                    attention_mask=attention_mask,
                )
                hidden = hidden_output["hidden_states"]
                shifted_targets = labels[:, 1:].contiguous().view(-1)
                shifted_mask = attention_mask[:, 1:].contiguous().view(-1)
                shifted_targets = shifted_targets.masked_fill(~shifted_mask.bool(), -100)
                chunked_loss = chunked_linear_cross_entropy(
                    hidden[:, :-1, :].reshape(-1, config.d_model),
                    chunked_model.lm_head.weight,
                    shifted_targets,
                    chunk_size=3,
                )
                chunked_loss.backward()

                self.assertTrue(torch.allclose(
                    dense_loss.float(), chunked_loss.float(), atol=atol, rtol=rtol
                ))
                dense_parameters = dict(dense_model.named_parameters())
                chunked_parameters = dict(chunked_model.named_parameters())
                for name in dense_parameters:
                    left = dense_parameters[name].grad
                    right = chunked_parameters[name].grad
                    with self.subTest(dtype=dtype, parameter=name):
                        self.assertEqual(left is None, right is None)
                        if left is not None:
                            self.assertTrue(torch.allclose(
                                left.float(), right.float(), atol=atol, rtol=rtol
                            ), msg=f"{dtype}: gradient mismatch for {name}")

    def test_native_transformer_bf16_autocast_with_context_prefix_and_masks(self):
        torch.manual_seed(424242)
        config = NativeTransformerConfig(
            vocab_size=41,
            d_model=16,
            n_layers=1,
            n_heads=2,
            n_kv_heads=1,
            d_ff=32,
            max_seq_len=16,
            dropout=0.0,
            tie_embeddings=True,
        )
        dense_model = build_model(config).eval()
        chunked_model = build_model(config).eval()
        chunked_model.load_state_dict(dense_model.state_dict())

        input_ids = torch.tensor([
            [1, 10, 11, 12, 13],
            [1, 14, 15, 16, 17],
        ], dtype=torch.long)
        labels = input_ids.clone()
        attention_mask = torch.tensor([
            [1, 1, 1, 1, 0],
            [1, 1, 1, 0, 0],
        ], dtype=torch.long)
        context_input_ids = torch.tensor([[18, 19], [20, 21]], dtype=torch.long)
        context_type_ids = torch.zeros_like(context_input_ids)
        context_attention_mask = torch.tensor([[1, 1], [1, 0]], dtype=torch.long)

        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            dense_output = dense_model(
                input_ids,
                labels=labels,
                attention_mask=attention_mask,
                context_input_ids=context_input_ids,
                context_type_ids=context_type_ids,
                context_attention_mask=context_attention_mask,
            )
            dense_loss = dense_output["language_model_loss"]
        dense_loss.backward()

        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            hidden_output = chunked_model(
                input_ids,
                compute_logits=False,
                return_hidden_states=True,
                attention_mask=attention_mask,
                context_input_ids=context_input_ids,
                context_type_ids=context_type_ids,
                context_attention_mask=context_attention_mask,
            )
            hidden = hidden_output["hidden_states"]
            combined_labels = torch.cat((
                torch.full_like(context_input_ids, -100), labels,
            ), dim=1)
            combined_mask = torch.cat((
                context_attention_mask, attention_mask,
            ), dim=1)
            combined_labels = combined_labels.masked_fill(
                ~combined_mask.bool(), -100
            )
            shifted_targets = combined_labels[:, 1:].contiguous().view(-1)
            chunked_loss = chunked_linear_cross_entropy(
                hidden[:, :-1, :].reshape(-1, config.d_model),
                chunked_model.lm_head.weight,
                shifted_targets,
                chunk_size=3,
            )
        chunked_loss.backward()

        self.assertTrue(torch.allclose(
            dense_loss.float(), chunked_loss.float(), atol=2e-2, rtol=2e-2
        ))
        dense_parameters = dict(dense_model.named_parameters())
        chunked_parameters = dict(chunked_model.named_parameters())
        self.assertEqual(dense_parameters.keys(), chunked_parameters.keys())
        for name in dense_parameters:
            dense_grad = dense_parameters[name].grad
            chunked_grad = chunked_parameters[name].grad
            with self.subTest(parameter=name):
                self.assertEqual(dense_grad is None, chunked_grad is None)
                if dense_grad is not None:
                    self.assertTrue(torch.allclose(
                        dense_grad.float(), chunked_grad.float(),
                        atol=3e-2, rtol=3e-2,
                    ), msg=f"BF16 autocast gradient mismatch for {name}")

    def test_native_transformer_loss_and_all_parameter_gradients_match_with_prefix_and_masks(self):
        torch.manual_seed(31415)
        config = NativeTransformerConfig(
            vocab_size=41,
            d_model=16,
            n_layers=1,
            n_heads=2,
            n_kv_heads=1,
            d_ff=32,
            max_seq_len=16,
            dropout=0.0,
            tie_embeddings=True,
        )
        dense_model = build_model(config).eval()
        chunked_model = build_model(config).eval()
        chunked_model.load_state_dict(dense_model.state_dict())

        input_ids = torch.tensor([
            [1, 10, 11, 12, 13],
            [1, 14, 15, 16, 17],
        ], dtype=torch.long)
        labels = input_ids.clone()
        attention_mask = torch.tensor([
            [1, 1, 1, 1, 0],
            [1, 1, 1, 0, 0],
        ], dtype=torch.long)
        context_input_ids = torch.tensor([
            [18, 19],
            [20, 21],
        ], dtype=torch.long)
        context_type_ids = torch.zeros_like(context_input_ids)
        context_attention_mask = torch.tensor([
            [1, 1],
            [1, 0],
        ], dtype=torch.long)

        dense_output = dense_model(
            input_ids,
            labels=labels,
            attention_mask=attention_mask,
            context_input_ids=context_input_ids,
            context_type_ids=context_type_ids,
            context_attention_mask=context_attention_mask,
        )
        dense_loss = dense_output["language_model_loss"]
        dense_loss.backward()

        hidden_output = chunked_model(
            input_ids,
            compute_logits=False,
            return_hidden_states=True,
            attention_mask=attention_mask,
            context_input_ids=context_input_ids,
            context_type_ids=context_type_ids,
            context_attention_mask=context_attention_mask,
        )
        hidden = hidden_output["hidden_states"]
        combined_labels = torch.cat((
            torch.full_like(context_input_ids, -100),
            labels,
        ), dim=1)
        combined_mask = torch.cat((
            context_attention_mask,
            attention_mask,
        ), dim=1)
        combined_labels = combined_labels.masked_fill(~combined_mask.bool(), -100)
        shifted_targets = combined_labels[:, 1:].contiguous().view(-1)
        chunked_loss = chunked_linear_cross_entropy(
            hidden[:, :-1, :].reshape(-1, config.d_model),
            chunked_model.lm_head.weight,
            shifted_targets,
            chunk_size=3,
        )
        chunked_loss.backward()

        self.assertTrue(torch.allclose(
            dense_loss, chunked_loss, atol=1e-6, rtol=1e-6
        ))
        dense_parameters = dict(dense_model.named_parameters())
        chunked_parameters = dict(chunked_model.named_parameters())
        self.assertEqual(dense_parameters.keys(), chunked_parameters.keys())
        for name in dense_parameters:
            dense_grad = dense_parameters[name].grad
            chunked_grad = chunked_parameters[name].grad
            with self.subTest(parameter=name):
                self.assertEqual(dense_grad is None, chunked_grad is None)
                if dense_grad is not None:
                    self.assertTrue(torch.allclose(
                        dense_grad, chunked_grad, atol=2e-6, rtol=2e-5
                    ), msg=f"gradient mismatch for {name}")


if __name__ == "__main__":
    unittest.main()
