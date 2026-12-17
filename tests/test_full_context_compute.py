import unittest

import torch

from types import SimpleNamespace

from torch import nn

from adgi.context_intake import ingest_request_context
from adgi.context_budget import CANONICAL_CONTEXT_WINDOW_TOKENS, FIRST_STABLE_CONTEXT_MILESTONE_TOKENS
from adgi.full_context_compute import (
    FullContextComputer, compute_manifest_context, estimate_full_context_compute,
    forward_with_manifest_context, generate_with_manifest_context,
)
from adgi.native_transformer import ByteTokenizer, NativeTransformerConfig, build_model


class FullContextComputeTests(unittest.TestCase):
    def _model(self):
        config = NativeTransformerConfig(
            vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
            d_ff=64, max_seq_len=8, max_position_embeddings=64, enable_lcsi=True,
        )
        return build_model(config)

    def test_left_padding_and_mask_holes_compact_before_chunking(self):
        canonical = torch.tensor([[11, 12, 13, 14, 15]])
        left_padded = torch.tensor([[0, 0, 11, 12, 13, 14, 15]])
        left_mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1]])
        holes = torch.tensor([[11, 0, 12, 13, 0, 14, 15]])
        holes_mask = torch.tensor([[1, 0, 1, 1, 0, 1, 1]])

        for exchange_interval in (0, 1):
            with self.subTest(exchange_interval=exchange_interval):
                model = self._model().eval()
                computer = FullContextComputer(
                    model, chunk_size=2, chunk_batch_size=2,
                    exchange_interval=exchange_interval,
                    gradient_checkpointing=False,
                ).eval()
                with torch.no_grad():
                    reference = computer(canonical)
                    left_result = computer(left_padded, attention_mask=left_mask)
                    holes_result = computer(holes, attention_mask=holes_mask)

                for result in (left_result, holes_result):
                    self.assertTrue(torch.allclose(
                        reference["cognitive_state_vectors"],
                        result["cognitive_state_vectors"],
                        atol=1e-6, rtol=1e-6,
                    ))
                    self.assertTrue(torch.allclose(
                        reference["chunk_states"], result["chunk_states"],
                        atol=1e-6, rtol=1e-6,
                    ))
                    self.assertEqual(result["processed_tokens"].tolist(), [5])
                self.assertEqual(
                    left_result["source_position_indices"].tolist(),
                    [[2, 3, 4, 5, 6]],
                )
                self.assertEqual(
                    holes_result["source_position_indices"].tolist(),
                    [[0, 2, 3, 5, 6]],
                )

    def test_compaction_preserves_unequal_batch_rows_and_source_columns(self):
        input_ids = torch.tensor([
            [0, 11, 0, 12, 13, 14, 15],
            [21, 0, 22, 0, 0, 0, 0],
        ])
        attention_mask = torch.tensor([
            [0, 1, 0, 1, 1, 1, 1],
            [1, 0, 1, 0, 0, 0, 0],
        ])
        expected_sources = [[1, 3, 4, 5, 6], [0, 2, -1, -1, -1]]
        expected_counts = [5, 2]

        for exchange_interval in (0, 1):
            with self.subTest(exchange_interval=exchange_interval):
                model = self._model().eval()
                computer = FullContextComputer(
                    model, chunk_size=2, chunk_batch_size=2,
                    exchange_interval=exchange_interval,
                    gradient_checkpointing=False,
                ).eval()
                with torch.no_grad():
                    batched = computer(input_ids, attention_mask=attention_mask)
                    independent = [
                        computer(input_ids[row:row + 1, attention_mask[row].bool()])
                        for row in range(input_ids.shape[0])
                    ]

                self.assertEqual(
                    batched["source_position_indices"].tolist(), expected_sources,
                )
                self.assertEqual(batched["processed_tokens"].tolist(), expected_counts)
                self.assertEqual(
                    batched["processed_chunks"].tolist(),
                    [item["processed_chunks"].item() for item in independent],
                )
                for row, single in enumerate(independent):
                    self.assertTrue(torch.allclose(
                        batched["cognitive_state_vectors"][row:row + 1],
                        single["cognitive_state_vectors"],
                        atol=1e-6, rtol=1e-6,
                    ))
                    valid_chunks = int(single["processed_chunks"].item())
                    self.assertTrue(torch.allclose(
                        batched["chunk_states"][row:row + 1, :valid_chunks],
                        single["chunk_states"],
                        atol=1e-6, rtol=1e-6,
                    ))

    def test_empty_ragged_chunk_rows_skip_transformer_but_keep_gradients(self):
        input_ids = torch.tensor([
            [11, 12, 13, 14, 15, 16, 17, 18, 19],
            [21, 0, 0, 0, 0, 0, 0, 0, 0],
        ])
        attention_mask = torch.tensor([
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 0],
        ])

        for exchange_interval in (0, 1):
            for gradient_checkpointing in (False, True):
                with self.subTest(
                    exchange_interval=exchange_interval,
                    gradient_checkpointing=gradient_checkpointing,
                ):
                    model = self._model()
                    observed_rows = []
                    if exchange_interval == 0:
                        original = model.forward

                        def recording_forward(ids, **kwargs):
                            observed_rows.append(ids.shape[0])
                            return original(ids, **kwargs)

                        model.forward = recording_forward
                    else:
                        original = model.forward_layer_range

                        def recording_layer_range(hidden, **kwargs):
                            observed_rows.append(hidden.shape[0])
                            return original(hidden, **kwargs)

                        model.forward_layer_range = recording_layer_range

                    computer = FullContextComputer(
                        model, chunk_size=2, chunk_batch_size=2,
                        exchange_interval=exchange_interval,
                        gradient_checkpointing=gradient_checkpointing,
                    )
                    result = computer(input_ids, attention_mask=attention_mask)
                    expected_per_stage = [3, 2, 1]
                    expected_rows = (
                        expected_per_stage if exchange_interval == 0
                        else expected_per_stage * model.config.n_layers
                    )
                    self.assertEqual(observed_rows, expected_rows)
                    self.assertEqual(result["processed_tokens"].tolist(), [9, 1])
                    self.assertEqual(result["processed_chunks"].tolist(), [5, 1])

                    result["cognitive_state_vectors"].square().mean().backward()
                    grad = model.token_embedding.weight.grad
                    self.assertIsNotNone(grad)
                    self.assertGreater(float(grad[11:20].abs().sum()), 0.0)
                    self.assertGreater(float(grad[21].abs().sum()), 0.0)

    def test_ragged_batch_gradients_match_independent_requests(self):
        input_ids = torch.tensor([
            [11, 12, 13, 14, 15, 16, 17, 18, 19],
            [21, 0, 0, 0, 0, 0, 0, 0, 0],
        ])
        attention_mask = torch.tensor([
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 0],
        ])

        for exchange_interval in (0, 1):
            for gradient_checkpointing in (False, True):
                with self.subTest(
                    exchange_interval=exchange_interval,
                    gradient_checkpointing=gradient_checkpointing,
                ):
                    torch.manual_seed(1701)
                    model = self._model()
                    computer = FullContextComputer(
                        model, chunk_size=2, chunk_batch_size=2,
                        latent_count=4, exchange_interval=exchange_interval,
                        gradient_checkpointing=gradient_checkpointing,
                    )
                    parameters = tuple(computer.parameters())
                    batched = computer(input_ids, attention_mask=attention_mask)
                    batched_gradients = []
                    for row in range(input_ids.shape[0]):
                        loss = batched["cognitive_state_vectors"][row:row + 1].square().mean()
                        gradients = torch.autograd.grad(
                            loss, parameters, retain_graph=row + 1 < input_ids.shape[0],
                            allow_unused=True,
                        )
                        batched_gradients.append(gradients)

                    for row in range(input_ids.shape[0]):
                        single_ids = input_ids[row:row + 1, attention_mask[row].bool()]
                        single = computer(single_ids)
                        self.assertTrue(torch.allclose(
                            batched["cognitive_state_vectors"][row:row + 1],
                            single["cognitive_state_vectors"],
                            atol=2e-5, rtol=2e-4,
                        ))
                        single_loss = single["cognitive_state_vectors"].square().mean()
                        single_gradients = torch.autograd.grad(
                            single_loss, parameters, allow_unused=True,
                        )
                        for name, batched_grad, single_grad in zip(
                            (name for name, _ in computer.named_parameters()),
                            batched_gradients[row], single_gradients,
                        ):
                            with self.subTest(
                                exchange_interval=exchange_interval,
                                gradient_checkpointing=gradient_checkpointing,
                                row=row,
                                parameter=name,
                            ):
                                self.assertEqual(
                                    batched_grad is None, single_grad is None,
                                    msg=f"gradient-use mismatch for {name}",
                                )
                                if batched_grad is not None:
                                    self.assertTrue(torch.allclose(
                                        batched_grad, single_grad,
                                        atol=2e-5, rtol=2e-4,
                                    ), msg=f"gradient mismatch for {name}",
                                    )

    def test_baseline_chunks_preserve_request_global_rope_positions(self):
        model = self._model().eval()
        observed = []
        original = model.forward

        def recording_forward(input_ids, **kwargs):
            observed.append((
                kwargs["position_ids"].detach().cpu().clone(),
                kwargs["attention_mask"].detach().cpu().clone(),
            ))
            return original(input_ids, **kwargs)

        model.forward = recording_forward
        computer = FullContextComputer(
            model, chunk_size=8, chunk_batch_size=2, latent_count=4,
            gradient_checkpointing=False, exchange_interval=0,
        ).eval()
        ids = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11,
                             12, 13, 14, 15, 16, 17, 18, 19,
                             20, 21, 22]])
        with torch.no_grad():
            result = computer(ids)
        self.assertEqual(result["processed_tokens"].tolist(), [19])
        self.assertTrue(observed)
        real_positions = []
        for positions, mask in observed:
            self.assertEqual(positions.shape, mask.shape)
            real_positions.extend(positions[mask].tolist())
        self.assertEqual(real_positions, list(range(19)))
        # The three padding slots in the final partial chunk do not exceed the
        # model's position capacity and cannot masquerade as additional tokens.
        final_positions, final_mask = observed[-1]
        self.assertEqual(final_mask.tolist(), [[True, True, True, False, False, False, False, False]])
        self.assertEqual(final_positions.tolist(), [[16, 17, 18, 18, 18, 18, 18, 18]])

    def test_baseline_positions_ignore_batch_padding_and_use_per_request_offsets(self):
        model = build_model(NativeTransformerConfig(
            vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
            d_ff=64, max_seq_len=8, max_position_embeddings=9, enable_lcsi=True,
        )).eval()
        observed = []
        original = model.forward

        def recording_forward(input_ids, **kwargs):
            observed.append((
                kwargs["position_ids"].detach().cpu().clone(),
                kwargs["attention_mask"].detach().cpu().clone(),
            ))
            return original(input_ids, **kwargs)

        model.forward = recording_forward
        computer = FullContextComputer(
            model, chunk_size=8, chunk_batch_size=2, latent_count=4,
            gradient_checkpointing=False, exchange_interval=0,
        ).eval()
        ids = torch.tensor([
            [0, 0, 0, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            [4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 0, 0],
        ])
        mask = torch.tensor([
            [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
        ], dtype=torch.bool)
        with torch.no_grad():
            result = computer(ids, attention_mask=mask)
        self.assertEqual(result["processed_tokens"].tolist(), [9, 9])
        self.assertTrue(observed)
        positions_by_request = [[], []]
        for positions, attention in observed:
            self.assertEqual(positions.shape, attention.shape)
            # Flattened rows are ordered by chunk first, then original request.
            for row in range(positions.shape[0]):
                request_index = row % 2
                positions_by_request[request_index].extend(
                    positions[row][attention[row]].tolist()
                )
        self.assertEqual(positions_by_request, [list(range(9)), list(range(9))])

    def test_periodic_exchange_preserves_far_global_rope_positions(self):
        model = self._model().eval()
        observed = []
        original = model.forward_layer_range

        def recording_forward(hidden_states, **kwargs):
            observed.append(kwargs["position_ids"].detach().cpu().clone())
            return original(hidden_states, **kwargs)

        model.forward_layer_range = recording_forward
        computer = FullContextComputer(
            model, chunk_size=8, chunk_batch_size=2, latent_count=4,
            gradient_checkpointing=False, exchange_interval=1,
        ).eval()
        ids = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11,
                             12, 13, 14, 15, 16, 17, 18, 19,
                             20, 21, 22, 23, 24, 25, 26, 27]])
        with torch.no_grad():
            result = computer(ids)
        self.assertEqual(result["processed_tokens"].tolist(), [24])
        self.assertTrue(observed)
        positions = torch.cat([item.reshape(-1) for item in observed]).unique().tolist()
        self.assertEqual(positions, list(range(24)))
        self.assertGreater(max(positions), model.config.max_seq_len - 1)

    def test_partial_final_chunk_uses_safe_masked_positions_at_capacity(self):
        ids = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11, 12, 13,
                             14, 15, 16, 17, 18, 19, 20, 21, 22]])
        for exchange_interval in (0, 1):
            model = build_model(NativeTransformerConfig(
                vocab_size=64, d_model=32, n_layers=2, n_heads=4,
                n_kv_heads=2, d_ff=64, max_seq_len=8,
                max_position_embeddings=19, enable_lcsi=True,
            )).eval()
            computer = FullContextComputer(
                model, chunk_size=8, chunk_batch_size=2, latent_count=4,
                exchange_interval=exchange_interval, gradient_checkpointing=False,
            ).eval()
            with torch.no_grad():
                result = computer(ids)
            self.assertEqual(result["processed_tokens"].tolist(), [19])
            self.assertEqual(result["processed_chunks"].tolist(), [3])
            self.assertEqual(result["information_flow_mode"], "BIDIRECTIONAL_EVIDENCE")

    def test_full_context_rejects_valid_tokens_beyond_position_capacity_before_execution(self):
        model = build_model(NativeTransformerConfig(
            vocab_size=64, d_model=32, n_layers=2, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=8,
            max_position_embeddings=19, enable_lcsi=True,
        ))
        computer = FullContextComputer(
            model, chunk_size=8, chunk_batch_size=2, latent_count=4,
            exchange_interval=1, gradient_checkpointing=False,
        )
        with self.assertRaisesRegex(ValueError, "exceeds max_position_embeddings"):
            computer(torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11, 12, 13,
                                    14, 15, 16, 17, 18, 19, 20, 21, 22, 23]]))

    def test_every_chunk_is_encoded_and_globally_fused(self):
        torch.manual_seed(7)
        model = self._model()
        computer = FullContextComputer(model, chunk_size=8, latent_count=4)
        computer.eval()
        ids = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]])
        with torch.no_grad():
            first = computer(ids)
            changed = ids.clone()
            changed[0, -1] = 31
            second = computer(changed)
        self.assertEqual(first["processed_tokens"].tolist(), [16])
        self.assertEqual(first["processed_chunks"].tolist(), [2])
        self.assertEqual(first["chunk_states"].shape, (1, 2, 32))
        self.assertEqual(first["chunk_latents"].shape, (1, 8, 32))
        self.assertEqual(first["chunk_latent_mask"].shape, (1, 8))
        self.assertEqual(first["chunk_latent_count"], 4)
        self.assertEqual(first["information_flow_mode"], "BIDIRECTIONAL_EVIDENCE")
        self.assertFalse(torch.allclose(
            first["chunk_latents"][:, 0], first["chunk_latents"][:, 1]
        ))
        self.assertEqual(first["cognitive_state_vectors"].shape, (1, 4, 32))
        self.assertFalse(torch.allclose(first["cognitive_state_vectors"], second["cognitive_state_vectors"]))

    def test_chunk_order_changes_fused_context(self):
        torch.manual_seed(19)
        model = self._model()
        computer = FullContextComputer(model, chunk_size=8, latent_count=4)
        computer.eval()
        first_chunk = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11]])
        second_chunk = torch.tensor([[12, 13, 14, 15, 16, 17, 18, 19]])
        forward_order = torch.cat((first_chunk, second_chunk), dim=1)
        reverse_order = torch.cat((second_chunk, first_chunk), dim=1)
        with torch.no_grad():
            first = computer(forward_order)["cognitive_state_vectors"]
            second = computer(reverse_order)["cognitive_state_vectors"]
        self.assertFalse(torch.allclose(first, second))

    def test_chunk_microbatch_matches_single_chunk_execution(self):
        torch.manual_seed(23)
        model = self._model()
        model.eval()
        ids = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]])
        one = FullContextComputer(model, chunk_size=8, latent_count=4, chunk_batch_size=1)
        two = FullContextComputer(model, chunk_size=8, latent_count=4, chunk_batch_size=2)
        two.load_state_dict(one.state_dict())
        one.eval()
        two.eval()
        with torch.no_grad():
            out_one = one(ids)
            out_two = two(ids)
        self.assertTrue(torch.allclose(out_one["chunk_states"], out_two["chunk_states"], atol=1e-6))
        self.assertTrue(torch.allclose(out_one["cognitive_state_vectors"], out_two["cognitive_state_vectors"], atol=1e-6))
        self.assertEqual(out_two["chunk_batch_size"], 2)

    def test_all_chunks_have_gradient_paths_into_shared_transformer(self):
        torch.manual_seed(11)
        model = self._model()
        computer = FullContextComputer(model, chunk_size=8, latent_count=4)
        ids = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]])
        result = computer(ids)
        result["cognitive_state_vectors"].square().mean().backward()
        grad = model.token_embedding.weight.grad
        self.assertIsNotNone(grad)
        for token_id in ids[0].tolist():
            self.assertGreater(float(grad[token_id].abs().sum()), 0.0)

    def test_checkpointed_and_plain_context_gradients_match(self):
        torch.manual_seed(41)
        model_checkpointed = self._model()
        model_plain = self._model()
        model_plain.load_state_dict(model_checkpointed.state_dict())
        checkpointed = FullContextComputer(
            model_checkpointed, chunk_size=8, latent_count=4,
            gradient_checkpointing=True,
        )
        plain = FullContextComputer(
            model_plain, chunk_size=8, latent_count=4,
            gradient_checkpointing=False,
        )
        plain.load_state_dict(checkpointed.state_dict())
        ids = torch.tensor([[4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19]])
        out_checkpointed = checkpointed(ids)["cognitive_state_vectors"]
        out_plain = plain(ids)["cognitive_state_vectors"]
        self.assertTrue(torch.allclose(out_checkpointed, out_plain, atol=1e-6, rtol=1e-6))
        out_checkpointed.square().mean().backward()
        out_plain.square().mean().backward()
        self.assertTrue(torch.allclose(
            model_checkpointed.token_embedding.weight.grad,
            model_plain.token_embedding.weight.grad,
            atol=1e-5, rtol=1e-5,
        ))

    def test_full_context_changes_logits_when_lcsi_gates_are_open(self):
        torch.manual_seed(13)
        model = self._model()
        with torch.no_grad():
            for layer in model.layers:
                layer.cognitive_state_cross_gate.fill_(0.25)
        computer = FullContextComputer(model, chunk_size=8, latent_count=4)
        context_a = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11, 12, 13]])
        context_b = context_a.clone()
        context_b[0, -1] = 31
        target = torch.tensor([[20, 21, 22]])
        encoded_a = computer(context_a)
        encoded_b = computer(context_b)
        output_a = model(
            target, cognitive_state_vectors=encoded_a["cognitive_state_vectors"],
            cognitive_state_mask=encoded_a["cognitive_state_mask"],
            cognitive_state_mode="cross_attention",
        )
        output_b = model(
            target, cognitive_state_vectors=encoded_b["cognitive_state_vectors"],
            cognitive_state_mask=encoded_b["cognitive_state_mask"],
            cognitive_state_mode="cross_attention",
        )
        self.assertEqual(output_a["logits"].shape, (1, 3, 64))
        self.assertFalse(torch.allclose(output_a["logits"], output_b["logits"]))

    def test_padding_only_chunks_are_excluded_from_global_fusion(self):
        torch.manual_seed(17)
        model = self._model()
        computer = FullContextComputer(model, chunk_size=8, latent_count=4)
        computer.eval()
        ids = torch.tensor([
            [4, 5, 6, 7, 8, 9, 10, 11, 40, 41, 42, 43, 44, 45, 46, 47],
            [40, 41, 42, 43, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23],
        ])
        mask = torch.tensor([
            [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        ], dtype=torch.bool)
        with torch.no_grad():
            result = computer(ids, attention_mask=mask)
        # Valid tokens are compacted before chunking: row 0 has one real chunk
        # and one empty chunk; row 1 has two real chunks.
        self.assertEqual(result["chunk_mask"].tolist(), [[True, False], [True, True]])
        self.assertEqual(
            result["chunk_latent_mask"].tolist(),
            [[True, True, True, True, False, False, False, False],
             [True, True, True, True, True, True, True, True]],
        )
        self.assertTrue(torch.isfinite(result["cognitive_state_vectors"]).all().item())
        self.assertEqual(result["processed_tokens"].tolist(), [8, 12])

    def test_periodic_exchange_processes_all_tokens_and_keeps_request_rows_isolated(self):
        torch.manual_seed(401)
        model = self._model().eval()
        computer = FullContextComputer(
            model, chunk_size=8, chunk_batch_size=2, latent_count=4,
            gradient_checkpointing=False, exchange_interval=1,
        ).eval()
        ids = torch.tensor([
            [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
            [40, 41, 42, 43, 44, 45, 46, 47, 20, 21, 22, 23, 24, 25, 26, 27],
        ])
        mask = torch.tensor([
            [1] * 16,
            [0] * 8 + [1] * 8,
        ], dtype=torch.bool)
        with torch.no_grad():
            together = computer(ids, attention_mask=mask)
            first = computer(ids[:1], attention_mask=mask[:1])
            second = computer(ids[1:], attention_mask=mask[1:])
        self.assertEqual(together["processed_tokens"].tolist(), [16, 8])
        self.assertEqual(together["executed_token_layer_evaluations"].tolist(), [32, 16])
        self.assertEqual(together["exchange_count"], 2)
        # The second request's valid tokens are compacted from source columns
        # 8..15 into semantic chunk 0, not left in physical chunk 1.
        self.assertEqual(together["chunk_mask"].tolist(), [[True, True], [True, False]])
        self.assertEqual(together["chunk_latents"].shape, (2, 8, 32))
        self.assertEqual(
            together["chunk_latent_mask"].tolist(),
            [[True] * 8, [True] * 4 + [False] * 4],
        )
        self.assertEqual(together["chunk_latents"].shape, (2, 8, 32))
        self.assertEqual(together["chunk_latent_mask"].shape, (2, 8))
        self.assertEqual(together["chunk_latent_count"], 4)
        self.assertTrue(torch.isfinite(together["cognitive_state_vectors"]).all().item())
        self.assertTrue(torch.allclose(together["cognitive_state_vectors"][:1], first["cognitive_state_vectors"], atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.allclose(together["cognitive_state_vectors"][1:], second["cognitive_state_vectors"], atol=1e-6, rtol=1e-6))

    def test_periodic_exchange_checkpointed_and_plain_gradients_match(self):
        torch.manual_seed(409)
        model_checkpointed = self._model()
        model_plain = self._model()
        model_plain.load_state_dict(model_checkpointed.state_dict())
        checkpointed = FullContextComputer(
            model_checkpointed, chunk_size=8, chunk_batch_size=2,
            latent_count=4, gradient_checkpointing=True, exchange_interval=1,
        )
        plain = FullContextComputer(
            model_plain, chunk_size=8, chunk_batch_size=2,
            latent_count=4, gradient_checkpointing=False, exchange_interval=1,
        )
        plain.load_state_dict(checkpointed.state_dict())
        with torch.no_grad():
            for layer in model_checkpointed.layers:
                layer.cognitive_state_cross_gate.fill_(0.2)
            for layer in model_plain.layers:
                layer.cognitive_state_cross_gate.fill_(0.2)
        ids = torch.tensor([[4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19]])
        out_checkpointed = checkpointed(ids)
        out_plain = plain(ids)
        self.assertTrue(torch.allclose(
            out_checkpointed["cognitive_state_vectors"],
            out_plain["cognitive_state_vectors"], atol=1e-6, rtol=1e-6,
        ))
        (out_checkpointed["cognitive_state_vectors"].square().mean() + out_checkpointed["moe_aux_loss"]).backward()
        (out_plain["cognitive_state_vectors"].square().mean() + out_plain["moe_aux_loss"]).backward()
        self.assertTrue(torch.allclose(
            model_checkpointed.token_embedding.weight.grad,
            model_plain.token_embedding.weight.grad, atol=1e-5, rtol=1e-5,
        ))
        self.assertTrue(torch.allclose(
            checkpointed.inter_chunk_reducer.reducer.in_proj_weight.grad,
            plain.inter_chunk_reducer.reducer.in_proj_weight.grad, atol=1e-5, rtol=1e-5,
        ))
        self.assertTrue(torch.allclose(
            checkpointed.chunk_fusion.in_proj_weight.grad,
            plain.chunk_fusion.in_proj_weight.grad, atol=1e-5, rtol=1e-5,
        ))
        self.assertTrue(torch.allclose(
            checkpointed.chunk_latent_queries.grad,
            plain.chunk_latent_queries.grad, atol=1e-5, rtol=1e-5,
        ))

    def test_periodic_exchange_preserves_moe_auxiliary_gradients(self):
        torch.manual_seed(419)
        model = build_model(NativeTransformerConfig(
            vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
            d_ff=64, max_seq_len=8, max_position_embeddings=64,
            enable_lcsi=True, ffn_type="moe",
            moe_num_experts=4, moe_top_k=2, moe_aux_loss_coefficient=0.1,
            moe_max_routed_tokens=64,
        ))
        computer = FullContextComputer(
            model, chunk_size=8, chunk_batch_size=2, latent_count=4,
            gradient_checkpointing=True, exchange_interval=1,
        )
        with torch.no_grad():
            for layer in model.layers:
                layer.cognitive_state_cross_gate.fill_(0.2)
        ids = torch.tensor([[4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19]])
        output = computer(ids)
        self.assertTrue(torch.isfinite(output["moe_aux_loss"]).item())
        self.assertGreater(float(output["moe_aux_loss"].detach()), 0.0)
        self.assertEqual(len(output["moe_router_stats_by_stage"]), 2)
        (output["cognitive_state_vectors"].square().mean() + output["moe_aux_loss"]).backward()
        for layer in model.layers:
            grad = layer.feed_forward.router.weight.grad
            self.assertIsNotNone(grad)
            self.assertGreater(float(grad.abs().sum()), 0.0)

    def test_periodic_exchange_aux_loss_weights_partial_final_layer_range(self):
        model = build_model(NativeTransformerConfig(
            vocab_size=64, d_model=32, n_layers=3, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=8, enable_lcsi=True,
            max_position_embeddings=8192,
        ))
        seen_position_ids = []
        def fake_range(hidden, *, layer_start, layer_end, attention_mask=None,
                       cognitive_state_vectors=None, cognitive_state_mask=None,
                       cognitive_state_mode="cross_attention", position_ids=None):
            seen_position_ids.append(position_ids.detach().clone())
            return {
                "hidden_states": hidden,
                "moe_aux_loss": hidden.new_tensor(1.0 if layer_end - layer_start == 2 else 3.0),
                "moe_router_stats": [],
            }
        model.forward_layer_range = fake_range
        ids = torch.tensor([[4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20]])
        computer = FullContextComputer(
            model, chunk_size=8, chunk_batch_size=2,
            latent_count=4, exchange_interval=2,
            gradient_checkpointing=False,
        )
        result = computer(ids)
        self.assertEqual(result["exchange_count"], 2)
        observed = torch.cat(seen_position_ids, dim=0)
        expected = torch.tensor([
            list(range(8)), list(range(8, 16)), [16] * 8,
            list(range(8)), list(range(8, 16)), [16] * 8,
        ])
        self.assertTrue(torch.equal(observed, expected))
        self.assertEqual(result["processed_tokens"].tolist(), [17])
        self.assertEqual(result["processed_chunks"].tolist(), [3])
        self.assertTrue(torch.allclose(result["moe_aux_loss"], torch.tensor(5.0 / 3.0)))
        self.assertIn("layer-weighted", result["moe_aux_loss_scope"])

    def test_real_attention_accepts_positions_beyond_4096_with_finite_gradients(self):
        torch.manual_seed(20261216)
        model = build_model(NativeTransformerConfig(
            vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
            d_ff=64, max_seq_len=8, max_position_embeddings=8192,
            enable_lcsi=True,
        ))
        model.train()
        input_ids = torch.tensor([[4, 5, 6, 7]])
        hidden = model.token_embedding(input_ids)
        positions = torch.tensor([[4095, 4096, 4097, 8191]], dtype=torch.long)
        result = model.forward_layer_range(
            hidden, layer_start=0, layer_end=2, position_ids=positions,
        )
        states = result["hidden_states"]
        self.assertTrue(torch.isfinite(states).all().item())
        loss = states.float().square().mean()
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        for parameter in model.parameters():
            if parameter.grad is not None:
                self.assertTrue(torch.isfinite(parameter.grad).all().item())

    def test_periodic_exchange_interval_must_be_valid(self):
        model = self._model()
        with self.assertRaisesRegex(ValueError, "non-negative"):
            FullContextComputer(model, exchange_interval=-1)
        with self.assertRaisesRegex(ValueError, "cannot exceed"):
            FullContextComputer(model, exchange_interval=3)


    def test_manifest_context_budget_rejects_before_any_transformer_chunk(self):
        class CountingModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(
                    enable_lcsi=True, max_seq_len=8,
                    max_position_embeddings=128, d_model=8, n_heads=2,
                    n_kv_heads=2, vocab_size=260, n_layers=1,
                    d_ff=16, ffn_type="swiglu", moe_top_k=2,
                    moe_num_experts=4,
                )
                self.token_embedding = nn.Embedding(260, 8)
                self.calls = 0

            def forward(self, input_ids, *, attention_mask=None, position_ids=None,
                        return_hidden_states=False, compute_logits=True):
                self.calls += 1
                return {"hidden_states": self.token_embedding(input_ids)}

        model = CountingModel()
        computer = FullContextComputer(model, chunk_size=8, latent_count=2)
        manifest = ingest_request_context("budget overflow " * 8, chunk_bytes=16)
        with self.assertRaisesRegex(ValueError, "exceeds context window"):
            compute_manifest_context(
                manifest, tokenizer=ByteTokenizer(), computer=computer,
                context_window_tokens=32, output_reserve_tokens=8,
            )
        self.assertEqual(model.calls, 0)

    def test_manifest_context_reports_exact_token_and_output_budget(self):
        model = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
            d_ff=64, max_seq_len=8, max_position_embeddings=128, enable_lcsi=True,
        ))
        computer = FullContextComputer(model, chunk_size=8, latent_count=2)
        manifest = ingest_request_context("small request", chunk_bytes=8)
        result = compute_manifest_context(
            manifest, tokenizer=ByteTokenizer(), computer=computer,
            context_window_tokens=128, output_reserve_tokens=16,
        )
        self.assertEqual(result["context_window_tokens"], 128)
        self.assertEqual(result["output_reserve_tokens"], 16)
        self.assertEqual(result["total_reserved_tokens"], result["token_count"] + 16)
        self.assertEqual(result["remaining_prompt_tokens"], 128 - result["total_reserved_tokens"])

    def test_manifest_to_model_path_processes_all_128k_token_milestone_tokens(self):
        class CountingModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(
                    enable_lcsi=True, max_seq_len=2048,
                    max_position_embeddings=1_000_000,
                    d_model=8, n_heads=2, n_kv_heads=2, vocab_size=260,
                    n_layers=1, d_ff=16, ffn_type="swiglu",
                    moe_top_k=2, moe_num_experts=4,
                )
                self.token_embedding = nn.Embedding(260, 8)
                self.calls = 0
                self.seen_tokens = 0

            def forward(self, input_ids, *, attention_mask=None, position_ids=None, return_hidden_states=False, compute_logits=True):
                self.calls += 1
                self.seen_tokens += int(attention_mask.sum().item())
                return {"hidden_states": self.token_embedding(input_ids)}

        payload = "a" * FIRST_STABLE_CONTEXT_MILESTONE_TOKENS
        manifest = ingest_request_context(payload, chunk_bytes=8192)
        model = CountingModel()
        computer = FullContextComputer(model, chunk_size=2048, latent_count=4)
        computer.eval()
        result = compute_manifest_context(
            manifest, tokenizer=ByteTokenizer(), computer=computer, device="cpu"
        )
        self.assertEqual(result["source_byte_length"], FIRST_STABLE_CONTEXT_MILESTONE_TOKENS)
        self.assertEqual(result["token_count"], FIRST_STABLE_CONTEXT_MILESTONE_TOKENS)
        self.assertTrue(result["all_tokens_processed"])
        self.assertEqual(result["processed_tokens"].tolist(), [FIRST_STABLE_CONTEXT_MILESTONE_TOKENS])
        self.assertEqual(model.seen_tokens, FIRST_STABLE_CONTEXT_MILESTONE_TOKENS)
        self.assertEqual(
            model.calls,
            ((FIRST_STABLE_CONTEXT_MILESTONE_TOKENS + 2047) // 2048 + computer.chunk_batch_size - 1)
            // computer.chunk_batch_size,
        )

    def test_moe_routed_token_cap_fails_before_chunk_forward(self):
        model = build_model(NativeTransformerConfig(
            vocab_size=64, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=8, enable_lcsi=True,
            ffn_type="moe", moe_num_experts=4, moe_top_k=2,
            moe_max_routed_tokens=4,
        ))
        computer = FullContextComputer(
            model, chunk_size=8, chunk_batch_size=1, latent_count=2,
        )
        with self.assertRaisesRegex(ValueError, "reduce chunk_size"):
            computer(torch.tensor([[4,5,6,7,8,9,10,11]]))

    def test_context_moe_auxiliary_loss_reaches_router_parameters(self):
        torch.manual_seed(31)
        model = build_model(NativeTransformerConfig(
            vocab_size=64, d_model=32, n_layers=2, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=8,
            max_position_embeddings=64, enable_lcsi=True,
            ffn_type="moe", moe_num_experts=4, moe_top_k=2,
            moe_aux_loss_coefficient=0.1, moe_max_routed_tokens=64,
        ))
        computer = FullContextComputer(
            model, chunk_size=8, chunk_batch_size=2, latent_count=4,
        )
        result = computer(torch.tensor([[4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19]]))
        self.assertGreater(float(result["moe_aux_loss"].detach()), 0.0)
        self.assertIn("token-weighted", result["moe_aux_loss_scope"])
        self.assertEqual(len(result["moe_router_stats_by_microbatch"]), 1)
        self.assertEqual(len(result["moe_router_stats_by_microbatch"][0]), 2)
        self.assertEqual(
            result["moe_router_stats_by_microbatch"][0][0]["routed_token_count"], 16
        )
        result["moe_aux_loss"].backward()
        for layer in model.layers:
            grad = layer.feed_forward.router.weight.grad
            self.assertIsNotNone(grad)
            self.assertGreater(float(grad.abs().sum()), 0.0)

    def test_cost_estimate_accounts_for_periodic_exchange_compute(self):
        config = NativeTransformerConfig(
            vocab_size=64, d_model=32, n_layers=2, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=8, enable_lcsi=True,
        )
        estimate = estimate_full_context_compute(
            config, token_count=10, chunk_size=8, latent_count=4,
            chunk_latent_count=2, exchange_interval=1,
        )
        self.assertEqual(estimate["pice_exchange_count"], 2)
        self.assertGreater(estimate["estimated_pice_reader_macs"], 0)
        self.assertGreater(estimate["estimated_pice_chunk_fusion_macs"], 0)
        self.assertGreater(estimate["estimated_pice_reducer_macs"], 0)
        self.assertEqual(
            estimate["estimated_pice_exchange_macs"],
            estimate["estimated_pice_reader_macs"]
            + estimate["estimated_pice_reducer_macs"],
        )
        self.assertEqual(
            estimate["estimated_total_included_macs"],
            estimate["estimated_context_encoder_macs"]
            + estimate["estimated_pice_chunk_fusion_macs"]
            + estimate["estimated_pice_exchange_macs"]
            + estimate["estimated_reasoning_lcsi_macs"],
        )
        with self.assertRaisesRegex(ValueError, "cannot exceed"):
            estimate_full_context_compute(
                config, token_count=10, chunk_size=8, exchange_interval=3,
            )

    def test_cost_estimate_exposes_attention_reduction_and_dense_ffn_work(self):
        config = NativeTransformerConfig.adgi_80l_profile(enable_lcsi=True)
        estimate = estimate_full_context_compute(config, token_count=CANONICAL_CONTEXT_WINDOW_TOKENS, chunk_size=2048, latent_count=32)
        self.assertEqual(estimate["chunk_count"], CANONICAL_CONTEXT_WINDOW_TOKENS // 2048)
        self.assertEqual(estimate["layer_count"], 80)
        self.assertAlmostEqual(estimate["local_to_dense_attention_ratio"], 1 / 128)
        self.assertEqual(estimate["estimated_swiglu_ffn_macs"], 80 * CANONICAL_CONTEXT_WINDOW_TOKENS * 3 * 256 * 704)
        self.assertIn("does not remove", estimate["important_boundary"])
        self.assertEqual(
            estimate["estimated_attention_projection_macs"],
            CANONICAL_CONTEXT_WINDOW_TOKENS * 80 * (2 * 256 * 256 + 2 * 256 * 128),
        )
        self.assertEqual(
            estimate["estimated_attention_score_value_macs"],
            2 * 80 * CANONICAL_CONTEXT_WINDOW_TOKENS * 2048 * 256,
        )
        self.assertGreater(estimate["estimated_local_chunk_fusion_macs"], 0)
        self.assertGreater(estimate["estimated_global_latent_fusion_macs"], 0)
        with_target = estimate_full_context_compute(
            config, token_count=CANONICAL_CONTEXT_WINDOW_TOKENS, chunk_size=2048,
            latent_count=32, target_tokens=10,
        )
        self.assertGreater(with_target["estimated_reasoning_lcsi_macs"], 0)
        self.assertEqual(
            with_target["estimated_total_included_macs"],
            with_target["estimated_context_encoder_macs"]
            + with_target["estimated_local_chunk_fusion_macs"]
            + with_target["estimated_global_latent_fusion_macs"]
            + with_target["estimated_reasoning_lcsi_macs"],
        )
        self.assertEqual(estimate["estimated_attention_score_value_macs"], 2 * 80 * CANONICAL_CONTEXT_WINDOW_TOKENS * 2048 * 256)
        self.assertEqual(
            estimate["estimated_attention_projection_macs"],
            80 * CANONICAL_CONTEXT_WINDOW_TOKENS * (2 * 256 * 256 + 2 * 256 * 128),
        )
        self.assertEqual(
            estimate["estimated_core_transformer_macs"],
            estimate["estimated_attention_score_value_macs"]
            + estimate["estimated_attention_projection_macs"]
            + estimate["estimated_swiglu_ffn_macs"],
        )

    def test_manifest_tokenizer_is_called_once_on_full_source_for_bpe_boundaries(self):
        class MergeTokenizer:
            vocab_size = 16
            def __init__(self):
                self.calls = []
            def encode(self, text, *, add_bos=False, add_eos=False):
                self.calls.append(text)
                return [5] if text == "ab" else [6, 7]

        class CountingModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(
                    enable_lcsi=True, max_seq_len=8, d_model=8, n_heads=2, n_kv_heads=2,
                    vocab_size=16, n_layers=1, d_ff=16, ffn_type="swiglu",
                    moe_top_k=2, moe_num_experts=4,
                )
                self.token_embedding = nn.Embedding(16, 8)
            def forward(self, input_ids, *, attention_mask=None, position_ids=None, return_hidden_states=False, compute_logits=True):
                return {"hidden_states": self.token_embedding(input_ids)}

        tokenizer = MergeTokenizer()
        manifest = ingest_request_context("ab", chunk_bytes=4)
        computer = FullContextComputer(CountingModel(), chunk_size=4, latent_count=2)
        result = compute_manifest_context(manifest, tokenizer=tokenizer, computer=computer)
        self.assertEqual(tokenizer.calls, ["ab"])
        self.assertEqual(result["token_count"], 1)

    def test_compute_estimate_accounts_for_padded_final_chunk(self):
        config = NativeTransformerConfig.adgi_80l_profile(n_layers=2)
        estimate = estimate_full_context_compute(
            config, token_count=10, chunk_size=8, latent_count=4,
        )
        self.assertEqual(estimate["chunk_count"], 2)
        self.assertEqual(estimate["executed_token_slots_per_layer"], 16)
        self.assertEqual(estimate["padding_token_slots_per_layer"], 6)
        self.assertEqual(
            estimate["estimated_attention_score_value_macs"],
            2 * config.n_layers * (8 * 8 + 8 * 8) * config.d_model,
        )
        self.assertEqual(
            estimate["estimated_attention_projection_macs"],
            16 * config.n_layers * (
                2 * config.d_model * config.d_model
                + 2 * config.d_model * config.n_kv_heads * (config.d_model // config.n_heads)
            ),
        )

    def test_cost_estimate_accounts_for_ragged_request_rows_filtered_before_transformer(self):
        config = NativeTransformerConfig.adgi_80l_profile(n_layers=2, ffn_type="swiglu")
        estimate = estimate_full_context_compute(
            config, token_count=10, chunk_size=8, batch_size=2,
            request_token_counts=[10, 1], latent_count=4, chunk_latent_count=2,
        )
        self.assertEqual(estimate["active_chunk_rows_per_pass"], 3)
        self.assertEqual(estimate["executed_token_slots_per_layer"], 24)
        self.assertEqual(estimate["token_layer_evaluations"], 22)
        self.assertEqual(estimate["padding_token_slots_per_layer"], 13)
        self.assertEqual(estimate["local_fusion_token_slots"], 32)
        self.assertEqual(estimate["local_chunk_fusion_score_positions"], config.n_heads * 2 * 32)
        self.assertEqual(
            estimate["estimated_local_chunk_fusion_projection_macs"],
            2 * 2 * 2 * 2 * config.d_model * config.d_model
            + 2 * 32 * config.d_model * config.d_model,
        )
        self.assertEqual(estimate["local_attention_score_positions_per_layer"], 3 * config.n_heads * 8 * 8)
        self.assertEqual(estimate["dense_attention_score_positions_per_layer"], config.n_heads * (10 * 10 + 1))
        self.assertEqual(
            estimate["estimated_attention_projection_macs"],
            24 * config.n_layers * (
                2 * config.d_model * config.d_model
                + 2 * config.d_model * config.n_kv_heads * (config.d_model // config.n_heads)
            ),
        )
        expected_ffn = 24 * config.n_layers * 3 * config.d_model * config.d_ff
        self.assertEqual(estimate["estimated_swiglu_ffn_macs"], expected_ffn)
        with self.assertRaisesRegex(ValueError, "one count per batch row"):
            estimate_full_context_compute(
                config, token_count=10, chunk_size=8, batch_size=2,
                request_token_counts=[10],
            )

    def test_moe_compute_estimate_counts_valid_tokens_not_padding(self):
        config = NativeTransformerConfig.adgi_80l_profile(
            n_layers=2, ffn_type="moe", moe_num_experts=4, moe_top_k=2,
        )
        estimate = estimate_full_context_compute(
            config, token_count=10, chunk_size=8, latent_count=4,
        )
        expected_expert_macs = (
            config.n_layers * 10 * 3 * config.d_model * config.d_ff * config.moe_top_k
        )
        expected_router_macs = (
            config.n_layers * 10 * config.d_model * config.moe_num_experts
        )
        self.assertEqual(estimate["executed_token_slots_per_layer"], 16)
        self.assertEqual(estimate["padding_token_slots_per_layer"], 6)
        self.assertEqual(estimate["estimated_swiglu_ffn_macs"], expected_expert_macs)
        self.assertEqual(estimate["estimated_moe_router_macs"], expected_router_macs)

    def test_pice_cost_estimator_matches_repeated_reader_and_chunk_reducer(self):
        config = self._model().config
        estimate = estimate_full_context_compute(
            config, token_count=16, chunk_size=8, latent_count=4,
            chunk_latent_count=4, exchange_interval=1, target_tokens=2,
        )
        baseline = estimate_full_context_compute(
            config, token_count=16, chunk_size=8, latent_count=4,
            chunk_latent_count=4, exchange_interval=0, target_tokens=2,
        )
        self.assertEqual(estimate["pice_exchange_count"], 2)
        self.assertEqual(
            estimate["estimated_pice_chunk_fusion_macs"],
            baseline["estimated_local_chunk_fusion_macs"] * 2,
        )
        self.assertEqual(estimate["estimated_local_chunk_fusion_macs"], 0)
        self.assertEqual(estimate["estimated_global_latent_fusion_macs"], 0)
        self.assertEqual(
            estimate["estimated_pice_reader_projection_macs"],
            2 * (2 * 16 * 32 * 32 + 2 * 2 * 4 * 32 * 32),
        )
        self.assertEqual(
            estimate["estimated_pice_reducer_projection_macs"],
            2 * (2 * 4 * 32 * 32 + 2 * 8 * 32 * 32),
        )
        self.assertEqual(
            estimate["estimated_pice_reducer_score_value_macs"],
            2 * 2 * 4 * 8 * 32,
        )
        self.assertEqual(
            estimate["estimated_total_included_macs"],
            estimate["estimated_pice_total_included_macs"],
        )

    def test_manifest_compute_rejects_tokenizer_vocabulary_mismatch(self):
        class BadTokenizer:
            vocab_size = 259
            def encode(self, text, *, add_bos=False, add_eos=False):
                return [4] * len(text)

        class CountingModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(
                    enable_lcsi=True, max_seq_len=8, d_model=8, n_heads=2, vocab_size=260,
                )
                self.token_embedding = nn.Embedding(260, 8)
            def forward(self, input_ids, *, attention_mask=None, position_ids=None, return_hidden_states=False, compute_logits=True):
                return {"hidden_states": self.token_embedding(input_ids)}

        manifest = ingest_request_context("small", chunk_bytes=8)
        computer = FullContextComputer(CountingModel(), chunk_size=8, latent_count=2)
        with self.assertRaisesRegex(ValueError, "tokenizer vocabulary"):
            compute_manifest_context(manifest, tokenizer=BadTokenizer(), computer=computer)

    def test_supervised_forward_adds_context_moe_auxiliary_loss_once(self):
        torch.manual_seed(37)
        model = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=2, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=8,
            max_position_embeddings=64, enable_lcsi=True,
            ffn_type="moe", moe_num_experts=4, moe_top_k=2,
            moe_aux_loss_coefficient=0.1, moe_max_routed_tokens=64,
        ))
        with torch.no_grad():
            for layer in model.layers:
                layer.cognitive_state_cross_gate.fill_(0.2)
        computer = FullContextComputer(
            model, chunk_size=8, chunk_batch_size=2, latent_count=4,
        )
        tokenizer = ByteTokenizer()
        manifest = ingest_request_context("完整上下文事实：库存为 17。", chunk_bytes=16)
        target_row = tokenizer.encode("Q", add_bos=True, add_eos=True)
        target = torch.tensor([target_row, target_row])
        result = forward_with_manifest_context(
            manifest, tokenizer=tokenizer, computer=computer,
            input_ids=target, labels=target,
        )
        expected = result["target_loss"] + result["context_moe_aux_loss"]
        self.assertTrue(torch.allclose(result["loss"], expected))
        self.assertEqual(result["context_token_count"], len("完整上下文事实：库存为 17。".encode("utf-8")))
        self.assertEqual(result["context_compute_estimate"]["batch_size"], 1)
        self.assertEqual(result["context_compute_estimate"]["target_batch_size"], 2)
        self.assertEqual(result["logits"].shape[0], 2)
        result["loss"].backward()
        self.assertGreater(
            float(model.layers[0].feed_forward.router.weight.grad.abs().sum()), 0.0
        )

    def test_manifest_context_is_passed_into_normal_native_generation(self):
        torch.manual_seed(23)
        model = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=2, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=8,
            max_position_embeddings=64, enable_lcsi=True,
        ))
        with torch.no_grad():
            for layer in model.layers:
                layer.cognitive_state_cross_gate.fill_(0.2)
        model.train()
        model.layers[0].eval()
        computer = FullContextComputer(model, chunk_size=8, latent_count=4)
        module_modes_before = [module.training for module in computer.modules()]
        request_text = "ADGI"
        manifest = ingest_request_context(request_text, chunk_bytes=16)
        tokenizer = ByteTokenizer()
        encode_calls = []
        original_encode = tokenizer.encode
        def counted_encode(*args, **kwargs):
            encode_calls.append(args[0])
            return original_encode(*args, **kwargs)
        tokenizer.encode = counted_encode
        request_ids = tokenizer.encode(request_text, add_bos=False, add_eos=False)
        calls_before_generation = len(encode_calls)
        prompt = torch.tensor([request_ids, request_ids], dtype=torch.long)
        result = generate_with_manifest_context(
            manifest, tokenizer=tokenizer, computer=computer,
            prompt_input_ids=prompt, max_new_tokens=2,
        )
        # Native generate() returns the full prompt-plus-continuation sequence.
        self.assertEqual(result["generated_ids"].shape, (2, 6))
        self.assertTrue(torch.equal(result["generated_ids"][:, :4], prompt))
        self.assertEqual(encode_calls[calls_before_generation:], [request_text])
        self.assertEqual(result["source_byte_length"], len(request_text.encode("utf-8")))
        self.assertEqual(result["token_count"], result["source_byte_length"])
        self.assertTrue(result["all_tokens_processed"])
        self.assertEqual(result["compute_estimate"]["batch_size"], 1)
        self.assertEqual(result["compute_estimate"]["target_batch_size"], 2)
        self.assertGreater(result["compute_estimate"]["reasoning_cross_attention_score_positions"], 0)
        self.assertEqual(result["cognitive_state_vectors"].shape, (2, 4, 32))
        self.assertTrue(torch.equal(
            result["cognitive_state_vectors"][0], result["cognitive_state_vectors"][1]
        ))
        self.assertEqual(
            [module.training for module in computer.modules()], module_modes_before,
        )

    def test_generation_rejects_prompt_not_covered_by_manifest_budget(self):
        model = self._model()
        computer = FullContextComputer(model, chunk_size=8, latent_count=2)
        request_text = "canonical request"
        manifest = ingest_request_context(request_text, chunk_bytes=8)
        tokenizer = ByteTokenizer()
        wrong_prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)
        modes_before = [module.training for module in computer.modules()]
        with self.assertRaisesRegex(ValueError, "must equal the canonical manifest"):
            generate_with_manifest_context(
                manifest, tokenizer=tokenizer, computer=computer,
                prompt_input_ids=wrong_prompt, max_new_tokens=2,
            )
        self.assertEqual([module.training for module in computer.modules()], modes_before)

    def test_generation_rejects_output_reserve_overflow_before_mode_change(self):
        model = self._model()
        computer = FullContextComputer(model, chunk_size=8, latent_count=2)
        request_text = "short"
        manifest = ingest_request_context(request_text, chunk_bytes=8)
        tokenizer = ByteTokenizer()
        request_ids = tokenizer.encode(request_text, add_bos=False, add_eos=False)
        prompt = torch.tensor([request_ids], dtype=torch.long)
        modes_before = [module.training for module in computer.modules()]
        with self.assertRaisesRegex(ValueError, "exceeds context window"):
            generate_with_manifest_context(
                manifest, tokenizer=tokenizer, computer=computer,
                prompt_input_ids=prompt, max_new_tokens=96, context_window_tokens=100,
            )
        self.assertEqual([module.training for module in computer.modules()], modes_before)

    def test_chunk_latent_count_must_be_positive(self):
        with self.assertRaisesRegex(ValueError, "chunk_latent_count"):
            FullContextComputer(self._model(), chunk_latent_count=0)

    def test_rejects_model_without_lcsi_and_empty_rows(self):
        base = build_model(NativeTransformerConfig(
            vocab_size=32, d_model=16, n_layers=1, n_heads=2, n_kv_heads=1,
            d_ff=32, max_seq_len=8,
        ))
        with self.assertRaisesRegex(ValueError, "enable_lcsi"):
            FullContextComputer(base, chunk_size=8)
        model = self._model()
        computer = FullContextComputer(model, chunk_size=8)
        with self.assertRaisesRegex(ValueError, "at least one valid"):
            computer(torch.tensor([[4, 5]]), attention_mask=torch.zeros((1, 2), dtype=torch.bool))


if __name__ == "__main__":
    unittest.main()
