import unittest

import torch
from torch import nn

from adgi.native_transformer import NativeTransformerConfig, build_model
from scripts.context_lcsi_heldout_composition_experiment import (
    as_state_records, encode_state, evaluate_pair, evaluate_matching,
    train_seed, parameter_counts, fingerprint, HELDOUT_BY_SEED,
    PROMPT, OUTPUT_VALUE_IDS, ROLE_SCHEDULE,
)
from scripts.context_heldout_composition_experiment import (
    HELDOUT_BY_SEED as BASELINE_HELDOUT_BY_SEED,
)
from scripts.context_heldout_composition_experiment import (
    TASK_RECORD_CHANNEL_ID, EVIDENCE_RECORD_CHANNEL_ID,
)


def tiny_lcsi_model(role_conditioning=True, output_readout=True, activation_checkpointing=False):
    if not role_conditioning:
        output_readout = False
    return build_model(NativeTransformerConfig(
        vocab_size=64, d_model=32, n_layers=1, n_heads=4,
        n_kv_heads=2, d_ff=64, max_seq_len=8, dropout=0.0,
        context_types=6, tie_embeddings=False, enable_lcsi=True,
        enable_lcsi_role_conditioning=role_conditioning,
        enable_lcsi_role_output_readout=output_readout,
        activation_checkpointing=activation_checkpointing,
    ))


class FingerprintFixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.matrix = nn.Parameter(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
        self.vector = nn.Parameter(torch.tensor([5.0, 6.0]))
        self.scalar = nn.Parameter(torch.tensor(7.0))


class LCSIHeldoutCompositionTests(unittest.TestCase):
    def test_parameter_fingerprint_handles_matrix_vector_and_scalar_parameters(self):
        first = FingerprintFixture()
        second = FingerprintFixture()
        self.assertEqual(fingerprint(first), fingerprint(second))
        with torch.no_grad():
            second.scalar.add_(1.0)
        self.assertNotEqual(fingerprint(first), fingerprint(second))

    def test_lcsi_matching_schedule_is_unique_and_matches_raw_prefix_baseline(self):
        self.assertEqual(len({frozenset(m) for m in HELDOUT_BY_SEED}), 5)
        self.assertEqual(HELDOUT_BY_SEED, BASELINE_HELDOUT_BY_SEED)

    def test_evaluate_matching_covers_four_pairs_and_both_record_orders(self):
        model = tiny_lcsi_model()
        result = evaluate_matching(model, ((0, 0), (1, 1), (2, 2), (3, 3)))
        self.assertEqual(set(result), {"00", "11", "22", "33"})
        self.assertTrue(all(set(permutations) == {"0", "1"} for permutations in result.values()))
        sample = result["00"]["0"]
        self.assertIn("second_given_gold_first_correct", sample)
        self.assertIn("second_given_predicted_first_correct", sample)
        self.assertTrue(sample["teacher_forced_incremental_consistent"])
        self.assertTrue(sample["manual_incremental_matches_generate"])
        self.assertGreaterEqual(sample["teacher_forced_incremental_max_abs_diff"], 0.0)

    def test_query_only_and_final_readout_share_initial_state_and_training_batches(self):
        template = tiny_lcsi_model(output_readout=True)
        shared_initial_state = {
            name: tensor.detach().clone()
            for name, tensor in template.state_dict().items()
        }
        shared_fingerprint = fingerprint(template)
        query_model, query_training = train_seed(
            1729, BASELINE_HELDOUT_BY_SEED[0], steps=3,
            output_readout=False, initial_state_dict=shared_initial_state,
        )
        readout_model, readout_training = train_seed(
            1729, BASELINE_HELDOUT_BY_SEED[0], steps=3,
            output_readout=True, initial_state_dict=shared_initial_state,
        )
        self.assertEqual(query_training["initial_parameter_fingerprint"], shared_fingerprint)
        self.assertEqual(readout_training["initial_parameter_fingerprint"], shared_fingerprint)
        self.assertEqual(
            query_training["training_batch_schedule_sha256"],
            readout_training["training_batch_schedule_sha256"],
        )
        self.assertEqual(
            query_training["optimizer_initial_state_sha256"],
            readout_training["optimizer_initial_state_sha256"],
        )
        self.assertEqual(parameter_counts(query_model), parameter_counts(readout_model))
        for training in (query_training, readout_training):
            self.assertTrue(training["all_four_shared_input_value_rows_pass"])
            self.assertTrue(training["both_type_embedding_rows_pass"])
            self.assertTrue(training["both_output_role_embedding_rows_pass"])
            self.assertTrue(training["all_four_shared_output_rows_pass"])
            self.assertTrue(training["record_encoder_parameters_pass"])
            self.assertTrue(training["cross_attention_parameters_pass"])
        self.assertFalse(query_model.config.enable_lcsi_role_output_readout)
        self.assertTrue(readout_model.config.enable_lcsi_role_output_readout)
        self.assertTrue(query_training["parameters_changed"])
        self.assertTrue(readout_training["parameters_changed"])

    def test_batch_schedule_digest_frames_tensor_dtype_shape_and_role_config(self):
        import hashlib
        import torch

        from scripts.context_lcsi_heldout_composition_experiment import (
            _update_batch_schedule_digest,
        )

        def digest(tensor):
            value = hashlib.sha256()
            _update_batch_schedule_digest(
                value,
                step=0,
                tensors=(("input_ids", tensor),),
                rows=[],
                permutations=[],
                seed=1729,
                heldout=((0, 0), (1, 1), (2, 2), (3, 3)),
            )
            return value.hexdigest()

        flat = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
        reshaped = torch.tensor([[1, 2], [3, 4]], dtype=torch.int64)
        different_dtype = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
        self.assertNotEqual(digest(flat), digest(reshaped))
        self.assertNotEqual(digest(flat), digest(different_dtype))
        self.assertEqual(digest(flat), digest(flat.clone()))

    def test_lcsi_training_batch_and_row_diagnostics_cover_four_values(self):
        model, training = train_seed(1729, BASELINE_HELDOUT_BY_SEED[0], steps=3)
        self.assertEqual(len(training["train_combinations"]), 12)
        self.assertEqual(len(training["training_permutation_counts"]), 12)
        self.assertTrue(all(counts == {"0": 5, "1": 5}
                            for counts in training["training_permutation_counts"].values()))
        evidence = training["gradient_and_update_evidence"]
        self.assertEqual(len(evidence["all_four_shared_input_value_rows"]), 4)
        self.assertEqual(len(evidence["both_task_and_evidence_type_rows"]), 2)
        self.assertEqual(len(evidence["all_four_shared_output_rows"]), 4)
        self.assertEqual(len(evidence["both_output_role_rows"]), 2)
        self.assertTrue(training["both_output_role_embedding_rows_pass"])
        counts = parameter_counts(model)
        self.assertGreater(counts["total"], 0)
        self.assertGreater(counts["record_encoder_mlp"], 0)

    def test_typed_records_are_encoded_as_two_records_not_one_sequence(self):
        ids = torch.tensor([[40, 41], [41, 40]], dtype=torch.long)
        types = torch.tensor([
            [TASK_RECORD_CHANNEL_ID, EVIDENCE_RECORD_CHANNEL_ID],
            [EVIDENCE_RECORD_CHANNEL_ID, TASK_RECORD_CHANNEL_ID],
        ], dtype=torch.long)
        state_ids, state_types, mask = as_state_records(ids, types)
        self.assertEqual(state_ids.shape, (2, 2, 1))
        self.assertEqual(state_types.shape, (2, 2, 1))
        self.assertEqual(mask.shape, (2, 2, 1))
        self.assertTrue(torch.all(mask == 1))

    def test_actual_lcsi_record_encoder_returns_masked_state_vectors(self):
        model = tiny_lcsi_model()
        ids = torch.tensor([[40, 41]], dtype=torch.long)
        types = torch.tensor([[
            TASK_RECORD_CHANNEL_ID, EVIDENCE_RECORD_CHANNEL_ID,
        ]], dtype=torch.long)
        vectors, mask = encode_state(model, ids, types)
        self.assertEqual(vectors.shape, (1, 2, 32))
        self.assertEqual(mask.shape, (1, 2))
        self.assertTrue(torch.all(mask))

    def test_lcsi_cross_attention_generates_both_output_tokens(self):
        model = tiny_lcsi_model()
        result = evaluate_pair(model, (0, 1))
        self.assertEqual(set(result), {"0", "1"})
        self.assertTrue(all(len(item["tokens"]) == 2 for item in result.values()))
        self.assertTrue(all(item["length_ok"] for item in result.values()))

    def test_lcsi_model_has_separate_record_encoder_cross_attention_and_role_embedding(self):
        model = tiny_lcsi_model()
        self.assertTrue(model.config.enable_lcsi)
        self.assertTrue(model.config.enable_lcsi_role_conditioning)
        self.assertTrue(model.config.enable_lcsi_role_output_readout)
        self.assertTrue(hasattr(model, "cognitive_state_record_mlp"))
        self.assertTrue(hasattr(model, "cognitive_state_role_embedding"))
        self.assertTrue(torch.equal(
            model.cognitive_state_role_embedding.weight,
            torch.zeros_like(model.cognitive_state_role_embedding.weight),
        ))
        self.assertTrue(hasattr(model.layers[0], "cognitive_state_cross_q"))
        self.assertTrue(hasattr(model.layers[0], "cognitive_state_cross_gate"))

    def test_role_conditioning_is_opt_in_and_legacy_lcsi_still_works(self):
        model = tiny_lcsi_model(role_conditioning=False)
        self.assertFalse(model.config.enable_lcsi_role_conditioning)
        self.assertFalse(hasattr(model, "cognitive_state_role_embedding"))
        ids = torch.tensor([[40, 41]], dtype=torch.long)
        types = torch.tensor([[TASK_RECORD_CHANNEL_ID, EVIDENCE_RECORD_CHANNEL_ID]], dtype=torch.long)
        vectors, mask = encode_state(model, ids, types)
        output = model(
            torch.tensor([[1, 10, 12]], dtype=torch.long),
            cognitive_state_vectors=vectors, cognitive_state_mask=mask,
            cognitive_state_mode="cross_attention",
        )
        self.assertEqual(output["logits"].shape, (1, 3, 64))

    def test_role_conditioning_adds_only_three_role_embedding_rows(self):
        role_model = tiny_lcsi_model(role_conditioning=True)
        baseline_model = tiny_lcsi_model(role_conditioning=False)
        role_counts = parameter_counts(role_model)
        baseline_counts = parameter_counts(baseline_model)
        self.assertEqual(role_counts["output_role_embedding"], 3 * 32)
        self.assertEqual(role_counts["total"] - baseline_counts["total"], 3 * 32)

    def test_role_conditioned_lcsi_state_dict_round_trips(self):
        model = tiny_lcsi_model()
        restored = tiny_lcsi_model()
        result = restored.load_state_dict(model.state_dict(), strict=True)
        self.assertEqual(result.missing_keys, [])
        self.assertEqual(result.unexpected_keys, [])
        self.assertTrue(torch.equal(
            model.cognitive_state_role_embedding.weight,
            restored.cognitive_state_role_embedding.weight,
        ))

    def test_role_conditioning_requires_lcsi(self):
        with self.assertRaises(ValueError):
            NativeTransformerConfig(
                vocab_size=64, d_model=32, n_layers=1, n_heads=4,
                n_kv_heads=2, d_ff=64, max_seq_len=8,
                enable_lcsi_role_conditioning=True,
            ).validate()
        with self.assertRaises(ValueError):
            NativeTransformerConfig(
                vocab_size=64, d_model=32, n_layers=1, n_heads=4,
                n_kv_heads=2, d_ff=64, max_seq_len=8, enable_lcsi=True,
                enable_lcsi_role_output_readout=True,
            ).validate()

    def test_role_ids_are_validated_for_forward_and_generate(self):
        model = tiny_lcsi_model()
        ids = torch.tensor([[40, 41]], dtype=torch.long)
        types = torch.tensor([[TASK_RECORD_CHANNEL_ID, EVIDENCE_RECORD_CHANNEL_ID]], dtype=torch.long)
        vectors, mask = encode_state(model, ids, types)
        input_ids = torch.tensor([[1, PROMPT[1], PROMPT[2]]], dtype=torch.long)
        with self.assertRaises(ValueError):
            model(
                input_ids, cognitive_state_vectors=vectors, cognitive_state_mask=mask,
                cognitive_state_mode="cross_attention",
                cognitive_state_role_ids=torch.tensor([[0, 1]], dtype=torch.long),
            )
        with self.assertRaises(ValueError):
            model(
                input_ids, cognitive_state_vectors=vectors, cognitive_state_mask=mask,
                cognitive_state_mode="cross_attention",
                cognitive_state_role_ids=torch.tensor([[0, 1, 3]], dtype=torch.long),
            )
        with self.assertRaises(ValueError):
            model.generate(
                input_ids, max_new_tokens=2, cognitive_state_vectors=vectors,
                cognitive_state_mask=mask, cognitive_state_mode="cross_attention",
                cognitive_state_role_ids=torch.tensor([[0, 0, 1, 2]], dtype=torch.long),
            )

    def test_final_role_readout_is_an_independent_opt_in_ablation(self):
        query_only = tiny_lcsi_model(output_readout=False)
        query_plus_readout = tiny_lcsi_model(output_readout=True)
        with torch.no_grad():
            query_only.cognitive_state_role_embedding.weight[1].fill_(0.1)
            query_only.cognitive_state_role_embedding.weight[2].fill_(0.2)
        query_plus_readout.load_state_dict(query_only.state_dict(), strict=True)
        query_only.eval()
        query_plus_readout.eval()
        ids = torch.tensor([[40, 41]], dtype=torch.long)
        types = torch.tensor([[TASK_RECORD_CHANNEL_ID, EVIDENCE_RECORD_CHANNEL_ID]], dtype=torch.long)
        vectors, mask = encode_state(query_only, ids, types)
        input_ids = torch.tensor([[1, PROMPT[1], PROMPT[2], OUTPUT_VALUE_IDS[2]]])
        role_ids = torch.tensor([[0, 0, 1, 2]], dtype=torch.long)
        with torch.no_grad():
            query_logits = query_only(
                input_ids, cognitive_state_vectors=vectors, cognitive_state_mask=mask,
                cognitive_state_mode="cross_attention", cognitive_state_role_ids=role_ids,
            )["logits"]
            readout_logits = query_plus_readout(
                input_ids, cognitive_state_vectors=vectors, cognitive_state_mask=mask,
                cognitive_state_mode="cross_attention", cognitive_state_role_ids=role_ids,
            )["logits"]
        self.assertFalse(torch.allclose(query_logits, readout_logits))

    def test_final_role_readout_requires_explicit_role_ids(self):
        model = tiny_lcsi_model(output_readout=True)
        ids = torch.tensor([[40, 41]], dtype=torch.long)
        types = torch.tensor([[TASK_RECORD_CHANNEL_ID, EVIDENCE_RECORD_CHANNEL_ID]], dtype=torch.long)
        vectors, mask = encode_state(model, ids, types)
        with self.assertRaises(ValueError):
            model(
                torch.tensor([[1, PROMPT[1], PROMPT[2]]]),
                cognitive_state_vectors=vectors, cognitive_state_mask=mask,
                cognitive_state_mode="cross_attention",
            )

    def test_role_embedding_rows_receive_gradients_and_updates(self):
        model = tiny_lcsi_model(activation_checkpointing=True)
        with torch.no_grad():
            model.layers[0].cognitive_state_cross_gate.fill_(0.25)
        ids = torch.tensor([[40, 41]], dtype=torch.long)
        types = torch.tensor([[TASK_RECORD_CHANNEL_ID, EVIDENCE_RECORD_CHANNEL_ID]], dtype=torch.long)
        vectors, mask = encode_state(model, ids, types)
        x = torch.tensor([[1, PROMPT[1], PROMPT[2], OUTPUT_VALUE_IDS[2], OUTPUT_VALUE_IDS[1]]])
        labels = torch.tensor([[-100, -100, -100, OUTPUT_VALUE_IDS[2], OUTPUT_VALUE_IDS[1]]])
        role_ids = torch.tensor([ROLE_SCHEDULE], dtype=torch.long)
        before = model.cognitive_state_role_embedding.weight.detach().clone()
        loss = model(
            x, labels=labels, cognitive_state_vectors=vectors,
            cognitive_state_mask=mask, cognitive_state_mode="cross_attention",
            cognitive_state_role_ids=role_ids,
        )["loss"]
        loss.backward()
        grad = model.cognitive_state_role_embedding.weight.grad
        self.assertGreater(torch.count_nonzero(grad[1]).item(), 0)
        self.assertGreater(torch.count_nonzero(grad[2]).item(), 0)
        self.assertEqual(torch.count_nonzero(grad[0]).item(), 0)
        optimizer = torch.optim.SGD([model.cognitive_state_role_embedding.weight], lr=0.1)
        optimizer.step()
        self.assertFalse(torch.equal(before[1], model.cognitive_state_role_embedding.weight[1]))
        self.assertFalse(torch.equal(before[2], model.cognitive_state_role_embedding.weight[2]))
        self.assertTrue(torch.equal(before[0], model.cognitive_state_role_embedding.weight[0]))

    def test_role_ids_align_with_text_positions_when_context_prefix_is_prepended(self):
        model = tiny_lcsi_model()
        model.eval()
        prompt = torch.tensor([[1, PROMPT[1], PROMPT[2]]], dtype=torch.long)
        context_ids = torch.tensor([[40, 41]], dtype=torch.long)
        context_types = torch.tensor([[
            TASK_RECORD_CHANNEL_ID, EVIDENCE_RECORD_CHANNEL_ID,
        ]], dtype=torch.long)
        state_vectors, state_mask = encode_state(model, context_ids, context_types)
        prompt_roles = torch.tensor([[0, 0, 1]], dtype=torch.long)
        full_roles = torch.tensor([[0, 0, 1, 2]], dtype=torch.long)
        gold_first = torch.tensor([[OUTPUT_VALUE_IDS[2]]], dtype=torch.long)

        output = model(
            prompt, context_input_ids=context_ids, context_type_ids=context_types,
            cognitive_state_vectors=state_vectors, cognitive_state_mask=state_mask,
            cognitive_state_mode="cross_attention",
            cognitive_state_role_ids=prompt_roles,
        )
        self.assertEqual(output["logits"].shape, (1, 5, 64))

        teacher_forced = model(
            torch.cat((prompt, gold_first), dim=1),
            context_input_ids=context_ids, context_type_ids=context_types,
            cognitive_state_vectors=state_vectors, cognitive_state_mask=state_mask,
            cognitive_state_mode="cross_attention", cognitive_state_role_ids=full_roles,
        )
        prefill = model(
            prompt, context_input_ids=context_ids, context_type_ids=context_types,
            cognitive_state_vectors=state_vectors, cognitive_state_mask=state_mask,
            cognitive_state_mode="cross_attention", cognitive_state_role_ids=prompt_roles,
            use_cache=True,
        )
        incremental_gold = model(
            gold_first, past_key_values=prefill["past_key_values"],
            cognitive_state_vectors=state_vectors, cognitive_state_mask=state_mask,
            cognitive_state_mode="cross_attention",
            cognitive_state_role_ids=torch.tensor([[2]], dtype=torch.long), use_cache=True,
        )
        second_output_logit_position = context_ids.shape[1] + len(PROMPT)
        self.assertEqual(full_roles[0, -1].item(), 2)  # gold_first input position has channel role
        self.assertTrue(torch.allclose(
            teacher_forced["logits"][:, second_output_logit_position, :],
            incremental_gold["logits"][:, -1, :], atol=1e-5, rtol=1e-5,
        ))

        generated = model.generate(
            prompt, max_new_tokens=2,
            context_input_ids=context_ids, context_type_ids=context_types,
            cognitive_state_vectors=state_vectors, cognitive_state_mask=state_mask,
            cognitive_state_mode="cross_attention",
            cognitive_state_role_ids=torch.tensor([ROLE_SCHEDULE], dtype=torch.long),
        )
        first = prefill["logits"][:, -1, :].argmax(dim=-1, keepdim=True)
        incremental_predicted = model(
            first, past_key_values=prefill["past_key_values"],
            cognitive_state_vectors=state_vectors, cognitive_state_mask=state_mask,
            cognitive_state_mode="cross_attention",
            cognitive_state_role_ids=torch.tensor([[2]], dtype=torch.long), use_cache=True,
        )
        second = incremental_predicted["logits"][:, -1, :].argmax(dim=-1, keepdim=True)
        expected = torch.cat((prompt, first, second), dim=1)
        self.assertTrue(torch.equal(generated, expected))
        self.assertEqual(generated.shape, (1, 5))

    def test_role_conditioned_lcsi_layer_range_execution(self):
        model = tiny_lcsi_model()
        model.eval()
        ids = torch.tensor([[40, 41]], dtype=torch.long)
        types = torch.tensor([[TASK_RECORD_CHANNEL_ID, EVIDENCE_RECORD_CHANNEL_ID]], dtype=torch.long)
        vectors, mask = encode_state(model, ids, types)
        tokens = torch.tensor([[1, PROMPT[1], PROMPT[2], OUTPUT_VALUE_IDS[2], OUTPUT_VALUE_IDS[1]]])
        roles = torch.tensor([ROLE_SCHEDULE], dtype=torch.long)
        hidden = model.token_embedding(tokens)
        result = model.forward_layer_range(
            hidden, layer_start=0, layer_end=1,
            cognitive_state_vectors=vectors, cognitive_state_mask=mask,
            cognitive_state_mode="cross_attention",
            cognitive_state_role_ids=roles,
        )
        canonical = model(
            tokens, cognitive_state_vectors=vectors, cognitive_state_mask=mask,
            cognitive_state_mode="cross_attention", cognitive_state_role_ids=roles,
            return_hidden_states=True,
        )
        self.assertEqual(result["hidden_states"].shape, hidden.shape)
        self.assertTrue(torch.allclose(
            result["hidden_states"], canonical["hidden_states"], atol=1e-6, rtol=1e-6,
        ))
        with self.assertRaises(ValueError):
            model.forward_layer_range(
                hidden, layer_start=0, layer_end=1,
                cognitive_state_vectors=vectors, cognitive_state_mask=mask,
                cognitive_state_mode="cross_attention",
                cognitive_state_role_ids=torch.tensor([[0, 0, 1, 3, 0]], dtype=torch.long),
            )

    def test_role_conditioned_teacher_forcing_matches_incremental_generation(self):
        model = tiny_lcsi_model()
        model.eval()
        with torch.no_grad():
            model.layers[0].cognitive_state_cross_gate.fill_(0.25)
        ids = torch.tensor([[[40], [41]]], dtype=torch.long)
        types = torch.tensor([[[TASK_RECORD_CHANNEL_ID], [EVIDENCE_RECORD_CHANNEL_ID]]], dtype=torch.long)
        state_mask = torch.ones_like(ids)
        vectors, mask = encode_state(model, ids.squeeze(-1), types.squeeze(-1))
        prompt = torch.tensor([PROMPT], dtype=torch.long)
        gold_first = torch.tensor([[OUTPUT_VALUE_IDS[2]]], dtype=torch.long)
        full_input = torch.cat((prompt, gold_first), dim=1)
        full_roles = torch.tensor([[0, 0, 1, 2]], dtype=torch.long)
        teacher_forced = model(
            full_input, cognitive_state_vectors=vectors, cognitive_state_mask=mask,
            cognitive_state_mode="cross_attention", cognitive_state_role_ids=full_roles,
        )
        prefill = model(
            prompt, cognitive_state_vectors=vectors, cognitive_state_mask=mask,
            cognitive_state_mode="cross_attention",
            cognitive_state_role_ids=torch.tensor([[0, 0, 1]], dtype=torch.long),
            use_cache=True,
        )
        incremental_gold = model(
            gold_first, past_key_values=prefill["past_key_values"],
            cognitive_state_vectors=vectors, cognitive_state_mask=mask,
            cognitive_state_mode="cross_attention",
            cognitive_state_role_ids=torch.tensor([[2]], dtype=torch.long),
            use_cache=True,
        )
        self.assertTrue(torch.allclose(
            teacher_forced["logits"][:, 3, :], incremental_gold["logits"][:, -1, :],
            atol=1e-5, rtol=1e-5,
        ))
        generated = model.generate(
            prompt, max_new_tokens=2, cognitive_state_vectors=vectors,
            cognitive_state_mask=mask, cognitive_state_mode="cross_attention",
            cognitive_state_role_ids=torch.tensor([ROLE_SCHEDULE], dtype=torch.long),
        )
        first_predicted = prefill["logits"][:, -1, :].argmax(dim=-1, keepdim=True)
        incremental_predicted = model(
            first_predicted, past_key_values=prefill["past_key_values"],
            cognitive_state_vectors=vectors, cognitive_state_mask=mask,
            cognitive_state_mode="cross_attention",
            cognitive_state_role_ids=torch.tensor([[2]], dtype=torch.long),
            use_cache=True,
        )
        second_predicted = incremental_predicted["logits"][:, -1, :].argmax(dim=-1, keepdim=True)
        expected = torch.cat((prompt, first_predicted, second_predicted), dim=1)
        self.assertTrue(torch.equal(generated, expected))


if __name__ == "__main__":
    unittest.main()
