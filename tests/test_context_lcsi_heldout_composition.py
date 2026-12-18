import unittest

import torch
from torch import nn

from adgi.native_transformer import NativeTransformerConfig, build_model
from scripts.context_lcsi_heldout_composition_experiment import (
    as_state_records, encode_state, evaluate_pair, evaluate_matching,
    train_seed, parameter_counts, fingerprint,
)
from scripts.context_heldout_composition_experiment import (
    HELDOUT_BY_SEED as BASELINE_HELDOUT_BY_SEED,
)
from scripts.context_heldout_composition_experiment import (
    TASK_RECORD_CHANNEL_ID, EVIDENCE_RECORD_CHANNEL_ID,
)


def tiny_lcsi_model():
    return build_model(NativeTransformerConfig(
        vocab_size=64, d_model=32, n_layers=1, n_heads=4,
        n_kv_heads=2, d_ff=64, max_seq_len=8, dropout=0.0,
        context_types=6, tie_embeddings=False, enable_lcsi=True,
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
        self.assertEqual(len({frozenset(m) for m in BASELINE_HELDOUT_BY_SEED}), 5)
        self.assertEqual(BASELINE_HELDOUT_BY_SEED, tuple(BASELINE_HELDOUT_BY_SEED))

    def test_evaluate_matching_covers_four_pairs_and_both_record_orders(self):
        model = tiny_lcsi_model()
        result = evaluate_matching(model, ((0, 0), (1, 1), (2, 2), (3, 3)))
        self.assertEqual(set(result), {"00", "11", "22", "33"})
        self.assertTrue(all(set(permutations) == {"0", "1"} for permutations in result.values()))

    def test_lcsi_training_batch_and_row_diagnostics_cover_four_values(self):
        model, training = train_seed(1729, BASELINE_HELDOUT_BY_SEED[0], steps=2)
        self.assertEqual(len(training["train_combinations"]), 12)
        self.assertEqual(len(training["training_permutation_counts"]), 12)
        self.assertTrue(all(counts == {"0": 5, "1": 5}
                            for counts in training["training_permutation_counts"].values()))
        evidence = training["gradient_and_update_evidence"]
        self.assertEqual(len(evidence["all_four_shared_input_value_rows"]), 4)
        self.assertEqual(len(evidence["both_task_and_evidence_type_rows"]), 2)
        self.assertEqual(len(evidence["all_four_shared_output_rows"]), 4)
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

    def test_lcsi_model_has_separate_record_encoder_and_cross_attention(self):
        model = tiny_lcsi_model()
        self.assertTrue(model.config.enable_lcsi)
        self.assertTrue(hasattr(model, "cognitive_state_record_mlp"))
        self.assertTrue(hasattr(model.layers[0], "cognitive_state_cross_q"))
        self.assertTrue(hasattr(model.layers[0], "cognitive_state_cross_gate"))


if __name__ == "__main__":
    unittest.main()
