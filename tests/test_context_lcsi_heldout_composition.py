import unittest

import torch
from torch import nn

from adgi.native_transformer import NativeTransformerConfig, build_model
from scripts.context_lcsi_heldout_composition_experiment import (
    as_state_records, encode_state, evaluate_pair, fingerprint,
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
