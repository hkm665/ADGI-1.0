import random
import unittest
import torch

from scripts.context_unseen_symbol_kv_address_ablation import (
    TRAIN_IDS, EVAL_SEEN_IDS, HELDOUT_IDS, CopyKVReader, build_schedule,
    make_program, gold_record_indices_for_queries, train, evaluate,
)

class AddressSupervisionAblationTests(unittest.TestCase):
    def test_gold_record_indices_selects_exact_matching_lhs(self):
        lhs = torch.tensor([[10, 12, 11], [22, 20, 21]])
        queries = torch.tensor([11, 22])
        self.assertEqual(gold_record_indices_for_queries(lhs, queries).tolist(), [2, 0])

    def test_gold_record_indices_rejects_missing_or_duplicate_lhs(self):
        with self.assertRaises(ValueError):
            gold_record_indices_for_queries(torch.tensor([[10, 11, 12]]), torch.tensor([13]))
        with self.assertRaises(ValueError):
            gold_record_indices_for_queries(torch.tensor([[10, 11, 11]]), torch.tensor([11]))

    def test_paired_arms_start_from_bitwise_identical_initialization(self):
        schedule, digest = build_schedule(1729, 1)
        (_, control_reader), control_ev, (control_model0, control_reader0) = train(
            1729, schedule, "independent_orthogonal", address_loss_weight=0.0)
        (_, candidate_reader), candidate_ev, (candidate_model0, candidate_reader0) = train(
            1729, schedule, "independent_orthogonal", address_loss_weight=1.0)
        self.assertGreater(control_ev["changed_parameter_count"], 0)
        self.assertGreater(candidate_ev["changed_parameter_count"], 0)
        self.assertGreater(candidate_ev["address_loss_mean"], 0.0)
        self.assertIsNone(control_ev["address_loss_mean"])
        self.assertEqual(digest, build_schedule(1729, 1)[1])
        for a, b in zip(control_model0.parameters(), candidate_model0.parameters()):
            self.assertTrue(torch.equal(a, b))
        for a, b in zip(control_reader0.parameters(), candidate_reader0.parameters()):
            self.assertTrue(torch.equal(a, b))
        self.assertTrue(any(
            not torch.equal(a, b)
            for a, b in zip(control_reader.parameters(), candidate_reader.parameters())
        ))

    def test_eval_reports_gold_record_attention_mass(self):
        from scripts.context_unseen_symbol_kv_address_ablation import build_model
        model = build_model(2718).eval()
        reader = CopyKVReader(model.config.d_model, "independent_orthogonal", 2718).eval()
        program = make_program(random.Random(55), 3, HELDOUT_IDS)
        rows = evaluate(model, reader, [program])
        self.assertEqual(len(rows[0]["per_hop_gold_record_attention_mass"]), 3)
        masses = rows[0]["per_hop_gold_record_attention_mass"]
        observed = [mass for mass in masses if mass is not None]
        self.assertTrue(observed)
        for mass in observed:
            self.assertGreaterEqual(mass, 0.0)
            self.assertLessEqual(mass, 1.0)
        self.assertTrue(all(mass is None or 0.0 <= mass <= 1.0 for mass in masses))

if __name__ == "__main__":
    unittest.main()
