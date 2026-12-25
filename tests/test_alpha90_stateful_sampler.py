import importlib.util
import unittest
from pathlib import Path

import torch

_SCRIPT = Path(__file__).resolve().parents[1] / "build" / "continuous_scratch.py"
_SPEC = importlib.util.spec_from_file_location("adgi_alpha90_continuous_scratch", _SCRIPT)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
StatefulRandomSampler = _MODULE.StatefulRandomSampler


class StatefulRandomSamplerTests(unittest.TestCase):
    def test_restored_sampler_yields_exact_unconsumed_suffix(self):
        dataset = list(range(17))
        original = StatefulRandomSampler(dataset, seed=123)
        iterator = iter(original)
        consumed = [next(iterator) for _ in range(6)]
        saved = original.state_dict()
        expected_suffix = list(iterator)

        restored = StatefulRandomSampler(dataset, seed=999)
        restored.load_state_dict(saved)
        self.assertEqual(list(restored), expected_suffix)
        self.assertEqual(len(set(consumed + expected_suffix)), len(dataset))
        self.assertEqual(set(consumed + expected_suffix), set(range(len(dataset))))

    def test_restored_generator_produces_same_next_epoch_permutation(self):
        dataset = list(range(11))
        original = StatefulRandomSampler(dataset, seed=44)
        first_epoch = list(original)
        state = original.state_dict()
        expected_second_epoch = list(original)

        restored = StatefulRandomSampler(dataset, seed=999)
        restored.load_state_dict(state)
        self.assertEqual(list(restored), expected_second_epoch)
        self.assertEqual(set(first_epoch), set(range(len(dataset))))

    def test_sampler_rejects_dataset_mismatch_and_invalid_cursor(self):
        sampler = StatefulRandomSampler(list(range(5)), seed=1)
        state = sampler.state_dict()
        other = StatefulRandomSampler(list(range(6)), seed=1)
        with self.assertRaisesRegex(ValueError, "dataset length"):
            other.load_state_dict(state)

        bad = dict(state)
        bad["cursor"] = 99
        with self.assertRaisesRegex(ValueError, "cursor"):
            sampler.load_state_dict(bad)

    def test_sampler_state_is_independent_copy(self):
        sampler = StatefulRandomSampler(list(range(7)), seed=3)
        state = sampler.state_dict()
        state["permutation"].clear()
        self.assertEqual(len(sampler.permutation), 7)


if __name__ == "__main__":
    unittest.main()
