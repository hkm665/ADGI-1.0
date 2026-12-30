import importlib.util
import pathlib
import unittest

_MODULE_PATH = pathlib.Path(__file__).resolve().parents[1] / "adgi" / "acs" / "dynamics89.py"
_SPEC = importlib.util.spec_from_file_location("dynamics89_isolated", _MODULE_PATH)
_DYNAMICS = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_DYNAMICS)

INSUFFICIENT_EVIDENCE = _DYNAMICS.INSUFFICIENT_EVIDENCE
MECHANISM_STABLE_SUPPORTED = _DYNAMICS.MECHANISM_STABLE_SUPPORTED
MECHANISM_SWITCH_SUPPORTED = _DYNAMICS.MECHANISM_SWITCH_SUPPORTED
PARAMETER_DRIFT_SUPPORTED = _DYNAMICS.PARAMETER_DRIFT_SUPPORTED
UNDERDETERMINED = _DYNAMICS.UNDERDETERMINED
diagnose_transition = _DYNAMICS.diagnose_transition


class DynamicCausalTransitionTests(unittest.TestCase):
    def _run(self, old, refit, switched, verified=None):
        n = len(old)
        return diagnose_transition(
            old,
            refit,
            switched,
            verified if verified is not None else [True] * n,
            bootstrap_rounds=500,
            seed=17,
        )

    def test_competing_mechanism_wins_on_verified_interventions(self):
        result = self._run([-2.0] * 40, [-1.0] * 40, [-0.1] * 40)
        self.assertEqual(result["state"], MECHANISM_SWITCH_SUPPORTED)

    def test_same_family_refit_wins_without_switch_advantage(self):
        result = self._run([-2.0] * 40, [-0.1] * 40, [-1.0] * 40)
        self.assertEqual(result["state"], PARAMETER_DRIFT_SUPPORTED)

    def test_no_material_gain_supports_stability(self):
        result = self._run([-0.2] * 40, [-0.2] * 40, [-0.2] * 40)
        self.assertEqual(result["state"], MECHANISM_STABLE_SUPPORTED)

    def test_nonseparating_scores_abstain(self):
        result = self._run([-0.5] * 40, [-0.2] * 40, [-0.2] * 40)
        self.assertEqual(result["state"], UNDERDETERMINED)

    def test_unverified_interventions_are_excluded(self):
        verified = [True] * 20 + [False] * 20
        result = self._run([-2.0] * 40, [-1.0] * 40, [-0.1] * 40, verified)
        self.assertEqual(result["valid_episode_count"], 20)
        self.assertEqual(result["excluded_unverified_count"], 20)
        self.assertEqual(result["state"], INSUFFICIENT_EVIDENCE)

    def test_mismatched_episode_arrays_are_rejected(self):
        with self.assertRaises(ValueError):
            diagnose_transition([0.0] * 3, [0.0] * 2, [0.0] * 3, [True] * 3)

    def test_nonfinite_scores_are_rejected(self):
        with self.assertRaises(ValueError):
            diagnose_transition([0.0, float("nan")], [0.0, 0.0],
                                [0.0, 0.0], [True, True])

    def test_non_boolean_execution_receipts_are_rejected(self):
        with self.assertRaises(ValueError):
            diagnose_transition([0.0, 0.0], [0.0, 0.0],
                                [0.0, 0.0], [True, 1])


if __name__ == "__main__":
    unittest.main()
