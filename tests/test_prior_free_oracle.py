"""Independent bounded-integer oracle for prior-free affine enumeration.

The oracle deliberately does not call the production linear solver. It
enumerates small integer coefficient assignments over every declared feature
subset and compares the resulting exact-fit model signatures.
"""
import itertools
import unittest

from adgi.structure_revision import revise_model_structure


class PriorFreeAffineOracleTests(unittest.TestCase):
    def _dataset(self):
        rows = [
            (0, 0, 0, 1),
            (1, 0, 0, 3),
            (0, 1, 0, 1),
            (0, 0, 1, 1),
            (1, 1, 1, 3),
            (2, -1, 1, 5),
        ]
        observations = [
            {
                "id": f"train-{i}",
                "state": {"a": a, "b": b, "c": c},
                "value": y,
                "source": "TRAIN",
            }
            for i, (a, b, c, y) in enumerate(rows)
        ]
        return {"variables": ["a", "b", "c"], "models": []}, observations

    def _independent_oracle(self, variables, observations, max_features, coefficient_values):
        expected = set()
        for size in range(max_features + 1):
            for selected in itertools.combinations(variables, size):
                for coefficients in itertools.product(coefficient_values, repeat=size + 1):
                    *slopes, intercept = coefficients
                    if all(
                        sum(
                            slope * observation["state"][variable]
                            for slope, variable in zip(slopes, selected)
                        ) + intercept == observation["value"]
                        for observation in observations
                    ):
                        expected.add((selected, tuple(slopes), intercept))
        return expected

    def test_prior_free_candidates_match_independent_bounded_integer_oracle(self):
        dataset, observations = self._dataset()
        max_features = 2
        oracle = self._independent_oracle(
            dataset["variables"], observations, max_features, range(-2, 3)
        )
        result = revise_model_structure(
            dataset,
            observations,
            prior_free_max_features=max_features,
            max_candidates=7,
            include_piecewise=False,
        )

        actual = set()
        for item in result["consistent_candidates_ranked"]:
            model = item["model"]
            candidate_id = model["id"]
            if candidate_id == "prior_free__intercept_only":
                selected = ()
            else:
                selected = tuple(candidate_id.removeprefix("prior_free__").split("__"))
            actual.add((
                selected,
                tuple(int(model["coefficients"][v]) for v in selected),
                int(model["constant"]),
            ))

        self.assertEqual(actual, oracle)
        self.assertEqual(result["search_space"]["generation_mode"],
                         "PRIOR_FREE_TRAINING_ENUMERATION")
        self.assertTrue(result["search_complete"])
        self.assertFalse(result["search_space"]["prior_free_search_truncated"])

    def test_oracle_fixture_has_no_underdetermined_tested_subset(self):
        dataset, observations = self._dataset()
        result = revise_model_structure(
            dataset,
            observations,
            prior_free_max_features=2,
            max_candidates=7,
            include_piecewise=False,
        )
        self.assertEqual(result["search_space"]["prior_free_search"]["underdetermined"], 0)
        self.assertEqual(result["search_space"]["prior_free_search"]["subsets_tested"], 7)


if __name__ == "__main__":
    unittest.main()
