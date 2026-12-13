import unittest
from adgi.relation_reasoning import reason_affine_relations, validate_transfer, RelationReasoningError

class RelationReasoningTests(unittest.TestCase):
    def test_derives_sum_from_two_equations(self):
        data={"variables":["x","y"],"relations":[
            {"id":"r1","coefficients":{"x":1,"y":1},"constant":10},
            {"id":"r2","coefficients":{"x":1,"y":-1},"constant":2}],
            "queries":[{"id":"q1","coefficients":{"x":1,"y":1},"constant":10},
                      {"id":"q2","coefficients":{"x":1},"constant":7}]}
        r=reason_affine_relations(data)
        self.assertEqual(r["status"],"consistent_relation_set")
        self.assertTrue(r["queries"][0]["implied"])
        self.assertFalse(r["queries"][1]["implied"])
        self.assertTrue(any("x + y = 10" == x["relation"] for x in r["derived_relations"]))

    def test_detects_inconsistent_equations(self):
        d={"variables":["x"],"relations":[{"coefficients":{"x":1},"constant":1},
            {"coefficients":{"x":1},"constant":2}]}
        self.assertEqual(reason_affine_relations(d)["status"],"inconsistent_relation_set")

    def test_transfer_requires_target_observation_check(self):
        rel={"coefficients":{"x":1,"y":1},"constant":"10"}
        r=validate_transfer(rel,[{"x":4,"y":6},{"x":2,"y":8}], ["x","y"])
        self.assertTrue(r["passed"])
        self.assertEqual(r["status"],"supported_on_target_observations")

    def test_transfer_rejects_counterexample(self):
        rel={"coefficients":{"x":1,"y":1},"constant":10}
        r=validate_transfer(rel,[{"x":4,"y":5}], ["x","y"])
        self.assertFalse(r["passed"])

    def test_rejects_unknown_variable(self):
        with self.assertRaises(RelationReasoningError):
            reason_affine_relations({"variables":["x"],"relations":[{"coefficients":{"z":1},"constant":1}]})

if __name__ == "__main__": unittest.main()
