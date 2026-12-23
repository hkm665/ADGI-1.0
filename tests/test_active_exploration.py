import unittest
from adgi.active_exploration import identify_unknowns, rank_exploration_questions, find_discriminator
from adgi.relation_reasoning import RelationReasoningError

class ActiveExplorationTests(unittest.TestCase):
    def setUp(self):
        self.data={"variables":["x","y","z"],"relations":[
            {"id":"sum","coefficients":{"x":1,"y":1},"constant":10},
            {"id":"diff","coefficients":{"x":1,"y":-1},"constant":2}]}
    def test_unknown_variable_detected(self):
        r=identify_unknowns(self.data)
        self.assertEqual([x["id"] for x in r["unknowns"]],["z"])
    def test_determined_variables_not_unknown(self):
        r=identify_unknowns(self.data)
        self.assertEqual({x["id"] for x in r["determined"]},{"x","y"})
    def test_custom_linear_form_unknown(self):
        r=identify_unknowns(self.data,[{"id":"x_plus_z","coefficients":{"x":1,"z":1}}])
        self.assertEqual(r["unknown_count"],1)
    def test_rank_is_stable_and_excludes_entailed(self):
        qs=[{"id":"x","coefficients":{"x":1}},{"id":"z","coefficients":{"z":1}},{"id":"yz","coefficients":{"y":1,"z":1}}]
        a=rank_exploration_questions(self.data,qs); b=rank_exploration_questions(self.data,qs)
        self.assertEqual(a,b); self.assertEqual([q["id"] for q in a["ranked_questions"]],["yz","z"])
    def test_rank_weights_validation(self):
        with self.assertRaises(RelationReasoningError): rank_exploration_questions(self.data,weights={"uncertainty":-1})
    def test_find_discriminator(self):
        d={"variables":["x","y"],"models":[{"id":"h1","coefficients":{"x":1}},{"id":"h2","coefficients":{"y":1}}],
           "domains":{"x":{"min":0,"max":2},"y":{"min":0,"max":2}}}
        r=find_discriminator(d); self.assertEqual(r["status"],"discriminator_found")
        self.assertNotEqual(len(set(r["predictions"].values())),1)
        self.assertEqual(r["evidence_status"],"simulated_discriminator_not_real_world_observation")
    def test_bounded_domain_no_witness_is_not_equivalence(self):
        d={"variables":["x"],"models":[{"id":"h1","coefficients":{"x":1}},{"id":"h2","coefficients":{"x":2},"constant":0}],
           "domains":{"x":{"min":0,"max":0}}}
        r=find_discriminator(d); self.assertEqual(r["status"],"no_discriminator_in_bounded_domain")
        self.assertIn("does not prove equivalence",r["limitations"][-1])
    def test_invalid_domain_rejected(self):
        d={"variables":["x"],"models":[{"coefficients":{"x":1}},{"coefficients":{"x":2}}],"domains":{"x":{"min":3,"max":1}}}
        with self.assertRaises(RelationReasoningError): find_discriminator(d)
    def test_inconsistent_relations_stop_unknown_search(self):
        d={"variables":["x"],"relations":[{"coefficients":{"x":1},"constant":1},{"coefficients":{"x":1},"constant":2}]}
        self.assertEqual(identify_unknowns(d)["status"],"inconsistent_relation_set")

if __name__=="__main__": unittest.main()
