import unittest
from adgi.nonlinear_expansion import expand_nonlinear
from adgi.relation_reasoning import RelationReasoningError

class ComposedStructureTests(unittest.TestCase):
    def test_discovers_two_simultaneous_nonlinear_terms(self):
        ds={"variables":["x","z"],"models":[{"id":"base","coefficients":{"x":"0","z":"0"},"constant":"0"}]}
        train=[]
        for i,(x,z) in enumerate([(-2,1),(-1,2),(0,-2),(1,1),(2,-1),(3,2)]):
            train.append({"id":f"t{i}","state":{"x":str(x),"z":str(z)},"value":str(x*x+z*z),"source":"synthetic_train"})
        hold=[{"id":"h0","state":{"x":"4","z":"-2"},"value":"20","source":"synthetic_holdout"},
              {"id":"h1","state":{"x":"-3","z":"3"},"value":"18","source":"synthetic_holdout"}]
        one=expand_nonlinear(ds,train,hold,["1"],max_features=10,max_candidates=5000,max_joint_edits=1)
        two=expand_nonlinear(ds,train,hold,["1"],max_features=10,max_candidates=5000,max_joint_edits=2)
        self.assertNotEqual(one["status"],"nonlinear_feature_candidate_survives")
        self.assertEqual(two["status"],"nonlinear_feature_candidate_survives")
        self.assertTrue(any(m["coefficients"].get("sq__x")=="1" and m["coefficients"].get("sq__z")=="1" for m in two["survivors"]))
        self.assertEqual(two["feature_generation"]["max_joint_edits"],2)

    def test_diagnostic_domain_is_expanded_after_feature_grammar_is_fixed(self):
        ds={"variables":["x","z"],"models":[{"id":"base","coefficients":{"x":"0","z":"0"},"constant":"0"}]}
        train=[{"id":f"t{i}","state":{"x":str(x),"z":str(z)},"value":str(x*x+z*z),"source":"train"}
               for i,(x,z) in enumerate([(-2,1),(-1,2),(0,-2),(1,1),(2,-1),(3,2)])]
        hold=[{"id":"h0","state":{"x":"4","z":"-2"},"value":"20","source":"holdout"}]
        result=expand_nonlinear(ds,train,hold,["1"],max_features=10,max_candidates=5000,
                               max_joint_edits=2,diagnostic_states=[{"x":"5","z":"2"}])
        self.assertEqual(result["model_diagnostics"]["probe_count"],1)
        self.assertEqual(result["model_diagnostics"]["complexity_ranking"][0]["probe_predictions"],["29"])

    def test_joint_edit_limit_must_be_positive(self):
        ds={"variables":["x"],"models":[{"id":"base","coefficients":{"x":"0"},"constant":"0"}]}
        tr=[{"id":f"t{i}","state":{"x":str(i)},"value":str(i*i)} for i in range(4)]
        ho=[{"id":"h","state":{"x":"4"},"value":"16"}]
        with self.assertRaises(RelationReasoningError):
            expand_nonlinear(ds,tr,ho,max_joint_edits=0)

if __name__ == '__main__': unittest.main()
