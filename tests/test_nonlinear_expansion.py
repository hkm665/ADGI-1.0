import unittest
from adgi.nonlinear_expansion import expand_nonlinear
from adgi.relation_reasoning import RelationReasoningError

class NonlinearExpansionTests(unittest.TestCase):
    def setUp(self):
        self.dataset={"variables":["x"],"models":[{"id":"base","coefficients":{"x":"0"},"constant":"0"}]}
        self.train=[{"id":f"t{i}","state":{"x":str(i)},"value":str(i*i),"source":"synthetic_train"} for i in range(-3,4)]
        self.hold=[{"id":f"h{i}","state":{"x":str(i)},"value":str(i*i),"source":"synthetic_holdout"} for i in (4,5)]
    def test_discovers_square_feature(self):
        r=expand_nonlinear(self.dataset,self.train,self.hold,["1","-1"],max_features=20,include_squares=True,include_interactions=False)
        self.assertEqual(r["status"],"nonlinear_feature_candidate_survives")
        self.assertEqual(len(r["survivors"]),1)
        self.assertEqual(r["survivors"][0]["coefficients"]["sq__x"],"1")
    def test_holdout_ids_must_be_unique(self):
        with self.assertRaises(RelationReasoningError):
            expand_nonlinear(self.dataset,self.train,[self.train[0]])
    def test_no_interactions_or_squares(self):
        r=expand_nonlinear(self.dataset,self.train,self.hold,include_squares=False,include_interactions=False)
        self.assertEqual(r["status"],"no_varying_nonlinear_features")
    def test_feature_cap(self):
        ds={"variables":["x","z"],"models":[{"id":"base","coefficients":{"x":"0","z":"0"},"constant":"0"}]}
        tr=[{"id":f"t{i}","state":{"x":str(i),"z":str(i+1)},"value":"0","source":"s"} for i in range(4)]
        ho=[{"id":"h","state":{"x":"5","z":"6"},"value":"0","source":"s"}]
        with self.assertRaises(RelationReasoningError): expand_nonlinear(ds,tr,ho,max_features=1)
    def test_reports_noncausal_boundary(self):
        r=expand_nonlinear(self.dataset,self.train,self.hold,["1"])
        self.assertIn("does not establish causality",r["interpretation"])

if __name__ == '__main__': unittest.main()
