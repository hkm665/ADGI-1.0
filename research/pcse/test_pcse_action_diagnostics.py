import unittest
from pcse_action_diagnostics import ActionAwarePCSE, demo_mechanisms

class ActionDiagnosticsTests(unittest.TestCase):
    def setUp(self): self.engine=ActionAwarePCSE(demo_mechanisms(),"s")
    def test_informative_probe_beats_uninformative_wait(self):
        self.assertGreater(self.engine.information_gain("probe"),self.engine.information_gain("wait"))
    def test_probe_choice_maximizes_information_gain(self):
        self.assertEqual(self.engine.choose_probe(["wait","probe"])["action"],"probe")
    def test_observation_updates_mechanism_posterior(self):
        result=self.engine.observe("probe","red")
        self.assertGreater(result["posterior"]["A"],.99)
    def test_unconfirmed_execution_does_not_update_dynamics(self):
        before=dict(self.engine.posterior)
        result=self.engine.observe("probe","red",execution_confirmed=False)
        self.assertEqual(before,result["posterior"])
        self.assertFalse(result["dynamics_updated"])
    def test_unexplained_observation_not_fabricated(self):
        result=self.engine.observe("probe","green",noise=0.)
        self.assertEqual(result["diagnosis"],"unexplained_observation")
        self.assertEqual(result["posterior"],{"A":.5,"B":.5})
    def test_state_dependent_transition(self):
        self.engine.observe("advance","x")
        self.assertEqual(self.engine.predict(["probe"])["probe"],{"red":1.})
if __name__=="__main__": unittest.main()
