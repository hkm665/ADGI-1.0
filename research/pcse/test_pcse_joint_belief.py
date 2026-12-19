import unittest
from pcse_joint_belief import Model, JointBeliefFilter

def models():
    a=Model("A",
      {("s0","probe"):{"s1":1.0},("s0","idle"):{"s0":1.0},
       ("s1","probe"):{"s1":1.0},("s1","idle"):{"s1":1.0}},
      {"s0":{"start":1.0},"s1":{"red":1.0}})
    b=Model("B",
      {("s0","probe"):{"s1":1.0},("s0","idle"):{"s0":1.0},
       ("s1","probe"):{"s1":1.0},("s1","idle"):{"s1":1.0}},
      {"s0":{"start":1.0},"s1":{"blue":1.0}})
    return [a,b]

class JointBeliefTests(unittest.TestCase):
    def setUp(self): self.f=JointBeliefFilter(models(),["s0","s1"])
    def test_informative_probe_beats_idle(self):
        self.assertGreater(self.f.expected_information_gain("probe"),self.f.expected_information_gain("idle"))
    def test_active_action_selection(self):
        self.assertEqual(self.f.choose_action(["idle","probe"])["action"],"probe")
    def test_confirmed_feedback_updates_mechanism_and_state(self):
        r=self.f.update("probe","red",execution_confirmed=True)
        self.assertTrue(r["belief_updated"])
        self.assertGreater(r["mechanism_posterior"]["A"],.999)
        self.assertGreater(r["state_posterior"]["s1"],.999)
    def test_unconfirmed_execution_does_not_change_belief(self):
        before=dict(self.f.belief)
        r=self.f.update("probe","red",execution_confirmed=False)
        self.assertFalse(r["belief_updated"])
        self.assertEqual(before,self.f.belief)
    def test_unexplained_observation_does_not_invent_mechanism(self):
        before=dict(self.f.belief)
        r=self.f.update("probe","green",execution_confirmed=True)
        self.assertEqual(r["diagnosis"],"unexplained_observation")
        self.assertEqual(before,self.f.belief)
    def test_state_uncertainty_is_explicit(self):
        self.assertAlmostEqual(sum(self.f.state_marginal().values()),1.0)
        self.assertAlmostEqual(self.f.state_marginal()["s0"],0.5)
        self.assertAlmostEqual(self.f.state_marginal()["s1"],0.5)
if __name__=="__main__": unittest.main()
