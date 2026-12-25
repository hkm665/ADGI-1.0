import unittest
from pcse_joint_belief import Model
from pcse_execution_attribution import ExecutionAwareFilter, UnknownResponseProposer

def build_filter():
    a=Model("A",
      {("s0","probe"):{"s1":1.0},("s0","idle"):{"s0":1.0},
       ("s1","probe"):{"s1":1.0},("s1","idle"):{"s1":1.0}},
      {"s0":{"start":1.0},"s1":{"red":1.0}})
    b=Model("B",
      {("s0","probe"):{"s1":1.0},("s0","idle"):{"s0":1.0},
       ("s1","probe"):{"s1":1.0},("s1","idle"):{"s1":1.0}},
      {"s0":{"start":1.0},"s1":{"blue":1.0}})
    modes={"normal":{"probe":"probe","idle":"idle"},
           "failed_noop":{"probe":"idle","idle":"idle"}}
    priors={"normal":0.9,"failed_noop":0.1}
    reports={"normal":{"executed":0.99,"not_executed":0.01},
             "failed_noop":{"executed":0.01,"not_executed":0.99}}
    return ExecutionAwareFilter([a,b],["s0","s1"],modes,priors,reports,
                                 prior={(m,"s0",e):priors[e] for m in ("A","B") for e in modes})

class ExecutionAttributionTests(unittest.TestCase):
    def test_mode_prior_is_respected_before_observations(self):
        f=build_filter()
        p=f.marginals()["execution_mode"]
        self.assertAlmostEqual(p["normal"],0.9)
        self.assertAlmostEqual(p["failed_noop"],0.1)

    def test_noop_observation_plus_telemetry_identifies_execution_failure(self):
        f=build_filter()
        r=f.update("probe","start","not_executed")
        self.assertEqual(r["diagnosis"],"execution_fault_likely")
        self.assertGreater(r["posterior"]["execution_mode"]["failed_noop"],.99)
        self.assertAlmostEqual(r["posterior"]["mechanism"]["A"],.5)
    def test_normal_execution_and_red_observation_identifies_world_model_A(self):
        f=build_filter()
        r=f.update("probe","red","executed")
        self.assertEqual(r["diagnosis"],"execution_consistent")
        self.assertGreater(r["posterior"]["mechanism"]["A"],.99)
        self.assertGreater(r["posterior"]["execution_mode"]["normal"],.99)
    def test_normal_execution_with_unexplained_observation_preserves_world_belief(self):
        f=build_filter()
        before=dict(f.belief)
        r=f.update("probe","green","executed")
        self.assertFalse(r["belief_updated"])
        self.assertEqual(before,f.belief)
        self.assertEqual(r["diagnosis"],"normal_execution_but_observation_unexplained")
        self.assertGreater(r["telemetry_only_execution_posterior"]["normal"],.99)

    def test_uninformative_telemetry_and_unexplained_observation_remain_ambiguous(self):
        f=build_filter()
        before=dict(f.belief)
        f.report_likelihoods={"normal":{"executed":0.5},
                              "failed_noop":{"executed":0.5}}
        r=f.update("probe","green","executed")
        self.assertFalse(r["belief_updated"])
        self.assertEqual(before,f.belief)
        self.assertEqual(r["diagnosis"],"unexplained_or_sensor_conflict")
    def test_ambiguous_telemetry_is_not_forced_into_cause(self):
        f=build_filter()
        f.report_likelihoods={"normal":{"executed":0.5,"not_executed":0.5},
                              "failed_noop":{"executed":0.5,"not_executed":0.5}}
        # Make the observation uninformative about the next latent state too.
        for model in f.models.values():
            model.emissions["s0"]={"common":1.0}
            model.emissions["s1"]={"common":1.0}
        r=f.update("probe","common","executed")
        self.assertEqual(r["diagnosis"],"cause_ambiguous")
    def test_duplicate_trial_is_rejected(self):
        p=UnknownResponseProposer()
        p.add(trial_id="1",state="s0",action="a",observation="x",
              execution_status="executed",feedback_confirmed=True)
        with self.assertRaises(ValueError):
            p.add(trial_id="1",state="s0",action="a",observation="x",
                  execution_status="executed",feedback_confirmed=True)
    def test_unconfirmed_or_failed_action_not_used_as_world_evidence(self):
        p=UnknownResponseProposer()
        r=p.add(trial_id="1",state="s0",action="a",observation="x",
                execution_status="not_executed",feedback_confirmed=True)
        self.assertFalse(r["accepted"])
        self.assertEqual(p.records,[])
    def test_unknown_candidate_requires_multiple_contexts_and_replication(self):
        p=UnknownResponseProposer()
        for i,(s,a,o) in enumerate([("s0","a","x"),("s0","a","x"),("s1","b","y")]):
            p.add(trial_id=str(i),state=s,action=a,observation=o,
                  execution_status="executed",feedback_confirmed=True)
        self.assertEqual(p.propose()["status"],"insufficient_evidence")
    def test_heldout_validated_unknown_signature_is_proposed_not_activated(self):
        p=UnknownResponseProposer()
        rows=[("s0","a","x"),("s0","a","x"),("s1","b","y"),("s1","b","y")]
        for i,(s,a,o) in enumerate(rows):
            p.add(trial_id=str(i),state=s,action=a,observation=o,
                  execution_status="executed",feedback_confirmed=True)
        r=p.propose()
        self.assertEqual(r["status"],"candidate_proposed_not_activated")
        self.assertTrue(r["activation_requires_independent_review"])
    def test_inconsistent_heldout_residual_is_rejected(self):
        p=UnknownResponseProposer()
        rows=[("s0","a","x"),("s0","a","z"),("s1","b","y"),("s1","b","y")]
        for i,(s,a,o) in enumerate(rows):
            p.add(trial_id=str(i),state=s,action=a,observation=o,
                  execution_status="executed",feedback_confirmed=True)
        self.assertEqual(p.propose()["status"],"heldout_validation_failed")

if __name__=="__main__": unittest.main()
