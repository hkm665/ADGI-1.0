import unittest
from pcse_forecast_ledger import Dynamics, ForecastLedger, StaleForecastError

class ForecastLedgerTests(unittest.TestCase):
    def setUp(self):
        self.engine=ForecastLedger([
          Dynamics("A",{("s","go"):"high"}),Dynamics("B",{("s","go"):"low"})],{"s":1.})
    def test_feedback_scores_original_forecast(self):
        f=self.engine.predict("go"); r=self.engine.observe(f.forecast_id,"high",noise=.01)
        self.assertAlmostEqual(r["predicted_probability"],.5)
        self.assertGreater(r["context_belief"]["A"],.98)
    def test_unconfirmed_action_no_dynamics_update(self):
        f=self.engine.predict("go"); r=self.engine.observe(f.forecast_id,"high",execution_confirmed=False)
        self.assertFalse(r["dynamics_updated"]); self.assertEqual(r["context_belief"],{"A":.5,"B":.5})
    def test_forecast_single_use(self):
        f=self.engine.predict("go"); self.engine.observe(f.forecast_id,"high")
        with self.assertRaises(KeyError): self.engine.observe(f.forecast_id,"high")
    def test_stale_forecast_rejected(self):
        old=self.engine.predict("go"); current=self.engine.predict("go")
        self.engine.observe(current.forecast_id,"high")
        with self.assertRaises(StaleForecastError): self.engine.observe(old.forecast_id,"high")
    def test_unexplained_observation_does_not_invent_model(self):
        f=self.engine.predict("go"); r=self.engine.observe(f.forecast_id,"unknown")
        self.assertTrue(r["unexplained_observation"]); self.assertEqual(r["context_belief"],{"A":.5,"B":.5})

if __name__=="__main__": unittest.main()
