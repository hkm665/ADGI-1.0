import unittest
from experiments.causal_transportability.run_measurement_simex_exp004 import run

class MeasurementSIMEXTests(unittest.TestCase):
    def test_grid_and_reproducibility(self):
        a=run(20,1234); b=run(20,1234)
        self.assertEqual(a["summaries"],b["summaries"])
        self.assertEqual(len(a["summaries"]),9)
    def test_validation_arm_only_when_validation_exists(self):
        r=run(20,2345)
        self.assertIsNone(r["summaries"]["measurement_sd_0_20__validation_0"]["mean_sigma_hat"])
        self.assertNotIn("simex_validation_sigma",r["summaries"]["measurement_sd_0_20__validation_0"])
        self.assertIn("simex_validation_sigma",r["summaries"]["measurement_sd_0_20__validation_250"])
    def test_truth_and_calibration_grid(self):
        r=run(20,3456)
        row=r["summaries"]["measurement_sd_0_20__validation_1000"]
        self.assertAlmostEqual(row["truth"],0.24285714285714285)
        self.assertAlmostEqual(row["measurement_sd"],0.2)

if __name__=="__main__": unittest.main()
