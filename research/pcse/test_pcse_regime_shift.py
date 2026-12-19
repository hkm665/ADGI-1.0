import unittest
from pcse_regime_shift import BOCPD, FixedForgetting, make_schedule, run_trial

class RegimeShiftTests(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(make_schedule(7,(3,5)),["A","A","A","B","B","A","A"])
    def test_bocpd_normalized(self):
        m=BOCPD()
        for y in (0,0,0,1,1,1):
            self.assertAlmostEqual(sum(m.update(y,.05).values()),1.)
    def test_forgetting_validation(self):
        with self.assertRaises(ValueError): FixedForgetting(0)
    def test_three_algorithms(self):
        rows=run_trial(7,.05,180,(60,120))
        self.assertEqual(set(rows),{"static_bayes","fixed_forgetting","bocpd"})
    def test_metrics_bounded(self):
        for row in run_trial(11,.15,120,(60,)).values():
            self.assertTrue(0<=row["accuracy"]<=1)
            self.assertTrue(0<=row["false_alarm_rate"]<=1)

if __name__=="__main__": unittest.main()
