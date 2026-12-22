import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from scripts.analyze_post_skip_early_warning import analyze, extract_rows, main

class PostSkipEarlyWarningTests(unittest.TestCase):
    @staticmethod
    def fixture():
        seeds=[]
        for seed in range(12):
            base={"final_validation":{"loss":1.0+seed*.01,"accuracy":.8},
                  "steps":[{"update":255,"skipped":False,"validation_after":{"loss":.9+seed*.01,"accuracy":.85}}]}
            skip={"skipped_update":254,"final_validation":{"loss":1.02+seed*.01,"accuracy":.79},
                  "steps":[{"update":254,"skipped":True},{"update":255,"skipped":False,
                    "validation_after":{"loss":.91+seed*.02,"accuracy":.84}}]}
            seeds.append({"seed":seed,"within_run_no_skip_repeat_exact":True,
                          "candidate_prefix_pairs_match":True,"branches":[base,skip]})
        return {"seeds":seeds}

    def test_extracts_delayed_and_final_effect(self):
        rows=extract_rows(self.fixture(),set(range(8)))
        self.assertEqual(len(rows),8)
        self.assertAlmostEqual(rows[0]["early_validation_loss_delta_after_255"],.01)
        self.assertAlmostEqual(rows[0]["final_validation_loss_delta"],.02)

    def test_rejects_overlapping_seed_sets(self):
        with self.assertRaisesRegex(ValueError,"disjoint"):
            analyze(self.fixture(),[0,1,2,3,4,5,6,7],[7,8,9,10,11],n_resamples=1000)

    def test_rejects_missing_update_255_observation(self):
        payload=self.fixture(); payload["seeds"][0]["branches"][1]["steps"]=[{"update":254,"skipped":True}]
        with self.assertRaisesRegex(ValueError,"missing update-255"):
            extract_rows(payload,{0})

    def test_rejects_skipped_update_255(self):
        payload=self.fixture(); payload["seeds"][0]["branches"][1]["steps"][1]["skipped"]=True
        with self.assertRaisesRegex(AssertionError,"must be applied"):
            extract_rows(payload,{0})

    def test_rejects_missing_seed(self):
        with self.assertRaisesRegex(ValueError,"missing from artifact"):
            analyze(self.fixture(),[0,1,2,3,4,5,6,7],[20,21,22,23],n_resamples=1000)


    def test_cli_writes_parseable_json(self):
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/"input.json"
            target=Path(directory)/"output.json"
            source.write_text(json.dumps(self.fixture()),encoding="utf-8")
            args=["--input",str(source),"--output",str(target),
                  "--calibration-seeds",*map(str,range(8)),
                  "--holdout-seeds",*map(str,range(8,12)),
                  "--bootstrap-resamples","1000"]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(args),0)
            report=json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(report["holdout_rows"],4)

if __name__=="__main__": unittest.main()
