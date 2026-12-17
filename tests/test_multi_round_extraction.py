import hashlib
import unittest
from adgi.multi_round_extraction import ExtractionLedgerEntry, ExtractionRound, RoundMetrics, RoundPolicy, build_round_conditioning_context, ledger_digest, recommend_next_round, round_cache_key
from adgi.native_training import _validated_multi_round_metadata

def sha(s): return hashlib.sha256(s.encode()).hexdigest()

class MultiRoundExtractionTests(unittest.TestCase):
    def first(self):
        return ExtractionRound("r1",1,"extract facts","corpus",sha("source"))

    def test_round_identity_and_cache_key(self):
        spec=self.first()
        self.assertEqual(spec.to_dict()["round_index"],1)
        self.assertEqual(round_cache_key(spec),round_cache_key(spec))
        other=ExtractionRound("r2",2,"causal relations","corpus",sha("source"),parent_round_id="r1",prior_extractions_ref="ledger://r1",prior_ledger_digest=sha("ledger"),parent_checkpoint_sha256=sha("parent-checkpoint"))
        self.assertNotEqual(round_cache_key(spec),round_cache_key(other))

    def test_later_round_requires_parent_and_prior_ref(self):
        with self.assertRaises(ValueError):
            ExtractionRound("r2",2,"relations","corpus",sha("s")).validate()
        with self.assertRaisesRegex(ValueError, "prior_ledger_digest"):
            ExtractionRound(
                "r2", 2, "relations", "corpus", sha("s"),
                parent_round_id="r1", prior_extractions_ref="ledger://r1",
            ).validate()
        with self.assertRaisesRegex(ValueError, "parent_checkpoint_sha256"):
            ExtractionRound(
                "r2", 2, "relations", "corpus", sha("s"),
                parent_round_id="r1", prior_extractions_ref="ledger://r1",
                prior_ledger_digest=sha("ledger"),
            ).validate()

    def test_checkpoint_round_metadata_requires_prior_ledger_digest(self):
        metadata = {
            "schema": "adgi-mrke-round-v1",
            "round_id": "r2",
            "round_index": 2,
            "round_objective": "causal relations",
            "source_corpus_id": "corpus",
            "source_digest": sha("source"),
            "round_policy_version": "mrke-default-v1",
            "parent_round_id": "r1",
            "prior_extractions_ref": "ledger://r1",
        }
        with self.assertRaisesRegex(ValueError, "prior_ledger_digest"):
            _validated_multi_round_metadata(metadata)
        metadata["prior_ledger_digest"] = sha("ledger")
        with self.assertRaisesRegex(ValueError, "parent_checkpoint_sha256"):
            _validated_multi_round_metadata(metadata)
        metadata["parent_checkpoint_sha256"] = sha("parent-checkpoint")
        self.assertTrue(_validated_multi_round_metadata(metadata)["round_aware"])

    def test_context_contains_round_and_untrusted_source(self):
        items=build_round_conditioning_context(self.first(),source_text="A causes B",source_ref="doc://1")
        self.assertEqual([x["channel"] for x in items],["task","evidence"])
        self.assertEqual(items[1]["trust"],"untrusted")
        self.assertIn('"round_index":1',items[0]["text"])

    def test_later_round_requires_prior_ledger_and_checks_digest(self):
        entry=ExtractionLedgerEntry("e1","FACT","A exists","VALIDATED",("doc://1",),"r1", evidence_status="VERIFIED", validation_ref="validator://run/1").to_dict()
        spec=ExtractionRound("r2",2,"causal relations","corpus",sha("source"),parent_round_id="r1",prior_extractions_ref="ledger://r1",prior_ledger_digest=ledger_digest([entry]),parent_checkpoint_sha256=sha("parent-checkpoint"))
        items=build_round_conditioning_context(spec,source_text="A causes B",source_ref="doc://1",prior_ledger=[entry])
        self.assertEqual(items[-1]["channel"],"memory")
        self.assertEqual(items[-1]["trust"],"candidate")
        changed={**entry,"proposition":"changed"}
        with self.assertRaises(ValueError):
            build_round_conditioning_context(spec,source_text="A causes B",source_ref="doc://1",prior_ledger=[changed])

    def test_ledger_digest_rejects_duplicate_entry_ids(self):
        entry=ExtractionLedgerEntry("e1","FACT","A exists","VALIDATED",("doc://1",),"r1", evidence_status="VERIFIED", validation_ref="validator://run/1").to_dict()
        with self.assertRaisesRegex(ValueError,"duplicate ledger entry_id"):
            ledger_digest([entry,entry])

    def test_ledger_digest_validates_mapping_records(self):
        entry=ExtractionLedgerEntry("e1","FACT","A exists","VALIDATED",("doc://1",),"r1", evidence_status="VERIFIED", validation_ref="validator://run/1").to_dict()
        malformed={**entry,"confidence":float("nan")}
        with self.assertRaisesRegex(ValueError,"confidence"):
            ledger_digest([malformed])

    def test_memory_context_pins_prior_ledger_digest(self):
        entry=ExtractionLedgerEntry("e1","FACT","A exists","VALIDATED",("doc://1",),"r1", evidence_status="VERIFIED", validation_ref="validator://run/1").to_dict()
        digest=ledger_digest([entry])
        spec=ExtractionRound("r2",2,"causal relations","corpus",sha("source"),
            parent_round_id="r1",prior_extractions_ref="ledger://r1",prior_ledger_digest=digest,parent_checkpoint_sha256=sha("parent-checkpoint"))
        items=build_round_conditioning_context(spec,source_text="A causes B",
            source_ref="doc://1",prior_ledger=[entry])
        import json
        memory=json.loads(items[-1]["text"])
        self.assertEqual(memory["prior_ledger_digest"],digest)
        self.assertEqual(memory["parent_round_id"],"r1")
        self.assertEqual(memory["parent_checkpoint_sha256"],sha("parent-checkpoint"))
        self.assertEqual(items[-1]["trust"],"candidate")

    def test_explicit_cache_digest_cannot_override_round_pin(self):
        spec=ExtractionRound("r2",2,"relations","corpus",sha("source"),
            parent_round_id="r1",prior_extractions_ref="ledger://r1",
            prior_ledger_digest=sha("ledger-a"),parent_checkpoint_sha256=sha("parent-checkpoint"))
        with self.assertRaisesRegex(ValueError,"conflicts with round metadata"):
            round_cache_key(spec,prior_ledger_digest=sha("ledger-b"))

    def test_correction_requires_lineage(self):
        entry=ExtractionLedgerEntry("e2","CORRECTION","corrected","CANDIDATE",("doc://2",),"r2")
        with self.assertRaises(ValueError): entry.validate()

    def test_unresolved_count_cannot_exceed_candidate_count(self):
        metrics = RoundMetrics(0, 0, 0, 0, 1, None, 0.0)
        with self.assertRaisesRegex(ValueError, "counts cannot exceed candidate_count"):
            metrics.validate()

    def test_conflict_or_unresolved_blocks_auto_control(self):
        metrics=RoundMetrics(10,5,1,4,0,0.1,100.0)
        self.assertEqual(recommend_next_round(metrics),"NEEDS_REVIEW")
        metrics=RoundMetrics(10,5,1,0,1,0.1,100.0)
        self.assertEqual(recommend_next_round(metrics),"NEEDS_REVIEW")

    def test_low_gain_stops_only_current_branch_after_patience(self):
        metrics=RoundMetrics(10,0,9,0,0,0.0,100.0)
        self.assertEqual(recommend_next_round(metrics,consecutive_low_gain_rounds=0),"CONTINUE")
        self.assertEqual(recommend_next_round(metrics,consecutive_low_gain_rounds=1),"STOP")

    def test_sealed_test_cannot_control_round_selection(self):
        metrics=RoundMetrics(10,8,0,0,0,0.5,100.0)
        self.assertEqual(recommend_next_round(metrics,sealed_test_open=True),"NEEDS_REVIEW")


    def test_validated_ledger_entry_requires_explicit_verifier_evidence(self):
        with self.assertRaisesRegex(ValueError, "VERIFIED evidence_status"):
            ExtractionLedgerEntry(
                "e-invalid", "FACT", "A exists", "VALIDATED",
                ("doc://1",), "r1",
            ).validate()
        with self.assertRaisesRegex(ValueError, "validation_ref"):
            ExtractionLedgerEntry(
                "e-invalid", "FACT", "A exists", "VALIDATED",
                ("doc://1",), "r1", evidence_status="VERIFIED",
            ).validate()
        with self.assertRaisesRegex(ValueError, "unsupported evidence_status"):
            ExtractionLedgerEntry(
                "e-invalid", "FACT", "A exists", "CANDIDATE",
                ("doc://1",), "r1", evidence_status="MADE_UP",
            ).validate()

    def test_missing_transfer_measurement_is_unresolved_by_default(self):
        metrics = RoundMetrics(10, 8, 0, 0, 0, None, 100.0)
        self.assertEqual(recommend_next_round(metrics), "NEEDS_REVIEW")
        # A policy may explicitly waive transfer evaluation for a defined round.
        self.assertEqual(
            recommend_next_round(
                metrics, RoundPolicy(require_transfer_measurement=False)
            ),
            "DEEPEN",
        )

if __name__ == "__main__": unittest.main()
