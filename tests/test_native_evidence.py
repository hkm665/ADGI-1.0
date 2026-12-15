import unittest

try:
    import torch
except ImportError:
    torch = None

from adgi.native_transformer import ByteTokenizer, NativeTransformerConfig, build_model
from adgi.native_evidence import EvidenceRecord, build_evidence_context


def record(**overrides):
    values = {
        "record_id": "r-1",
        "content": "The service currently supports feature X.",
        "source_ref": "provider:doc-1",
        "domain": "software",
        "verification_status": "verified",
        "observed_at": "2026-12-15T10:00:00Z",
        "version": "4.2",
        "valid_from": "2026-01-01",
        "valid_until": "2027-01-01",
        "spatial_scope": None,
        "subject_scope": None,
    }
    values.update(overrides)
    return EvidenceRecord(**values)


class NativeEvidenceContextTests(unittest.TestCase):
    def test_verified_evidence_is_encoded_with_provenance(self):
        result = build_evidence_context(
            [record()], as_of="2026-12-15T12:00:00Z", authorized=True
        )
        self.assertEqual(result["selected_record_ids"], ["r-1"])
        self.assertEqual(result["provenance"][0]["channel"], "evidence")
        self.assertEqual(result["provenance"][0]["trust"], "verified")
        self.assertGreater(result["token_count"], 0)
        self.assertEqual(result["attention_mask"], [1] * result["token_count"])

    def test_candidate_evidence_is_not_promoted_to_verified(self):
        result = build_evidence_context(
            [record(verification_status="candidate")],
            as_of="2026-12-15T12:00:00Z", authorized=True,
        )
        self.assertEqual(result["provenance"][0]["trust"], "candidate")

    def test_expired_future_and_out_of_scope_records_are_excluded(self):
        result = build_evidence_context(
            [
                record(record_id="expired", valid_until="2026-01-01"),
                record(record_id="future", valid_from="2027-01-01"),
                record(record_id="wrong-domain", domain="finance"),
                record(record_id="valid"),
            ],
            as_of="2026-12-15T12:00:00Z", authorized=True, domain="software",
        )
        self.assertEqual(result["selected_record_ids"], ["valid"])
        self.assertEqual(result["excluded_count"], 3)

    def test_current_authorization_is_mandatory(self):
        with self.assertRaises(PermissionError):
            build_evidence_context([record()], as_of="2026-12-15T12:00:00Z", authorized=False)
        with self.assertRaises(PermissionError):
            build_evidence_context([record()], as_of="2026-12-15T12:00:00Z", authorized=1)

    def test_contradicted_evidence_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "contradicted"):
            build_evidence_context(
                [record(verification_status="contradicted")],
                as_of="2026-12-15T12:00:00Z", authorized=True,
            )

    def test_timezone_is_required_and_context_is_never_silently_truncated(self):
        with self.assertRaisesRegex(ValueError, "timezone"):
            build_evidence_context([record()], as_of="2026-12-15T12:00:00", authorized=True)
        with self.assertRaisesRegex(ValueError, "exceeds"):
            build_evidence_context(
                [record()], as_of="2026-12-15T12:00:00Z",
                authorized=True, max_context_tokens=2,
            )


    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_evidence_context_is_consumed_by_native_transformer(self):
        evidence = build_evidence_context(
            [record()], as_of="2026-12-15T12:00:00Z", authorized=True,
            max_context_tokens=900,
        )
        tokenizer = ByteTokenizer()
        prompt = torch.tensor([tokenizer.encode("请根据证据回答：", add_bos=True)])
        model = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=1024,
        ))
        output = model(
            prompt,
            context_input_ids=torch.tensor([evidence["input_ids"]]),
            context_type_ids=torch.tensor([evidence["type_ids"]]),
            context_attention_mask=torch.tensor([evidence["attention_mask"]]),
        )
        self.assertEqual(
            tuple(output["logits"].shape),
            (1, len(evidence["input_ids"]) + prompt.shape[1], 260),
        )


    def test_observation_freshness_window_excludes_stale_and_future_records(self):
        result = build_evidence_context(
            [
                record(record_id="stale", observed_at="2026-12-01T10:00:00Z"),
                record(record_id="future", observed_at="2026-12-16T10:00:00Z"),
                record(record_id="fresh", observed_at="2026-12-15T11:00:00Z"),
            ],
            as_of="2026-12-15T12:00:00Z", authorized=True,
            max_age_seconds=7200,
        )
        self.assertEqual(result["selected_record_ids"], ["fresh"])
        self.assertEqual(result["excluded_count"], 2)

    def test_duplicate_record_ids_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            build_evidence_context(
                [record(), record()], as_of="2026-12-15T12:00:00Z", authorized=True
            )


if __name__ == "__main__":
    unittest.main()
