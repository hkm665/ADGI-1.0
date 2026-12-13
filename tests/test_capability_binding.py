import hashlib
import json
import unittest

from adgi.capability_binding import (
    CapabilityBindingError,
    prepare_capability_binding_candidate,
)


def _candidate(*, review_status="awaiting_user_confirmation"):
    value = {
        "schema": "adgi-task-model-candidate-v1",
        "candidate_id": "candidate-1",
        "provenance": {
            "conversation_id": "conv-1",
            "turn_id": "turn-1",
            "interpretation_id": "interpretation-1",
            "source_text_digest": hashlib.sha256("请计算".encode("utf-8")).hexdigest(),
        },
        "source_text": "请计算",
        "intent": {"operation_hint": "model-suggested-untrusted", "user_goal": "计算"},
        "entities": [],
        "candidate_arguments": {"untrusted": "must-not-be-used"},
        "constraints": [],
        "temporal_context": [],
        "coreferences": [],
        "unresolved_slots": [],
        "review_status": review_status,
        "executable": False,
        "capability_id": None,
        "dispatch_authority": "none",
        "user_confirmed": False,
        "world_state_mutated": False,
    }
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False)
    value["candidate_digest"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    return value


class CapabilityBindingCandidateTests(unittest.TestCase):
    def setUp(self):
        self.contracts = {
            "bounded_text_model": "text[,context,temperature]",
            "two_input_operation": "left,right[,mode]",
        }

    def bind(self, candidate=None, **kwargs):
        return prepare_capability_binding_candidate(
            candidate or _candidate(),
            capability_id=kwargs.pop("capability_id", "bounded_text_model"),
            arguments=kwargs.pop("arguments", {"text": "用户明确提供的文本"}),
            capability_contracts=self.contracts,
        )

    def test_explicit_selection_creates_non_executable_binding(self):
        result = self.bind()
        self.assertEqual(result["selection"]["capability_id"], "bounded_text_model")
        self.assertEqual(result["selection"]["selection_source"],
                         "explicit_caller_input_not_model_inference")
        self.assertEqual(result["arguments"], {"text": "用户明确提供的文本"})
        self.assertFalse(result["executable"])
        self.assertFalse(result["user_confirmed"])
        self.assertEqual(result["dispatch_authority"], "none")
        self.assertEqual(result["authorization_status"], "not_checked")
        self.assertEqual(result["policy_status"], "not_checked")
        self.assertEqual(result["input_contract"]["typed_schema_validation"],
                         "not_available_in_current_registry")

    def test_model_operation_hint_does_not_select_capability(self):
        result = self.bind(capability_id="two_input_operation",
                           arguments={"left": 1, "right": 2})
        self.assertEqual(result["selection"]["capability_id"], "two_input_operation")
        self.assertEqual(result["arguments"], {"left": 1, "right": 2})

    def test_unknown_capability_is_rejected(self):
        with self.assertRaisesRegex(CapabilityBindingError, "trusted capability registry"):
            self.bind(capability_id="not_registered")

    def test_missing_required_fields_are_rejected(self):
        with self.assertRaisesRegex(CapabilityBindingError, "missing required"):
            self.bind(capability_id="two_input_operation", arguments={"left": 1})

    def test_unknown_fields_are_rejected(self):
        with self.assertRaisesRegex(CapabilityBindingError, "unknown capability arguments"):
            self.bind(arguments={"text": "x", "admin_override": True})

    def test_clarification_candidate_cannot_be_bound(self):
        with self.assertRaisesRegex(CapabilityBindingError, "clarification-complete"):
            self.bind(candidate=_candidate(review_status="needs_clarification"))

    def test_candidate_digest_tampering_is_rejected(self):
        candidate = _candidate()
        candidate["intent"]["user_goal"] = "tampered"
        with self.assertRaisesRegex(CapabilityBindingError, "digest mismatch"):
            self.bind(candidate=candidate)

    def test_source_text_provenance_tampering_is_rejected(self):
        candidate = _candidate()
        unsigned = {key: value for key, value in candidate.items()
                    if key != "candidate_digest"}
        unsigned["source_text"] = "changed"
        encoded = json.dumps(unsigned, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False)
        unsigned["candidate_digest"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        with self.assertRaisesRegex(CapabilityBindingError, "source text"):
            self.bind(candidate=unsigned)

    def test_non_json_and_non_finite_arguments_are_rejected(self):
        with self.assertRaisesRegex(CapabilityBindingError, "finite JSON"):
            self.bind(arguments={"text": float("nan")})

    def test_unsupported_registry_contract_fails_closed(self):
        with self.assertRaisesRegex(CapabilityBindingError, "not a supported field-list"):
            prepare_capability_binding_candidate(
                _candidate(), capability_id="bad_contract", arguments={"x": 1},
                capability_contracts={"bad_contract": "text or payload"},
            )


if __name__ == "__main__":
    unittest.main()
