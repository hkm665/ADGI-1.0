import hashlib
import json
import unittest

from adgi.capability_binding import (
    CapabilityBindingError,
    prepare_capability_binding_candidate,
)
from adgi.capability_schemas import CAPABILITY_SCHEMA_VERSION


def _candidate(*, review_status="awaiting_user_confirmation"):
    value = {
        "schema": "adgi-task-model-candidate-v1",
        "candidate_id": "candidate-1",
        "provenance": {
            "conversation_id": "conv-1",
            "turn_id": "turn-1",
            "interpretation_id": "interpretation-1",
            "source": "persisted_user_input",
            "source_text_digest": hashlib.sha256("请计算".encode("utf-8")).hexdigest(),
            "context_truncated": False,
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
        self.schemas = {
            "text_operation": {
                "schema_version": CAPABILITY_SCHEMA_VERSION,
                "type": "object",
                "required": ["text"],
                "additionalProperties": False,
                "properties": {
                    "text": {"type": "string", "minLength": 1},
                    "mode": {"type": "string", "enum": ["brief", "full"]},
                },
            },
            "two_input_operation": {
                "schema_version": CAPABILITY_SCHEMA_VERSION,
                "type": "object",
                "required": ["left", "right"],
                "additionalProperties": False,
                "properties": {
                    "left": {"type": "integer", "minimum": 0},
                    "right": {"type": "integer", "minimum": 0},
                },
            },
        }

    def bind(self, candidate=None, **kwargs):
        return prepare_capability_binding_candidate(
            candidate or _candidate(),
            capability_id=kwargs.pop("capability_id", "text_operation"),
            arguments=kwargs.pop("arguments", {"text": "用户明确提供的文本"}),
            capability_schemas=self.schemas,
        )

    def test_explicit_selection_creates_non_executable_binding(self):
        result = self.bind()
        self.assertEqual(result["selection"]["capability_id"], "text_operation")
        self.assertEqual(result["selection"]["selection_source"],
                         "explicit_caller_input_not_model_inference")
        self.assertEqual(result["arguments"], {"text": "用户明确提供的文本"})
        self.assertFalse(result["executable"])
        self.assertFalse(result["user_confirmed"])
        self.assertEqual(result["dispatch_authority"], "none")
        self.assertEqual(result["authorization_status"], "not_checked")
        self.assertEqual(result["policy_status"], "not_checked")
        self.assertEqual(result["input_contract"]["validation_level"], "typed_json_schema_subset")

    def test_versioned_schema_envelope_is_not_treated_as_schema_keyword(self):
        result = self.bind()
        self.assertEqual(
            result["input_contract"]["schema_version"], CAPABILITY_SCHEMA_VERSION
        )
        self.assertEqual(result["input_contract"]["validation_level"],
                         "typed_json_schema_subset")

    def test_model_operation_hint_does_not_select_capability(self):
        result = self.bind(capability_id="two_input_operation",
                           arguments={"left": 1, "right": 2})
        self.assertEqual(result["selection"]["capability_id"], "two_input_operation")
        self.assertEqual(result["arguments"], {"left": 1, "right": 2})

    def test_unknown_capability_is_rejected(self):
        with self.assertRaisesRegex(CapabilityBindingError, "no trusted versioned typed schema"):
            self.bind(capability_id="not_registered")

    def test_missing_required_fields_are_rejected(self):
        with self.assertRaisesRegex(CapabilityBindingError, "missing required"):
            self.bind(capability_id="two_input_operation", arguments={"left": 1})

    def test_unknown_fields_are_rejected(self):
        with self.assertRaisesRegex(CapabilityBindingError, "unknown fields"):
            self.bind(arguments={"text": "x", "admin_override": True})

    def test_wrong_scalar_type_is_rejected(self):
        with self.assertRaisesRegex(CapabilityBindingError, "expected integer"):
            self.bind(capability_id="two_input_operation",
                       arguments={"left": True, "right": 2})

    def test_enum_and_minimum_constraints_are_enforced(self):
        with self.assertRaisesRegex(CapabilityBindingError, "not in enum"):
            self.bind(arguments={"text": "x", "mode": "admin"})
        with self.assertRaisesRegex(CapabilityBindingError, "below minimum"):
            self.bind(capability_id="two_input_operation",
                       arguments={"left": -1, "right": 2})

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

    def test_non_persisted_or_truncated_candidate_cannot_be_bound(self):
        candidate = _candidate()
        candidate["provenance"]["source"] = "model_generated"
        unsigned = {key: value for key, value in candidate.items() if key != "candidate_digest"}
        encoded = json.dumps(unsigned, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False)
        candidate["candidate_digest"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        with self.assertRaisesRegex(CapabilityBindingError, "persisted user input"):
            self.bind(candidate=candidate)

        candidate = _candidate()
        candidate["provenance"]["context_truncated"] = True
        unsigned = {key: value for key, value in candidate.items() if key != "candidate_digest"}
        encoded = json.dumps(unsigned, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False)
        candidate["candidate_digest"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        with self.assertRaisesRegex(CapabilityBindingError, "context must be complete"):
            self.bind(candidate=candidate)

    def test_non_json_and_non_finite_arguments_are_rejected(self):
        with self.assertRaisesRegex(CapabilityBindingError, "schema validation failed"):
            self.bind(arguments={"text": float("nan")})

    def test_unsupported_schema_version_fails_closed(self):
        self.schemas["text_operation"]["schema_version"] = "unknown"
        with self.assertRaisesRegex(CapabilityBindingError, "unsupported capability schema version"):
            self.bind()

    def test_binding_digest_is_stable_and_bound_to_selection(self):
        one = self.bind()
        two = self.bind()
        other = self.bind(capability_id="two_input_operation",
                          arguments={"left": 1, "right": 2})
        self.assertEqual(one["binding_digest"], two["binding_digest"])
        self.assertNotEqual(one["binding_digest"], other["binding_digest"])


    def test_unsupported_schema_keyword_fails_closed(self):
        self.schemas["text_operation"]["properties"]["text"]["pattern"] = "^[a-z]+$"
        with self.assertRaisesRegex(CapabilityBindingError, "unsupported schema keywords"):
            self.bind()

    def test_malformed_required_definition_fails_closed(self):
        self.schemas["text_operation"]["required"] = ["missing"]
        with self.assertRaisesRegex(CapabilityBindingError, "required fields lack definitions"):
            self.bind()

    def test_invalid_schema_keyword_type_fails_closed(self):
        self.schemas["text_operation"]["properties"]["text"]["minLength"] = True
        with self.assertRaisesRegex(CapabilityBindingError, "minLength must be a non-negative integer"):
            self.bind()

    def test_non_boolean_additional_properties_fails_closed(self):
        self.schemas["text_operation"]["additionalProperties"] = "true"
        with self.assertRaisesRegex(CapabilityBindingError, "additionalProperties must be boolean"):
            self.bind()

    def test_invalid_numeric_schema_bounds_fail_closed(self):
        self.schemas["two_input_operation"]["properties"]["left"]["minimum"] = float("nan")
        with self.assertRaisesRegex(CapabilityBindingError, "minimum must be a finite number"):
            self.bind(capability_id="two_input_operation",
                       arguments={"left": 1, "right": 2})

    def test_unknown_nested_schema_type_fails_closed(self):
        self.schemas["text_operation"]["properties"]["text"] = {"type": "date"}
        with self.assertRaisesRegex(CapabilityBindingError, "unsupported schema type"):
            self.bind()


if __name__ == "__main__":
    unittest.main()
