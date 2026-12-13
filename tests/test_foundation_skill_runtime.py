import unittest

from adgi.foundation_skill_runtime import execute_skill, SkillExecutionError


def skill():
    return {
        "skill_id": "employee-payload",
        "task_family": "employee_payload_validation",
        "description": "Validate a minimal employee payload.",
        "input_schema": {
            "type": "object",
            "required": ["employee_id", "status", "age"],
            "properties": {
                "employee_id": {"type": "string"},
                "status": {"type": "string", "enum": ["active", "inactive"]},
                "age": {"type": "integer", "minimum": 16, "maximum": 80},
            },
            "additionalProperties": False,
        },
        "output_schema": {"type": "object", "required": ["valid"]},
        "operators": [
            {"name": "require_fields", "config": {"fields": ["employee_id", "status", "age"]}},
            {"name": "enum_check", "config": {"field": "status", "values": ["active", "inactive"]}},
            {"name": "range_check", "config": {"field": "age", "minimum": 16, "maximum": 80}},
            {"name": "reject_unknown_fields", "config": {"allowed_fields": ["employee_id", "status", "age"]}},
        ],
        "preconditions": ["Payload is decoded JSON."],
        "failure_boundaries": ["Does not verify identity or employment authority."],
        "provenance": {"dataset_id": "foundation-runtime-test", "dataset_version": "1",
                       "split": "train", "training_record_ids": ["train-employee-001"],
                       "training_record_hashes": ["b" * 64],
                       "generator_id": "test-authoring-service",
                       "code_version": "git:test", "dependency_version": "stdlib",
                       "validator_version": "validator-v1"},
    }


class FoundationSkillRuntimeTests(unittest.TestCase):
    def test_valid_payload_succeeds_deterministically(self):
        payload = {"employee_id": "E-100", "status": "active", "age": 32}
        first = execute_skill(skill(), payload)
        second = execute_skill(skill(), payload)
        self.assertEqual(first, second)
        self.assertEqual(first["status"], "succeeded")
        self.assertTrue(first["output"]["valid"])

    def test_invalid_enum_and_range_are_rejected(self):
        result = execute_skill(skill(), {"employee_id": "E-100", "status": "terminated", "age": 12})
        self.assertEqual(result["status"], "rejected")
        self.assertTrue(any("enum" in error for error in result["errors"]))
        self.assertTrue(any("minimum" in error for error in result["errors"]))

    def test_missing_and_unknown_fields_are_rejected(self):
        result = execute_skill(skill(), {"employee_id": "E-100", "status": "active", "extra": True})
        self.assertEqual(result["status"], "rejected")
        self.assertTrue(any("required" in error for error in result["errors"]))
        self.assertTrue(any("unknown field" in error for error in result["errors"]))

    def test_bool_is_not_accepted_as_integer_or_number(self):
        result = execute_skill(skill(), {"employee_id": "E-100", "status": "active", "age": True})
        self.assertEqual(result["status"], "rejected")
        self.assertTrue(any("expected integer" in error for error in result["errors"]))

    def test_non_object_input_is_rejected(self):
        result = execute_skill(skill(), ["not", "an", "object"])
        self.assertEqual(result["status"], "rejected")

    def test_unsupported_schema_keyword_fails_closed(self):
        candidate = skill()
        candidate["input_schema"]["patternProperties"] = {}
        result = execute_skill(candidate, {"employee_id": "E-100", "status": "active", "age": 32})
        self.assertEqual(result["status"], "rejected")
        self.assertIn("unsupported schema keywords", result["errors"][0])

    def test_malformed_operator_config_is_rejected(self):
        candidate = skill()
        candidate["operators"][0]["config"] = {"fields": "employee_id"}
        with self.assertRaises(SkillExecutionError):
            execute_skill(candidate, {"employee_id": "E-100", "status": "active", "age": 32})


if __name__ == "__main__":
    unittest.main()
