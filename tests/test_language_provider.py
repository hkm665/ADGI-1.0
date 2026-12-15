import unittest
import json

from adgi.language_provider import (
    LanguageRequest, ProviderResponse, OpenAICompatibleLanguageProvider,
    invoke_language_provider, LanguageProviderContractError, validate_intent_draft,
)
from adgi.capability_registry import CAPABILITIES


class MockProvider:
    def generate_intent_draft(self, request):
        return ProviderResponse(
            provider="mock", model="mock-model", model_version="test-1",
            intent_draft={"operation_hint": "lookup_employee",
                          "arguments": {"employee_id": "E-100"},
                          "speech_act": "question",
                          "entities": [{"type": "employee_id", "value": "E-100"}],
                          "user_goal": "查找员工信息"},
            raw_response={"choices": [{"text": "draft"}]},
            cost=0.001,
        )


class BrokenProvider:
    def generate_intent_draft(self, request):
        raise TimeoutError("provider timeout")


class LanguageProviderTests(unittest.TestCase):
    def setUp(self):
        self.request = LanguageRequest(request_id="req-1", text="查询员工 E-100")


    def test_runtime_provider_capability_is_unavailable_without_configuration(self):
        from adgi.language_provider import configure_language_provider
        configure_language_provider(None)
        handler = CAPABILITIES["language_provider_intent_draft"][0]
        result = handler({"request_id": "runtime-provider-1", "text": "查询员工 E-100"})
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["audit"]["failure"], "provider_not_configured")
        self.assertEqual(result["dispatch_authority"], "none")
        self.assertFalse(result["state_mutated"])

    def test_runtime_provider_capability_uses_mock_and_only_returns_draft(self):
        from adgi.language_provider import (ProviderResponse, configure_language_provider)
        class RuntimeMock:
            def generate_intent_draft(self, request):
                return ProviderResponse(provider="mock", model="m", model_version="1",
                    intent_draft={"operation_hint": "lookup_employee",
                                  "arguments": {"employee_id": "E-100"}})
        configure_language_provider(RuntimeMock())
        try:
            handler = CAPABILITIES["language_provider_intent_draft"][0]
            result = handler({"request_id": "runtime-provider-2", "text": "查询员工 E-100"})
            self.assertEqual(result["status"], "drafted")
            self.assertEqual(result["intent_draft"]["operation_hint"], "lookup_employee")
            self.assertEqual(result["dispatch_authority"], "none")
            self.assertFalse(result["state_mutated"])
        finally:
            configure_language_provider(None)

    def test_missing_provider_is_explicitly_unavailable(self):
        result = invoke_language_provider(None, self.request)
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["audit"]["failure"], "provider_not_configured")
        self.assertIsNone(result["intent_draft"])

    def test_mock_provider_returns_non_executable_draft_and_audit(self):
        result = invoke_language_provider(MockProvider(), self.request)
        self.assertEqual(result["status"], "drafted")
        self.assertTrue(result["intent_draft"]["requires_adgi_resolution"])
        self.assertTrue(result["intent_draft"]["requires_policy_validation"])
        self.assertEqual(result["audit"]["provider"], "mock")
        self.assertEqual(len(result["audit"]["request_sha256"]), 64)
        self.assertEqual(len(result["audit"]["response_sha256"]), 64)
        self.assertIn("response_body", result["audit"])
        self.assertEqual(result["intent_draft"]["speech_act"], "question")
        self.assertEqual(result["intent_draft"]["entities"][0]["value"], "E-100")

    def test_provider_cannot_select_or_execute_capabilities(self):
        for forbidden in ("capability", "handler", "execute", "confirmed_by_user"):
            with self.subTest(forbidden=forbidden):
                with self.assertRaises(LanguageProviderContractError):
                    validate_intent_draft({"operation_hint": "delete", forbidden: "danger"})

    def test_discourse_update_contract_accepts_targeted_correction(self):
        result = validate_intent_draft({
            "operation_hint": "update_employee",
            "arguments": {},
            "speech_act": "correction",
            "discourse_updates": [{
                "update_type": "correct", "status": "resolved",
                "target_turn_id": "turn-previous",
                "target_field": "department",
                "previous_value": "finance", "new_value": "sales",
                "scope": "current_department",
            }],
        })
        self.assertEqual(result["discourse_updates"][0]["new_value"], "sales")

    def test_discourse_update_contract_rejects_unanchored_resolved_correction(self):
        with self.assertRaisesRegex(LanguageProviderContractError, "requires a target"):
            validate_intent_draft({
                "operation_hint": "update_employee", "arguments": {},
                "discourse_updates": [{
                    "update_type": "correct", "status": "resolved",
                    "new_value": "sales",
                }],
            })

    def test_discourse_update_contract_rejects_unknown_fields_and_invalid_status(self):
        bad_updates = [
            [{"update_type": "correct", "status": "maybe", "target_field": "department"}],
            [{"update_type": "correct", "status": "resolved", "target_field": "department",
              "untrusted_execute": True}],
            {"update_type": "correct", "status": "resolved"},
            [{"update_type": [], "status": "resolved", "target_turn_id": "turn-1"}],
            [{"update_type": "correct", "status": ["resolved"], "target_turn_id": "turn-1"}],
        ]
        for updates in bad_updates:
            with self.subTest(updates=updates):
                with self.assertRaises(LanguageProviderContractError):
                    validate_intent_draft({
                        "operation_hint": "update_employee", "arguments": {},
                        "discourse_updates": updates,
                    })

    def test_provider_failure_is_audited_not_fabricated(self):
        result = invoke_language_provider(BrokenProvider(), self.request)
        self.assertEqual(result["status"], "failed")
        self.assertIsNone(result["intent_draft"])
        self.assertIn("TimeoutError", result["audit"]["failure"])

    def test_non_json_arguments_are_rejected(self):
        with self.assertRaises(LanguageProviderContractError):
            validate_intent_draft({"operation_hint": "x", "arguments": {"bad": object()}})

    def test_request_rejects_non_finite_sampling_parameters(self):
        with self.assertRaises(ValueError):
            LanguageRequest(request_id="r", text="x", temperature=float("nan"))




    def test_openai_compatible_adapter_parses_semantic_frame(self):
        from unittest.mock import patch
        import io
        response_body = {
            "id": "chatcmpl-test", "model": "local-model-v1",
            "system_fingerprint": "fp-test",
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
                "operation_hint": "find_employee",
                "arguments": {"employee_id": "E-100"},
                "speech_act": "question",
                "user_goal": "查询员工信息",
                "entities": [{"type": "employee_id", "value": "E-100"}],
                "relations": [], "constraints": [], "temporal_context": {},
                "coreferences": [], "ambiguities": [], "clarification_questions": [],
                "confidence": 0.94
            })}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 30}
        }
        adapter = OpenAICompatibleLanguageProvider(
            api_base="http://127.0.0.1:11434/v1", model="local-model")
        fake_response = io.BytesIO(json.dumps(response_body).encode("utf-8"))
        with patch("adgi.language_provider.urlopen", return_value=fake_response):
            result = adapter.generate_intent_draft(self.request)
        self.assertEqual(result.provider, "openai-compatible")
        self.assertEqual(result.intent_draft["speech_act"], "question")
        self.assertEqual(result.intent_draft["entities"][0]["value"], "E-100")
        self.assertEqual(result.raw_response["usage"]["prompt_tokens"], 20)

    def test_remote_adapter_requires_https_and_api_key(self):
        with self.assertRaises(ValueError):
            OpenAICompatibleLanguageProvider(
                api_base="http://api.example.com/v1", model="m", api_key="secret")
        with self.assertRaises(ValueError):
            OpenAICompatibleLanguageProvider(
                api_base="https://api.example.com/v1", model="m")

    def test_local_adapter_can_be_configured_without_api_key(self):
        adapter = OpenAICompatibleLanguageProvider(
            api_base="http://localhost:11434/v1", model="qwen-local")
        self.assertIsNone(adapter.api_key)

    def test_intent_draft_rejects_unknown_fields_and_bad_confidence(self):
        with self.assertRaises(LanguageProviderContractError):
            validate_intent_draft({"operation_hint": "x", "arguments": {}, "capability": "delete"})
        with self.assertRaises(LanguageProviderContractError):
            validate_intent_draft({"operation_hint": "x", "arguments": {}, "confidence": 1.5})


if __name__ == "__main__":
    unittest.main()
