import unittest

from adgi.language_provider import (
    LanguageRequest, ProviderResponse, invoke_language_provider,
    LanguageProviderContractError, validate_intent_draft,
)
from adgi.capability_registry import CAPABILITIES


class MockProvider:
    def generate_intent_draft(self, request):
        return ProviderResponse(
            provider="mock", model="mock-model", model_version="test-1",
            intent_draft={"operation_hint": "lookup_employee",
                          "arguments": {"employee_id": "E-100"}},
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

    def test_provider_cannot_select_or_execute_capabilities(self):
        for forbidden in ("capability", "handler", "execute", "confirmed_by_user"):
            with self.subTest(forbidden=forbidden):
                with self.assertRaises(LanguageProviderContractError):
                    validate_intent_draft({"operation_hint": "delete", forbidden: "danger"})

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


if __name__ == "__main__":
    unittest.main()
