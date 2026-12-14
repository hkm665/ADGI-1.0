import json
import unittest
from unittest.mock import patch

from adgi.expert_worker_runtime import (
    EXPERT_DESCRIPTORS, DeterministicFakeExpertProvider,
    ExpertInvocationRequest, ExpertInvocationResponse,
    ExpertWorkerContractError, OpenAICompatibleExpertProvider,
    build_configured_expert_providers, invoke_expert_candidate,
)


class FakeHTTPResponse:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self, size=-1):
        return self.payload if size < 0 else self.payload[:size]


def make_request():
    expert_id = "planning_optimization_expert"
    return ExpertInvocationRequest.create(
        run_id="provider-run", task_id="provider-task",
        work_item_id="provider-work", attempt_id="provider-attempt",
        expert_id=expert_id,
        expert_version=EXPERT_DESCRIPTORS[expert_id].version,
        objective="Analyze a staffing plan",
        constraints=["Advisory only"],
        context={
            "_adgi_execution_provenance": {
                "plan_digest": "a" * 64,
                "task_candidate_digest": "b" * 64,
                "routing_proposal_digest": "c" * 64,
                "work_item_id": "provider-work",
                "required_evidence": ["staffing-record"],
                "expected_outputs": ["summary"],
                "depends_on": [],
            },
        },
        dependency_artifacts={},
    )


class OpenAICompatibleExpertProviderTests(unittest.TestCase):
    def test_environment_configuration_is_opt_in(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertIsNone(OpenAICompatibleExpertProvider.from_environment())
            self.assertEqual(build_configured_expert_providers(), {})
        with patch.dict("os.environ", {
            "ADGI_LLM_API_BASE": "http://localhost:11434/v1",
            "ADGI_LLM_MODEL": "local-model",
            "ADGI_LLM_PROVIDER": "local-ollama",
            "ADGI_EXPERT_MAX_TOKENS": "1024",
        }, clear=True):
            provider = OpenAICompatibleExpertProvider.from_environment()
            self.assertEqual(provider.provider_id, "local-ollama")
            self.assertEqual(provider.max_tokens, 1024)
            self.assertEqual(
                set(build_configured_expert_providers(provider)),
                set(EXPERT_DESCRIPTORS),
            )

    def test_remote_endpoint_requires_https_and_api_key(self):
        with self.assertRaisesRegex(ExpertWorkerContractError, "HTTPS"):
            OpenAICompatibleExpertProvider(
                api_base="http://api.example.com/v1", model="model", api_key="secret",
            )
        with self.assertRaisesRegex(ExpertWorkerContractError, "API key"):
            OpenAICompatibleExpertProvider(
                api_base="https://api.example.com/v1", model="model",
            )

    def test_successful_json_completion_is_stamped_with_provider_metadata(self):
        request = make_request()
        provider = OpenAICompatibleExpertProvider(
            api_base="http://localhost:11434/v1", model="local-model",
            provider_id="ollama-local",
        )
        envelope = {
            "choices": [{
                "finish_reason": "stop",
                "message": {
                    "content": json.dumps({
                        "summary": "Candidate analysis",
                        "claims": [{
                            "claim_id": "staffing-claim",
                            "value": "Candidate result",
                            "evidence_refs": [],
                        }],
                    }),
                },
            }],
        }
        with patch("adgi.expert_worker_runtime.urlopen", return_value=FakeHTTPResponse(envelope)) as mocked:
            result = invoke_expert_candidate(provider, request)
        self.assertEqual(result["status"], "succeeded")
        self.assertEqual(result["provider_id"], "ollama-local")
        self.assertEqual(result["model_id"], "local-model")
        self.assertEqual(result["output"]["summary"], "Candidate analysis")
        sent_request = mocked.call_args.args[0]
        self.assertTrue(sent_request.full_url.endswith("/v1/chat/completions"))
        body = json.loads(sent_request.data.decode("utf-8"))
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertNotIn("tools", body)
        self.assertNotIn("Authorization", sent_request.headers)

    def test_refusal_and_truncated_or_malformed_content_are_not_success(self):
        request = make_request()
        provider = OpenAICompatibleExpertProvider(
            api_base="http://localhost:11434/v1", model="local-model",
        )
        refusal = {"choices": [{
            "finish_reason": "stop",
            "message": {"refusal": "cannot comply", "content": None},
        }]}
        with patch("adgi.expert_worker_runtime.urlopen", return_value=FakeHTTPResponse(refusal)):
            refused = provider.invoke_expert(request)
        self.assertEqual(refused.status, "refused")

        truncated = {"choices": [{
            "finish_reason": "length",
            "message": {"content": "{\"summary\":"},
        }]}
        with patch("adgi.expert_worker_runtime.urlopen", return_value=FakeHTTPResponse(truncated)):
            invalid = provider.invoke_expert(request)
        self.assertEqual(invalid.status, "invalid_output")

        malformed = {"choices": [{
            "finish_reason": "stop", "message": {"content": "not-json"},
        }]}
        with patch("adgi.expert_worker_runtime.urlopen", return_value=FakeHTTPResponse(malformed)):
            invalid_json = provider.invoke_expert(request)
        self.assertEqual(invalid_json.status, "invalid_output")

        non_finite = {"choices": [{
            "finish_reason": "stop",
            "message": {"content": '{"summary":"bad","claims":[],"score":NaN}'},
        }]}
        with patch("adgi.expert_worker_runtime.urlopen", return_value=FakeHTTPResponse(non_finite)):
            invalid_number = provider.invoke_expert(request)
        self.assertEqual(invalid_number.status, "invalid_output")

    def test_provider_failure_does_not_leak_transport_error_message(self):
        request = make_request()
        provider = OpenAICompatibleExpertProvider(
            api_base="http://localhost:11434/v1", model="local-model",
        )
        with patch("adgi.expert_worker_runtime.urlopen", side_effect=RuntimeError("secret-token-should-not-leak")):
            result = invoke_expert_candidate(provider, request)
        self.assertEqual(result["status"], "provider_failed")
        self.assertNotIn("secret-token-should-not-leak", str(result))
        self.assertEqual(result["provider_id"], "openai-compatible")

    def test_model_cannot_return_runtime_authority_fields(self):
        request = make_request()
        provider = OpenAICompatibleExpertProvider(
            api_base="http://localhost:11434/v1", model="local-model",
        )
        envelope = {"choices": [{
            "finish_reason": "stop",
            "message": {"content": json.dumps({
                "summary": "unsafe", "capability_id": "forged",
                "claims": [],
            })},
        }]}
        with patch("adgi.expert_worker_runtime.urlopen", return_value=FakeHTTPResponse(envelope)):
            with self.assertRaisesRegex(ExpertWorkerContractError, "reserved runtime metadata"):
                invoke_expert_candidate(provider, request)

    def test_fake_provider_remains_explicitly_identifiable(self):
        request = make_request()
        result = invoke_expert_candidate(DeterministicFakeExpertProvider(), request)
        self.assertEqual(result["status"], "succeeded")
        self.assertEqual(result["provider_id"], "deterministic_fake")
        self.assertEqual(result["model_id"], "fixture")


if __name__ == "__main__":
    unittest.main()
