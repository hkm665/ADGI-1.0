import unittest

from adgi.expert_worker_runtime import (
    DeterministicFakeExpertProvider,
    ExpertDescriptor,
    ExpertInvocationRequest,
    ExpertInvocationResponse,
    ExpertWorkerContractError,
    EXPERT_DESCRIPTORS,
    invoke_expert_candidate,
)


class ExpertWorkerContractTests(unittest.TestCase):
    def make_request(self, **overrides):
        values = {
            "run_id": "run-1",
            "task_id": "task-1",
            "work_item_id": "work-1",
            "attempt_id": "attempt-1",
            "expert_id": "research_expert",
            "expert_version": "1.0.0",
            "objective": "Compare the supplied research findings.",
            "constraints": ["Use only supplied context."],
            "context": {"source_text": "请比较两个方案"},
            "dependency_artifacts": {},
        }
        values.update(overrides)
        return ExpertInvocationRequest.create(**values)

    def test_static_expert_descriptors_are_versioned_and_bounded(self):
        self.assertIn("research_expert", EXPERT_DESCRIPTORS)
        descriptor = EXPERT_DESCRIPTORS["research_expert"]
        self.assertEqual(descriptor.version, "1.0.0")
        self.assertEqual(descriptor.execution_class, "advisory")
        with self.assertRaises(ExpertWorkerContractError):
            ExpertDescriptor("x", "1", "x", "in", "out", "execute")

    def test_unknown_expert_and_stale_version_fail_closed(self):
        with self.assertRaisesRegex(ExpertWorkerContractError, "unknown expert"):
            self.make_request(expert_id="unregistered")
        with self.assertRaisesRegex(ExpertWorkerContractError, "stale"):
            self.make_request(expert_version="9.9.9")

    def test_request_snapshots_json_context_and_dependency_artifacts(self):
        context = {"facts": ["a"]}
        request = self.make_request(context=context)
        context["facts"].append("mutated")
        self.assertEqual(request.context["facts"], ["a"])
        self.assertEqual(request.to_dict()["schema"], "adgi-expert-invocation-request-v1")
        self.assertEqual(len(request.request_digest), 64)

    def test_non_json_and_oversized_context_are_rejected(self):
        with self.assertRaises(ExpertWorkerContractError):
            self.make_request(context={"bad": object()})
        with self.assertRaisesRegex(ExpertWorkerContractError, "exceeds"):
            self.make_request(context={"large": "x" * 70_000})

    def test_deterministic_fake_provider_returns_advisory_non_executable_result(self):
        request = self.make_request()
        provider = DeterministicFakeExpertProvider()
        result = invoke_expert_candidate(provider, request)
        self.assertEqual(provider.calls, ["work-1"])
        self.assertEqual(result["status"], "succeeded")
        self.assertFalse(result["executable"])
        self.assertIsNone(result["capability_id"])
        self.assertEqual(result["dispatch_authority"], "none")
        self.assertFalse(result["world_state_mutated"])
        self.assertIn("FAKE_ONLY", result["output"]["answer"])

    def test_fixture_provider_preserves_request_identity_not_model_metadata(self):
        request = self.make_request()
        provider = DeterministicFakeExpertProvider({
            "work-1": {"answer": "fixture answer", "claims": []}
        })
        result = invoke_expert_candidate(provider, request)
        self.assertEqual(result["attempt_id"], "attempt-1")
        self.assertEqual(result["expert_id"], "research_expert")
        self.assertEqual(result["request_digest"], request.request_digest)
        self.assertEqual(result["output"]["answer"], "fixture answer")

    def test_invalid_provider_envelope_is_rejected(self):
        class BadProvider:
            def invoke_expert(self, request):
                return {"status": "succeeded", "output": {}}
        with self.assertRaisesRegex(ExpertWorkerContractError, "invalid response"):
            invoke_expert_candidate(BadProvider(), self.make_request())

    def test_model_output_cannot_shadow_trusted_runtime_metadata(self):
        request = self.make_request()
        provider = DeterministicFakeExpertProvider({
            "work-1": {
                "answer": "untrusted",
                "dispatch_authority": "granted",
                "executable": True,
            }
        })
        with self.assertRaisesRegex(ExpertWorkerContractError, "reserved runtime metadata"):
            invoke_expert_candidate(provider, request)

    def test_provider_response_rejects_unsupported_status_and_non_json_output(self):
        with self.assertRaises(ExpertWorkerContractError):
            ExpertInvocationResponse("completed", {})
        with self.assertRaises(ExpertWorkerContractError):
            ExpertInvocationResponse("succeeded", {"value": object()})


if __name__ == "__main__":
    unittest.main()
