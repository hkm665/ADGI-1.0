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
        self.assertEqual(request.context["facts"], ("a",))
        serialized = request.to_dict()
        self.assertEqual(serialized["context"]["facts"], ["a"])
        self.assertEqual(serialized["schema"], "adgi-expert-invocation-request-v1")
        self.assertEqual(len(request.request_digest), 64)
        digest_body = {key: value for key, value in serialized.items()
                       if key != "request_digest"}
        import hashlib
        import json
        expected = hashlib.sha256(json.dumps(
            digest_body, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")).hexdigest()
        self.assertEqual(request.request_digest, expected)

    def test_nested_request_snapshot_is_deeply_immutable_and_detached(self):
        context = {"nested": {"items": ["original"]}}
        request = self.make_request(context=context)
        context["nested"]["items"].append("mutated")
        self.assertEqual(request.context["nested"]["items"], ("original",))
        with self.assertRaises(TypeError):
            request.context["nested"]["new"] = "blocked"
        with self.assertRaises(AttributeError):
            request.context["nested"]["items"].append("blocked")
        exported = request.to_dict()
        exported["context"]["nested"]["items"].append("export mutation")
        self.assertEqual(request.context["nested"]["items"], ("original",))

    def test_expert_registry_is_read_only(self):
        with self.assertRaises(TypeError):
            EXPERT_DESCRIPTORS["untrusted"] = EXPERT_DESCRIPTORS["research_expert"]

    def test_response_output_is_deeply_immutable(self):
        response = ExpertInvocationResponse(
            "succeeded", {"claims": [{"text": "claim"}]}
        )
        with self.assertRaises(TypeError):
            response.output["claims"][0]["text"] = "tampered"
        with self.assertRaises(AttributeError):
            response.output["claims"].append({"text": "extra"})

    def test_non_string_json_keys_are_rejected_without_coercion(self):
        with self.assertRaisesRegex(ExpertWorkerContractError, "non-string object key"):
            self.make_request(context={1: "integer key"})

    def test_non_json_and_oversized_context_are_rejected(self):
        with self.assertRaises(ExpertWorkerContractError):
            self.make_request(context={"bad": object()})
        with self.assertRaisesRegex(ExpertWorkerContractError, "exceeds"):
            self.make_request(context={"large": "x" * 70_000})

    def test_provider_boundary_rejects_directly_constructed_tampered_request(self):
        from adgi.expert_worker_runtime import ExpertInvocationRequest
        valid = self.make_request(context={"nested": {"value": "original"}})
        forged = ExpertInvocationRequest(
            run_id=valid.run_id,
            task_id=valid.task_id,
            work_item_id=valid.work_item_id,
            attempt_id=valid.attempt_id,
            expert_id=valid.expert_id,
            expert_version=valid.expert_version,
            objective=valid.objective,
            constraints=valid.constraints,
            context={"nested": {"value": "tampered"}},
            dependency_artifacts=valid.dependency_artifacts,
            request_digest=valid.request_digest,
        )
        provider = DeterministicFakeExpertProvider()
        with self.assertRaisesRegex(ExpertWorkerContractError, "digest mismatch"):
            invoke_expert_candidate(provider, forged)
        self.assertEqual(provider.calls, [])

    def test_provider_receives_detached_immutable_request_snapshot(self):
        class InspectingProvider:
            def invoke_expert(self, request):
                with unittest.TestCase().assertRaises(TypeError):
                    request.context["nested"]["value"] = "changed"
                return ExpertInvocationResponse("succeeded", {"answer": "ok"})
        request = self.make_request(context={"nested": {"value": "original"}})
        result = invoke_expert_candidate(InspectingProvider(), request)
        self.assertEqual(result["output"]["answer"], "ok")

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


    def test_falsy_non_object_context_and_dependencies_are_rejected(self):
        for invalid in ([], "", False, 0):
            with self.subTest(value=invalid):
                with self.assertRaisesRegex(ExpertWorkerContractError, "must be an object"):
                    self.make_request(context=invalid)
                with self.assertRaisesRegex(ExpertWorkerContractError, "must be an object"):
                    self.make_request(dependency_artifacts=invalid)

    def test_json_nesting_depth_is_bounded(self):
        nested = {}
        cursor = nested
        for index in range(66):
            cursor["next"] = {}
            cursor = cursor["next"]
        with self.assertRaisesRegex(ExpertWorkerContractError, "maximum JSON nesting depth"):
            self.make_request(context=nested)

    def test_invalid_utf8_surrogates_become_contract_errors(self):
        with self.assertRaisesRegex(ExpertWorkerContractError, "valid UTF-8"):
            self.make_request(objective="bad-\\ud800")

    def test_unhashable_status_and_execution_class_are_contract_errors(self):
        with self.assertRaisesRegex(ExpertWorkerContractError, "execution_class"):
            ExpertDescriptor("x", "1", "x", "in", "out", [])
        with self.assertRaisesRegex(ExpertWorkerContractError, "response status"):
            ExpertInvocationResponse([], {})

    def test_fake_provider_rejects_falsy_non_mapping_fixtures(self):
        for invalid in ([], "", False, 0):
            with self.subTest(value=invalid):
                with self.assertRaisesRegex(ExpertWorkerContractError, "fixtures must be an object"):
                    DeterministicFakeExpertProvider(invalid)

    def test_missing_provider_method_is_a_contract_error(self):
        with self.assertRaisesRegex(ExpertWorkerContractError, "callable invoke_expert"):
            invoke_expert_candidate(object(), self.make_request())

    def test_provider_exception_is_classified_without_leaking_message(self):
        class RaisingProvider:
            def invoke_expert(self, request):
                raise RuntimeError("secret token must not escape")
        result = invoke_expert_candidate(RaisingProvider(), self.make_request())
        self.assertEqual(result["status"], "provider_failed")
        self.assertEqual(result["limitations"], ["provider raised RuntimeError"])
        self.assertNotIn("secret token", str(result))


if __name__ == "__main__":
    unittest.main()
