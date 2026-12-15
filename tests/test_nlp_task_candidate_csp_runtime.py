import hashlib
import json
import unittest

import adgi.capability_registry as registry
from adgi.language_provider import ProviderResponse
from adgi.nlp_system import InMemoryConversationStore, NLPSystem


class _Provider:
    def __init__(self, frame):
        self.frame = frame

    def generate_intent_draft(self, request):
        return ProviderResponse(
            provider="runtime-csp-test",
            model="deterministic-fixture",
            model_version="1",
            intent_draft=self.frame,
        )


def _frame(*, ambiguous=False):
    return {
        "operation_hint": "plan",
        "user_goal": "安排营业时长",
        "speech_act": "request",
        "arguments": {},
        "entities": [],
        "relations": [],
        "constraints": [
            {"kind": "comparison", "variable": "hours", "operator": "ge", "value": 8},
            {"kind": "comparison", "variable": "hours", "operator": "le", "value": 8},
        ],
        "temporal_context": [],
        "coreferences": [],
        "ambiguities": ["时长含义不明确"] if ambiguous else [],
        "clarification_questions": ["请确认时长含义"] if ambiguous else [],
        "confidence": 0.9,
    }


class NlpTaskCandidateCspRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.original_store = registry._NLP_RUNTIME_STORE
        self.store = InMemoryConversationStore()
        registry._NLP_RUNTIME_STORE = self.store
        from adgi.runtime import _HANDLERS
        self.handler = _HANDLERS["nlp_task_candidate_csp_proposal"]
        self.assertIs(self.handler, registry.handlers()["nlp_task_candidate_csp_proposal"])

    def tearDown(self):
        registry._NLP_RUNTIME_STORE = self.original_store

    def _process(self, text="安排营业时长", *, ambiguous=False):
        return NLPSystem(
            provider=_Provider(_frame(ambiguous=ambiguous)),
            store=self.store,
        ).process("csp-runtime-conversation", text)

    def _payload(self, result, **overrides):
        payload = {
            "conversation_id": "csp-runtime-conversation",
            "turn_id": result["turn_id"],
            "interpretation_id": result["interpretation_id"],
            "problem_id": "store-hours-review.v1",
            "trusted_domains": {"hours": [6, 8, 10, 12]},
        }
        payload.update(overrides)
        return payload

    def test_runtime_registered_handler_builds_review_only_proposal_from_persisted_turn(self):
        result = self._process()
        proposal = self.handler(self._payload(result))
        self.assertEqual(proposal["schema"], "adgi-task-candidate-csp-proposal-v1")
        self.assertEqual(proposal["problem_spec"]["problem_id"], "store-hours-review.v1")
        self.assertEqual(proposal["problem_spec"]["constraints"], [
            {"ge": [{"var": "hours"}, 8]},
            {"le": [{"var": "hours"}, 8]},
        ])
        self.assertEqual(proposal["provenance"]["turn_id"], result["turn_id"])
        self.assertEqual(proposal["trusted_contract"]["caller_supplied"], True)
        self.assertEqual(proposal["trusted_contract"]["schema"], "adgi-csp-trusted-domain-contract-v1")
        self.assertTrue(proposal["requires_human_review"])
        self.assertTrue(proposal["requires_explicit_confirmation_before_any_action"])
        self.assertFalse(proposal["executable"])
        self.assertEqual(proposal["dispatch_authority"], "none")
        self.assertFalse(proposal["world_state_mutated"])

    def test_runtime_handler_rejects_stale_turn_after_new_user_input(self):
        old = self._process()
        self._process("补充：只考虑工作日")
        with self.assertRaisesRegex(ValueError, "stale"):
            self.handler(self._payload(old))

    def test_runtime_handler_rejects_unresolved_ambiguity(self):
        result = self._process(ambiguous=True)
        with self.assertRaisesRegex(ValueError, "clarification-free"):
            self.handler(self._payload(result))

    def test_runtime_handler_rejects_malformed_domains_and_assignment_ceiling(self):
        result = self._process()
        with self.assertRaisesRegex(ValueError, "non-empty list"):
            self.handler(self._payload(result, trusted_domains={"hours": []}))
        with self.assertRaisesRegex(ValueError, "max_assignments"):
            self.handler(self._payload(result, max_assignments=10_000_001))

    def test_runtime_handler_never_grants_dispatch_authority(self):
        result = self._process()
        proposal = self.handler(self._payload(result))
        self.assertIsNone(proposal.get("capability_id"))
        self.assertFalse(proposal["executable"])
        self.assertEqual(proposal["dispatch_authority"], "none")
        self.assertFalse(proposal["world_state_mutated"])

    def test_runtime_handler_rejects_unknown_variable_and_mixed_domain_types(self):
        result = self._process()
        with self.assertRaisesRegex(ValueError, "not declared"):
            self.handler(self._payload(result, trusted_domains={"other": [6, 8, 10]}))
        with self.assertRaisesRegex(ValueError, "one consistent primitive type"):
            self.handler(self._payload(result, trusted_domains={"hours": [6, 8.0, 10]}))

    def test_runtime_capability_schema_accepts_shape_but_compiler_owns_domain_semantics(self):
        from adgi.capability_schemas import (
            CAPABILITY_INPUT_SCHEMAS,
            validate_json_schema_subset,
        )
        payload = self._payload(self._process())
        schema = dict(CAPABILITY_INPUT_SCHEMAS["nlp_task_candidate_csp_proposal"])
        schema.pop("schema_version", None)  # Registry metadata is stripped by the runtime before JSON-schema validation.
        self.assertTrue(validate_json_schema_subset(payload, schema))
        # The capability schema intentionally validates the outer object only;
        # the domain compiler remains the authoritative homogeneous-primitive gate.
        malformed = self._payload(self._process(), trusted_domains={"hours": [6, "8"]})
        self.assertTrue(validate_json_schema_subset(malformed, schema))
        with self.assertRaisesRegex(ValueError, "one consistent primitive type"):
            self.handler(malformed)

    def test_runtime_handler_rejects_non_finite_domain_values(self):
        result = self._process()
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.handler(self._payload(result, trusted_domains={"hours": [6.0, float("inf")]}))


    def test_task_model_candidate_runtime_metadata_has_a_valid_envelope_digest(self):
        from adgi.runtime import _HANDLERS
        from adgi.task_candidate_compiler import compile_task_candidate_to_csp
        result = self._process()
        payload = {
            "conversation_id": "csp-runtime-conversation",
            "turn_id": result["turn_id"],
            "interpretation_id": result["interpretation_id"],
        }
        candidate = _HANDLERS["nlp_task_model_candidate"](payload)
        self.assertEqual(candidate["conversation_store_scope"], "process_lifetime_in_memory")
        proposal = compile_task_candidate_to_csp(
            candidate,
            problem_id="store-hours-review.v1",
            trusted_domains={"hours": [6, 8, 10, 12]},
        )
        self.assertEqual(proposal["provenance"]["candidate_digest"], candidate["candidate_digest"])

    def _trusted_contract(self):
        return {
            "schema": "adgi-trusted-domain-contract-v1",
            "contract_id": "retail-store-hours",
            "version": "2026-12",
            "variables": {
                "hours": {
                    "meaning": "营业时长",
                    "unit": "hours_per_day",
                    "source": "approved-store-policy:rev-3",
                    "domain": [6, 8, 10, 12],
                },
            },
        }

    def test_v2_runtime_compiles_with_versioned_semantic_contract_and_digest(self):
        from adgi.runtime import _HANDLERS
        result = self._process()
        payload = self._payload(result)
        payload.pop("trusted_domains")
        payload["trusted_domain_contract"] = self._trusted_contract()
        proposal = _HANDLERS["nlp_task_candidate_csp_proposal_v2"](payload)
        contract = proposal["trusted_contract"]
        self.assertEqual(contract["contract_id"], "retail-store-hours")
        self.assertEqual(contract["version"], "2026-12")
        self.assertEqual(contract["variables"]["hours"]["meaning"], "营业时长")
        self.assertEqual(contract["variables"]["hours"]["unit"], "hours_per_day")
        self.assertEqual(contract["variables"]["hours"]["domain"], [6, 8, 10, 12])
        digest_payload = {
            "schema": contract["schema"],
            "contract_id": contract["contract_id"],
            "version": contract["version"],
            "variables": contract["variables"],
        }
        expected_digest = hashlib.sha256(json.dumps(
            digest_payload, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
        self.assertEqual(contract["digest"], expected_digest)
        self.assertEqual(len(contract["digest"]), 64)
        self.assertEqual(contract["semantic_status"], "caller_asserted_not_independently_verified")
        self.assertEqual(proposal["problem_spec"]["variables"], {"hours": [6, 8, 10, 12]})
        self.assertFalse(proposal["executable"])
        self.assertEqual(proposal["dispatch_authority"], "none")

    def test_v2_runtime_rejects_missing_unit_unknown_schema_and_contract_extras(self):
        from adgi.runtime import _HANDLERS
        result = self._process()
        payload = self._payload(result)
        payload.pop("trusted_domains")
        contract = self._trusted_contract()
        del contract["variables"]["hours"]["unit"]
        payload["trusted_domain_contract"] = contract
        with self.assertRaisesRegex(ValueError, "meaning, unit, source, domain"):
            _HANDLERS["nlp_task_candidate_csp_proposal_v2"](payload)
        contract = self._trusted_contract()
        contract["schema"] = "unversioned-contract"
        payload["trusted_domain_contract"] = contract
        with self.assertRaisesRegex(ValueError, "unsupported trusted_domain_contract schema"):
            _HANDLERS["nlp_task_candidate_csp_proposal_v2"](payload)
        contract = self._trusted_contract()
        contract["unexpected"] = True
        payload["trusted_domain_contract"] = contract
        with self.assertRaisesRegex(ValueError, "exactly schema"):
            _HANDLERS["nlp_task_candidate_csp_proposal_v2"](payload)

    def test_v2_contract_rejects_untrimmed_variable_names(self):
        from adgi.runtime import _HANDLERS
        result = self._process()
        payload = self._payload(result)
        payload.pop("trusted_domains")
        contract = self._trusted_contract()
        contract["variables"][" hours "] = contract["variables"].pop("hours")
        payload["trusted_domain_contract"] = contract
        with self.assertRaisesRegex(ValueError, "trimmed strings"):
            _HANDLERS["nlp_task_candidate_csp_proposal_v2"](payload)


    def test_v2_capability_schema_requires_versioned_contract_object(self):
        from adgi.capability_schemas import CAPABILITY_INPUT_SCHEMAS, validate_json_schema_subset
        result = self._process()
        payload = self._payload(result)
        payload.pop("trusted_domains")
        payload["trusted_domain_contract"] = self._trusted_contract()
        schema = dict(CAPABILITY_INPUT_SCHEMAS["nlp_task_candidate_csp_proposal_v2"])
        schema.pop("schema_version", None)  # Registry metadata is stripped by the runtime before JSON-schema validation.
        self.assertTrue(validate_json_schema_subset(payload, schema))
        malformed = dict(payload["trusted_domain_contract"])
        malformed.pop("version")
        payload["trusted_domain_contract"] = malformed
        with self.assertRaisesRegex(ValueError, "missing required fields: version"):
            validate_json_schema_subset(payload, schema)
        malformed = dict(self._trusted_contract())
        malformed["unexpected"] = True
        payload["trusted_domain_contract"] = malformed
        with self.assertRaisesRegex(ValueError, "unknown fields: unexpected"):
            validate_json_schema_subset(payload, schema)
        payload.pop("trusted_domain_contract")
        with self.assertRaisesRegex(ValueError, "missing required fields: trusted_domain_contract"):
            validate_json_schema_subset(payload, schema)

if __name__ == "__main__":
    unittest.main()
