import json
import unittest

try:
    import torch
except ImportError:
    torch = None

from adgi.native_retrieval import (
    PLAN_SCHEMA,
    RetrievalPlan,
    execute_retrieval_plan,
    parse_retrieval_plan,
    propose_retrieval_plan,
    retrieval_plan_prompt,
    build_retrieval_plan_dataloaders,
)
from adgi.native_transformer import ByteTokenizer, NativeTransformerConfig, build_model


def payload(**updates):
    value = {
        "schema": PLAN_SCHEMA,
        "action": "retrieve",
        "query": "current leave policy",
        "domain": "hr",
        "knowledge_kind": "versioned_fact",
        "entities": ["annual leave"],
        "max_results": 4,
        "reason": "The answer depends on a current policy version.",
    }
    value.update(updates)
    return value


class NativeRetrievalPlanTests(unittest.TestCase):
    def test_strict_plan_parser_accepts_only_supported_contract(self):
        plan = parse_retrieval_plan(json.dumps(payload()))
        self.assertEqual(plan.action, "retrieve")
        self.assertEqual(plan.entities, ("annual leave",))
        self.assertEqual(plan.max_results, 4)

    def test_parser_rejects_malformed_extra_authority_and_unsafe_limits(self):
        with self.assertRaises(ValueError):
            parse_retrieval_plan("Here is a plan: " + json.dumps(payload()))
        with self.assertRaisesRegex(ValueError, "unsupported fields"):
            parse_retrieval_plan(json.dumps(payload(authorization="granted")))
        with self.assertRaisesRegex(ValueError, "max_results"):
            parse_retrieval_plan(json.dumps(payload(max_results=1000)))
        with self.assertRaisesRegex(ValueError, "knowledge_kind"):
            parse_retrieval_plan(json.dumps(payload(knowledge_kind="secret")))

    def test_non_retrieval_actions_cannot_smuggle_query_fields(self):
        plan = parse_retrieval_plan(json.dumps({
            "schema": PLAN_SCHEMA, "action": "no_retrieval", "reason": "Known from context."
        }))
        self.assertEqual(plan.action, "no_retrieval")
        with self.assertRaises(ValueError):
            parse_retrieval_plan(json.dumps({
                "schema": PLAN_SCHEMA, "action": "clarify",
                "query": "smuggled query", "reason": "Need clarification."
            }))

    def test_provider_is_called_only_for_retrieve_and_receives_trusted_scope(self):
        calls = []
        def provider(**kwargs):
            calls.append(kwargs)
            return [{"id": "evidence-1"}]
        plan = RetrievalPlan(
            action="retrieve", query="policy", domain="hr",
            knowledge_kind="versioned_fact", entities=("leave",), max_results=3,
        )
        result = execute_retrieval_plan(
            plan, provider, trusted_scope={"tenant": "tenant-1", "subject": "hr-admin"}
        )
        self.assertEqual(result, [{"id": "evidence-1"}])
        self.assertEqual(calls[0]["trusted_scope"]["tenant"], "tenant-1")
        self.assertTrue(calls[0]["authorization_required"])
        self.assertEqual(calls[0]["limit"], 3)
        self.assertEqual(execute_retrieval_plan(
            RetrievalPlan(action="no_retrieval"), provider,
            trusted_scope={"tenant": "tenant-1"},
        ), [])
        self.assertEqual(len(calls), 1)

    def test_provider_requires_caller_scope_and_valid_result_shape(self):
        plan = RetrievalPlan(
            action="retrieve", query="x", domain="d", knowledge_kind="principle"
        )
        with self.assertRaises(PermissionError):
            execute_retrieval_plan(plan, lambda **kwargs: [], trusted_scope={})
        with self.assertRaises(TypeError):
            execute_retrieval_plan(
                plan, lambda **kwargs: {"not": "a list"},
                trusted_scope={"tenant": "tenant-1"},
            )

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_native_model_generation_is_parsed_as_a_retrieval_proposal(self):
        tokenizer = ByteTokenizer()
        target = json.dumps(payload(), ensure_ascii=False, separators=(",", ":"))
        class StubModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(1))
                self.config = type("Config", (), {"max_seq_len": 4096})()
            def generate(self, input_ids, **kwargs):
                suffix = torch.tensor([tokenizer.encode(target, add_bos=False)], device=input_ids.device)
                return torch.cat((input_ids, suffix), dim=1)
        plan = propose_retrieval_plan(StubModel(), "What is the current annual leave policy?")
        self.assertEqual(plan.query, "current leave policy")

    @unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
    def test_supervised_dataset_masks_prompt_and_builds_leakage_safe_splits(self):
        examples = []
        for i in range(8):
            examples.append({
                "user_request": f"Need current policy fact number {i}",
                "target_plan": payload(query=f"policy query {i}"),
                "split_family_id": f"family-{i}",
                "source_ref": f"reviewed-label:{i}",
                "license_status": "cc0",
                "license_ref": "https://example.org/adgi-original-cc0",
                "review_status": "approved",
                "verification_status": "passed",
                "training_approved": True,
            })
        # A near-duplicate request and same family must stay with its source example.
        examples.append({
            "user_request": "Need current policy fact number 0",
            "target_plan": payload(query="policy query 0"),
            "split_family_id": "family-0",
            "source_ref": "reviewed-label:0",
            "license_status": "cc0",
            "license_ref": "https://example.org/adgi-original-cc0",
            "review_status": "approved",
            "verification_status": "passed",
            "training_approved": True,
        })
        with self.assertRaises(PermissionError):
            build_retrieval_plan_dataloaders(
                examples, batch_size=2, max_seq_len=2048, validation_fraction=0.2,
                test_fraction=0.2, seed=13,
            )
        for fake_authorization in ("false", 1, object()):
            with self.assertRaises(PermissionError):
                build_retrieval_plan_dataloaders(
                    examples, batch_size=2, max_seq_len=2048, validation_fraction=0.2,
                    test_fraction=0.2, seed=13, authorize_training=fake_authorization,
                )
        with self.assertRaises(TypeError):
            build_retrieval_plan_dataloaders(
                examples, batch_size=2.5, max_seq_len=2048, validation_fraction=0.2,
                test_fraction=0.2, seed=13, authorize_training=True,
            )
        with self.assertRaisesRegex(ValueError, "finite"):
            build_retrieval_plan_dataloaders(
                examples, batch_size=2, max_seq_len=2048, validation_fraction=float("nan"),
                test_fraction=0.2, seed=13, authorize_training=True,
            )
        train, validation, sealed_test, manifest = build_retrieval_plan_dataloaders(
            examples, batch_size=2, max_seq_len=2048, validation_fraction=0.2,
            test_fraction=0.2, seed=13, authorize_training=True,
        )
        self.assertEqual(manifest["example_count"], 9)
        self.assertEqual(
            manifest["train_count"] + manifest["validation_count"] + manifest["sealed_test_count"],
            9,
        )
        train_batch = next(iter(train))
        self.assertTrue(torch.all(train_batch["labels"][:, 0] == -100))
        self.assertTrue(torch.any(train_batch["labels"] != -100))
        self.assertEqual(train_batch["attention_mask"].shape, train_batch["input_ids"].shape)
        model = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4, n_kv_heads=2,
            d_ff=64, max_seq_len=2048, dropout=0.0,
        ))
        output = model(**train_batch)
        self.assertTrue(torch.isfinite(output["loss"]).item())
        self.assertGreater(manifest["sealed_test_count"], 0)
        self.assertTrue(manifest["training_authorized_by_caller"])
        self.assertTrue(manifest["license_evidence"])
        self.assertFalse(set(manifest["train_family_hashes"]) & set(manifest["validation_family_hashes"]))
        self.assertFalse(set(manifest["train_family_hashes"]) & set(manifest["sealed_test_family_hashes"]))
        self.assertFalse(set(manifest["validation_family_hashes"]) & set(manifest["sealed_test_family_hashes"]))
        invalid_family = dict(examples[0])
        invalid_family["split_family_id"] = ""
        with self.assertRaisesRegex(ValueError, "split_family_id"):
            build_retrieval_plan_dataloaders(
                [invalid_family] + examples[1:],
                batch_size=2, max_seq_len=2048, validation_fraction=0.2,
                test_fraction=0.2, seed=13, authorize_training=True,
            )

    def test_prompt_contract_explicitly_denies_authority(self):
        prompt = retrieval_plan_prompt("Find the latest policy.")
        self.assertIn("never grants permission", prompt)
        self.assertIn("no_retrieval", prompt)


if __name__ == "__main__":
    unittest.main()
