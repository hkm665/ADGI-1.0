import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import torch

from adgi.native_sft_data import (
    SemanticSFTDataset,
    collate_semantic_sft,
    load_semantic_sft_jsonl,
    split_semantic_sft_examples,
    validate_semantic_sft_authorization,
)
from adgi.native_training import NativeTrainingConfig, train_native_transformer
from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.native_tokenizer import ByteBPETokenizer
from scripts.train_native_semantic_sft import seed_training_rng


def record(example_id, group_id, text):
    return {
        "id": example_id,
        "group_id": group_id,
        "text": text,
        "context": {"recent_turns": []},
        "target": {
            "operation_hint": "查询",
            "arguments": {"employee_id": "E-100"},
            "speech_act": "request",
        },
    }


class NativeSemanticSFTDataTests(unittest.TestCase):
    def write_jsonl(self, records):
        temp = tempfile.TemporaryDirectory()
        path = Path(temp.name) / "semantic.jsonl"
        path.write_text(
            "\n".join(json.dumps(item, ensure_ascii=False) for item in records),
            encoding="utf-8",
        )
        self.addCleanup(temp.cleanup)
        return path

    def test_loads_validated_semantic_frames(self):
        path = self.write_jsonl([
            record("a", "department-query", "查询员工 E-100 的部门"),
            record("b", "correction", "不对，他现在属于市场部"),
        ])
        examples = load_semantic_sft_jsonl(path)
        self.assertEqual(len(examples), 2)
        self.assertEqual(examples[0].target["arguments"]["employee_id"], "E-100")
        self.assertEqual(examples[0].target["discourse_updates"], [])
        self.assertNotIn("requires_adgi_resolution", examples[0].target)

    def test_preserves_annotated_discourse_updates_in_training_target(self):
        item = record("a", "correction", "不是财务部，是销售部")
        item["target"]["discourse_updates"] = [{
            "update_type": "correct",
            "status": "resolved",
            "target_turn_id": "turn-previous",
            "target_field": "department",
            "previous_value": "finance",
            "new_value": "sales",
            "scope": "department only",
            "rationale": "explicit user correction",
        }]
        examples = load_semantic_sft_jsonl(self.write_jsonl([
            item, record("b", "query", "查询员工部门")
        ]))
        self.assertEqual(examples[0].target["discourse_updates"][0]["target_turn_id"],
                         "turn-previous")
        self.assertEqual(examples[0].target["discourse_updates"][0]["new_value"], "sales")

    def test_rejects_execution_authority_in_training_target(self):
        bad = record("a", "g1", "删除员工")
        bad["target"]["capability_id"] = "delete_employee"
        with self.assertRaisesRegex(ValueError, "invalid semantic target"):
            load_semantic_sft_jsonl(self.write_jsonl([bad, record("b", "g2", "查询员工")]))

    def test_normalizes_semantic_frame_contract_errors(self):
        bad = record("a", "g1", "查询员工")
        bad["target"]["speech_act"] = "execute"
        with self.assertRaisesRegex(ValueError, "invalid semantic target"):
            load_semantic_sft_jsonl(self.write_jsonl([bad, record("b", "g2", "查询员工乙")]))

    def test_split_keeps_entire_scenario_groups_together(self):
        examples = [
            record("a1", "group-a", "查询员工甲"),
            record("a2", "group-a", "帮我查甲的部门"),
            record("b1", "group-b", "查询员工乙"),
            record("c1", "group-c", "员工丙在哪个部门"),
            record("d1", "group-d", "查一下丁"),
        ]
        loaded = load_semantic_sft_jsonl(self.write_jsonl(examples))
        train, validation = split_semantic_sft_examples(
            loaded, validation_fraction=0.25, seed=7
        )
        train_groups = {item.group_id for item in train}
        validation_groups = {item.group_id for item in validation}
        self.assertTrue(train)
        self.assertTrue(validation)
        self.assertFalse(train_groups & validation_groups)
        self.assertEqual(len(train) + len(validation), len(loaded))

    def test_sft_model_initialization_is_reproducible_from_seed(self):
        config = NativeTransformerConfig(
            d_model=32, n_layers=1, n_heads=4, n_kv_heads=2,
            d_ff=64, max_seq_len=64,
        )
        seed_training_rng(1234)
        first = build_model(config)
        first_state = {key: value.detach().clone() for key, value in first.state_dict().items()}
        seed_training_rng(1234)
        second = build_model(config)
        for key, value in second.state_dict().items():
            self.assertTrue(torch.equal(first_state[key], value), key)

    def test_sft_loss_masks_prompt_and_learns_only_semantic_target(self):
        examples = load_semantic_sft_jsonl(self.write_jsonl([
            record("a", "g1", "查询员工 E-100 的部门"),
        ]))
        dataset = SemanticSFTDataset(examples, max_seq_len=1024)
        row = dataset[0]
        first_target = int(torch.nonzero(row["labels"] != -100)[0].item())
        self.assertGreater(first_target, 1)
        self.assertTrue(torch.all(row["labels"][:first_target] == -100))
        self.assertTrue(torch.equal(
            row["labels"][first_target:],
            row["input_ids"][first_target:],
        ))
        self.assertEqual(int(row["input_ids"][-1]), 2)  # EOS is supervised.

    def test_semantic_sft_accepts_checkpointed_bpe_tokenizer(self):
        examples = load_semantic_sft_jsonl(self.write_jsonl([
            record("a", "g1", "查询员工 E-100 的部门"),
            record("b", "g2", "查询员工 E-200 的部门"),
        ]))
        tokenizer = ByteBPETokenizer.train(
            [item.text for item in examples] * 4,
            vocab_size=320,
        )
        dataset = SemanticSFTDataset(
            examples, tokenizer=tokenizer, max_seq_len=1024
        )
        self.assertEqual(len(dataset), 2)
        self.assertTrue(torch.all(dataset[0]["labels"][:10] == -100))
        self.assertEqual(tokenizer.decode(dataset[0]["input_ids"].tolist())[-1], "}")

    def test_collator_masks_padding_and_preserves_target_masks(self):
        examples = load_semantic_sft_jsonl(self.write_jsonl([
            record("a", "g1", "查甲"),
            record("b", "g2", "查询员工 E-100 的当前部门"),
        ]))
        dataset = SemanticSFTDataset(examples, max_seq_len=1024)
        batch = collate_semantic_sft([dataset[0], dataset[1]])
        self.assertEqual(batch["input_ids"].shape, batch["labels"].shape)
        self.assertEqual(batch["input_ids"].shape, batch["attention_mask"].shape)
        padding = batch["attention_mask"] == 0
        self.assertTrue(torch.all(batch["labels"][padding] == -100))
        self.assertTrue(torch.all(batch["input_ids"][padding] == 0))

    def test_semantic_sft_runs_through_native_transformer_training_loop(self):
        examples = load_semantic_sft_jsonl(self.write_jsonl([
            record("a", "g1", "查询员工甲的部门"),
            record("b", "g2", "查一下员工乙"),
            record("c", "g3", "员工丙在哪个部门"),
            record("d", "g4", "帮我查询丁的部门"),
        ]))
        train, validation = split_semantic_sft_examples(
            examples, validation_fraction=0.25, seed=3
        )
        train_data = SemanticSFTDataset(train, max_seq_len=1024)
        validation_data = SemanticSFTDataset(validation, max_seq_len=1024)
        train_batches = [
            collate_semantic_sft([train_data[index]])
            for index in range(len(train_data))
        ]
        validation_batches = [
            collate_semantic_sft([validation_data[index]])
            for index in range(len(validation_data))
        ]
        model = build_model(NativeTransformerConfig(
            d_model=32, n_layers=1, n_heads=4, n_kv_heads=2,
            d_ff=64, max_seq_len=1024,
        ))
        result = train_native_transformer(
            model, train_batches,
            config=NativeTrainingConfig(epochs=1, learning_rate=1e-4, seed=11),
            validation_batches=validation_batches,
        )
        self.assertEqual(result["global_step"], len(train_batches))
        self.assertTrue(torch.isfinite(torch.tensor(result["history"][0]["train_loss"])))
        self.assertTrue(torch.isfinite(torch.tensor(
            result["history"][0]["validation"]["loss"]
        )))
    def test_requires_multiple_scenario_groups_for_holdout(self):
        examples = load_semantic_sft_jsonl(self.write_jsonl([
            record("a", "same-group", "查询员工甲"),
            record("b", "same-group", "查一下甲的部门"),
        ]))
        with self.assertRaisesRegex(ValueError, "independent scenario groups"):
            split_semantic_sft_examples(examples)




class NativeSFTAuthorizationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data = self.root / "train.jsonl"
        self.data.write_text('{"id":"a"}\\n', encoding="utf-8")
        self.digest = hashlib.sha256(self.data.read_bytes()).hexdigest()
        self.manifest = self.root / "manifest.json"

    def tearDown(self):
        self.temp.cleanup()

    def write_manifest(self, value):
        self.manifest.write_text(json.dumps(value), encoding="utf-8")

    def test_synthetic_smoke_requires_explicit_opt_in_and_is_never_deployment_eligible(self):
        self.write_manifest({
            "schema_version": "adgi-native-semantic-sft-corpus-v2",
            "label_provenance": "synthetic_templates_not_human_annotated",
            "purpose": "pipeline and bounded semantic-frame task smoke data only",
            "files": {"train.jsonl": {"sha256": self.digest}},
        })
        with self.assertRaisesRegex(ValueError, "choose exactly one authorization mode"):
            validate_semantic_sft_authorization(self.data, data_sha256=self.digest, manifest_path=self.manifest)
        result = validate_semantic_sft_authorization(
            self.data, data_sha256=self.digest, manifest_path=self.manifest,
            allow_synthetic_smoke=True,
        )
        self.assertEqual(result["mode"], "synthetic_smoke_only")
        self.assertFalse(result["training_authorized_for_capability_claim"])
        self.assertFalse(result["deployment_eligible"])

    def test_rejects_manifest_digest_mismatch(self):
        self.write_manifest({
            "schema_version": "adgi-native-semantic-sft-corpus-v2",
            "label_provenance": "synthetic_templates_not_human_annotated",
            "purpose": "pipeline and bounded semantic-frame task smoke data only",
            "files": {"train.jsonl": {"sha256": "0" * 64}},
        })
        with self.assertRaisesRegex(ValueError, "digest does not match"):
            validate_semantic_sft_authorization(
                self.data, data_sha256=self.digest, manifest_path=self.manifest,
                allow_synthetic_smoke=True,
            )

    def test_reviewed_training_requires_all_independent_provenance_gates(self):
        value = {
            "schema_version": "adgi-semantic-sft-authorization-v1",
            "files": {"train.jsonl": {"sha256": self.digest}},
            "authorization_status": "approved_for_training",
            "label_provenance": "human_adjudicated",
            "annotator_count": 2,
            "dataset_version": "v1",
            "training_scope": "Chinese semantic frames",
            "source_records": [{"source_ref": "corpus://source", "license_ref": "license://approved", "license_status": "approved"}],
            "expert_review": {"status": "passed", "review_ref": "review://expert"},
            "independent_verification": {"status": "passed", "review_ref": "review://independent"},
            "authorization_ref": "approval://training",
        }
        self.write_manifest(value)
        result = validate_semantic_sft_authorization(
            self.data, data_sha256=self.digest, manifest_path=self.manifest,
            authorize_reviewed_data=True,
        )
        self.assertEqual(result["mode"], "reviewed_training")
        self.assertTrue(result["training_authorized_for_capability_claim"])
        self.assertFalse(result["deployment_eligible"])
        value["independent_verification"]["status"] = "pending"
        self.write_manifest(value)
        with self.assertRaisesRegex(ValueError, "independent_verification"):
            validate_semantic_sft_authorization(
                self.data, data_sha256=self.digest, manifest_path=self.manifest,
                authorize_reviewed_data=True,
            )

    def test_reviewed_mode_rejects_synthetic_label_provenance(self):
        self.write_manifest({
            "schema_version": "adgi-semantic-sft-authorization-v1",
            "files": {"train.jsonl": {"sha256": self.digest}},
            "authorization_status": "approved_for_training",
            "label_provenance": "synthetic_templates_not_human_annotated",
        })
        with self.assertRaisesRegex(ValueError, "human_adjudicated"):
            validate_semantic_sft_authorization(
                self.data, data_sha256=self.digest, manifest_path=self.manifest,
                authorize_reviewed_data=True,
            )

if __name__ == "__main__":
    unittest.main()
