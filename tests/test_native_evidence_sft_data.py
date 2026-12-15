import json
import tempfile
import unittest
from pathlib import Path

import torch

from adgi.native_evidence_sft_data import (
    EvidenceSFTDataset,
    collate_evidence_sft,
    load_evidence_sft_jsonl,
    split_evidence_sft_examples,
)
from adgi.native_training import NativeTrainingConfig, train_native_transformer
from adgi.native_transformer import ByteTokenizer, NativeTransformerConfig, build_model


def row(example_id, group_id, question, *, evidence=None):
    return {
        "id": example_id,
        "group_id": group_id,
        "question": question,
        "as_of": "2026-12-15T00:00:00+00:00",
        "evidence": evidence or [],
        "target_answer": "证据不足，无法确定。",
        "review": {
            "training_authorized": True,
            "license_status": "approved",
            "license_ref": "license://approved",
            "expert_review_status": "approved",
            "independent_verification_status": "passed",
            "verification_ref": "review://verification",
            "reviewer_ref": "reviewer://expert-1",
        },
    }


def evidence(record_id, content):
    return {
        "record_id": record_id,
        "content": content,
        "source_ref": f"source://{record_id}",
        "domain": "benchmark",
        "verification_status": "verified",
        "license_status": "approved",
        "license_ref": f"license://{record_id}",
    }


class NativeEvidenceSFTDataTests(unittest.TestCase):
    def write_jsonl(self, rows):
        temp = tempfile.TemporaryDirectory()
        path = Path(temp.name) / "evidence.jsonl"
        path.write_text("\n".join(json.dumps(item, ensure_ascii=False) for item in rows), encoding="utf-8")
        self.addCleanup(temp.cleanup)
        return path

    def test_requires_training_and_license_review(self):
        bad = row("a", "g1", "问题一")
        bad["review"]["training_authorized"] = False
        with self.assertRaisesRegex(ValueError, "training_authorized"):
            load_evidence_sft_jsonl(self.write_jsonl([bad, row("b", "g2", "问题二")]))

    def test_rejects_unlicensed_evidence_record(self):
        bad = row("a", "g1", "问题一", evidence=[evidence("doc-1", "内容")])
        bad["evidence"][0]["license_status"] = "pending"
        with self.assertRaisesRegex(ValueError, "license_status"):
            load_evidence_sft_jsonl(self.write_jsonl([bad, row("b", "g2", "问题二")]))

    def test_split_prevents_scenario_question_and_evidence_leakage(self):
        examples = [
            row("a1", "family-a", "问题甲", evidence=[evidence("doc-a", "内容甲")]),
            row("a2", "family-a", "问题甲的改写", evidence=[evidence("doc-a2", "内容甲二")]),
            row("b1", "family-b", "问题乙", evidence=[evidence("doc-b", "内容乙")]),
            row("c1", "family-c", "问题丙", evidence=[evidence("doc-c", "内容丙")]),
        ]
        loaded = load_evidence_sft_jsonl(self.write_jsonl(examples))
        train, validation = split_evidence_sft_examples(loaded, validation_fraction=0.25, seed=7)
        self.assertTrue(train)
        self.assertTrue(validation)
        train_groups = {x.group_id for x in train}
        val_groups = {x.group_id for x in validation}
        self.assertFalse(train_groups & val_groups)

    def test_rejects_same_evidence_across_different_declared_groups(self):
        examples = [
            row("a", "family-a", "问题甲", evidence=[evidence("shared-doc", "共享事实")]),
            row("b", "family-b", "问题乙", evidence=[evidence("shared-doc", "共享事实")]),
            row("c", "family-c", "问题丙", evidence=[evidence("doc-c", "独立事实")]),
        ]
        loaded = load_evidence_sft_jsonl(self.write_jsonl(examples))
        train, validation = split_evidence_sft_examples(loaded, validation_fraction=0.5, seed=3)
        keys = lambda xs: {(e.record_id, e.content) for x in xs for e in x.evidence}
        self.assertFalse(keys(train) & keys(validation))


    def test_split_prevents_unicode_compatibility_question_leakage(self):
        examples = [
            row("a", "family-a", "ＡＤＧＩ evidence retrieval"),
            row("b", "family-b", "ADGI evidence retrieval"),
            row("c", "family-c", "A different scenario"),
        ]
        loaded = load_evidence_sft_jsonl(self.write_jsonl(examples))
        train, validation = split_evidence_sft_examples(
            loaded, validation_fraction=0.5, seed=3
        )
        train_ids = {item.example_id for item in train}
        validation_ids = {item.example_id for item in validation}
        self.assertFalse(("a" in train_ids and "b" in validation_ids)
                         or ("b" in train_ids and "a" in validation_ids))

    def test_split_prevents_same_source_reference_leakage(self):
        first = evidence("doc-a", "第一份摘录")
        second = evidence("doc-b", "另一份摘录")
        second["source_ref"] = first["source_ref"]
        examples = [
            row("a", "family-a", "问题甲", evidence=[first]),
            row("b", "family-b", "问题乙", evidence=[second]),
            row("c", "family-c", "问题丙", evidence=[evidence("doc-c", "独立来源")]),
        ]
        loaded = load_evidence_sft_jsonl(self.write_jsonl(examples))
        train, validation = split_evidence_sft_examples(loaded, validation_fraction=0.5, seed=3)
        source_refs = lambda xs: {e.source_ref for item in xs for e in item.evidence}
        self.assertFalse(source_refs(train) & source_refs(validation))

    def test_evidence_tokens_are_separate_from_answer_loss(self):
        examples = load_evidence_sft_jsonl(self.write_jsonl([
            row("a", "g1", "问题甲", evidence=[evidence("doc-a", "甲事实")]),
        ]))
        dataset = EvidenceSFTDataset(examples, tokenizer=ByteTokenizer(), max_seq_len=1024)
        sample = dataset[0]
        first_target = int(torch.nonzero(sample["labels"] != -100)[0].item())
        self.assertTrue(torch.all(sample["labels"][:first_target] == -100))
        self.assertEqual(int(sample["labels"][-1]), ByteTokenizer.EOS)
        context_text = ByteTokenizer().decode(sample["context_input_ids"].tolist())
        self.assertIn("甲事实", context_text)
        self.assertEqual(sample["context_attention_mask"].numel(), sample["context_input_ids"].numel())

    def test_no_evidence_is_an_explicit_untrusted_context_item(self):
        examples = load_evidence_sft_jsonl(self.write_jsonl([
            row("a", "g1", "问题甲"),
        ]))
        dataset = EvidenceSFTDataset(examples, tokenizer=ByteTokenizer(), max_seq_len=1024)
        batch = collate_evidence_sft([dataset[0]])
        self.assertGreater(int(batch["context_attention_mask"].sum()), 0)
        context_text = ByteTokenizer().decode(batch["context_input_ids"][0].tolist())
        self.assertIn("No evidence was supplied", context_text)

    def test_real_native_optimizer_step_consumes_evidence_context(self):
        examples = load_evidence_sft_jsonl(self.write_jsonl([
            row("a", "g1", "问题甲", evidence=[evidence("doc-a", "甲事实")]),
        ]))
        dataset = EvidenceSFTDataset(examples, tokenizer=ByteTokenizer(), max_seq_len=1024)
        batch = collate_evidence_sft([dataset[0]])
        model = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=1024, dropout=0.0,
        ))
        before = {key: value.detach().clone() for key, value in model.state_dict().items()}
        result = train_native_transformer(
            model, [batch],
            config=NativeTrainingConfig(epochs=1, learning_rate=1e-3, seed=17),
        )
        self.assertEqual(result["global_step"], 1)
        self.assertTrue(any(not torch.equal(before[k], v) for k, v in model.state_dict().items()))

    def test_evidence_context_changes_native_answer_token_logits(self):
        examples = load_evidence_sft_jsonl(self.write_jsonl([
            row("a", "g1", "问题甲", evidence=[evidence("doc-a", "甲事实")]),
        ]))
        dataset = EvidenceSFTDataset(examples, tokenizer=ByteTokenizer(), max_seq_len=1024)
        batch = collate_evidence_sft([dataset[0]])
        model = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=1024, dropout=0.0,
        ))
        model.eval()
        with torch.no_grad():
            conditioned = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                context_input_ids=batch["context_input_ids"],
                context_type_ids=batch["context_type_ids"],
                context_attention_mask=batch["context_attention_mask"],
            )["logits"]
            unconditioned = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            )["logits"]
        offset = batch["context_input_ids"].shape[1]
        conditioned_text_logits = conditioned[:, offset:, :]
        self.assertEqual(conditioned_text_logits.shape, unconditioned.shape)
        self.assertFalse(torch.allclose(conditioned_text_logits, unconditioned))

    def test_model_forward_accepts_empty_evidence_prefix(self):
        examples = load_evidence_sft_jsonl(self.write_jsonl([
            row("a", "g1", "问题甲"),
        ]))
        dataset = EvidenceSFTDataset(examples, tokenizer=ByteTokenizer(), max_seq_len=1024)
        batch = collate_evidence_sft([dataset[0]])
        model = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=1024, dropout=0.0,
        ))
        output = model(**batch)
        self.assertTrue(torch.isfinite(output["loss"]))

if __name__ == "__main__":
    unittest.main()
