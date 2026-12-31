import tempfile
import unittest

import torch
from pathlib import Path

from adgi.native_language_provider import NativeLanguageProviderError, NativeTransformerLanguageProvider
from adgi.native_tokenizer import ByteBPETokenizer
from adgi.native_training import save_native_checkpoint
from adgi.native_transformer import NativeTransformerConfig, build_model


class ByteBPETokenizerTests(unittest.TestCase):
    def test_round_trip_chinese_and_json_and_reduces_repeated_text_length(self):
        corpus = [
            "查询员工当前部门",
            "查询员工历史部门",
            "员工当前部门是什么",
            '{"operation_hint":"查询","arguments":{"employee_id":"E-100"}}',
        ] * 4
        tokenizer = ByteBPETokenizer.train(corpus, vocab_size=400)
        text = "查询员工当前部门 E-100"
        encoded = tokenizer.encode(text)
        self.assertEqual(tokenizer.decode(encoded), text)
        byte_length = len(text.encode("utf-8")) + 1
        self.assertLess(len(encoded), byte_length)
        self.assertGreater(tokenizer.vocab_size, 260)

    def test_training_without_vocab_cap_stops_by_min_frequency(self):
        tokenizer = ByteBPETokenizer.train(["open vocabulary growth", "open vocabulary growth"] * 4)
        self.assertGreater(tokenizer.vocab_size, ByteBPETokenizer.BASE_VOCAB_SIZE)
        text = "open vocabulary growth — 新词与 emoji 🙂"
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)
    def test_training_is_deterministic_and_metadata_round_trips(self):
        corpus = ["员工部门查询", "员工部门调整", "查询员工部门"] * 3
        first = ByteBPETokenizer.train(corpus, vocab_size=350)
        second = ByteBPETokenizer.train(corpus, vocab_size=350)
        self.assertEqual(first.to_metadata(), second.to_metadata())
        restored = ByteBPETokenizer.from_metadata(first.to_metadata())
        self.assertEqual(
            restored.encode("员工部门查询"),
            first.encode("员工部门查询"),
        )

    def test_tokenizer_rejects_non_integer_and_ambiguous_inputs(self):
        tokenizer = ByteBPETokenizer.train(["short text"] * 3, vocab_size=270)
        with self.assertRaises(TypeError):
            ByteBPETokenizer.train(["text"], vocab_size=260.5)
        with self.assertRaises(TypeError):
            ByteBPETokenizer.train(["text"], min_frequency=True)
        with self.assertRaises(TypeError):
            ByteBPETokenizer.train("not a document iterable")
        with self.assertRaises(TypeError):
            tokenizer.encode("text", add_bos=1)
        with self.assertRaises(TypeError):
            tokenizer.decode([4.5])
        with self.assertRaises(TypeError):
            tokenizer.decode([True])
        with self.assertRaises(ValueError):
            ByteBPETokenizer([[4, 5], [4, 5]])
        metadata = tokenizer.to_metadata()
        metadata["vocab_size"] = float(metadata["vocab_size"])
        with self.assertRaises(TypeError):
            ByteBPETokenizer.from_metadata(metadata)

    def test_rejects_invalid_merge_and_inconsistent_metadata(self):
        with self.assertRaisesRegex(ValueError, "unavailable token"):
            ByteBPETokenizer([[260, 4]])
        tokenizer = ByteBPETokenizer.train(["重复文本重复文本"] * 4, vocab_size=280)
        metadata = tokenizer.to_metadata()
        metadata["vocab_size"] += 1
        with self.assertRaisesRegex(ValueError, "does not match"):
            ByteBPETokenizer.from_metadata(metadata)

    def test_append_only_extension_preserves_all_existing_ids_and_meanings(self):
        base = ByteBPETokenizer.train(["alpha beta alpha", "alpha beta gamma"] * 3, vocab_size=275)
        old_fingerprint = base.fingerprint
        old_pieces = [base.decode([token_id]) for token_id in range(base.vocab_size)]
        extended = base.extend(["novel phrase novel phrase", "novel phrase grows"] * 5, max_new_tokens=12)
        self.assertGreaterEqual(extended.vocab_size, base.vocab_size)
        self.assertEqual(extended.parent_fingerprint, old_fingerprint)
        for token_id, old_piece in enumerate(old_pieces):
            self.assertEqual(extended.decode([token_id]), old_piece)
        self.assertEqual(base.vocab_size, len(old_pieces))
        if extended.vocab_size > base.vocab_size:
            self.assertEqual(extended.merges[:len(base.merges)], base.merges)
        restored = ByteBPETokenizer.from_metadata(extended.to_metadata())
        self.assertEqual(restored.fingerprint, extended.fingerprint)
        self.assertEqual(restored.parent_fingerprint, old_fingerprint)
        self.assertEqual(restored.decode(restored.encode("novel phrase grows")), "novel phrase grows")

    def test_extension_is_deterministic_and_rejects_invalid_growth_limits(self):
        base = ByteBPETokenizer()
        corpus = ["扩展词表测试", "扩展词表测试", "新的表达"]
        first = base.extend(corpus, max_new_tokens=20)
        second = base.extend(corpus, max_new_tokens=20)
        self.assertEqual(first.to_metadata(), second.to_metadata())
        self.assertIs(base.extend(corpus, max_new_tokens=0), base)
        with self.assertRaises(ValueError):
            base.extend(corpus, max_new_tokens=-1)
        with self.assertRaises(TypeError):
            base.extend(corpus, max_new_tokens=True)
        with self.assertRaises(TypeError):
            base.extend("not a document iterable")

    def test_tokenizer_snapshots_are_read_only_at_public_boundaries(self):
        tokenizer = ByteBPETokenizer.train(["immutable snapshot"] * 4, vocab_size=270)
        with self.assertRaises(AttributeError):
            tokenizer.vocab_size = tokenizer.vocab_size + 1
        with self.assertRaises(AttributeError):
            tokenizer.parent_fingerprint = "tampered"
        with self.assertRaises(AttributeError):
            tokenizer.merges = ()
        with self.assertRaises(TypeError):
            tokenizer.merges[0] = (4, 5)
        with self.assertRaises(AttributeError):
            tokenizer.extra_field = True

    def test_full_generation_lineage_verifies_oldest_to_newest(self):
        generation_0 = ByteBPETokenizer()
        generation_1 = generation_0.extend(["generation one repeated text"] * 5, max_new_tokens=8)
        generation_2 = generation_1.extend(["generation two adds another phrase"] * 5, max_new_tokens=8)
        self.assertEqual(generation_1.lineage_fingerprints, (generation_0.fingerprint,))
        self.assertEqual(
            generation_2.lineage_fingerprints,
            (generation_0.fingerprint, generation_1.fingerprint),
        )
        self.assertTrue(generation_1.verify_lineage([generation_0]))
        self.assertTrue(generation_2.verify_lineage([generation_0, generation_1]))
        restored = ByteBPETokenizer.from_metadata(generation_2.to_metadata())
        self.assertEqual(restored.fingerprint, generation_2.fingerprint)
        self.assertTrue(restored.verify_lineage([generation_0, generation_1]))
        with self.assertRaisesRegex(ValueError, "ancestor chain is not contiguous"):
            generation_2.verify_lineage([generation_0, generation_0])
        with self.assertRaisesRegex(ValueError, "ancestor count"):
            generation_2.verify_lineage([generation_1])

    def test_lineage_metadata_tampering_is_detected(self):
        base = ByteBPETokenizer()
        child = base.extend(["lineage tampering detection"] * 5, max_new_tokens=8)
        metadata = child.to_metadata()
        metadata["lineage_fingerprints"][0] = "0" * 64
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            ByteBPETokenizer.from_metadata(metadata)

    def test_legacy_parent_only_snapshot_remains_loadable_but_not_claimed_as_full_lineage(self):
        base = ByteBPETokenizer()
        original_child = base.extend(["legacy snapshot compatibility"] * 5, max_new_tokens=8)
        legacy_child = ByteBPETokenizer(
            original_child.merges, parent_fingerprint=base.fingerprint
        )
        restored = ByteBPETokenizer.from_metadata(legacy_child.to_metadata())
        self.assertEqual(restored.fingerprint, legacy_child.fingerprint)
        with self.assertRaisesRegex(ValueError, "legacy tokenizer snapshot"):
            restored.verify_lineage([base])
        next_generation = restored.extend(["next generation extension"] * 5, max_new_tokens=8)
        self.assertTrue(next_generation.verify_lineage([restored]))

    def test_metadata_fingerprint_detects_merge_tampering(self):
        tokenizer = ByteBPETokenizer.train(["repeat repeat"] * 4, vocab_size=270)
        metadata = tokenizer.to_metadata()
        metadata["merges"][0] = [4, 6]
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            ByteBPETokenizer.from_metadata(metadata)
        extended = tokenizer.extend(["new lineage token", "new lineage token"] * 3)
        lineage_metadata = extended.to_metadata()
        lineage_metadata["parent_fingerprint"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            ByteBPETokenizer.from_metadata(lineage_metadata)
    def test_model_vocab_resize_preserves_tied_embedding_rows(self):
        model = build_model(NativeTransformerConfig(
            vocab_size=270, d_model=32, n_layers=1, n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=32,
        ))
        old_weight = model.token_embedding.weight.detach().clone()
        model.resize_token_embeddings(285)
        self.assertEqual(model.config.vocab_size, 285)
        self.assertIs(model.token_embedding.weight, model.lm_head.weight)
        self.assertTrue(torch.equal(model.token_embedding.weight[:270], old_weight))
        self.assertEqual(tuple(model.token_embedding.weight.shape), (285, 32))
        with self.assertRaises(ValueError):
            model.resize_token_embeddings(269)

    def test_model_vocab_resize_migrates_optimizer_parameter_and_moments(self):
        model = build_model(NativeTransformerConfig(
            vocab_size=270, d_model=32, n_layers=1, n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=32,
        ))
        optimizer = torch.optim.Adam(model.parameters())
        old_parameter = model.token_embedding.weight
        optimizer.state[old_parameter] = {
            "step": torch.tensor(3.0),
            "exp_avg": torch.ones_like(old_parameter),
            "exp_avg_sq": torch.full_like(old_parameter, 2.0),
        }
        model.resize_token_embeddings(280, optimizer=optimizer)
        new_parameter = model.token_embedding.weight
        self.assertTrue(any(parameter is new_parameter for group in optimizer.param_groups for parameter in group["params"]))
        self.assertNotIn(old_parameter, optimizer.state)
        self.assertEqual(tuple(optimizer.state[new_parameter]["exp_avg"].shape), (280, 32))
        self.assertTrue(torch.equal(optimizer.state[new_parameter]["exp_avg"][:270], torch.ones_like(old_parameter)))
        self.assertEqual(float(optimizer.state[new_parameter]["exp_avg"][270:].abs().sum()), 0.0)
        self.assertEqual(float(optimizer.state[new_parameter]["step"]), 3.0)
    def test_extended_tokenizer_and_resized_model_round_trip_through_checkpoint(self):
        tokenizer = ByteBPETokenizer()
        extended = tokenizer.extend(["checkpoint growth phrase", "checkpoint growth phrase"] * 4, max_new_tokens=16)
        model = build_model(NativeTransformerConfig(
            vocab_size=tokenizer.vocab_size, d_model=32, n_layers=1, n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=32,
        ))
        model.resize_token_embeddings(extended.vocab_size)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "native-grown-vocab.pt"
            save_native_checkpoint(
                path, model, training_state={"model_version": "append-only-growth-test"},
                tokenizer_metadata=extended.to_metadata(),
            )
            provider = NativeTransformerLanguageProvider.from_checkpoint(path)
        self.assertEqual(provider.tokenizer.fingerprint, extended.fingerprint)
        self.assertEqual(provider.model.config.vocab_size, extended.vocab_size)
        manifest = provider.checkpoint_manifest
        self.assertEqual(manifest["schema"], "adgi-native-inference-manifest-v1")
        self.assertEqual(manifest["tokenizer_fingerprint"], extended.fingerprint)
        self.assertEqual(manifest["tokenizer"], ByteBPETokenizer.tokenizer_id)
        self.assertEqual(manifest["vocab_size"], extended.vocab_size)
        self.assertEqual(manifest["checkpoint_sha256"], provider.checkpoint_digest)
        self.assertEqual(provider.tokenizer.decode(provider.tokenizer.encode("checkpoint growth phrase")), "checkpoint growth phrase")
    def test_checkpoint_rejects_valid_same_size_tokenizer_metadata_substitution(self):
        tokenizer = ByteBPETokenizer.train(
            ["checkpoint metadata must bind the tokenizer snapshot"] * 8,
            vocab_size=280,
        )
        alternative = ByteBPETokenizer.train(
            ["an unrelated but valid tokenizer snapshot"] * 8,
            vocab_size=tokenizer.vocab_size,
        )
        self.assertEqual(alternative.vocab_size, tokenizer.vocab_size)
        model = build_model(NativeTransformerConfig(
            vocab_size=tokenizer.vocab_size,
            d_model=32,
            n_layers=1,
            n_heads=4,
            n_kv_heads=2,
            d_ff=64,
            max_seq_len=64,
        ))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "tokenizer-substitution.pt"
            save_native_checkpoint(
                path,
                model,
                training_state={"model_version": "tokenizer-substitution-test"},
                tokenizer_metadata=tokenizer.to_metadata(),
            )
            payload = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(
                payload["tokenizer_snapshot_manifest"]["fingerprint"],
                tokenizer.fingerprint,
            )
            payload["tokenizer_metadata"] = alternative.to_metadata()
            torch.save(payload, path)
            with self.assertRaisesRegex(NativeLanguageProviderError, "could not be loaded"):
                NativeTransformerLanguageProvider.from_checkpoint(path)

    def test_checkpoint_rejects_tokenizer_metadata_tampering(self):
        tokenizer = ByteBPETokenizer.train(["metadata tampering detection"] * 8, vocab_size=280)
        model = build_model(NativeTransformerConfig(
            vocab_size=tokenizer.vocab_size,
            d_model=32,
            n_layers=1,
            n_heads=4,
            n_kv_heads=2,
            d_ff=64,
            max_seq_len=64,
        ))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "tokenizer-tampered.pt"
            save_native_checkpoint(
                path,
                model,
                training_state={"model_version": "tokenizer-tamper-test"},
                tokenizer_metadata=tokenizer.to_metadata(),
            )
            payload = torch.load(path, map_location="cpu", weights_only=True)
            payload["tokenizer_metadata"]["merges"][0] = [4, 4]
            torch.save(payload, path)
            with self.assertRaisesRegex(NativeLanguageProviderError, "could not be loaded"):
                NativeTransformerLanguageProvider.from_checkpoint(path)

    def test_checkpoint_loader_restores_matching_bpe_tokenizer(self):
        tokenizer = ByteBPETokenizer.train(
            ["查询员工部门", "查询员工历史部门"] * 4,
            vocab_size=300,
        )
        model = build_model(NativeTransformerConfig(
            vocab_size=tokenizer.vocab_size,
            d_model=32,
            n_layers=1,
            n_heads=4,
            n_kv_heads=2,
            d_ff=64,
            max_seq_len=512,
        ))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "native-bpe.pt"
            save_native_checkpoint(
                path,
                model,
                training_state={"model_version": "bpe-test-v1"},
                tokenizer_metadata=tokenizer.to_metadata(),
            )
            provider = NativeTransformerLanguageProvider.from_checkpoint(path)
        self.assertIsInstance(provider.tokenizer, ByteBPETokenizer)
        self.assertEqual(provider.tokenizer.vocab_size, model.config.vocab_size)
        self.assertEqual(provider.model_version, "bpe-test-v1")


if __name__ == "__main__":
    unittest.main()
