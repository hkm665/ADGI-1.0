import unittest
import torch

from adgi.codebook_registry import (
    create_root_release, extend_release, verify_checkpoint_binding,
    verify_release_chain, migrate_dictionary_model_rows,
    initialize_new_dictionary_rows_from_composition, initialize_new_dictionary_rows_from_contexts,
    extract_expression_context_vectors,
    migrate_adam_optimizer_state, checkpoint_release_binding,
    verify_checkpoint_release_binding, migrate_native_code_language_model,
    migrate_native_adam_optimizer_state, migrate_native_code_training_state,
)
from adgi.natural_language_codec import (
    DICTIONARY_CODE_BASE, FixedWidthNaturalLanguageCodec, InformationUnit,
)
from adgi.native_code_transformer import ADGINativeCodeLanguageModel
from adgi.natural_language_model_interface import (
    FixedWidthCodeEmbedding, FixedWidthCodeOutputHead,
)


class AppendOnlyCodebookRegistryTests(unittest.TestCase):
    def setUp(self):
        self.base = FixedWidthNaturalLanguageCodec([
            InformationUnit("人工智能", DICTIONARY_CODE_BASE + 1, "word", "zh", "ai"),
            InformationUnit("machine learning", DICTIONARY_CODE_BASE + 2, "phrase", "en", "ml"),
        ], version="v1")
        self.root = create_root_release("release-1", self.base)

    def test_extension_preserves_every_old_assignment_and_links_parent_digest(self):
        child = extend_release(
            self.root, release_id="release-2", version="v2",
            additions=[
                InformationUnit("生成式人工智能", DICTIONARY_CODE_BASE + 100, "phrase", "zh", "gen-ai"),
            ],
        )
        self.assertTrue(verify_release_chain(self.root, child))
        self.assertEqual(child.parent_digest, self.root.digest)
        for old in self.root.codec.entries:
            self.assertEqual(
                {x.code: x for x in child.codec.entries}[old.code], old
            )
        text = "生成式人工智能与人工智能"
        self.assertEqual(child.codec.decode(child.codec.encode(text)), text)

    def test_rejects_reuse_of_code_or_surface(self):
        with self.assertRaisesRegex(ValueError, "reuse existing code"):
            extend_release(
                self.root, release_id="release-bad-code", version="v2",
                additions=[InformationUnit("new surface", DICTIONARY_CODE_BASE + 1)],
            )
        with self.assertRaisesRegex(ValueError, "rewrite existing surface"):
            extend_release(
                self.root, release_id="release-bad-surface", version="v2",
                additions=[InformationUnit("人工智能", DICTIONARY_CODE_BASE + 99)],
            )

    def test_checkpoint_binding_is_exact(self):
        binding = self.root.checkpoint_binding()
        self.assertTrue(verify_checkpoint_binding(self.root, binding))
        binding["codebook_digest"] = "0" * 64
        self.assertFalse(verify_checkpoint_binding(self.root, binding))

    def test_release_manifest_is_strictly_bound_to_codec(self):
        manifest = self.root.to_manifest()
        binding = checkpoint_release_binding(self.base, manifest)
        self.assertEqual(binding["codebook_release_id"], "release-1")
        self.assertEqual(binding["codebook_digest"], self.base.codebook_sha256)
        self.assertTrue(verify_checkpoint_release_binding(self.base, binding))

        tampered = dict(binding)
        tampered["manifest"] = dict(binding["manifest"])
        tampered["manifest"]["release_id"] = "forged-release"
        self.assertFalse(verify_checkpoint_release_binding(self.base, tampered))

        wrong_codec = FixedWidthNaturalLanguageCodec(
            [InformationUnit("different", DICTIONARY_CODE_BASE + 9)], version="v1"
        )
        with self.assertRaisesRegex(ValueError, "digest does not match"):
            checkpoint_release_binding(wrong_codec, manifest)

    def test_release_manifest_rejects_incomplete_or_ambiguous_parent_identity(self):
        manifest = self.root.to_manifest()
        manifest["parent_release_id"] = "parent-without-digest"
        with self.assertRaisesRegex(ValueError, "both be present or absent"):
            checkpoint_release_binding(self.base, manifest)
        manifest = self.root.to_manifest()
        manifest["entry_count"] = True
        with self.assertRaisesRegex(ValueError, "entry_count"):
            checkpoint_release_binding(self.base, manifest)

    def test_native_transformer_migration_preserves_parent_behavior_and_gates_new_codes(self):
        parent_codes = [DICTIONARY_CODE_BASE + 901, DICTIONARY_CODE_BASE + 902]
        parent_codec = FixedWidthNaturalLanguageCodec([
            InformationUnit("人工", parent_codes[0], "word", "zh"),
            InformationUnit("智能", parent_codes[1], "word", "zh"),
        ], version="v1")
        parent = create_root_release("native-parent-v1", parent_codec)
        child = extend_release(
            parent, release_id="native-child-v2", version="v2",
            additions=[InformationUnit("人工智能", DICTIONARY_CODE_BASE + 903, "phrase", "zh")],
        )
        torch.manual_seed(601)
        config = dict(d_model=8, n_heads=2, n_layers=1, ff_dim=16,
                      dropout=0.0, max_sequence_length=16, causal=True)
        old_model = ADGINativeCodeLanguageModel(parent_codes, **config).eval()
        inputs = torch.tensor([[1, parent_codes[0], parent_codes[1]]], dtype=torch.long)
        targets = torch.tensor([[parent_codes[0], parent_codes[1], 2]], dtype=torch.long)
        with torch.no_grad():
            old_result = old_model(inputs, targets)

        expanded, report = migrate_native_code_language_model(parent, child, old_model)
        expanded.eval()
        with torch.no_grad():
            new_result = expanded(inputs, targets)
        self.assertTrue(torch.allclose(old_result["hidden_states"], new_result["hidden_states"], atol=1e-7, rtol=1e-7))
        self.assertTrue(torch.allclose(old_result["loss"], new_result["loss"], atol=1e-7, rtol=1e-7))
        self.assertEqual(report["added_dictionary_codes"], [DICTIONARY_CODE_BASE + 903])
        self.assertFalse(report["optimizer_state_migrated"])
        self.assertEqual(
            expanded.objective.active_dictionary_mask.tolist(), [True, True, False]
        )

        composition = parent.codec.encode("人工智能", add_bos=False, add_eos=False)
        expected = old_model.encoder.code_embedding(
            torch.tensor(composition, dtype=torch.long)
        ).mean(dim=0)
        new_row = expanded.encoder.code_embedding.dictionary_codes.tolist().index(
            DICTIONARY_CODE_BASE + 903
        )
        self.assertTrue(torch.allclose(
            expanded.encoder.code_embedding.dictionary_embedding.weight[new_row],
            expected,
        ))
        new_targets = targets.clone()
        new_targets[0, 0] = DICTIONARY_CODE_BASE + 903
        with self.assertRaisesRegex(ValueError, "not yet active"):
            expanded(inputs, new_targets)
        expanded.objective.set_active_dictionary_codes(child.codec.entries[i].code for i in range(len(child.codec.entries)))
        with torch.no_grad():
            activated = expanded(inputs, new_targets)
        self.assertTrue(torch.isfinite(activated["loss"]))

    def test_native_adamw_state_migrates_by_stable_code_rows(self):
        codes = [DICTIONARY_CODE_BASE + 921, DICTIONARY_CODE_BASE + 922]
        parent_codec = FixedWidthNaturalLanguageCodec([
            InformationUnit("甲", codes[0], "word", "zh"),
            InformationUnit("乙", codes[1], "word", "zh"),
        ], version="v1")
        parent = create_root_release("native-optimizer-parent", parent_codec)
        child = extend_release(
            parent, release_id="native-optimizer-child", version="v2",
            additions=[InformationUnit("甲乙", DICTIONARY_CODE_BASE + 923, "phrase", "zh")],
        )
        torch.manual_seed(701)
        config = dict(d_model=8, n_heads=2, n_layers=1, ff_dim=16,
                      dropout=0.0, max_sequence_length=16, causal=True)
        old_model = ADGINativeCodeLanguageModel(codes, **config)
        old_optimizer = torch.optim.AdamW(old_model.parameters(), lr=1e-3)
        inputs = torch.tensor([[1, codes[0], codes[1]]], dtype=torch.long)
        targets = torch.tensor([[codes[0], codes[1], 2]], dtype=torch.long)
        old_optimizer.zero_grad(set_to_none=True)
        old_model(inputs, targets)["loss"].backward()
        old_optimizer.step()

        expanded, _ = migrate_native_code_language_model(parent, child, old_model)
        new_optimizer = torch.optim.AdamW(expanded.parameters(), lr=1e-3)
        report = migrate_native_adam_optimizer_state(
            old_optimizer, new_optimizer, old_model, expanded,
        )
        self.assertEqual(report["optimizer"], "AdamW")
        self.assertGreater(report["migrated_parameters"], 0)
        self.assertEqual(report["new_code_rows_zero_initialized"], 1)

        for name in (
            "encoder.code_embedding.dictionary_embedding.weight",
            "objective.dictionary.weight",
            "objective.dictionary.bias",
        ):
            old_parameter = dict(old_model.named_parameters())[name]
            new_parameter = dict(expanded.named_parameters())[name]
            old_state = old_optimizer.state[old_parameter]
            new_state = new_optimizer.state[new_parameter]
            self.assertTrue(torch.equal(old_state["exp_avg"], new_state["exp_avg"][:2]), name)
            self.assertTrue(torch.equal(old_state["exp_avg_sq"], new_state["exp_avg_sq"][:2]), name)
            self.assertTrue(torch.equal(new_state["exp_avg"][2], torch.zeros_like(new_state["exp_avg"][2])), name)
            self.assertTrue(torch.equal(new_state["exp_avg_sq"][2], torch.zeros_like(new_state["exp_avg_sq"][2])), name)
            self.assertTrue(torch.equal(old_state["step"], new_state["step"]), name)

        old_transformer = dict(old_model.named_parameters())["encoder.transformer.layers.0.linear1.weight"]
        new_transformer = dict(expanded.named_parameters())["encoder.transformer.layers.0.linear1.weight"]
        self.assertTrue(torch.equal(
            old_optimizer.state[old_transformer]["exp_avg"],
            new_optimizer.state[new_transformer]["exp_avg"],
        ))

    def test_complete_native_training_state_migration_is_transactional_and_manifest_bound(self):
        codes = [DICTIONARY_CODE_BASE + 941, DICTIONARY_CODE_BASE + 942]
        codec = FixedWidthNaturalLanguageCodec([
            InformationUnit("丙", codes[0], "word", "zh"),
            InformationUnit("丁", codes[1], "word", "zh"),
        ], version="v1")
        parent = create_root_release("atomic-parent", codec)
        child = extend_release(
            parent, release_id="atomic-child", version="v2",
            additions=[InformationUnit("丙丁", DICTIONARY_CODE_BASE + 943, "phrase", "zh")],
        )
        torch.manual_seed(941)
        config = dict(d_model=8, n_heads=2, n_layers=1, ff_dim=16,
                      dropout=0.0, max_sequence_length=16, causal=True)
        old_model = ADGINativeCodeLanguageModel(codes, **config)
        old_optimizer = torch.optim.AdamW(old_model.parameters(), lr=2e-3, weight_decay=0.02)
        inputs = torch.tensor([[1, codes[0], codes[1]]], dtype=torch.long)
        targets = torch.tensor([[codes[0], codes[1], 2]], dtype=torch.long)
        old_optimizer.zero_grad(set_to_none=True)
        old_model(inputs, targets)["loss"].backward()
        old_optimizer.step()
        old_model_digest_before = {
            key: value.detach().clone() for key, value in old_model.state_dict().items()
        }
        old_optimizer_state_count = len(old_optimizer.state)

        new_model, new_optimizer, manifest = migrate_native_code_training_state(
            parent, child, old_model, old_optimizer,
        )
        self.assertEqual(manifest["schema"], "adgi-native-code-training-migration-v1")
        self.assertEqual(manifest["parent_release_id"], parent.release_id)
        self.assertEqual(manifest["child_release_id"], child.release_id)
        self.assertEqual(len(manifest["source_model_state_sha256"]), 64)
        self.assertEqual(len(manifest["destination_model_state_sha256"]), 64)
        self.assertEqual(len(manifest["source_optimizer_state_sha256"]), 64)
        self.assertEqual(len(manifest["destination_optimizer_state_sha256"]), 64)
        self.assertEqual(len(manifest["manifest_payload_sha256"]), 64)
        self.assertTrue(manifest["optimizer_state_migrated"])
        self.assertEqual(manifest["persistence"], "caller-must-atomically-persist-model-optimizer-and-manifest")
        self.assertEqual(new_optimizer.param_groups[0]["lr"], old_optimizer.param_groups[0]["lr"])
        self.assertEqual(new_optimizer.param_groups[0]["weight_decay"], old_optimizer.param_groups[0]["weight_decay"])
        self.assertEqual(len(old_optimizer.state), old_optimizer_state_count)
        self.assertEqual(new_model.objective.active_dictionary_mask.tolist(), [True, True, False])
        for key, value in old_model_digest_before.items():
            self.assertTrue(torch.equal(value, old_model.state_dict()[key]), key)
        self.assertGreater(len(new_optimizer.state), 0)

    def test_optimizer_state_migration_does_not_partially_commit_on_invalid_late_state(self):
        codes = [DICTIONARY_CODE_BASE + 951, DICTIONARY_CODE_BASE + 952]
        codec = FixedWidthNaturalLanguageCodec([
            InformationUnit("戊", codes[0], "word", "zh"),
            InformationUnit("己", codes[1], "word", "zh"),
        ], version="v1")
        parent = create_root_release("atomic-failure-parent", codec)
        child = extend_release(
            parent, release_id="atomic-failure-child", version="v2",
            additions=[InformationUnit("戊己", DICTIONARY_CODE_BASE + 953, "phrase", "zh")],
        )
        model = ADGINativeCodeLanguageModel(
            codes, d_model=8, n_heads=2, n_layers=1, ff_dim=16,
            dropout=0.0, max_sequence_length=16, causal=True,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        inputs = torch.tensor([[1, codes[0], codes[1]]], dtype=torch.long)
        targets = torch.tensor([[codes[0], codes[1], 2]], dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        model(inputs, targets)["loss"].backward()
        optimizer.step()
        expanded, _ = migrate_native_code_language_model(parent, child, model)
        destination = torch.optim.AdamW(expanded.parameters(), lr=1e-3)
        last_name, last_parameter = list(model.named_parameters())[-1]
        optimizer.state[last_parameter]["exp_avg"] = torch.zeros(1)
        with self.assertRaisesRegex(ValueError, "unsupported native optimizer state tensor shape"):
            migrate_native_adam_optimizer_state(optimizer, destination, model, expanded)
        self.assertEqual(len(destination.state), 0)

    def test_native_transformer_migration_rejects_unrelated_or_mismatched_parent(self):
        codes = [DICTIONARY_CODE_BASE + 911]
        codec = FixedWidthNaturalLanguageCodec([
            InformationUnit("词", codes[0], "word", "zh"),
        ], version="v1")
        parent = create_root_release("native-parent-a", codec)
        child = extend_release(
            parent, release_id="native-child-a", version="v2",
            additions=[InformationUnit("新词", DICTIONARY_CODE_BASE + 912, "word", "zh")],
        )
        other_parent = create_root_release("native-parent-b", codec)
        model = ADGINativeCodeLanguageModel(codes, d_model=8, n_heads=2, n_layers=1,
                                            ff_dim=16, dropout=0.0, max_sequence_length=16)
        with self.assertRaisesRegex(ValueError, "release chain"):
            migrate_native_code_language_model(other_parent, child, model)
        wrong_model = ADGINativeCodeLanguageModel(
            [DICTIONARY_CODE_BASE + 913], d_model=8, n_heads=2, n_layers=1,
            ff_dim=16, dropout=0.0, max_sequence_length=16,
        )
        with self.assertRaisesRegex(ValueError, "embedding dictionary"):
            migrate_native_code_language_model(parent, child, wrong_model)

    def test_model_row_migration_preserves_old_parameters_exactly(self):
        torch.manual_seed(23)
        old_codes = [DICTIONARY_CODE_BASE + 1, DICTIONARY_CODE_BASE + 2]
        new_codes = [DICTIONARY_CODE_BASE + 1, DICTIONARY_CODE_BASE + 2, DICTIONARY_CODE_BASE + 99]
        old_e = FixedWidthCodeEmbedding(old_codes, 16)
        old_o = FixedWidthCodeOutputHead(old_codes, 16)
        new_e, new_o, report = migrate_dictionary_model_rows(old_e, old_o, new_codes)
        self.assertEqual(report["preserved_existing_codes"], 2)
        self.assertFalse(report["optimizer_state_migrated"])
        for i in range(2):
            self.assertTrue(torch.equal(old_e.dictionary_embedding.weight[i], new_e.dictionary_embedding.weight[i]))
            self.assertTrue(torch.equal(old_o.dictionary_head.weight[i], new_o.dictionary_head.weight[i]))
            self.assertTrue(torch.equal(old_o.dictionary_head.bias[i], new_o.dictionary_head.bias[i]))
        for name in ("special_embedding", "unicode_high_embedding", "unicode_mid_embedding", "unicode_low_embedding"):
            self.assertTrue(torch.equal(
                getattr(old_e, name).weight, getattr(new_e, name).weight
            ))
        for name in ("kind_head", "special_head", "unicode_high_head", "unicode_mid_head", "unicode_low_head"):
            self.assertTrue(torch.equal(
                getattr(old_o, name).weight, getattr(new_o, name).weight
            ))
            self.assertTrue(torch.equal(
                getattr(old_o, name).bias, getattr(new_o, name).bias
            ))

    def test_migration_uses_canonical_sorted_code_order(self):
        old_codes = [DICTIONARY_CODE_BASE + 1, DICTIONARY_CODE_BASE + 8]
        old_e = FixedWidthCodeEmbedding(old_codes, 8)
        old_o = FixedWidthCodeOutputHead(old_codes, 8)
        with torch.no_grad():
            old_e.dictionary_embedding.weight[0].fill_(1.0)
            old_e.dictionary_embedding.weight[1].fill_(8.0)
            old_o.dictionary_head.weight[0].fill_(11.0)
            old_o.dictionary_head.weight[1].fill_(18.0)
        # Deliberately pass unsorted codes. Constructors canonicalize them.
        new_codes = [DICTIONARY_CODE_BASE + 99, DICTIONARY_CODE_BASE + 8, DICTIONARY_CODE_BASE + 1]
        new_e, new_o, _ = migrate_dictionary_model_rows(old_e, old_o, new_codes)
        self.assertEqual(new_e.dictionary_codes.tolist(), sorted(new_codes))
        self.assertTrue(torch.equal(new_e.dictionary_embedding.weight[0], old_e.dictionary_embedding.weight[0]))
        self.assertTrue(torch.equal(new_e.dictionary_embedding.weight[1], old_e.dictionary_embedding.weight[1]))
        self.assertTrue(torch.equal(new_o.dictionary_head.weight[0], old_o.dictionary_head.weight[0]))
        self.assertTrue(torch.equal(new_o.dictionary_head.weight[1], old_o.dictionary_head.weight[1]))

    def test_new_rows_start_inactive_and_old_output_distribution_is_preserved(self):
        torch.manual_seed(101)
        old_codes = [DICTIONARY_CODE_BASE + 1, DICTIONARY_CODE_BASE + 2]
        new_codes = old_codes + [DICTIONARY_CODE_BASE + 90]
        old_e = FixedWidthCodeEmbedding(old_codes, 12)
        old_o = FixedWidthCodeOutputHead(old_codes, 12)
        new_e, new_o, _ = migrate_dictionary_model_rows(old_e, old_o, new_codes)
        hidden = torch.randn(3, 12)
        old_logits = old_o(hidden)
        new_logits = new_o(hidden)
        self.assertTrue(torch.allclose(old_logits["kind_logits"], new_logits["kind_logits"], atol=1e-7, rtol=1e-7))
        self.assertTrue(torch.allclose(old_logits["dictionary_logits"], new_logits["dictionary_logits"][:, :len(old_codes)], atol=1e-7, rtol=1e-7))
        self.assertTrue(torch.isneginf(new_logits["dictionary_logits"][:, -1]).all())
        old_probs = torch.softmax(old_logits["dictionary_logits"], dim=-1)
        new_probs = torch.softmax(new_logits["dictionary_logits"], dim=-1)
        self.assertTrue(torch.allclose(old_probs, new_probs[:, :len(old_codes)], atol=1e-7, rtol=1e-7))
        self.assertTrue(torch.equal(new_probs[:, -1], torch.zeros(3)))

        # Activation is explicit and immediately adds the new code to support.
        new_o.set_active_dictionary_codes(new_codes)
        activated = new_o(hidden)["dictionary_logits"]
        self.assertTrue(torch.isfinite(activated[:, -1]).all())
        self.assertTrue(torch.all(torch.softmax(activated, dim=-1)[:, -1] > 0))

    def test_inactive_dictionary_target_is_rejected_until_activation(self):
        old_codes = [DICTIONARY_CODE_BASE + 1]
        new_codes = old_codes + [DICTIONARY_CODE_BASE + 5]
        old_e = FixedWidthCodeEmbedding(old_codes, 8)
        old_o = FixedWidthCodeOutputHead(old_codes, 8)
        _, expanded, _ = migrate_dictionary_model_rows(old_e, old_o, new_codes)
        hidden = torch.randn(1, 1, 8)
        target = torch.tensor([[new_codes[-1]]], dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "not yet active"):
            expanded.loss(hidden, target)
        expanded.set_active_dictionary_codes(new_codes)
        self.assertTrue(torch.isfinite(expanded.loss(hidden, target)["loss"]))

    def test_composition_initializes_only_new_rows_from_parent_codec(self):
        torch.manual_seed(211)
        old_codes = [DICTIONARY_CODE_BASE + 1, DICTIONARY_CODE_BASE + 2]
        parent_codec = FixedWidthNaturalLanguageCodec([
            InformationUnit("人工智能", old_codes[0], "word", "zh", "ai"),
            InformationUnit("机器学习", old_codes[1], "word", "zh", "ml"),
        ], version="v1")
        parent = create_root_release("compose-parent", parent_codec)
        child = extend_release(
            parent, release_id="compose-child", version="v2",
            additions=[
                InformationUnit("生成式人工智能", DICTIONARY_CODE_BASE + 77, "phrase", "zh", "gen-ai"),
            ],
        )
        old_e = FixedWidthCodeEmbedding(old_codes, 10)
        old_o = FixedWidthCodeOutputHead(old_codes, 10)
        child_codes = [entry.code for entry in child.codec.entries]
        new_e, new_o, _ = migrate_dictionary_model_rows(old_e, old_o, child_codes)

        parts = parent.codec.encode("生成式人工智能", add_bos=False, add_eos=False)
        expected_embedding = old_e(torch.tensor(parts, dtype=torch.long)).mean(dim=0)
        old_embedding_snapshot = old_e.dictionary_embedding.weight.detach().clone()
        old_output_snapshot = old_o.dictionary_head.weight.detach().clone()
        report = initialize_new_dictionary_rows_from_composition(
            old_e, new_e, old_o, new_o, parent, child,
        )
        new_row = child_codes.index(DICTIONARY_CODE_BASE + 77)
        self.assertTrue(torch.allclose(new_e.dictionary_embedding.weight[new_row], expected_embedding))
        self.assertEqual(report["composition_lengths"][DICTIONARY_CODE_BASE + 77], len(parts))
        self.assertEqual(report["initialized_codes"], [DICTIONARY_CODE_BASE + 77])
        self.assertTrue(torch.equal(old_e.dictionary_embedding.weight, old_embedding_snapshot))
        self.assertTrue(torch.equal(old_o.dictionary_head.weight, old_output_snapshot))
        self.assertTrue(torch.equal(new_e.dictionary_embedding.weight[:2], old_embedding_snapshot))
        self.assertTrue(torch.equal(new_o.dictionary_head.weight[:2], old_output_snapshot))

    def test_position_weighted_composition_distinguishes_reversed_sequences(self):
        codes = [DICTIONARY_CODE_BASE + 11, DICTIONARY_CODE_BASE + 12]
        parent = create_root_release("ordered-parent", FixedWidthNaturalLanguageCodec([
            InformationUnit("甲", codes[0], "word", "zh"),
            InformationUnit("乙", codes[1], "word", "zh"),
        ], version="v1"))
        child = extend_release(
            parent, release_id="ordered-child", version="v2",
            additions=[
                InformationUnit("甲乙", DICTIONARY_CODE_BASE + 101, "phrase", "zh"),
                InformationUnit("乙甲", DICTIONARY_CODE_BASE + 102, "phrase", "zh"),
            ],
        )
        old_e = FixedWidthCodeEmbedding(codes, 6)
        old_o = FixedWidthCodeOutputHead(codes, 6)
        with torch.no_grad():
            old_e.dictionary_embedding.weight[0].copy_(torch.tensor([1., 2., 3., 4., 5., 6.]))
            old_e.dictionary_embedding.weight[1].copy_(torch.tensor([6., 5., 4., 3., 2., 1.]))
        child_codes = [entry.code for entry in child.codec.entries]
        new_e, new_o, _ = migrate_dictionary_model_rows(old_e, old_o, child_codes)
        report = initialize_new_dictionary_rows_from_composition(
            old_e, new_e, old_o, new_o, parent, child,
            strategy="position_weighted", position_decay=0.5,
        )
        row_ab = child_codes.index(DICTIONARY_CODE_BASE + 101)
        row_ba = child_codes.index(DICTIONARY_CODE_BASE + 102)
        self.assertFalse(torch.allclose(
            new_e.dictionary_embedding.weight[row_ab],
            new_e.dictionary_embedding.weight[row_ba],
        ))
        self.assertEqual(report["initialization"], "position_weighted_parent_code_embedding_and_output_rows")
        self.assertEqual(report["position_decay"], 0.5)

    def test_composition_strategy_validation(self):
        with self.assertRaisesRegex(ValueError, "strategy"):
            initialize_new_dictionary_rows_from_composition(
                None, None, None, None, None, None, strategy="unknown",
            )
        with self.assertRaisesRegex(ValueError, "position_decay"):
            initialize_new_dictionary_rows_from_composition(
                None, None, None, None, None, None, strategy="position_weighted",
                position_decay=0,
            )

    def test_context_extraction_aligns_character_spans_to_parent_code_states(self):
        codes = [DICTIONARY_CODE_BASE + 1, DICTIONARY_CODE_BASE + 2]
        parent = create_root_release("extract-parent", FixedWidthNaturalLanguageCodec([
            InformationUnit("人工", codes[0], "word", "zh"),
            InformationUnit("智能", codes[1], "word", "zh"),
        ], version="v1"))
        new_code = DICTIONARY_CODE_BASE + 82
        child = extend_release(parent, release_id="extract-child", version="v2", additions=[
            InformationUnit("人工智能体", new_code, "phrase", "zh"),
        ])
        corpus = "我喜欢人工智能体，也研究人工智能体。"
        aligned = parent.codec.encode_with_offsets(corpus, add_bos=True, add_eos=False)
        states = torch.arange(len(aligned) * 3, dtype=torch.float32).reshape(len(aligned), 3)
        extracted = extract_expression_context_vectors(parent, child, [(corpus, states)])
        self.assertIn(new_code, extracted)
        self.assertEqual(extracted[new_code].shape, (2, 3))
        start = corpus.index("人工智能体")
        end = start + len("人工智能体")
        positions = [i for i, (_, a, b) in enumerate(aligned) if b > a and a < end and b > start]
        expected = states[positions].mean(dim=0)
        self.assertTrue(torch.equal(extracted[new_code][0], expected))

    def test_context_extraction_caps_occurrences_across_entire_corpus(self):
        parent = create_root_release("extract-cap-parent", FixedWidthNaturalLanguageCodec([
            InformationUnit("甲", DICTIONARY_CODE_BASE + 1, "word", "zh"),
        ], version="v1"))
        new_code = DICTIONARY_CODE_BASE + 84
        child = extend_release(parent, release_id="extract-cap-child", version="v2", additions=[
            InformationUnit("新词", new_code, "word", "zh"),
        ])
        records = []
        for text in ("新词新词", "新词", "新词"):
            aligned = parent.codec.encode_with_offsets(text, add_bos=True, add_eos=False)
            states = torch.arange(len(aligned) * 2, dtype=torch.float32).reshape(len(aligned), 2)
            records.append((text, states))
        extracted = extract_expression_context_vectors(
            parent, child, records, max_occurrences_per_code=2,
        )
        self.assertEqual(extracted[new_code].shape, (2, 2))

    def test_context_extraction_rejects_misaligned_hidden_states(self):
        parent = create_root_release("extract-bad-parent", FixedWidthNaturalLanguageCodec([
            InformationUnit("词", DICTIONARY_CODE_BASE + 1, "word", "zh"),
        ], version="v1"))
        child = extend_release(parent, release_id="extract-bad-child", version="v2", additions=[
            InformationUnit("新词", DICTIONARY_CODE_BASE + 83, "word", "zh"),
        ])
        with self.assertRaisesRegex(ValueError, "sequence length"):
            extract_expression_context_vectors(parent, child, [("新词", torch.zeros(1, 4))])

    def test_context_initialization_uses_occurrence_vectors_and_preserves_old_rows(self):
        codes = [DICTIONARY_CODE_BASE + 1, DICTIONARY_CODE_BASE + 2]
        parent = create_root_release("ctx-parent", FixedWidthNaturalLanguageCodec([
            InformationUnit("人工", codes[0], "word", "zh"),
            InformationUnit("智能", codes[1], "word", "zh"),
        ], version="v1"))
        new_code = DICTIONARY_CODE_BASE + 80
        child = extend_release(parent, release_id="ctx-child", version="v2", additions=[
            InformationUnit("人工智能体", new_code, "phrase", "zh"),
        ])
        old_e = FixedWidthCodeEmbedding(codes, 4)
        old_o = FixedWidthCodeOutputHead(codes, 4)
        new_e, new_o, _ = migrate_dictionary_model_rows(
            old_e, old_o, [entry.code for entry in child.codec.entries],
        )
        old_rows = old_e.dictionary_embedding.weight.detach().clone()
        output_rows = new_o.dictionary_head.weight.detach().clone()
        contexts = torch.tensor([[1., 2., 3., 4.], [3., 4., 5., 6.], [5., 6., 7., 8.]])
        report = initialize_new_dictionary_rows_from_contexts(
            old_e, new_e, parent, child, {new_code: contexts}, aggregation="mean",
        )
        row = new_e.dictionary_codes.tolist().index(new_code)
        self.assertTrue(torch.allclose(new_e.dictionary_embedding.weight[row], contexts.mean(dim=0)))
        self.assertEqual(report["initialized_codes"], [new_code])
        self.assertEqual(report["occurrence_counts"][new_code], 3)
        self.assertTrue(torch.equal(new_e.dictionary_embedding.weight[:2], old_rows))
        self.assertTrue(torch.equal(new_o.dictionary_head.weight, output_rows))
        self.assertFalse(report["output_rows_modified"])

    def test_context_initialization_skips_missing_or_rare_contexts(self):
        codes = [DICTIONARY_CODE_BASE + 1]
        parent = create_root_release("ctx-rare-parent", FixedWidthNaturalLanguageCodec([
            InformationUnit("词", codes[0], "word", "zh"),
        ], version="v1"))
        new_code = DICTIONARY_CODE_BASE + 81
        child = extend_release(parent, release_id="ctx-rare-child", version="v2", additions=[
            InformationUnit("新词", new_code, "word", "zh"),
        ])
        old_e = FixedWidthCodeEmbedding(codes, 3)
        new_e, _, _ = migrate_dictionary_model_rows(
            old_e, FixedWidthCodeOutputHead(codes, 3),
            [entry.code for entry in child.codec.entries],
        )
        report = initialize_new_dictionary_rows_from_contexts(
            old_e, new_e, parent, child, {}, min_occurrences=2,
        )
        self.assertEqual(report["skipped_codes"][new_code], "missing_context_vectors")
        report = initialize_new_dictionary_rows_from_contexts(
            old_e, new_e, parent, child, {new_code: torch.ones(1, 3)}, min_occurrences=2,
        )
        self.assertEqual(report["skipped_codes"][new_code], "insufficient_occurrences:1")

    def test_composition_initialization_rejects_unrelated_release(self):
        old_codes = [DICTIONARY_CODE_BASE + 1]
        parent = create_root_release("parent-a", FixedWidthNaturalLanguageCodec([
            InformationUnit("词", old_codes[0], "word", "zh"),
        ], version="v1"))
        child = extend_release(
            parent, release_id="child-a", version="v2",
            additions=[InformationUnit("新词", DICTIONARY_CODE_BASE + 2, "word", "zh")],
        )
        unrelated = create_root_release("other-parent", parent.codec)
        old_e = FixedWidthCodeEmbedding(old_codes, 8)
        old_o = FixedWidthCodeOutputHead(old_codes, 8)
        new_e, new_o, _ = migrate_dictionary_model_rows(
            old_e, old_o, [entry.code for entry in child.codec.entries],
        )
        with self.assertRaisesRegex(ValueError, "release chain"):
            initialize_new_dictionary_rows_from_composition(
                old_e, new_e, old_o, new_o, unrelated, child,
            )

    def test_adamw_state_migrates_by_code_and_zeros_new_rows(self):
        torch.manual_seed(307)
        old_codes = [DICTIONARY_CODE_BASE + 1, DICTIONARY_CODE_BASE + 9]
        new_codes = [DICTIONARY_CODE_BASE + 1, DICTIONARY_CODE_BASE + 9, DICTIONARY_CODE_BASE + 50]
        old_e = FixedWidthCodeEmbedding(old_codes, 8)
        old_o = FixedWidthCodeOutputHead(old_codes, 8)
        old_optimizer = torch.optim.AdamW(
            list(old_e.parameters()) + list(old_o.parameters()), lr=1e-3,
        )
        target = torch.tensor([[old_codes[0], old_codes[1]]], dtype=torch.long)
        hidden = old_e(target)
        old_o.loss(hidden, target)["loss"].backward()
        old_optimizer.step()

        new_e, new_o, _ = migrate_dictionary_model_rows(old_e, old_o, new_codes)
        new_optimizer = torch.optim.AdamW(
            list(new_e.parameters()) + list(new_o.parameters()), lr=1e-3,
        )
        report = migrate_adam_optimizer_state(
            old_optimizer, new_optimizer, old_e, new_e, old_o, new_o,
        )
        self.assertEqual(report["optimizer"], "AdamW")
        self.assertEqual(report["new_code_rows_zero_initialized"], 1)

        old_embedding_state = old_optimizer.state[old_e.dictionary_embedding.weight]
        new_embedding_state = new_optimizer.state[new_e.dictionary_embedding.weight]
        self.assertTrue(torch.equal(
            old_embedding_state["exp_avg"], new_embedding_state["exp_avg"][:2]
        ))
        self.assertTrue(torch.equal(
            old_embedding_state["exp_avg_sq"], new_embedding_state["exp_avg_sq"][:2]
        ))
        self.assertTrue(torch.equal(
            new_embedding_state["exp_avg"][2], torch.zeros_like(new_embedding_state["exp_avg"][2])
        ))
        self.assertTrue(torch.equal(
            old_embedding_state["step"], new_embedding_state["step"]
        ))

        old_output_state = old_optimizer.state[old_o.dictionary_head.weight]
        new_output_state = new_optimizer.state[new_o.dictionary_head.weight]
        self.assertTrue(torch.equal(
            old_output_state["exp_avg"], new_output_state["exp_avg"][:2]
        ))
        self.assertTrue(torch.equal(
            new_output_state["exp_avg"][2], torch.zeros_like(new_output_state["exp_avg"][2])
        ))

    def test_optimizer_migration_covers_transformer_modules_and_rejects_omissions(self):
        old_codes = [DICTIONARY_CODE_BASE + 1, DICTIONARY_CODE_BASE + 9]
        new_codes = old_codes + [DICTIONARY_CODE_BASE + 50]
        old_e = FixedWidthCodeEmbedding(old_codes, 8)
        old_o = FixedWidthCodeOutputHead(old_codes, 8)
        old_transformer = torch.nn.Linear(8, 8)
        old_optimizer = torch.optim.AdamW(
            list(old_e.parameters()) + list(old_o.parameters()) + list(old_transformer.parameters()),
            lr=1e-3,
        )
        target = torch.tensor([[old_codes[0], old_codes[1]]], dtype=torch.long)
        hidden = old_e(target)
        loss = old_o.loss(hidden, target)["loss"] + old_transformer(hidden).square().mean()
        loss.backward()
        old_optimizer.step()

        new_e, new_o, _ = migrate_dictionary_model_rows(old_e, old_o, new_codes)
        new_transformer = torch.nn.Linear(8, 8)
        new_transformer.load_state_dict(old_transformer.state_dict())
        new_optimizer = torch.optim.AdamW(
            list(new_e.parameters()) + list(new_o.parameters()) + list(new_transformer.parameters()),
            lr=1e-3,
        )
        with self.assertRaisesRegex(ValueError, "outside the supplied module pairs"):
            migrate_adam_optimizer_state(
                old_optimizer, new_optimizer, old_e, new_e, old_o, new_o,
            )

        report = migrate_adam_optimizer_state(
            old_optimizer, new_optimizer, old_e, new_e, old_o, new_o,
            additional_module_pairs=(("transformer", old_transformer, new_transformer),),
        )
        self.assertGreater(report["migrated_parameters"], 0)
        for name, old_parameter in old_transformer.named_parameters():
            new_parameter = dict(new_transformer.named_parameters())[name]
            old_state = old_optimizer.state[old_parameter]
            new_state = new_optimizer.state[new_parameter]
            self.assertTrue(torch.equal(old_state["exp_avg"], new_state["exp_avg"]))
            self.assertTrue(torch.equal(old_state["exp_avg_sq"], new_state["exp_avg_sq"]))
            self.assertTrue(torch.equal(old_state["step"], new_state["step"]))

    def test_migration_refuses_deletion(self):
        old_e = FixedWidthCodeEmbedding([DICTIONARY_CODE_BASE + 1], 8)
        old_o = FixedWidthCodeOutputHead([DICTIONARY_CODE_BASE + 1], 8)
        with self.assertRaisesRegex(ValueError, "cannot remove"):
            migrate_dictionary_model_rows(old_e, old_o, [])


if __name__ == "__main__":
    unittest.main()
