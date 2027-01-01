import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("native ADGI Transformer tests require PyTorch")

from adgi.natural_language_codec import (
    DICTIONARY_CODE_BASE,
    FixedWidthNaturalLanguageCodec,
    InformationUnit,
    PAD_CODE,
    RAW_UNICODE_BASE,
)
from adgi.native_code_transformer import (
    ADGINativeCodeLanguageModel,
    ADGINativeContextEncoder,
)


class ADGINativeContextEncoderTests(unittest.TestCase):
    def setUp(self):
        self.code = DICTIONARY_CODE_BASE + 101
        self.codec = FixedWidthNaturalLanguageCodec([
            InformationUnit("bank", self.code, language="en", kind="word"),
            InformationUnit("river bank", self.code + 1, language="en", kind="phrase"),
        ])
        self.model = ADGINativeContextEncoder(
            [self.code, self.code + 1],
            d_model=16,
            n_heads=4,
            n_layers=2,
            ff_dim=32,
            dropout=0.0,
            max_sequence_length=32,
            causal=True,
        )
        self.model.eval()

    def test_native_model_consumes_adgi_codes_and_preserves_positions(self):
        encoded = self.codec.encode("bank by the river")
        codes = torch.tensor([encoded], dtype=torch.long)
        hidden = self.model(codes)
        self.assertEqual(tuple(hidden.shape), (1, len(encoded), 16))
        self.assertTrue(torch.isfinite(hidden).all())

    def test_causal_context_does_not_depend_on_future_codes(self):
        left = torch.tensor([[1, self.code, self.code + 1, 2]])
        right = torch.tensor([[1, self.code, 0x00110000 + ord("x"), 2]])
        with torch.no_grad():
            first = self.model(left)
            second = self.model(right)
        self.assertTrue(torch.allclose(first[:, :2], second[:, :2], atol=1e-6, rtol=1e-6))

    def test_same_stable_code_gets_context_dependent_hidden_states(self):
        river_context = torch.tensor([[
            1,
            0x00110000 + ord("r"),
            self.code,
            2,
        ]])
        money_context = torch.tensor([[
            1,
            0x00110000 + ord("m"),
            self.code,
            2,
        ]])
        with torch.no_grad():
            river_hidden = self.model(river_context)
            money_hidden = self.model(money_context)
        self.assertFalse(torch.allclose(river_hidden[:, 2], money_hidden[:, 2]))

    def test_padding_is_masked_and_zeroed(self):
        codes = torch.tensor([
            [1, self.code, 2, PAD_CODE],
            [1, self.code + 1, self.code, 2],
        ])
        hidden = self.model(codes)
        self.assertTrue(torch.equal(hidden[0, 3], torch.zeros(16)))
        self.assertTrue(torch.isfinite(hidden).all())

    def test_encode_texts_returns_original_character_offsets(self):
        result = self.model.encode_texts(self.codec, ["bank", "river bank", "bank x"])
        self.assertEqual(tuple(result["hidden_states"].shape), (3, 5, 16))
        self.assertEqual(result["offsets"][0][1], (self.code, 0, 4))
        self.assertEqual(result["offsets"][1][1], (self.code + 1, 0, 10))
        self.assertFalse(bool(result["valid_mask"][0, 3]))
        pooled = self.model.pool_character_span(
            result["hidden_states"], result["offsets"], 1, 0, 10
        )
        self.assertEqual(tuple(pooled.shape), (16,))
        self.assertTrue(torch.isfinite(pooled).all())

    def test_encode_texts_is_deterministic_and_restores_training_mode(self):
        model = ADGINativeContextEncoder(
            [self.code, self.code + 1],
            d_model=16,
            n_heads=4,
            n_layers=2,
            ff_dim=32,
            dropout=0.8,
            max_sequence_length=32,
            causal=True,
        )
        model.train()
        first = model.encode_texts(self.codec, ["bank by the river"])["hidden_states"]
        second = model.encode_texts(self.codec, ["bank by the river"])["hidden_states"]
        self.assertTrue(model.training, "encode_texts must restore the caller's training mode")
        self.assertTrue(torch.equal(first, second), "inference vectors must not vary due to dropout")

    def test_encode_texts_rejects_mismatched_codebook(self):
        other = FixedWidthNaturalLanguageCodec([
            InformationUnit("other", DICTIONARY_CODE_BASE + 999, language="en")
        ])
        with self.assertRaisesRegex(ValueError, "do not match"):
            self.model.encode_texts(other, ["other"])

    def test_rejects_all_padding_rows_and_invalid_masks(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            self.model(torch.zeros((1, 3), dtype=torch.long))
        with self.assertRaisesRegex(TypeError, "boolean tensor"):
            self.model(torch.tensor([[1, self.code]]), valid_mask=torch.ones((1, 2)))

    def test_legacy_model_state_without_activation_mask_loads_strictly(self):
        codes = [DICTIONARY_CODE_BASE + 201, DICTIONARY_CODE_BASE + 202]
        model = ADGINativeCodeLanguageModel(
            codes, d_model=8, n_heads=2, n_layers=1,
            ff_dim=16, dropout=0.0, max_sequence_length=16,
        )
        legacy_state = dict(model.state_dict())
        legacy_state.pop("objective.active_dictionary_mask")
        restored = ADGINativeCodeLanguageModel(
            codes, d_model=8, n_heads=2, n_layers=1,
            ff_dim=16, dropout=0.0, max_sequence_length=16,
        )
        restored.load_state_dict(legacy_state, strict=True)
        self.assertEqual(restored.objective.active_dictionary_mask.tolist(), [True, True])

    def test_interaction_embedding_is_on_the_native_transformer_training_path(self):
        from adgi.experimental_unicode_composition import InteractionAwareUnicodeEmbedding
        model = ADGINativeCodeLanguageModel(
            [self.code], d_model=8, n_heads=2, n_layers=1,
            ff_dim=16, dropout=0.0, max_sequence_length=8,
            unicode_interaction_mode="full", unicode_interaction_rank=3,
            share_unicode_context_embeddings=True,
        )
        self.assertIsInstance(
            model.encoder.code_embedding.unicode_interaction,
            InteractionAwareUnicodeEmbedding,
        )
        inputs = torch.tensor([[1, RAW_UNICODE_BASE + ord("中")]], dtype=torch.long)
        targets = torch.tensor([[RAW_UNICODE_BASE + ord("中"), 2]], dtype=torch.long)
        result = model(inputs, targets)
        result["loss"].backward()
        interaction = model.encoder.code_embedding.unicode_interaction
        for parameter in (
            interaction.high_projection.weight,
            interaction.middle_projection.weight,
            interaction.low_projection.weight,
            interaction.pairwise_output.weight,
            interaction.triple_output.weight,
        ):
            self.assertIsNotNone(parameter.grad)
            self.assertGreater(parameter.grad.abs().sum().item(), 0.0)
        self.assertIs(
            model.objective.high_context,
            model.encoder.code_embedding.unicode_high_embedding,
        )

    def test_default_additive_embedding_preserves_legacy_parameter_keys(self):
        model = ADGINativeCodeLanguageModel(
            [self.code], d_model=8, n_heads=2, n_layers=1,
            ff_dim=16, dropout=0.0, max_sequence_length=8,
        )
        self.assertIsNone(model.encoder.code_embedding.unicode_interaction)
        self.assertFalse(any("unicode_interaction" in key for key in model.state_dict()))

    def test_all_interaction_modes_run_through_native_embedding_and_roundtrip(self):
        modes = ("full", "pairwise_only", "additive_control", "shuffled_control")
        codes = [self.code]
        input_codes = torch.tensor([
            [1, RAW_UNICODE_BASE + ord("中"), self.code],
            [1, RAW_UNICODE_BASE + ord("🙂"), self.code],
        ], dtype=torch.long)
        for mode in modes:
            with self.subTest(mode=mode):
                model = ADGINativeCodeLanguageModel(
                    codes, d_model=8, n_heads=2, n_layers=1,
                    ff_dim=16, dropout=0.0, max_sequence_length=8,
                    unicode_interaction_mode=mode, unicode_interaction_rank=3,
                    share_unicode_context_embeddings=True,
                )
                embedded = model.encoder.code_embedding(input_codes)
                self.assertEqual(tuple(embedded.shape), (2, 3, 8))
                self.assertTrue(torch.isfinite(embedded).all())
                restored = ADGINativeCodeLanguageModel(
                    codes, d_model=8, n_heads=2, n_layers=1,
                    ff_dim=16, dropout=0.0, max_sequence_length=8,
                    unicode_interaction_mode=mode, unicode_interaction_rank=3,
                    share_unicode_context_embeddings=True,
                )
                restored.load_state_dict(model.state_dict(), strict=True)
                self.assertIs(
                    restored.objective.high_context,
                    restored.encoder.code_embedding.unicode_high_embedding,
                )

    def test_native_language_model_runs_joint_next_code_objective(self):
        model = ADGINativeCodeLanguageModel(
            [self.code, self.code + 1],
            d_model=16,
            n_heads=4,
            n_layers=1,
            ff_dim=32,
            dropout=0.0,
            max_sequence_length=16,
        )
        input_codes = torch.tensor([[1, self.code]], dtype=torch.long)
        target_codes = torch.tensor([[self.code, 2]], dtype=torch.long)
        result = model(input_codes, target_codes)
        self.assertTrue(torch.isfinite(result["loss"]))
        self.assertEqual(result["active_count"].item(), 2)
        result["loss"].backward()
        self.assertIsNotNone(model.encoder.code_embedding.dictionary_embedding.weight.grad)
        self.assertIsNotNone(model.objective.dictionary.weight.grad)
        self.assertIsNotNone(model.objective.kind.weight.grad)

    def test_native_language_model_rejects_target_on_masked_input_position(self):
        model = ADGINativeCodeLanguageModel(
            [self.code],
            d_model=8,
            n_heads=2,
            n_layers=1,
            dropout=0.0,
            max_sequence_length=8,
        )
        input_codes = torch.tensor([[1, PAD_CODE]])
        target_codes = torch.tensor([[PAD_CODE, self.code]])
        with self.assertRaisesRegex(ValueError, "masked input positions"):
            model(input_codes, target_codes)

    def test_next_code_language_model_requires_causal_encoder(self):
        with self.assertRaisesRegex(ValueError, "causal=True"):
            ADGINativeCodeLanguageModel([self.code], d_model=8, n_heads=2, n_layers=1, causal=False)


    def test_native_objective_masks_codepoints_above_unicode_maximum(self):
        model = ADGINativeCodeLanguageModel(
            [self.code], d_model=8, n_heads=2, n_layers=1,
            dropout=0.0, max_sequence_length=8,
        )
        input_codes = torch.tensor([[1]], dtype=torch.long)
        invalid_target = torch.tensor([[RAW_UNICODE_BASE + 0x110000]], dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "unknown or invalid ADGI target code"):
            model(input_codes, invalid_target)

    def test_greedy_decode_uses_joint_head_and_masks_surrogate_scalars(self):
        model = ADGINativeCodeLanguageModel(
            [self.code], d_model=8, n_heads=2, n_layers=1,
            dropout=0.0, max_sequence_length=8,
        )
        objective = model.objective
        with torch.no_grad():
            objective.kind.weight.zero_()
            objective.kind.bias[:] = torch.tensor([-5.0, -5.0, 5.0])
            objective.high.weight.zero_()
            objective.high.bias.zero_()
            objective.middle.weight.zero_()
            objective.middle.bias.zero_()
            objective.middle.bias[0xD8] = 10.0
            objective.middle.bias[0xD7] = 9.0
            objective.low.weight.zero_()
            objective.low.bias.zero_()
        hidden = torch.zeros((2, 8))
        predicted = model.predict_next_code(hidden)
        self.assertEqual(tuple(predicted.shape), (2,))
        scalar = predicted - RAW_UNICODE_BASE
        self.assertTrue(bool((scalar >= 0).all()))
        self.assertTrue(bool((scalar <= 0x10FFFF).all()))
        self.assertFalse(bool(((scalar >= 0xD800) & (scalar <= 0xDFFF)).any()))

    def test_greedy_decode_allows_maximum_unicode_middle_byte(self):
        model = ADGINativeCodeLanguageModel(
            [self.code], d_model=8, n_heads=2, n_layers=1,
            dropout=0.0, max_sequence_length=8,
        )
        objective = model.objective
        with torch.no_grad():
            objective.kind.weight.zero_()
            objective.kind.bias[:] = torch.tensor([-5.0, -5.0, 5.0])
            objective.high.weight.zero_()
            objective.high.bias.fill_(-10.0)
            objective.high.bias[16] = 10.0
            objective.high_context.weight.zero_()
            objective.middle_context.weight.zero_()
            objective.middle.weight.zero_()
            objective.middle.bias.fill_(-10.0)
            objective.middle.bias[255] = 11.0
            objective.middle.bias[0x10] = 10.0
            objective.middle.bias[0x0F] = 10.0
            objective.low.weight.zero_()
            objective.low.bias.fill_(-10.0)
            objective.low.bias[255] = 10.0
        predicted = model.predict_next_code(torch.zeros((1, 8)))
        self.assertEqual(int(predicted.item()), RAW_UNICODE_BASE + 0x10FFFF)

    def test_independent_unicode_byte_baseline_disables_context_parameters(self):
        model = ADGINativeCodeLanguageModel(
            [self.code], d_model=16, n_heads=4, n_layers=1,
            dropout=0.0, max_sequence_length=8, conditional_unicode=False,
        )
        self.assertFalse(model.objective.high_context.weight.requires_grad)
        self.assertFalse(model.objective.middle_context.weight.requires_grad)
        hidden = torch.randn((1, 1, 16), requires_grad=True)
        target = torch.tensor([[RAW_UNICODE_BASE + 0x1F642]], dtype=torch.long)
        loss = model.objective(hidden, target)["loss"]
        prediction = model.objective.greedy_decode(hidden.detach())
        with torch.no_grad():
            model.objective.high_context.weight.fill_(1000.0)
            model.objective.middle_context.weight.fill_(-1000.0)
        altered_loss = model.objective(hidden, target)["loss"]
        altered_prediction = model.objective.greedy_decode(hidden.detach())
        self.assertTrue(torch.equal(prediction, altered_prediction))
        self.assertTrue(torch.allclose(loss, altered_loss))
        loss.backward()
        self.assertIsNone(model.objective.high_context.weight.grad)
        self.assertIsNone(model.objective.middle_context.weight.grad)
        self.assertTrue(torch.isfinite(loss))

    def test_unicode_ablation_flag_requires_boolean(self):
        with self.assertRaisesRegex(TypeError, "conditional_unicode must be a bool"):
            ADGINativeCodeLanguageModel(
                [self.code], d_model=8, n_heads=2, n_layers=1,
                conditional_unicode="false",
            )

    def test_unicode_fallback_learns_conditional_byte_dependencies(self):
        torch.manual_seed(20261231)
        model = ADGINativeCodeLanguageModel(
            [self.code], d_model=16, n_heads=4, n_layers=1,
            dropout=0.0, max_sequence_length=8,
        )
        hidden = torch.randn((1, 1, 16), requires_grad=True)
        scalar = 0x1F642  # high=0, middle=0xF6, low=0x42
        target = torch.tensor([[RAW_UNICODE_BASE + scalar]], dtype=torch.long)
        loss = model.objective(hidden, target)["loss"]
        loss.backward()
        high_grad = model.objective.high_context.weight.grad[1]
        middle_grad = model.objective.middle_context.weight.grad[0xF6]
        self.assertGreater(float(high_grad.abs().sum()), 0.0)
        self.assertGreater(float(middle_grad.abs().sum()), 0.0)

    def test_legacy_unicode_objective_checkpoint_loads_with_independent_heads(self):
        model = ADGINativeCodeLanguageModel(
            [self.code], d_model=8, n_heads=2, n_layers=1,
            dropout=0.0, max_sequence_length=8,
        )
        legacy_state = dict(model.state_dict())
        legacy_state.pop("objective.high_context.weight")
        legacy_state.pop("objective.middle_context.weight")
        restored = ADGINativeCodeLanguageModel(
            [self.code], d_model=8, n_heads=2, n_layers=1,
            dropout=0.0, max_sequence_length=8,
        )
        restored.load_state_dict(legacy_state, strict=True)
        self.assertTrue(torch.equal(
            restored.objective.high_context.weight,
            torch.zeros_like(restored.objective.high_context.weight),
        ))
        self.assertTrue(torch.equal(
            restored.objective.middle_context.weight,
            torch.zeros_like(restored.objective.middle_context.weight),
        ))

    def test_native_objective_keeps_maximum_unicode_scalar_trainable(self):
        model = ADGINativeCodeLanguageModel(
            [self.code], d_model=8, n_heads=2, n_layers=1,
            dropout=0.0, max_sequence_length=8,
        )
        hidden = torch.zeros((1, 1, 8), requires_grad=True)
        target = torch.tensor([[RAW_UNICODE_BASE + 0x10FFFF]], dtype=torch.long)
        loss = model.objective(hidden, target)["loss"]
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(abs(float(model.objective.middle.bias.grad[0xFF])), 0.0)

    def test_unicode_evaluation_reports_byte_and_greedy_codepoint_metrics(self):
        model = ADGINativeCodeLanguageModel(
            [self.code], d_model=8, n_heads=2, n_layers=1,
            dropout=0.0, max_sequence_length=8,
        )
        hidden = torch.randn((1, 3, 8))
        targets = torch.tensor([[
            RAW_UNICODE_BASE + 0x1F642,
            RAW_UNICODE_BASE + 0x10FFFF,
            PAD_CODE,
        ]], dtype=torch.long)
        metrics = model.objective.unicode_evaluation(hidden, targets)
        self.assertEqual(metrics["unicode_codepoints"], 2)
        self.assertGreater(metrics["unicode_nll_sum"], 0.0)
        self.assertGreaterEqual(metrics["unicode_byte_correct"], 0)
        self.assertLessEqual(metrics["unicode_byte_correct"], 6)
        self.assertGreaterEqual(metrics["unicode_codepoint_correct"], 0)
        self.assertLessEqual(metrics["unicode_codepoint_correct"], 2)
        self.assertEqual(metrics["unicode_valid_codepoints"], 2)

    def test_rejects_sequences_longer_than_position_table(self):
        with self.assertRaisesRegex(ValueError, "exceeds max_sequence_length"):
            self.model(torch.tensor([[1] * 33]))


    def test_native_model_can_tie_all_input_code_tables_to_output_weights(self):
        model = ADGINativeCodeLanguageModel(
            [self.code, self.code + 1],
            d_model=16, n_heads=4, n_layers=1,
            dropout=0.0, max_sequence_length=8,
            tie_embeddings=True,
        )
        embedding = model.encoder.code_embedding
        objective = model.objective
        pairs = (
            (embedding.special_embedding.weight, objective.special.weight),
            (embedding.dictionary_embedding.weight, objective.dictionary.weight),
            (embedding.unicode_high_embedding.weight, objective.high.weight),
            (embedding.unicode_mid_embedding.weight, objective.middle.weight),
            (embedding.unicode_low_embedding.weight, objective.low.weight),
        )
        for input_weight, output_weight in pairs:
            self.assertIs(input_weight, output_weight)
            self.assertEqual(input_weight.data_ptr(), output_weight.data_ptr())
        self.assertTrue(model.tie_embeddings)
        unique_parameters = list(model.parameters())
        self.assertEqual(len(unique_parameters), len({id(parameter) for parameter in unique_parameters}))
        inputs = torch.tensor([[1, self.code, RAW_UNICODE_BASE + 0x1F642]])
        targets = torch.tensor([[self.code, RAW_UNICODE_BASE + 0x1F642, 2]])
        loss = model(inputs, targets)["loss"]
        loss.backward()
        for input_weight, _ in pairs:
            self.assertIsNotNone(input_weight.grad)
            self.assertTrue(torch.isfinite(input_weight.grad).all())

    def test_native_model_keeps_input_output_weights_independent_by_default(self):
        model = ADGINativeCodeLanguageModel(
            [self.code], d_model=8, n_heads=2, n_layers=1,
            dropout=0.0, max_sequence_length=8,
        )
        self.assertFalse(model.tie_embeddings)
        self.assertIsNot(
            model.encoder.code_embedding.dictionary_embedding.weight,
            model.objective.dictionary.weight,
        )


if __name__ == "__main__":
    unittest.main()
