import json
import unittest

from adgi.native_semantic_prompt import (
    SEMANTIC_FRAME_PROMPT_V1,
    SEMANTIC_FRAME_PROMPT_V2,
    build_semantic_frame_prompt,
)
from adgi.native_sft_data import SemanticSFTExample, _prompt as sft_prompt


class NativeSemanticPromptTests(unittest.TestCase):
    def test_v1_prompt_remains_byte_compatible(self):
        text = "查一下员工 E-123。"
        context = {"recent_turns": []}
        fields = (
            "operation_hint,arguments,speech_act,entities,relations,constraints,"
            "temporal_context,coreferences,ambiguities,clarification_questions"
        )
        expected = (
            f"JSON frame fields: {fields}. No invented facts. Input="
            + json.dumps(
                {"text": text, "context": context},
                ensure_ascii=False, separators=(",", ":"), allow_nan=False,
            )
        )
        self.assertEqual(
            build_semantic_frame_prompt(text, context, version=SEMANTIC_FRAME_PROMPT_V1),
            expected,
        )

    def test_v2_prompt_preserves_semantic_rules_and_exact_input(self):
        text = "不是周一，是周二；只改日期。"
        context = {"recent_turns": [{"turn_id": "t1", "text": "周一开会"}]}
        prompt = build_semantic_frame_prompt(
            text, context, version=SEMANTIC_FRAME_PROMPT_V2
        )
        self.assertIn("Treat user statements as claims, not verified facts", prompt)
        self.assertIn("negation, modality", prompt)
        self.assertIn("A correction replaces only its stated scope", prompt)
        self.assertIn("Mark unresolved references or ambiguity", prompt)
        self.assertIn("never authorization", prompt)
        self.assertIn("every listed field", prompt)
        self.assertIn("discourse_updates", prompt)
        self.assertIn("target_turn_id", prompt)
        self.assertIn("Never claim a prior turn was changed", prompt)
        payload = json.loads(prompt.split("Input=", 1)[1])
        self.assertEqual(payload, {"text": text, "context": context})

    def test_sft_uses_the_same_v2_prompt_contract(self):
        example = SemanticSFTExample(
            example_id="example-1",
            group_id="correction",
            text="不是周一，是周二。",
            target={"speech_act": "correction"},
            context={"recent_turns": []},
        )
        self.assertEqual(
            sft_prompt(example),
            build_semantic_frame_prompt(
                example.text, example.context, version=SEMANTIC_FRAME_PROMPT_V2
            ),
        )

    def test_provider_uses_the_prompt_version_pinned_by_checkpoint(self):
        from adgi.native_language_provider import NativeTransformerLanguageProvider

        provider = NativeTransformerLanguageProvider.__new__(NativeTransformerLanguageProvider)
        provider.prompt_contract_version = SEMANTIC_FRAME_PROMPT_V2
        text, context = "他改到哪里了？", {"recent_turns": [{"text": "员工 E-123"}]}
        self.assertEqual(
            provider._prompt(text, context),
            build_semantic_frame_prompt(
                text, context, version=SEMANTIC_FRAME_PROMPT_V2
            ),
        )

    def test_unknown_prompt_contract_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "unsupported semantic prompt contract"):
            build_semantic_frame_prompt("hello", {}, version="unrecognized-v9")

    def test_non_finite_context_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Out of range float"):
            build_semantic_frame_prompt("hello", {"score": float("inf")}, version=SEMANTIC_FRAME_PROMPT_V2)


if __name__ == "__main__":
    unittest.main()
