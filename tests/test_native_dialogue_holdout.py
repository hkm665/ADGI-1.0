import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from adgi.native_tokenizer import ByteBPETokenizer
from scripts.evaluate_native_dialogue_holdout import (
    _safe_prompt_suffix,
    _select_one_record_per_dialog,
    _truncate_at_role_boundary,
    _visible_generation,
)
from scripts.prepare_crosswoz_eval_corpus import (
    extract_records,
    load_test_payload,
    normalize_dialog_content,
)


def _dialog(dialog_id, contents, roles, dialog_type="S"):
    return {
        "dialog_id": dialog_id,
        "type": dialog_type,
        "goal": ["DO_NOT_LEAK_THIS_ANNOTATION"],
        "messages": {"content": contents, "role": roles},
    }


class NativeDialogueHoldoutTests(unittest.TestCase):
    def test_extracts_only_message_text_and_pairs_user_with_next_system_turn(self):
        payload = {
            "d1": _dialog(
                "d1",
                [
                    "你好，我想找一家适合家庭聚餐的餐馆。",
                    "当然可以，请问您希望人均消费大概是多少？",
                    "人均一百元左右，希望交通方便，最好靠近地铁站。",
                    "我可以根据预算和交通位置帮您筛选合适的餐馆。",
                ],
                ["usr", "sys", "usr", "sys"],
                "M",
            )
        }
        records, excluded = extract_records(payload)
        self.assertEqual(2, len(records))
        self.assertEqual({}, excluded)
        self.assertEqual("d1", records[1]["dialog_id"])
        self.assertIn("User:\n你好", records[0]["prompt"])
        self.assertTrue(records[0]["prompt"].endswith("Assistant:\n"))
        self.assertEqual(
            "当然可以，请问您希望人均消费大概是多少？",
            records[0]["reference_continuation"],
        )
        self.assertNotIn("DO_NOT_LEAK_THIS_ANNOTATION", records[0]["prompt"])
        self.assertEqual("zh", records[0]["language_bucket"])
        self.assertEqual("test", records[0]["source_split"])

    def test_extracts_official_crosswoz_message_object_list_schema(self):
        payload = {
            "2303": {
                "dialog_id": "2303",
                "type": "S",
                "messages": [
                    {"content": "你好，我想找一家餐馆。", "role": "usr", "dialog_act": [["Request"]]},
                    {"content": "当然可以，我可以帮您查找。", "role": "sys", "sys_state": {"private": "must not leak"}},
                    {"content": "希望人均消费在一百元以内。", "role": "usr", "user_state": {"private": "must not leak"}},
                    {"content": "我会优先筛选预算合适的餐馆。", "role": "sys", "sys_state": {"private": "must not leak"}},
                ],
            }
        }
        records, excluded = extract_records(payload)
        self.assertEqual(2, len(records))
        self.assertEqual({}, excluded)
        self.assertIn("User:\n你好", records[0]["prompt"])
        self.assertTrue(records[0]["prompt"].endswith("Assistant:\n"))
        self.assertNotIn("private", records[0]["prompt"])
        self.assertEqual("当然可以，我可以帮您查找。", records[0]["reference_continuation"])

    def test_extracts_no_pair_when_user_turn_is_not_followed_by_system_turn(self):
        payload = {
            "d1": _dialog(
                "d1",
                ["你好", "我还有一个问题"],
                ["usr", "usr"],
            )
        }
        records, excluded = extract_records(payload)
        self.assertEqual([], records)
        self.assertEqual(2, excluded["user_turn_without_system_response"])

    def test_contact_and_url_patterns_are_quarantined(self):
        payload = {
            "d1": _dialog(
                "d1",
                ["请拨打 010-12345678 联系我。", "好的，我会帮您查询。"],
                ["usr", "sys"],
            )
        }
        records, excluded = extract_records(payload)
        self.assertEqual([], records)
        self.assertEqual(1, excluded["contact_or_url_pattern"])

    def test_dialog_content_normalization_removes_role_labels(self):
        self.assertEqual(
            "你好 世界",
            normalize_dialog_content("User:\n你好\n\nAssistant:\n世界"),
        )
        self.assertEqual(
            "你好 世界",
            normalize_dialog_content("用户：你好\n系统：世界"),
        )

    def test_test_archive_loader_requires_single_json_member(self):
        payload = {
            "d1": _dialog("d1", ["你好", "您好，很高兴为您服务。"], ["usr", "sys"])
        }
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "test.json.zip"
            with zipfile.ZipFile(archive, "w") as bundle:
                bundle.writestr("test.json", json.dumps(payload, ensure_ascii=False))
            loaded, member = load_test_payload(archive)
        self.assertEqual("test.json", member)
        self.assertEqual("d1", next(iter(loaded.values()))["dialog_id"])

    def test_selection_keeps_one_turn_per_distinct_dialog_and_is_deterministic(self):
        tokenizer = ByteBPETokenizer()
        records = []
        for dialog_id in ("a", "b", "c"):
            for turn in range(3):
                records.append({
                    "sample_id": f"{dialog_id}-{turn}",
                    "dialog_id": dialog_id,
                    "prompt": f"用户：问题{dialog_id}{turn}\n系统：",
                    "reference_continuation": "这是一个足够长的中文回复内容，用于通过最小参考长度门槛。",
                })
        first, report = _select_one_record_per_dialog(
            records, tokenizer=tokenizer, min_reference_tokens=16,
            samples=2, seed=23,
        )
        second, _ = _select_one_record_per_dialog(
            records, tokenizer=tokenizer, min_reference_tokens=16,
            samples=2, seed=23,
        )
        self.assertEqual([row["sample_id"] for row in first], [row["sample_id"] for row in second])
        self.assertEqual(2, len(first))
        self.assertEqual(2, len({row["dialog_id"] for row in first}))
        self.assertEqual(3, report["eligible_distinct_dialog_count"])

    def test_short_reference_turns_do_not_count_toward_review_minimum(self):
        tokenizer = ByteBPETokenizer()
        records = [
            {
                "sample_id": "short",
                "dialog_id": "short-dialog",
                "prompt": "用户：你好\n系统：",
                "reference_continuation": "好",
            },
            {
                "sample_id": "long",
                "dialog_id": "long-dialog",
                "prompt": "用户：你好\n系统：",
                "reference_continuation": "这是一个长度足够的中文参考回答内容。",
            },
        ]
        selected, report = _select_one_record_per_dialog(
            records, tokenizer=tokenizer, min_reference_tokens=16,
            samples=50, seed=7,
        )
        self.assertEqual(["long"], [row["sample_id"] for row in selected])
        self.assertEqual(1, report["rejected_short_reference_turn_count"])
        self.assertEqual(1, report["eligible_distinct_dialog_count"])

    def test_truncates_after_next_user_turn_marker(self):
        visible, reason = _truncate_at_role_boundary(
            "这是当前回复。\\nUser:\\n下一轮用户消息。\\nAssistant:\\n后续回复。"
        )
        self.assertEqual("这是当前回复。", visible)
        self.assertEqual("next_user_turn", reason)

    def test_truncates_unexpected_duplicate_assistant_marker(self):
        visible, reason = _truncate_at_role_boundary(
            "这是当前回复。\\nAssistant:\\n不应继续生成第二个助手轮次。"
        )
        self.assertEqual("这是当前回复。", visible)
        self.assertEqual("unexpected_assistant_marker", reason)

    def test_keeps_text_when_no_role_boundary_is_generated(self):
        text = "这是当前回复，没有生成下一个角色标记。"
        visible, reason = _truncate_at_role_boundary(text)
        self.assertEqual(text, visible)
        self.assertEqual("no_role_boundary", reason)

    def test_visible_generation_truncates_and_records_role_stop_reason(self):
        tokenizer = ByteBPETokenizer()
        raw_ids = tokenizer.encode(
            "当前回复。\\nUser:\\n下一轮用户消息。",
            add_bos=False,
            add_eos=False,
        )
        visible, visible_ids, diagnostics = _visible_generation(
            tokenizer, raw_ids, max_new_tokens=80
        )
        self.assertEqual("当前回复。", visible)
        self.assertEqual("next_user_turn", diagnostics["stop_reason"])
        self.assertEqual(len(raw_ids), diagnostics["raw_generated_token_count"])
        self.assertEqual(len(visible_ids), diagnostics["visible_token_count"])

    def test_visible_generation_records_terminal_eos(self):
        tokenizer = ByteBPETokenizer()
        raw_ids = tokenizer.encode("完成", add_bos=False, add_eos=True)
        visible, visible_ids, diagnostics = _visible_generation(
            tokenizer, raw_ids, max_new_tokens=80
        )
        self.assertEqual("完成", visible)
        self.assertEqual("eos", diagnostics["stop_reason"])
        self.assertTrue(diagnostics["eos_terminated"])
        self.assertEqual(len(raw_ids), diagnostics["raw_generated_token_count"])
        self.assertEqual(len(raw_ids) - 1, diagnostics["raw_content_token_count"])
        self.assertEqual(len(tokenizer.encode("完成", add_bos=False, add_eos=False)), len(visible_ids))

    def test_prompt_suffix_preserves_complete_utf8_characters(self):
        tokenizer = ByteBPETokenizer()
        prompt_ids = _safe_prompt_suffix(
            tokenizer, "ABC你好", max_prompt_tokens=4
        )
        self.assertEqual(tokenizer.BOS, prompt_ids[0])
        self.assertEqual("好", tokenizer.decode(prompt_ids[1:], errors="strict"))


if __name__ == "__main__":
    unittest.main()
