from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.generate_compositionality_probe import generate_probe
from adgi.halc import HALCPairedTokenIDAdapter, HALCTokenizer


def sample_spec() -> dict:
    return {
        "schema": "adgi-compositionality-probe-spec-v1",
        "families": [{
            "family_id": "approval",
            "family_completeness": True,
            "components": [
                {"component_id": "role_manager", "surface": "经理"},
                {"component_id": "role_director", "surface": "总监"},
                {"component_id": "role_legal", "surface": "法务"},
                {"component_id": "action_approval", "surface": "审批"},
            ],
            "seen_members": [
                {"member_id": "manager_approval", "component_ids": ["role_manager", "action_approval"],
                 "surface": "经理审批", "frequency": 3},
                {"member_id": "director_approval", "component_ids": ["role_director", "action_approval"],
                 "surface": "总监审批", "frequency": 2},
            ],
            "heldout_members": [
                {"member_id": "legal_approval", "component_ids": ["role_legal", "action_approval"],
                 "surface": "法务审批"},
            ],
            "selective_member_ids": ["manager_approval"],
        }],
    }


class CompositionalityProbeGeneratorTests(unittest.TestCase):
    def test_builds_paired_arms_with_shared_raw_splits_and_different_phrase_lexicons(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            manifest = generate_probe(sample_spec(), output)
            selective = json.loads((output / "arms/selective/lexicon.json").read_text(encoding="utf-8"))
            all_whole = json.loads((output / "arms/all_whole_phrase/lexicon.json").read_text(encoding="utf-8"))
            train = [json.loads(line) for line in (output / "train.jsonl").read_text(encoding="utf-8").splitlines()]
            test = [json.loads(line) for line in (output / "test.jsonl").read_text(encoding="utf-8").splitlines()]

            selective_phrases = {entry["surface"] for entry in selective["entries"] if entry["kind"] == "phrase"}
            all_whole_phrases = {entry["surface"] for entry in all_whole["entries"] if entry["kind"] == "phrase"}
            self.assertEqual(selective_phrases, {"经理审批"})
            self.assertEqual(all_whole_phrases, {"经理审批", "总监审批"})
            self.assertTrue(manifest["heldout_surfaces_absent_from_non_test_splits"])
            self.assertFalse(manifest["vocabulary_size_matched_between_arms"])
            self.assertFalse(manifest["model_training_allowed"])
            budget = manifest["model_parameter_budget_plan"]
            self.assertEqual(budget["embedding_rows_per_arm"], 266)
            self.assertEqual(budget["reserved_rows_per_arm"], {
                "selective": 1, "all_whole_phrase": 0,
            })
            self.assertEqual(budget["reserved_rows_per_arm"], {
                "selective": 1, "all_whole_phrase": 0,
            })
            self.assertEqual(budget["model_config_contract"]["vocab_size"], 266)
            selective_map = json.loads(
                (output / "arms/selective/model_id_map.json").read_text(encoding="utf-8")
            )
            all_whole_map = json.loads(
                (output / "arms/all_whole_phrase/model_id_map.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                selective_map["model_token_id_by_surface"],
                all_whole_map["model_token_id_by_surface"],
            )
            self.assertEqual(
                selective_map["reserved_token_ids"],
                [selective_map["model_token_id_by_surface"]["总监审批"]],
            )
            for surface in ("经理", "总监", "法务", "审批"):
                self.assertEqual(
                    selective_map["model_token_id_by_surface"][surface],
                    all_whole_map["model_token_id_by_surface"][surface],
                )
            for local_id, model_id in selective_map["local_token_id_to_model_token_id"].items():
                self.assertEqual(selective_map["model_token_id_to_local_token_id"][str(model_id)],
                                 int(local_id))
            self.assertEqual(
                budget["reserved_token_ids_per_arm"]["selective"],
                selective_map["reserved_token_ids"],
            )
            selective_tokenizer = HALCTokenizer.from_metadata(selective, allow_unreviewed=True)
            all_whole_tokenizer = HALCTokenizer.from_metadata(all_whole, allow_unreviewed=True)
            selective_adapter = HALCPairedTokenIDAdapter(selective_tokenizer, selective_map)
            all_whole_adapter = HALCPairedTokenIDAdapter(all_whole_tokenizer, all_whole_map)
            for surface in ("经理", "总监", "法务", "审批"):
                self.assertEqual(
                    selective_adapter.encode(surface, add_bos=False),
                    all_whole_adapter.encode(surface, add_bos=False),
                )
            self.assertEqual(
                selective_adapter.decode(selective_adapter.encode("法务审批", add_bos=False)),
                "法务审批",
            )
            self.assertEqual(budget["model_config_contract"]["reserved_token_ids_field"],
                             "NativeTransformerConfig.reserved_token_ids")
            self.assertTrue(budget["reserved_output_classes_must_be_masked"])
            self.assertNotIn("法务审批", "".join(row["text"] for row in train))
            self.assertTrue(any(row["task_type"] == "unseen_composition" for row in test))
            self.assertTrue(any(row["task_type"] == "variable_substitution" for row in test))
            self.assertEqual(manifest["splits"]["train"]["records"], len(train))
            for arm in ("selective", "all_whole_phrase"):
                metrics = json.loads((output / f"arms/{arm}/metrics.json").read_text(encoding="utf-8"))
                heldout = metrics["heldout_composition_checks"][0]
                self.assertEqual(heldout["encoded_component_sequence"], ["法务", "审批"])
                self.assertTrue(heldout["component_sequence_matches"])
                self.assertFalse(heldout["whole_phrase_token_present"])
                self.assertTrue(heldout["exact_round_trip"])
            self.assertEqual(manifest["arms"]["selective"]["actual_vocab_size"],
                             manifest["arms"]["all_whole_phrase"]["actual_vocab_size"] - 1)

    def test_deduplicates_shared_components_across_families(self) -> None:
        spec = sample_spec()
        spec["families"].append({
            "family_id": "leave_approval",
            "family_completeness": True,
            "components": [
                {"component_id": "role_employee", "surface": "员工"},
                {"component_id": "role_department", "surface": "部门"},
                {"component_id": "role_union", "surface": "工会"},
                {"component_id": "action_approval", "surface": "审批"},
            ],
            "seen_members": [
                {"member_id": "employee_approval", "component_ids": ["role_employee", "action_approval"],
                 "surface": "员工审批", "frequency": 2},
                {"member_id": "department_approval", "component_ids": ["role_department", "action_approval"],
                 "surface": "部门审批", "frequency": 2},
            ],
            "heldout_members": [
                {"member_id": "union_approval", "component_ids": ["role_union", "action_approval"],
                 "surface": "工会审批"},
            ],
            "selective_member_ids": ["employee_approval"],
        })
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            manifest = generate_probe(spec, output)
            lexicon = json.loads((output / "arms/selective/lexicon.json").read_text(encoding="utf-8"))
            surfaces = [entry["surface"] for entry in lexicon["entries"]]
            self.assertEqual(surfaces.count("审批"), 1)
            self.assertEqual(len(manifest["family_ids"]), 2)
            self.assertEqual(len(manifest["heldout_member_ids"]), 2)
            self.assertEqual(manifest["component_surface_independent_exposure_counts"]["审批"], 4)
            selective_map = json.loads(
                (output / "arms/selective/model_id_map.json").read_text(encoding="utf-8")
            )
            all_whole_map = json.loads(
                (output / "arms/all_whole_phrase/model_id_map.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                selective_map["model_token_id_by_surface"],
                all_whole_map["model_token_id_by_surface"],
            )
            self.assertEqual(
                manifest["model_parameter_budget_plan"]["reserved_token_ids_per_arm"]["selective"],
                selective_map["reserved_token_ids"],
            )
            self.assertEqual(
                manifest["model_parameter_budget_plan"]["reserved_token_ids_per_arm"]["all_whole_phrase"],
                [],
            )
            for surface in ("审批", "员工", "部门", "工会", "经理", "总监", "法务"):
                self.assertEqual(
                    selective_map["model_token_id_by_surface"][surface],
                    all_whole_map["model_token_id_by_surface"][surface],
                )

    def test_requires_explicit_complete_family(self) -> None:
        spec = sample_spec()
        spec["families"][0]["family_completeness"] = False
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "family_completeness"):
                generate_probe(spec, Path(directory))

    def test_rejects_heldout_surface_leakage_inside_seen_member(self) -> None:
        spec = sample_spec()
        family = spec["families"][0]
        family["components"].append({"component_id": "suffix_flow", "surface": "流程"})
        family["seen_members"].append({
            "member_id": "legal_approval_flow",
            "component_ids": ["role_legal", "action_approval", "suffix_flow"],
            "surface": "法务审批流程",
            "frequency": 1,
        })
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "leaked into a non-test split"):
                generate_probe(spec, Path(directory))

    def test_rejects_member_surface_that_does_not_match_components(self) -> None:
        spec = sample_spec()
        spec["families"][0]["heldout_members"][0]["surface"] = "法务复核"
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "exact concatenation"):
                generate_probe(spec, Path(directory))


if __name__ == "__main__":
    unittest.main()
