#!/usr/bin/env python3
"""Generate paired, leak-checked compositionality probes for HALC research.

The generator creates identical raw train/validation/test text for two lexicon
arms. Only the approved phrase entries differ: selective admits a curated
subset of seen phrases; all_whole_phrase admits every seen family member.
Held-out combinations never enter either training lexicon.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from adgi.halc import BASE_VOCAB_SIZE, DictionaryEntry, HALCTokenizer, is_fixed_literal_candidate

SCHEMA = "adgi-compositionality-probe-spec-v1"
GENERATOR = "adgi-compositionality-probe-generator-v2"


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _jsonl(rows: list[dict]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)


def _validate_spec(spec: dict) -> list[dict]:
    if not isinstance(spec, dict) or spec.get("schema") != SCHEMA:
        raise ValueError(f"spec schema must be {SCHEMA}")
    families = spec.get("families")
    if not isinstance(families, list) or not families:
        raise ValueError("families must be a non-empty array")
    family_ids: set[str] = set()
    normalized = []
    for family in families:
        if not isinstance(family, dict):
            raise ValueError("each family must be an object")
        family_id = family.get("family_id")
        if not isinstance(family_id, str) or not family_id or family_id in family_ids:
            raise ValueError("family_id must be a unique non-empty string")
        family_ids.add(family_id)
        if family.get("family_completeness") is not True:
            raise ValueError(f"{family_id}: family_completeness must be explicitly true")
        raw_components = family.get("components")
        if not isinstance(raw_components, list) or len(raw_components) < 2:
            raise ValueError(f"{family_id}: at least two components are required")
        components: dict[str, str] = {}
        surfaces: set[str] = set()
        for item in raw_components:
            if not isinstance(item, dict):
                raise ValueError(f"{family_id}: component must be an object")
            cid, surface = item.get("component_id"), item.get("surface")
            if not isinstance(cid, str) or not cid or cid in components:
                raise ValueError(f"{family_id}: component_id must be unique and non-empty")
            if not isinstance(surface, str) or not is_fixed_literal_candidate(surface):
                raise ValueError(f"{family_id}: invalid fixed component surface {surface!r}")
            if surface in surfaces:
                raise ValueError(f"{family_id}: component surfaces must be unique")
            components[cid] = surface
            surfaces.add(surface)

        seen = family.get("seen_members")
        heldout = family.get("heldout_members")
        selected = family.get("selective_member_ids")
        if not isinstance(seen, list) or not seen or not isinstance(heldout, list) or not heldout:
            raise ValueError(f"{family_id}: seen_members and heldout_members must be non-empty arrays")
        if not isinstance(selected, list) or not selected:
            raise ValueError(f"{family_id}: selective_member_ids must be a non-empty array")
        seen_ids: set[str] = set()
        heldout_ids: set[str] = set()
        for is_heldout, members, target_ids in ((False, seen, seen_ids), (True, heldout, heldout_ids)):
            for member in members:
                if not isinstance(member, dict):
                    raise ValueError(f"{family_id}: member must be an object")
                mid = member.get("member_id")
                cids = member.get("component_ids")
                surface = member.get("surface")
                if not isinstance(mid, str) or not mid or mid in target_ids:
                    raise ValueError(f"{family_id}: member_id must be unique within its split")
                if not isinstance(cids, list) or len(cids) < 2 or any(cid not in components for cid in cids):
                    raise ValueError(f"{family_id}/{mid}: component_ids must reference at least two known components")
                expected = "".join(components[cid] for cid in cids)
                if surface != expected:
                    raise ValueError(f"{family_id}/{mid}: surface must equal the exact concatenation of component surfaces")
                if not is_fixed_literal_candidate(surface):
                    raise ValueError(f"{family_id}/{mid}: member surface is not a fixed literal")
                target_ids.add(mid)
                if not is_heldout:
                    frequency = member.get("frequency")
                    if isinstance(frequency, bool) or not isinstance(frequency, int) or frequency < 1:
                        raise ValueError(f"{family_id}/{mid}: frequency must be a positive integer")
        if seen_ids & heldout_ids:
            raise ValueError(f"{family_id}: seen and held-out member IDs overlap")
        if len(set(selected)) != len(selected) or not set(selected).issubset(seen_ids):
            raise ValueError(f"{family_id}: selective_member_ids must be unique seen member IDs")
        if len({m["surface"] for m in seen + heldout}) != len(seen) + len(heldout):
            raise ValueError(f"{family_id}: member surfaces must be unique")
        normalized.append({
            "family_id": family_id,
            "components": components,
            "seen_members": seen,
            "heldout_members": heldout,
            "selective_member_ids": set(selected),
        })
    return normalized


def _make_entries(family: dict, arm: str) -> list[DictionaryEntry]:
    entries = [
        DictionaryEntry(surface=surface, kind="word", frequency=2, language="zh")
        for surface in family["components"].values()
    ]
    phrase_members = family["seen_members"]
    if arm == "selective":
        phrase_members = [m for m in phrase_members if m["member_id"] in family["selective_member_ids"]]
    elif arm != "all_whole_phrase":
        raise ValueError(f"unsupported arm: {arm}")
    entries.extend(
        DictionaryEntry(surface=m["surface"], kind="phrase", frequency=m["frequency"], language="zh")
        for m in phrase_members
    )
    return entries


def _measure_arm(rows_by_split: dict[str, list[dict]], entries: list[DictionaryEntry]) -> dict:
    tokenizer = HALCTokenizer(entries)
    phrase_ids = {
        BASE_VOCAB_SIZE + i
        for i, entry in enumerate(tokenizer.entries)
        if entry.kind == "phrase"
    }
    split_metrics = {}
    for split, rows in rows_by_split.items():
        total_tokens = 0
        phrase_hits = 0
        source_bytes = 0
        for row in rows:
            ids = tokenizer.encode(row["text"], add_bos=False, add_eos=False)
            total_tokens += len(ids)
            phrase_hits += sum(token_id in phrase_ids for token_id in ids)
            source_bytes += len(row["text"].encode("utf-8"))
        split_metrics[split] = {
            "records": len(rows),
            "source_utf8_bytes": source_bytes,
            "token_count": total_tokens,
            "phrase_token_hits": phrase_hits,
            "tokens_per_source_byte": total_tokens / source_bytes if source_bytes else 0.0,
        }
    test_rows = rows_by_split["test"]
    token_to_entry = {
        BASE_VOCAB_SIZE + i: entry
        for i, entry in enumerate(tokenizer.entries)
    }
    heldout_decomposition = []
    for row in test_rows:
        if row["task_type"] != "unseen_composition":
            continue
        member_surface = row["member_surface"]
        component_surfaces = row["component_surfaces"]
        ids = tokenizer.encode(member_surface, add_bos=False, add_eos=False)
        encoded_component_sequence = [
            token_to_entry[token_id].surface
            for token_id in ids
            if token_id in token_to_entry and token_to_entry[token_id].kind == "word"
        ]
        component_sequence_matches = encoded_component_sequence == component_surfaces
        if not component_sequence_matches:
            raise ValueError(
                f"held-out member {row['member_id']} did not encode as its declared components: "
                f"{encoded_component_sequence!r} != {component_surfaces!r}"
            )
        heldout_decomposition.append({
            "member_id": row["member_id"],
            "component_surfaces": component_surfaces,
            "encoded_component_sequence": encoded_component_sequence,
            "component_sequence_matches": component_sequence_matches,
            "encoded_token_count": len(ids),
            "whole_phrase_token_present": any(token_id in phrase_ids for token_id in ids),
            "exact_round_trip": tokenizer.decode(ids) == member_surface,
        })
    return {
        "actual_vocab_size": tokenizer.vocab_size,
        "dictionary_entries": len(tokenizer.entries),
        "dictionary_sha256": tokenizer.dictionary_sha256,
        "split_metrics": split_metrics,
        "heldout_composition_checks": heldout_decomposition,
        "limitations": [
            "Synthetic pipeline probe only; not evidence of learned semantic generalization.",
            "HALC phrase matching is literal substring matching; no semantic matching is performed.",
        ],
    }, tokenizer.to_metadata()


def generate_probe(spec: dict, output_dir: Path) -> dict:
    families = _validate_spec(spec)
    train_rows: list[dict] = []
    validation_rows: list[dict] = []
    test_rows: list[dict] = []
    component_exposures: dict[str, int] = {}
    component_surface_exposures: dict[str, int] = {}
    train_surfaces: set[str] = set()
    heldout_surfaces: set[str] = set()

    for family in families:
        fid = family["family_id"]
        components = family["components"]
        for cid, surface in components.items():
            component_exposures[f"{fid}:{cid}"] = 2
            component_surface_exposures[surface] = component_surface_exposures.get(surface, 0) + 2
            train_rows.extend([
                {"id": f"{fid}:component:{cid}:0", "split": "train", "family_id": fid,
                 "task_type": "component_exposure", "component_id": cid, "text": f"{surface}是一个独立流程要素。样本编号 {fid}-{cid}-A。"},
                {"id": f"{fid}:component:{cid}:1", "split": "train", "family_id": fid,
                 "task_type": "component_exposure", "component_id": cid, "text": f"本记录只提及{surface}，用于识别单独要素。样本编号 {fid}-{cid}-B。"},
            ])
        for member in family["seen_members"]:
            train_surfaces.add(member["surface"])
            for index in range(member["frequency"]):
                train_rows.append({
                    "id": f"{fid}:seen:{member['member_id']}:{index}",
                    "split": "train",
                    "family_id": fid,
                    "member_id": member["member_id"],
                    "component_ids": member["component_ids"],
                    "task_type": "seen_phrase_training",
                    "text": f"{member['surface']}完成后，流程进入下一阶段。记录号 {member['member_id']}-{index}。",
                })
            validation_rows.append({
                "id": f"{fid}:seen-control:{member['member_id']}",
                "split": "validation",
                "family_id": fid,
                "member_id": member["member_id"],
                "task_type": "seen_phrase_control",
                "text": f"{member['surface']}完成后，请报告组成要素。验证编号 {member['member_id']}。",
                "expected_components": [components[cid] for cid in member["component_ids"]],
            })
        for member in family["heldout_members"]:
            heldout_surfaces.add(member["surface"])
            component_surfaces = [components[cid] for cid in member["component_ids"]]
            test_rows.append({
                "id": f"{fid}:unseen:{member['member_id']}",
                "split": "test",
                "family_id": fid,
                "member_id": member["member_id"],
                "member_surface": member["surface"],
                "component_surfaces": component_surfaces,
                "task_type": "unseen_composition",
                "text": f"{member['surface']}完成后，请报告组成要素。测试编号 {member['member_id']}。",
                "expected_components": component_surfaces,
            })
            for amount in (1500, 2300):
                test_rows.append({
                    "id": f"{fid}:variable:{member['member_id']}:{amount}",
                    "split": "test",
                    "family_id": fid,
                    "member_id": member["member_id"],
                    "task_type": "variable_substitution",
                    "variable": {"name": "amount", "type": "currency_amount", "value": amount, "unit": "CNY"},
                    "text": f"金额为 {amount} 元时，执行{member['surface']}。变量测试 {member['member_id']}-{amount}。",
                    "expected_components": component_surfaces,
                })

    non_test_texts = [row["text"] for row in train_rows + validation_rows]
    for surface in heldout_surfaces:
        if any(surface in text for text in non_test_texts):
            raise ValueError(f"held-out composition leaked into a non-test split: {surface!r}")
    if len({row["text"] for row in train_rows}) != len(train_rows):
        raise ValueError("duplicate training text rows detected")
    if len({row["id"] for rows in (train_rows, validation_rows, test_rows) for row in rows}) != sum(map(len, (train_rows, validation_rows, test_rows))):
        raise ValueError("duplicate record IDs detected")

    rows_by_split = {"train": train_rows, "validation": validation_rows, "test": test_rows}
    arms = {}
    for arm in ("selective", "all_whole_phrase"):
        entries_by_surface: dict[str, DictionaryEntry] = {}
        for family in families:
            for entry in _make_entries(family, arm):
                existing = entries_by_surface.get(entry.surface)
                if existing is None:
                    entries_by_surface[entry.surface] = entry
                elif existing.kind == "word" and entry.kind == "word" and existing.language == entry.language:
                    # A shared lexical component is one vocabulary item even
                    # when multiple independently curated families use it.
                    continue
                else:
                    raise ValueError(
                        f"{arm}: non-component dictionary surface collides across families: {entry.surface!r}"
                    )
        all_entries = list(entries_by_surface.values())
        metrics, metadata = _measure_arm(rows_by_split, all_entries)
        arms[arm] = {"metrics": metrics, "lexicon": metadata}

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "train.jsonl").write_text(_jsonl(train_rows), encoding="utf-8")
    (output_dir / "validation.jsonl").write_text(_jsonl(validation_rows), encoding="utf-8")
    (output_dir / "test.jsonl").write_text(_jsonl(test_rows), encoding="utf-8")
    for arm, payload in arms.items():
        arm_dir = output_dir / "arms" / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        (arm_dir / "lexicon.json").write_text(json.dumps(payload["lexicon"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (arm_dir / "metrics.json").write_text(json.dumps(payload["metrics"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Build one stable union ID space. Per-arm HALCTokenizer IDs are local
    # to each sorted lexicon; using them directly would shift shared component
    # rows whenever one arm admits an extra phrase.
    union_entries = arms["all_whole_phrase"]["lexicon"]["entries"]
    model_token_id_by_surface = {
        entry["surface"]: BASE_VOCAB_SIZE + index
        for index, entry in enumerate(union_entries)
    }
    common_model_rows = BASE_VOCAB_SIZE + len(union_entries)
    model_id_maps = {}
    reserved_ids_by_arm = {}
    for arm, payload in arms.items():
        local_entries = payload["lexicon"]["entries"]
        # Special and byte-fallback IDs remain identity-mapped; dictionary
        # IDs are remapped into the stable union vocabulary.
        local_to_model = {
            str(token_id): token_id for token_id in range(BASE_VOCAB_SIZE)
        }
        local_to_model.update({
            str(BASE_VOCAB_SIZE + index): model_token_id_by_surface[entry["surface"]]
            for index, entry in enumerate(local_entries)
        })
        local_surfaces = {entry["surface"] for entry in local_entries}
        reserved_ids = sorted(
            model_token_id_by_surface[surface]
            for surface in model_token_id_by_surface
            if surface not in local_surfaces
        )
        reserved_ids_by_arm[arm] = reserved_ids
        model_id_maps[arm] = {
            "schema": "adgi-paired-model-token-id-map-v1",
            "model_vocab_size": common_model_rows,
            "base_vocab_size": BASE_VOCAB_SIZE,
            "local_token_id_to_model_token_id": local_to_model,
            "model_token_id_to_local_token_id": {
                str(model_id): int(local_id)
                for local_id, model_id in local_to_model.items()
            },
            "model_token_id_by_surface": model_token_id_by_surface,
            "reserved_token_ids": reserved_ids,
        }
    manifest = {
        "schema": "adgi-compositionality-probe-manifest-v2",
        "generator": GENERATOR,
        "spec_sha256": hashlib.sha256(_canonical(spec)).hexdigest(),
        "synthetic": True,
        "human_annotated": False,
        "semantic_generalization_evaluated": False,
        "splits": {name: {"records": len(rows), "sha256": hashlib.sha256(_jsonl(rows).encode("utf-8")).hexdigest()}
                   for name, rows in rows_by_split.items()},
        "family_ids": [family["family_id"] for family in families],
        "seen_member_ids": [m["member_id"] for f in families for m in f["seen_members"]],
        "heldout_member_ids": [m["member_id"] for f in families for m in f["heldout_members"]],
        "heldout_surfaces_absent_from_non_test_splits": True,
        "vocabulary_size_matched_between_arms": (
            arms["selective"]["metrics"]["actual_vocab_size"]
            == arms["all_whole_phrase"]["metrics"]["actual_vocab_size"]
        ),
        "model_training_allowed": False,
        "model_parameter_budget_plan": {
            "status": "planning_only",
            "embedding_rows_per_arm": common_model_rows,
            "reserved_rows_per_arm": {
                name: len(reserved_ids_by_arm[name])
                for name in arms
            },
            "reserved_token_ids_per_arm": reserved_ids_by_arm,
            "shared_model_token_id_by_surface": model_token_id_by_surface,
            "model_id_map_sha256_per_arm": {
                name: hashlib.sha256(_canonical(model_id_maps[name])).hexdigest()
                for name in arms
            },
            "model_config_contract": {
                "vocab_size": common_model_rows,
                "reserved_token_ids_field": "NativeTransformerConfig.reserved_token_ids",
                "input_reserved_ids_rejected": True,
                "reserved_output_logits_masked": True,
                "reserved_training_targets_rejected": True
            },
            "reserved_output_classes_must_be_masked": True,
            "reserved_rows_must_never_appear_as_training_targets": True,
        },
        "component_independent_exposure_counts": component_exposures,
        "component_surface_independent_exposure_counts": component_surface_exposures,
        "arms": {
            name: {
                "actual_vocab_size": payload["metrics"]["actual_vocab_size"],
                "dictionary_sha256": payload["metrics"]["dictionary_sha256"],
                "model_id_map_sha256": hashlib.sha256(_canonical(model_id_maps[name])).hexdigest(),
                "phrase_token_hits_train": payload["metrics"]["split_metrics"]["train"]["phrase_token_hits"],
                "phrase_token_hits_validation": payload["metrics"]["split_metrics"]["validation"]["phrase_token_hits"],
                "phrase_token_hits_test": payload["metrics"]["split_metrics"]["test"]["phrase_token_hits"],
            } for name, payload in arms.items()
        },
        "caveats": [
            "The same raw train/validation/test records are used by both arms; only phrase lexicon admission differs.",
            "Selective and all-whole phrase lexicons are synthetic experimental interventions, not approved production vocabulary.",
            "The probe generator verifies data construction and literal encoding only; a trained model is required to evaluate semantic compositional generalization.",
            "Near-duplicate semantic leakage is not inferred automatically; families and member combinations require curated review.",
        ],
    }
    for arm, model_id_map in model_id_maps.items():
        arm_dir = output_dir / "arms" / arm
        (arm_dir / "model_id_map.json").write_text(
            json.dumps(model_id_map, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    manifest = generate_probe(spec, args.output_dir)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
