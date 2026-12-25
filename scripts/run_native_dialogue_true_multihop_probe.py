#!/usr/bin/env python3
"""From-scratch relational join probe with distractor facts and unseen world assignments."""
import argparse
import hashlib
import itertools
import json
import random
import unicodedata
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from adgi.dialogue_prompt import bounded_prompt_ids, render_prompt
from adgi.native_dialogue_sft_data import DialogueExample, DialogueSFTDataset, collate_dialogue_sft
from adgi.native_training import NativeTrainingConfig, load_native_checkpoint, train_native_transformer
from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.native_tokenizer import ByteBPETokenizer

PEOPLE = ["Mira", "Noah", "Lena", "Omar", "Iris", "Evan", "Zoe", "Kai"]
PROJECTS = ["Orion", "Nova", "Atlas", "Vega", "Lumen", "Cedar", "Aster", "Sol"]
CITIES_EN = ["Lisbon", "Oslo", "Kyoto", "Lima", "Accra", "Perth", "Riga", "Quito"]
CITIES_ZH = ["里斯本", "奥斯陆", "京都", "利马", "阿克拉", "珀斯", "里加", "基多"]
EN_QUERIES = [
    "Records: {facts}. Question: Which city is assigned to the project for {person}?",
    "Known links: {facts}. Find the office city for the project that {person} works on.",
]
ZH_QUERIES = [
    "记录：{facts}。问题：{person} 对应项目的办公城市是哪里？",
    "已知关系：{facts}。请找出 {person} 所在项目的办公城市。",
]
EN_ANSWERS = [
    "The project assigned to {person} is based in {city}.",
    "The office city is {city}.",
]
ZH_ANSWERS = [
    "分配给 {person} 的项目位于{city}。",
    "办公城市是{city}。",
]


def _world_from_shift(shift):
    person_project = {person: PROJECTS[(i + shift) % 8] for i, person in enumerate(PEOPLE)}
    project_city = {project: CITIES_EN[(i + shift) % 8] for i, project in enumerate(PROJECTS)}
    return person_project, project_city


def build_worlds(seed=23, train_world_count=128, heldout_world_count=32):
    if train_world_count < 8 or heldout_world_count < 1:
        raise ValueError("need at least eight train worlds and one held-out world")
    rng = random.Random(seed)
    train_worlds = []
    signatures = set()
    # Eight cyclic worlds guarantee that every atomic person-project and
    # project-city edge is observed in training at least once.
    for shift in range(8):
        pp, pc = _world_from_shift(shift)
        signature = tuple(pp[p] for p in PEOPLE) + tuple(pc[p] for p in PROJECTS)
        train_worlds.append({"id": f"train-{shift:04d}", "person_project": pp, "project_city": pc})
        signatures.add(signature)
    while len(train_worlds) < train_world_count:
        pp = dict(zip(PEOPLE, rng.sample(PROJECTS, len(PROJECTS))))
        pc = dict(zip(PROJECTS, rng.sample(CITIES_EN, len(CITIES_EN))))
        signature = tuple(pp[p] for p in PEOPLE) + tuple(pc[p] for p in PROJECTS)
        if signature in signatures:
            continue
        signatures.add(signature)
        train_worlds.append({"id": f"train-{len(train_worlds):04d}", "person_project": pp, "project_city": pc})
    heldout_worlds = []
    while len(heldout_worlds) < heldout_world_count:
        pp = dict(zip(PEOPLE, rng.sample(PROJECTS, len(PROJECTS))))
        pc = dict(zip(PROJECTS, rng.sample(CITIES_EN, len(CITIES_EN))))
        signature = tuple(pp[p] for p in PEOPLE) + tuple(pc[p] for p in PROJECTS)
        if signature in signatures:
            continue
        signatures.add(signature)
        heldout_worlds.append({"id": f"heldout-{len(heldout_worlds):04d}", "person_project": pp, "project_city": pc})
    return train_worlds, heldout_worlds


def _facts(world, lang, rng):
    pp = world["person_project"]
    pc = world["project_city"]
    city_map = dict(zip(CITIES_EN, CITIES_ZH))
    facts = [f"{person}->{project}" for person, project in pp.items()]
    facts += [f"{project}@{city if lang == 'en' else city_map[city]}" for project, city in pc.items()]
    rng.shuffle(facts)
    return ";".join(facts)


def expand_worlds(worlds, split, seed):
    rng = random.Random(seed)
    rows = []
    queries = EN_QUERIES if False else None
    for world in worlds:
        for person_index, person in enumerate(PEOPLE):
            project = world["person_project"][person]
            city_en = world["project_city"][project]
            city_zh = CITIES_ZH[CITIES_EN.index(city_en)]
            for lang in ("en", "zh"):
                templates = EN_QUERIES if lang == "en" else ZH_QUERIES
                answers = EN_ANSWERS if lang == "en" else ZH_ANSWERS
                for variant in range(2):
                    facts = _facts(world, lang, rng)
                    prompt = templates[variant].format(facts=facts, person=person)
                    city = city_en if lang == "en" else city_zh
                    reference = answers[variant].format(person=person, city=city)
                    refs = [x.format(person=person, city=city) for x in answers]
                    rows.append({
                        "id": f"{split}-{world['id']}-{person_index}-{lang}-{variant}",
                        "tree_id": f"{split}-{world['id']}-{person_index}-{lang}-{variant}",
                        "world_id": world["id"], "language": lang, "person": person,
                        "expected_project": project, "expected_city": city,
                        "person_project": world["person_project"],
                        "project_city": world["project_city"],
                        "prompt": prompt, "reference": reference, "references": refs,
                        "split": split,
                    })
    return rows


def _norm(value):
    return "".join(c.casefold() for c in value if not c.isspace() and not unicodedata.category(c).startswith("P"))


def city_in(text, lang):
    names = CITIES_EN if lang == "en" else CITIES_ZH
    hits = [name for name in names if name.casefold() in text.casefold()]
    return hits[0] if len(hits) == 1 else None


def _grams(value):
    value = _norm(value)
    return {value[i:i + 3] for i in range(max(0, len(value) - 2))}


def nearest_neighbor(prompt, lang, train_rows):
    query = _grams(prompt)
    best_row, best_score = None, -1.0
    for row in train_rows:
        if row["language"] != lang:
            continue
        grams = _grams(row["prompt"])
        score = len(query & grams) / max(1, len(query | grams))
        if score > best_score:
            best_row, best_score = row, score
    return best_row["reference"], best_score


def _dialogue_examples(rows):
    return [DialogueExample(row["id"], row["tree_id"], row["language"],
                            (("user", row["prompt"]), ("assistant", row["reference"])))
            for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="build/true-multihop-dialogue")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--train-worlds", type=int, default=128)
    parser.add_argument("--heldout-worlds", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    torch.set_num_threads(2)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)

    train_worlds, heldout_worlds = build_worlds(args.seed, args.train_worlds, args.heldout_worlds)
    train_rows = expand_worlds(train_worlds, "train", args.seed + 101)
    heldout_rows = expand_worlds(heldout_worlds, "heldout", args.seed + 202)

    train_pp = {(p, g) for w in train_worlds for p, g in w["person_project"].items()}
    train_pc = {(g, c) for w in train_worlds for g, c in w["project_city"].items()}
    heldout_pp = {(p, g) for w in heldout_worlds for p, g in w["person_project"].items()}
    heldout_pc = {(g, c) for w in heldout_worlds for g, c in w["project_city"].items()}
    assert len(train_pp) == 64 and len(train_pc) == 64
    assert heldout_pp <= train_pp and heldout_pc <= train_pc
    train_signatures = {tuple(w["person_project"][p] for p in PEOPLE) +
                        tuple(w["project_city"][p] for p in PROJECTS) for w in train_worlds}
    heldout_signatures = {tuple(w["person_project"][p] for p in PEOPLE) +
                          tuple(w["project_city"][p] for p in PROJECTS) for w in heldout_worlds}
    assert train_signatures.isdisjoint(heldout_signatures)

    def dump(name, rows):
        (root / name).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                                 encoding="utf-8")
    dump("train.jsonl", train_rows)
    dump("heldout.jsonl", heldout_rows)

    train_examples = _dialogue_examples(train_rows)
    heldout_examples = _dialogue_examples(heldout_rows)
    tokenizer = ByteBPETokenizer.train(
        [text for example in train_examples for _, text in example.turns], vocab_size=2048
    )
    max_seq_len = 512
    train_dataset = DialogueSFTDataset(train_examples, tokenizer=tokenizer, max_seq_len=max_seq_len)
    heldout_dataset = DialogueSFTDataset(heldout_examples, tokenizer=tokenizer, max_seq_len=max_seq_len)
    if train_dataset.truncated_context_count or heldout_dataset.truncated_context_count:
        raise AssertionError("relational facts were truncated from the model context")
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed), collate_fn=collate_dialogue_sft,
    )
    heldout_loader = DataLoader(
        heldout_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_dialogue_sft,
    )

    config = NativeTransformerConfig(
        vocab_size=tokenizer.vocab_size, d_model=192, n_layers=4, n_heads=6,
        n_kv_heads=3, d_ff=264, max_seq_len=max_seq_len,
    )
    model = build_model(config)
    checkpoint = root / "true-multihop-dialogue.pt"
    tokenizer_metadata = {
        **tokenizer.to_metadata(), "objective": "relational_join_with_distractor_facts",
        "initialization": "random_from_scratch", "seed": args.seed,
    }
    history = train_native_transformer(
        model, train_loader,
        config=NativeTrainingConfig(epochs=args.epochs, learning_rate=2e-4, seed=args.seed),
        validation_batches=heldout_loader, checkpoint_path=checkpoint,
        tokenizer_metadata=tokenizer_metadata, device="cpu",
    )
    restored = build_model(config)
    state = load_native_checkpoint(checkpoint, restored, map_location="cpu")
    tokenizer = ByteBPETokenizer.from_metadata(state["tokenizer_metadata"])
    restored.eval()

    predictions = []
    nearest_correct = 0
    for row in heldout_rows:
        prompt_ids, prompt_meta = bounded_prompt_ids(tokenizer, [("user", row["prompt"])], max_seq_len)
        if prompt_meta["context_truncated"]:
            raise AssertionError("held-out relational facts were truncated at inference")
        ids = torch.tensor([prompt_ids], dtype=torch.long)
        with torch.no_grad():
            output = restored.generate(ids, max_new_tokens=48, eos_token_id=tokenizer.EOS)
        generated = tokenizer.decode(output[0, ids.shape[1]:].tolist()).strip()
        predicted_city = city_in(generated, row["language"])
        exact = _norm(generated) in {_norm(ref) for ref in row["references"]}
        nn_text, nn_score = nearest_neighbor(row["prompt"], row["language"], train_rows)
        nn_city = city_in(nn_text, row["language"])
        nearest_correct += int(nn_city == row["expected_city"])
        predictions.append({
            "id": row["id"], "world_id": row["world_id"], "language": row["language"],
            "person": row["person"], "expected_project": row["expected_project"],
            "expected_city": row["expected_city"], "prompt": row["prompt"],
            "generated": generated, "predicted_city": predicted_city,
            "slot_correct": predicted_city == row["expected_city"],
            "accepted_reference_exact": exact, "nearest_neighbor_city": nn_city,
            "nearest_neighbor_correct": nn_city == row["expected_city"],
            "nearest_neighbor_similarity": nn_score, "references": row["references"],
        })
    dump("heldout-predictions.jsonl", predictions)

    counterfactuals = []
    for row in heldout_rows[::4]:
        pp = dict(row["person_project"])
        pc = dict(row["project_city"])
        target_project = pp[row["person"]]
        other_project = next(project for project in PROJECTS if project != target_project)
        original_city = pc[target_project]
        swapped_city = pc[other_project]
        pc[target_project], pc[other_project] = swapped_city, original_city
        cf_world = {"person_project": pp, "project_city": pc}
        rng = random.Random(args.seed + len(counterfactuals) + 7000)
        facts = _facts(cf_world, row["language"], rng)
        templates = EN_QUERIES if row["language"] == "en" else ZH_QUERIES
        prompt = templates[0].format(facts=facts, person=row["person"])
        prompt_ids, prompt_meta = bounded_prompt_ids(tokenizer, [("user", prompt)], max_seq_len)
        if prompt_meta["context_truncated"]:
            raise AssertionError("counterfactual relational facts were truncated")
        ids = torch.tensor([prompt_ids], dtype=torch.long)
        with torch.no_grad():
            output = restored.generate(ids, max_new_tokens=48, eos_token_id=tokenizer.EOS)
        generated = tokenizer.decode(output[0, ids.shape[1]:].tolist()).strip()
        predicted_city = city_in(generated, row["language"])
        swapped_expected = swapped_city if row["language"] == "en" else CITIES_ZH[CITIES_EN.index(swapped_city)]
        counterfactuals.append({
            "id": row["id"], "person": row["person"], "project": target_project,
            "original_city": row["expected_city"], "intervened_city": swapped_expected,
            "generated": generated, "predicted_city": predicted_city,
            "followed_intervention": predicted_city == swapped_expected,
        })
    dump("counterfactual-predictions.jsonl", counterfactuals)

    by_language = {}
    for lang in ("en", "zh"):
        group = [row for row in predictions if row["language"] == lang]
        by_language[lang] = {
            "n": len(group),
            "slot_accuracy": sum(row["slot_correct"] for row in group) / len(group),
            "exact_reference_rate": sum(row["accepted_reference_exact"] for row in group) / len(group),
        }
    report = {
        "schema": "adgi-relational-join-probe-v1",
        "scope": "synthetic two-hop relational join with distractor facts and unseen world assignments; not open-domain dialogue qualification",
        "initialization": "random_from_scratch", "seed": args.seed,
        "worlds": {"train": len(train_worlds), "heldout": len(heldout_worlds),
                   "assignment_signature_overlap": 0},
        "examples": {"train": len(train_rows), "heldout": len(heldout_rows)},
        "split_contract": {
            "unit": "complete world assignment",
            "all_person_project_atomic_edges_seen_in_train": len(train_pp) == 64,
            "all_project_city_atomic_edges_seen_in_train": len(train_pc) == 64,
            "heldout_person_project_edges_seen_in_train": heldout_pp <= train_pp,
            "heldout_project_city_edges_seen_in_train": heldout_pc <= train_pc,
            "heldout_world_assignments_unseen": train_signatures.isdisjoint(heldout_signatures),
            "prompt_contains_distractor_records": True,
            "target_city_not_singleton_fact_in_prompt": True,
        },
        "train_windows": len(train_dataset), "heldout_windows": len(heldout_dataset),
        "train_target_tokens": train_dataset.target_token_count,
        "heldout_target_tokens": heldout_dataset.target_token_count,
        "context_truncations_train": train_dataset.truncated_context_count,
        "context_truncations_heldout": heldout_dataset.truncated_context_count,
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "model_config": config.to_dict(), "epochs": args.epochs,
        "global_step": history["global_step"], "history": history["history"],
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "checkpoint_restore_status": "restored",
        "heldout_slot_accuracy": sum(row["slot_correct"] for row in predictions) / len(predictions),
        "heldout_exact_reference_rate": sum(row["accepted_reference_exact"] for row in predictions) / len(predictions),
        "nearest_neighbor_slot_accuracy": nearest_correct / len(predictions),
        "rule_oracle_slot_accuracy": 1.0,
        "by_language": by_language,
        "counterfactual_count": len(counterfactuals),
        "counterfactual_follow_rate": sum(row["followed_intervention"] for row in counterfactuals) / len(counterfactuals),
        "semantic_quality_status": "NOT_EVALUATED",
    }
    (root / "probe-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        key: report[key] for key in (
            "worlds", "examples", "split_contract", "train_target_tokens",
            "heldout_target_tokens", "heldout_slot_accuracy",
            "heldout_exact_reference_rate", "nearest_neighbor_slot_accuracy",
            "counterfactual_follow_rate", "by_language",
        )
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
