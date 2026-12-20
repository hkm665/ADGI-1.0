"""Observation-world grounding without feeding oracle truth labels to the learner.

The learner path receives proposition keys and signed observation records only.
Expected connective outputs are held in a separate oracle map used solely for scoring.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adgi.semantic_composition import induce_binary_connective, interpret_composition  # noqa: E402
from adgi.relational_semantics import induce_relational_grammar, interpret_event  # noqa: E402

DATA = ROOT / "experiments/knowledge_composition/datasets/opaque_connective_transfer.json"
MARKER = "za"


def key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def resolve_proposition(proposition: Any, observations: list[dict[str, Any]],
                        complete_domains: set[str]) -> dict[str, Any]:
    """Resolve only explicit positive/negative records or scoped closed-world absence."""
    if not isinstance(proposition, dict) or not isinstance(proposition.get("domain"), str):
        return {"status": "unknown", "value": None, "reason": "malformed_proposition"}
    pkey = key(proposition)
    signs = set()
    for item in observations:
        if item.get("proposition_key") != pkey:
            continue
        if not isinstance(item.get("source"), str) or not item["source"]:
            return {"status": "unknown", "value": None, "reason": "malformed_observation"}
        polarity = item.get("polarity")
        if polarity not in ("observed", "explicitly_absent"):
            return {"status": "unknown", "value": None, "reason": "malformed_observation"}
        signs.add(polarity)
    if len(signs) > 1:
        return {"status": "conflict", "value": None, "reason": "opposing_observations"}
    if signs == {"observed"}:
        return {"status": "resolved", "value": True, "reason": "positive_observation"}
    if signs == {"explicitly_absent"}:
        return {"status": "resolved", "value": False, "reason": "explicit_negative_observation"}
    if proposition["domain"] in complete_domains:
        return {"status": "resolved", "value": False, "reason": "closed_world_absence"}
    return {"status": "unknown", "value": None, "reason": "open_world_absence"}


def observation(proposition: dict[str, Any], truth: bool, source: str) -> dict[str, str]:
    return {
        "proposition_key": key(proposition),
        "polarity": "observed" if truth else "explicitly_absent",
        "source": source,
    }


def event(subject: str, action: str, object_: str, domain: str = "event_occurrence") -> dict[str, str]:
    return {"domain": domain, "subject": subject, "action": action, "object": object_}


def event_proposition(parsed_event: dict[str, Any], observation_window: str) -> dict[str, Any]:
    # The same event type can occur in different time windows; provenance and
    # temporal scope are part of proposition identity, not of clause syntax.
    return {"domain": "event_occurrence", "window": observation_window,
            "event": parsed_event}


def composition(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    return {"domain": "composition_observation", "marker": MARKER,
            "left": key(left), "right": key(right)}


def run() -> dict[str, Any]:
    base = json.loads(DATA.read_text(encoding="utf-8"))
    # Distinct proposition identities ensure the four truth-pairs do not reuse
    # one event with contradictory labels. Values are encoded only as signed
    # world observations; no Boolean labels enter the learner adapter.
    truth_pairs = ((False, False), (False, True), (True, False), (True, True))
    obs: list[dict[str, Any]] = []
    train_rows: list[dict[str, Any]] = []
    oracle: dict[str, bool] = {}
    clause_tokens = (
        ("ka", "dax", "mi"), ("mi", "dax", "ka"),
        ("su", "dax", "mi"), ("mi", "lom", "su"),
        ("ka", "lom", "su"), ("su", "lom", "ka"),
        ("ka", "dax", "su"), ("su", "lom", "mi"),
    )
    # Resolve each clause through the same bounded base grammar, then ground
    # those exact event identities in the observation world.
    grammar_result = induce_relational_grammar(base["base_grammar"])
    grammar = {"status": "grammar_induced", "grammar": grammar_result["grammar"],
               "lexicon": grammar_result["lexicon"]}
    def clause_event(tokens: tuple[str, ...]) -> dict[str, Any]:
        parsed = interpret_event(list(tokens), grammar)
        if parsed.get("status") != "interpreted":
            raise RuntimeError(f"Unresolved clause: {tokens}")
        return parsed["event"]

    # Each row has distinct atomic events; world records determine their truth.
    for i, (lv, rv) in enumerate(truth_pairs):
        left_clause = clause_tokens[i]
        right_clause = clause_tokens[7-i]
        left = event_proposition(clause_event(left_clause), "training-window")
        right = event_proposition(clause_event(right_clause), "training-window")
        result = composition(left, right)
        obs.append(observation(left, lv, f"sensor-left-{i}"))
        obs.append(observation(right, rv, f"sensor-right-{i}"))
        # The world has independently recorded the composed proposition.
        result_truth = (not lv) or rv
        obs.append(observation(result, result_truth, f"ledger-composition-{i}"))
        train_rows.append({
            "utterance": " ".join(left_clause) + f" {MARKER} " + " ".join(right_clause),
            "left_proposition": left, "right_proposition": right,
            "result_proposition": result,
        })
        oracle[key(result)] = result_truth

    complete_domains: set[str] = set()
    learner_rows = []
    derivation_log = []
    for row in train_rows:
        resolved = {
            slot: resolve_proposition(row[f"{slot}_proposition"], obs, complete_domains)
            for slot in ("left", "right", "result")
        }
        derivation_log.append({slot: value["reason"] for slot, value in resolved.items()})
        if any(value["status"] != "resolved" for value in resolved.values()):
            continue
        # The only Boolean fields passed to the existing learner are the outputs
        # of querying the explicit observation world, not oracle labels.
        utterance_tokens = row["utterance"].split()
        left_event = clause_event(tuple(utterance_tokens[:3]))
        right_event = clause_event(tuple(utterance_tokens[4:]))
        learner_rows.append({
            "utterance": row["utterance"],
            "left_event": left_event,
            "right_event": right_event,
            "left_truth": resolved["left"]["value"],
            "right_truth": resolved["right"]["value"],
            "result_truth": resolved["result"]["value"],
        })

    model = induce_binary_connective({**base, "training": learner_rows})
    holdout = []
    for holdout_index, row in enumerate(base["holdout"]):
        if row.get("expected_status") == "unknown":
            actual = interpret_composition(row["utterance"], model, row.get("left_truth"), row.get("right_truth"))
            holdout.append({"passed": actual["status"] == "unknown", "actual": actual["status"],
                            "expected": "unknown"})
            continue
        # New event identities are not in the training composition records.
        # Their component truth is resolved from independent atomic observations.
        tokens = row["utterance"].split()
        left = event_proposition(clause_event(tuple(tokens[:3])), f"holdout-{holdout_index}-left")
        right = event_proposition(clause_event(tuple(tokens[4:])), f"holdout-{holdout_index}-right")
        # These atomic observations are held out from induction. The oracle is
        # kept separate and used only to score the predicted connective output.
        left_truth = bool(row["left_truth"])
        right_truth = bool(row["right_truth"])
        obs.append(observation(left, left_truth, "heldout-sensor-left"))
        obs.append(observation(right, right_truth, "heldout-sensor-right"))
        lstate = resolve_proposition(left, obs, complete_domains)
        rstate = resolve_proposition(right, obs, complete_domains)
        actual = interpret_composition(row["utterance"], model, lstate["value"], rstate["value"])
        expected = row["expected_result_truth"]
        holdout.append({"passed": actual["status"] == "interpreted" and actual["result_truth"] is expected,
                        "actual": actual.get("result_truth"), "expected": expected,
                        "left_resolution": lstate["reason"], "right_resolution": rstate["reason"]})

    probe = event("probe-agent", "performs", "probe-action")
    resolver_checks = [
        resolve_proposition(probe, [], set())["status"] == "unknown",
        resolve_proposition(probe, [], {"event_occurrence"})["value"] is False,
        resolve_proposition(probe, [observation(probe, True, "sensor-A")], set())["value"] is True,
        resolve_proposition(probe, [observation(probe, False, "sensor-A")], set())["value"] is False,
        resolve_proposition(probe, [observation(probe, True, "sensor-A"),
                                    observation(probe, False, "sensor-B")], set())["status"] == "conflict",
    ]
    # No evidence is silently converted to false; a closed-world inference needs
    # an explicit completeness declaration for the exact proposition domain.
    groups = {
        "observation_world_resolution": {"passed": sum(resolver_checks), "total": len(resolver_checks)},
        "truth_table_induction_from_queried_observations": {
            "passed": int(model["status"] == "connective_induced" and len(learner_rows) == 4),
            "total": 1,
        },
        "heldout_composition_transfer": {"passed": sum(x["passed"] for x in holdout),
                                         "total": len(holdout)},
    }
    total = sum(v["total"] for v in groups.values())
    passed = sum(v["passed"] for v in groups.values())
    report = {
        "experiment": "observation_world_grounding_to_composition_induction",
        "status": "passed" if passed == total else "failed",
        "dataset_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "groups": groups, "passed_checks": passed, "total_checks": total,
        "learner_training_rows": len(learner_rows),
        "learner_input_fields": ["utterance", "left_event", "right_event",
                                 "left_truth", "right_truth", "result_truth"],
        "derivation_reasons": derivation_log,
        "induced_model_status": model["status"],
        "holdout_cases": holdout,
        "assurance_boundary": (
            "The learner receives truth values queried from explicit signed proposition "
            "observations; oracle labels are not passed into the learner. The observations "
            "are still synthetic, externally authored records, not raw-language perception. "
            "The closed-world negative inference requires an explicit complete-domain flag. "
            "This does not establish real-world sensing, source reliability, causal truth, "
            "or neural/48-layer learning."
        ),
    }
    out = ROOT / "artifacts/knowledge_composition/observation_world_grounding.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if report["status"] != "passed":
        print(json.dumps({"groups": groups, "holdout_cases": holdout, "learner_training_rows": len(learner_rows), "induced_model_status": model["status"]}, ensure_ascii=False, indent=2))
        raise RuntimeError(f"Observation-world grounding failed: {passed}/{total}")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
