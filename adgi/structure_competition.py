"""Independent holdout competition for bounded revised model structures.

Candidate generation is delegated to the existing finite affine/piecewise
revision grammar. Holdout observations are never passed to that generator.
This is a deterministic exact-consistency screen, not statistical inference.
"""
from __future__ import annotations

import argparse
import json
import hashlib
from fractions import Fraction
from pathlib import Path
from typing import Any

from .relation_reasoning import _frac, RelationReasoningError
from .structure_revision import revise_model_structure, _validate_dataset, _predict
from .experiment_protocol import build_split_manifest, freeze_experiment, unseal_sealed_test


def _restore_model(rendered: dict[str, Any]) -> dict[str, Any]:
    kind = rendered.get("kind")
    if kind == "affine":
        coefficients = rendered.get("coefficients")
        if not isinstance(coefficients, dict):
            raise RelationReasoningError("candidate affine coefficients are malformed")
        return {"kind": "affine", "id": rendered["id"],
                "coefficients": {k: _frac(v) for k, v in coefficients.items()},
                "constant": _frac(rendered["constant"])}
    if kind == "piecewise_affine":
        return {"kind": "piecewise_affine", "id": rendered["id"],
                "split_variable": rendered["split_variable"],
                "threshold": _frac(rendered["threshold"]),
                "lower": _restore_model(rendered["lower"]),
                "upper": _restore_model(rendered["upper"])}
    raise RelationReasoningError("unknown candidate model kind")


def _complexity(model: dict[str, Any]) -> int:
    if model["kind"] == "affine":
        return sum(v != 0 for v in model["coefficients"].values()) + 1
    return (_complexity(model["lower"]) + _complexity(model["upper"]) + 2)


def compete_model_structures(dataset: dict[str, Any], training_observations: list[dict[str, Any]],
                             holdout_observations: list[dict[str, Any]],
                             edit_deltas: list[Any] | None = None,
                             max_joint_edits: int = 2,
                             max_candidates: int = 1000,
                             include_piecewise: bool = True,
                             max_piecewise_candidates: int = 250) -> dict[str, Any]:
    """Generate structures on training data, then evaluate unchanged on holdout."""
    _, _, train = _validate_dataset(dataset, training_observations, allow_empty_models=True)
    _, _, holdout = _validate_dataset(dataset, holdout_observations, allow_empty_models=True)
    train_ids = {o["id"] for o in train}
    holdout_ids = {o["id"] for o in holdout}
    overlap = sorted(train_ids & holdout_ids)
    if overlap:
        raise RelationReasoningError(f"training and holdout observation ids overlap: {overlap}")

    generated = revise_model_structure(
        dataset, training_observations, edit_deltas=edit_deltas,
        max_joint_edits=max_joint_edits, max_candidates=max_candidates,
        include_piecewise=include_piecewise,
        max_piecewise_candidates=max_piecewise_candidates)

    ranked = []
    for item in generated["consistent_candidates_ranked"]:
        rendered = item["model"]
        model = _restore_model(rendered)
        mismatches = []
        for obs in holdout:
            predicted = _predict(model, obs["state"])
            if predicted != obs["value"]:
                mismatches.append({"observation_id": obs["id"],
                                   "predicted": str(predicted),
                                   "observed": str(obs["value"])})
        ranked.append({
            "model": rendered,
            "revision_type": "structure_change" if model["kind"] == "piecewise_affine" else "affine_parameter_candidate",
            "complexity_score": _complexity(model),
            "holdout_status": "passed" if not mismatches else "rejected",
            "holdout_mismatch_count": len(mismatches),
            "holdout_mismatches": mismatches,
            "candidate_generation_rank": len(ranked) + 1,
        })

    # Preserve the training-only generator order. Do not rank candidates by
    # holdout residuals: that turns validation into a model-selection signal.
    survivors = [x for x in ranked if x["holdout_status"] == "passed"]
    search_complete = generated["search_complete"]
    if not generated["consistent_candidates_ranked"]:
        status = ("no_training_consistent_candidate" if search_complete
                  else "no_training_consistent_candidate_in_incomplete_search")
    elif not survivors:
        status = ("no_candidate_survives_holdout" if search_complete
                  else "no_candidate_survives_in_incomplete_candidate_set")
    elif len(survivors) == 1:
        status = ("one_holdout_survivor" if search_complete
                  else "one_holdout_survivor_in_incomplete_candidate_set")
    else:
        status = ("multiple_holdout_survivors" if search_complete
                  else "multiple_holdout_survivors_in_incomplete_candidate_set")

    return {
        "status": status,
        "candidate_generation": {
            "method": "bounded_joint_affine_and_one_threshold_piecewise_revision",
            "generation_mode": generated["search_space"]["generation_mode"],
            "prior_used": generated["provenance"]["prior_used"],
            "prior_free_search": generated["search_space"]["prior_free_search"],
            "search_complete": generated["search_complete"],
            "candidate_set_completeness": generated["candidate_set_completeness"],
            "search_truncation_reasons": generated["search_truncation_reasons"],            "training_observation_ids": [o["id"] for o in train],
            "generated_candidate_count": generated["generated_candidate_count"],
            "training_consistent_candidate_count": len(generated["consistent_candidates_ranked"]),
            "rejected_on_training_count": generated["rejected_candidate_count"],
            "candidate_order_source": "training_only_generator_order",
            "validation_accessed_during_generation": False,
        },
        "holdout_evaluation": {
            "method": "exact_rational_prediction_consistency",
            "role": "VALIDATION_ONLY_NOT_SEALED_TEST",
            "holdout_observation_ids": [o["id"] for o in holdout],
            "holdout_candidate_count": len(ranked),
            "survivor_count": len(survivors),
            "used_to_reorder_candidates": False,
        },
        "ranked_competitors": ranked,
        "surviving_candidates": [x["model"] for x in survivors],
        "interpretation": {
            "claim": "A survivor is consistent with the supplied training and holdout observations only.",
            "unique_structure": len(survivors) == 1 and search_complete,
            "uniqueness_established": len(survivors) == 1 and search_complete,
            "candidate_set_complete": search_complete,
            "global_truth_established": False,            "causality_established": False,
        },
        "assumptions": generated["assumptions"],
        "limitations": generated["limitations"] + [
            "Holdout data are separate from candidate generation but may still share source or measurement biases.",
            "Exact consistency is suitable only for deterministic exact-valued observations in this version.",
            "A single surviving candidate is not proof of a unique real-world law.",
            "The candidate family remains bounded to seed-edited affine or TRAIN-only prior-free affine structures, plus one-threshold two-branch piecewise-affine structures.",
        ],
    }



def compete_model_structures_with_sealed_protocol(
        dataset: dict[str, Any],
        training_observations: list[dict[str, Any]],
        validation_observations: list[dict[str, Any]],
        sealed_test_observations: list[dict[str, Any]],
        freeze_path: str | Path,
        unseal_path: str | Path,
        code_commit: str,
        edit_deltas: list[Any] | None = None,
        max_joint_edits: int = 2,
        max_candidates: int = 1000,
        include_piecewise: bool = True,
        max_piecewise_candidates: int = 250) -> dict[str, Any]:
    """Run TRAIN generation, VALIDATION selection, then report-only SEALED_TEST.

    SEALED_TEST is never passed to candidate generation or validation filtering.
    An incomplete candidate enumeration is frozen for audit but cannot consume
    the sealed partition.
    """
    _, _, train = _validate_dataset(dataset, training_observations, allow_empty_models=True)
    _, _, validation = _validate_dataset(dataset, validation_observations, allow_empty_models=True)
    # Validate sealed rows' schema and exact-value representation before freezing,
    # but do not pass them to the candidate generator or validation selector.
    _, _, sealed_validated = _validate_dataset(
        dataset, sealed_test_observations, allow_empty_models=True
    )
    split_manifest = build_split_manifest(
        training_observations, validation_observations, sealed_test_observations
    )
    competition = compete_model_structures(
        dataset, training_observations, validation_observations,
        edit_deltas=edit_deltas, max_joint_edits=max_joint_edits,
        max_candidates=max_candidates, include_piecewise=include_piecewise,
        max_piecewise_candidates=max_piecewise_candidates,
    )
    generated = competition["candidate_generation"]
    reported_train_ids = set(generated.get("training_observation_ids", []))
    reported_validation_ids = set(
        competition["holdout_evaluation"].get("holdout_observation_ids", [])
    )
    train_ids = [row["id"] for row in training_observations]
    validation_ids = [row["id"] for row in validation_observations]
    sealed_ids = [row["id"] for row in sealed_test_observations]
    if reported_train_ids != set(train_ids) or reported_validation_ids != set(validation_ids):
        raise RelationReasoningError(
            "candidate-generation provenance does not match the declared TRAIN/VALIDATION split"
        )

    candidate_manifest = []
    for model in competition["surviving_candidates"]:
        canonical = json.dumps(
            model, sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, allow_nan=False,
        ).encode("utf-8")
        candidate_manifest.append({
            "candidate_id": hashlib.sha256(canonical).hexdigest(),
            "model": model,
        })
    configuration = {
        "algorithm": "compete_model_structures_with_sealed_protocol.v1",
        "edit_deltas": [str(x) for x in edit_deltas] if edit_deltas is not None else None,
        "max_joint_edits": max_joint_edits,
        "max_candidates": max_candidates,
        "include_piecewise": include_piecewise,
        "max_piecewise_candidates": max_piecewise_candidates,
        "train_ids": train_ids,
        "validation_ids": validation_ids,
        "sealed_test_ids": sealed_ids,
    }
    freeze = freeze_experiment(
        split_manifest, candidate_manifest, configuration, code_commit, freeze_path,
        selection_observation_ids=train_ids + validation_ids,
    )
    search_complete = bool(generated.get("search_complete", False))
    if not candidate_manifest:
        status = (
            "no_validation_survivor" if search_complete
            else "search_incomplete_no_validation_survivor"
        )
        return {
            **competition,
            "status": status,
            "candidate_manifest": [],
            "candidate_manifest_sha256": freeze["candidate_manifest_sha256"],
            "candidate_manifest_complete": search_complete,
            "freeze_record": freeze,
            "unseal_record": None,
            "sealed_test_evaluation": {
                "status": "NOT_OPENED_NO_VALIDATION_SURVIVORS",
                "used_for_candidate_selection": False,
                "candidate_order_preserved": True,
            },
            "blindness_status": "NOT_INDEPENDENTLY_BLINDED",
        }
    if not search_complete:
        return {
            **competition,
            "status": "sealed_test_blocked_incomplete_candidate_manifest",
            "candidate_manifest": candidate_manifest,
            "candidate_manifest_sha256": freeze["candidate_manifest_sha256"],
            "candidate_manifest_complete": False,
            "freeze_record": freeze,
            "unseal_record": None,
            "sealed_test_evaluation": {
                "status": "NOT_OPENED_INCOMPLETE_CANDIDATE_MANIFEST",
                "used_for_candidate_selection": False,
                "candidate_order_preserved": True,
            },
            "blindness_status": "NOT_INDEPENDENTLY_BLINDED",
            "claim_scope": (
                "The candidate set is incomplete within the declared search bounds; "
                "SEALED_TEST remains unopened until a complete candidate manifest is frozen."
            ),
        }

    released, unseal_record = unseal_sealed_test(
        freeze_path, training_observations, validation_observations,
        sealed_test_observations, unseal_path,
        candidate_manifest=candidate_manifest,
        configuration=configuration,
        code_commit=code_commit,
    )
    # Re-parse the exact released payload for prediction only after the one-time
    # unseal record has been durably created.
    _, _, released_validated = _validate_dataset(
        dataset, released, allow_empty_models=True
    )
    sealed_results = []
    for item in candidate_manifest:
        model = _restore_model(item["model"])
        predictions = []
        for observation in released_validated:
            try:
                predicted = _predict(model, observation["state"])
            except (KeyError, ZeroDivisionError, RelationReasoningError):
                predicted = None
            observed = observation["value"]
            predictions.append({
                "observation_id": observation["id"],
                "predicted": str(predicted) if predicted is not None else None,
                "observed": str(observed),
                "match": predicted is not None and predicted == observed,
            })
        sealed_results.append({
            "candidate_id": item["candidate_id"],
            "predictions": predictions,
            "sealed_test_pass": all(row["match"] for row in predictions),
        })
    pass_count = sum(item["sealed_test_pass"] for item in sealed_results)
    if pass_count == len(sealed_results):
        final_status = "sealed_test_all_frozen_candidates_passed"
    elif pass_count == 0:
        final_status = "sealed_test_no_frozen_candidate_passed"
    else:
        final_status = "sealed_test_mixed_results"
    return {
        **competition,
        "status": final_status,
        "candidate_manifest": candidate_manifest,
        "candidate_manifest_sha256": freeze["candidate_manifest_sha256"],
        "candidate_manifest_complete": True,
        "freeze_record": freeze,
        "unseal_record": unseal_record,
        "blindness_status": "NOT_INDEPENDENTLY_BLINDED",
        "sealed_test_evaluation": {
            "status": "EVALUATED_NOT_USED_FOR_SELECTION",
            "role": "SEALED_TEST",
            "candidate_results": sealed_results,
            "candidate_count": len(sealed_results),
            "pass_count": pass_count,
            "all_frozen_candidates_passed": pass_count == len(sealed_results),
            "used_for_candidate_generation": False,
            "used_for_candidate_selection": False,
            "used_to_reorder_candidates": False,
            "candidate_order_preserved": True,
        },
        "claim_scope": (
            "SEALED_TEST evaluates the frozen validation-selected candidate set only. "
            "Its results are report-only: they do not filter, rank, retrain, or select a winner, "
            "and do not establish universal truth or causality."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Bounded model-structure competition with independent holdout")
    parser.add_argument("dataset")
    parser.add_argument("training")
    parser.add_argument("holdout")
    parser.add_argument("--output", default="artifacts/alpha33_structure_competition.json")
    parser.add_argument("--deltas", nargs="*", default=["-1", "1"])
    parser.add_argument("--max-joint-edits", type=int, default=2)
    parser.add_argument("--max-candidates", type=int, default=1000)
    parser.add_argument("--no-piecewise", action="store_true")
    parser.add_argument("--max-piecewise-candidates", type=int, default=250)
    args = parser.parse_args()
    load = lambda path: json.loads(Path(path).read_text(encoding="utf-8"))
    result = compete_model_structures(load(args.dataset), load(args.training), load(args.holdout),
                                      args.deltas, args.max_joint_edits, args.max_candidates,
                                      not args.no_piecewise, args.max_piecewise_candidates)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"],
                      "generated": result["candidate_generation"]["generated_candidate_count"],
                      "training_consistent": result["candidate_generation"]["training_consistent_candidate_count"],
                      "holdout_survivors": result["holdout_evaluation"]["survivor_count"],
                      "output": str(output)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
