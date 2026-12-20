"""Independent recomputation and integrity checks for CT-EXP-018 artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import t as student_t

from experiments.causal_transportability.analytic_truth_audit import truth_for

EXPECTED_CELLS = (
    "moderate|ell=1", "moderate|ell=2",
    "severe|ell=1", "severe|ell=2",
    "severe_small_source|ell=1", "severe_small_source|ell=2",
)
BETA = 0.20
FAMILY_ALPHA = 0.05
COVERAGE_TOLERANCE = 0.01
NUMERIC_FIELDS = (
    "population_mmd", "mcdiarmid_mmd_upper", "candidate_mmd_upper",
    "mcdiarmid_target_width", "candidate_target_width",
    "paired_width_difference", "weighted_empirical_mmd",
    "candidate_source_radius", "candidate_target_radius",
    "data_seed", "source_ate_truth", "target_ate_truth",
    "source_ate_estimate", "source_ate_low", "source_ate_high",
    "source_ate_radius", "old_target_low", "old_target_high",
    "candidate_target_low", "candidate_target_high",
)


def _reject_constant(value: str):
    raise ValueError(f"non-standard JSON numeric constant is not permitted: {value}")

def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key: {key!r}")
        result[key] = value
    return result

def _load_json(text: str):
    return json.loads(text, parse_constant=_reject_constant, object_pairs_hook=_unique_object)

def _load_jsonl(path: Path) -> list[dict]:
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    if raw and not raw.endswith("\n"):
        raise ValueError("JSONL must end with a complete newline-terminated record")
    if any(not line.strip() for line in lines):
        raise ValueError("blank JSONL record is not permitted")
    rows = [_load_json(line) for line in lines]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("every JSONL record must be an object")
    return rows

def _close(actual: float, expected: float, label: str, atol: float = 1e-10) -> None:
    if not np.isclose(actual, expected, rtol=1e-10, atol=atol):
        raise ValueError(f"{label} mismatch: artifact={actual}, recomputed={expected}")


def _cp_lower(successes: int, trials: int, alpha: float) -> float:
    if successes == 0:
        return 0.0
    return float(beta_dist.ppf(alpha, successes, trials - successes + 1))


def _coverage(rows: list[dict], flag: str, nominal: float) -> dict:
    n = len(rows)
    successes = sum(row[flag] is True for row in rows)
    estimate = successes / n
    lower = _cp_lower(successes, n, FAMILY_ALPHA / len(EXPECTED_CELLS))
    floor = nominal - COVERAGE_TOLERANCE
    return {
        "successes": successes,
        "trials": n,
        "estimate": estimate,
        "exact_one_sided_cp_lower_bonferroni": lower,
        "acceptance_floor": floor,
        "passes_cell_gate": lower >= floor,
    }


def _width_summary(rows: list[dict]) -> dict:
    values = np.asarray([float(row["paired_width_difference"]) for row in rows])
    n = len(values)
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if n > 1 else 0.0
    critical = float(student_t.ppf(1.0 - (FAMILY_ALPHA / len(EXPECTED_CELLS)) / 2.0, n - 1)) if n > 1 else float("inf")
    half = critical * sd / np.sqrt(n) if n > 1 else float("inf")
    return {
        "n": n,
        "mean_candidate_minus_mcdiarmid": mean,
        "sample_sd": sd,
        "bonferroni_familywise_95_ci": [mean - half, mean + half],
        "median": float(np.median(values)),
        "p10": float(np.quantile(values, 0.10)),
        "p90": float(np.quantile(values, 0.90)),
    }


def _assert_nested(actual: dict, expected: dict, prefix: str = "summary") -> None:
    if not isinstance(actual, dict) or set(actual) != set(expected):
        raise ValueError(f"{prefix} keys do not match the recomputed schema")
    for key, value in expected.items():
        observed = actual[key]
        if isinstance(value, dict):
            _assert_nested(observed, value, f"{prefix}.{key}")
        elif isinstance(value, list):
            if not isinstance(observed, list) or len(observed) != len(value):
                raise ValueError(f"{prefix}.{key} length mismatch")
            for index, (left, right) in enumerate(zip(observed, value)):
                if isinstance(left, bool) or not isinstance(left, (int, float)) or not np.isfinite(left):
                    raise ValueError(f"{prefix}.{key}[{index}] must be a finite number")
                _close(float(left), right, f"{prefix}.{key}[{index}]")
        elif isinstance(value, float):
            if isinstance(observed, bool) or not isinstance(observed, (int, float)) or not np.isfinite(observed):
                raise ValueError(f"{prefix}.{key} must be a finite number")
            _close(float(observed), value, f"{prefix}.{key}")
        elif isinstance(value, bool):
            if not isinstance(observed, bool) or observed is not value:
                raise ValueError(f"{prefix}.{key} must equal boolean {value}")
        elif isinstance(value, int):
            if not isinstance(observed, int) or isinstance(observed, bool) or observed != value:
                raise ValueError(f"{prefix}.{key} must equal integer {value}")
        elif observed != value:
            raise ValueError(f"{prefix}.{key} mismatch: {observed!r} != {value!r}")

def validate(summary_path: Path, rows_path: Path) -> dict:
    summary = _load_json(summary_path.read_text(encoding="utf-8"))
    if not isinstance(summary, dict):
        raise ValueError("summary must be a JSON object")
    required_summary = {"replicates_per_cell", "root_seed", "subsample_per_domain", "expected_cells", "raw_row_count", "formal", "results", "candidate_all_cell_coverage_gate_passes"}
    missing_summary = required_summary - summary.keys()
    if missing_summary:
        raise ValueError(f"summary missing required fields: {sorted(missing_summary)}")
    reps, root_seed, subsample = summary["replicates_per_cell"], summary["root_seed"], summary["subsample_per_domain"]
    if any(not isinstance(v, int) or isinstance(v, bool) for v in (reps, root_seed, subsample)):
        raise ValueError("replicates_per_cell, root_seed, and subsample_per_domain must be integers")
    if reps < 1 or subsample < 1:
        raise ValueError("replicate count and subsample cap must be positive")
    formal = summary["formal"]
    if not isinstance(formal, bool):
        raise ValueError("formal must be boolean")
    if not isinstance(summary["expected_cells"], list) or tuple(summary["expected_cells"]) != EXPECTED_CELLS:
        raise ValueError("unexpected cell list or ordering")
    if not isinstance(summary["results"], dict):
        raise ValueError("summary.results must be an object")
    if not isinstance(summary["raw_row_count"], int) or isinstance(summary["raw_row_count"], bool):
        raise ValueError("summary.raw_row_count must be an integer")
    rows = _load_jsonl(rows_path)
    if formal and (reps != 5000 or root_seed != 20261220 or subsample != 512):
        raise ValueError("formal artifact does not match frozen preregistration")
    expected = reps * len(EXPECTED_CELLS)
    if len(rows) != expected or summary["raw_row_count"] != expected:
        raise ValueError(f"row count mismatch: expected {expected}, found {len(rows)}")
    expected_keys = [(cell, rep) for cell in EXPECTED_CELLS for rep in range(reps)]
    keys = []
    for index, row in enumerate(rows):
        required_row = {"cell", "replicate", *NUMERIC_FIELDS, "mcdiarmid_mmd_covers", "candidate_mmd_covers", "mcdiarmid_target_covers", "candidate_target_covers"}
        if not required_row <= row.keys():
            raise ValueError(f"row {index} missing required fields: {sorted(required_row - row.keys())}")
        if not isinstance(row["cell"], str):
            raise ValueError(f"row {index} cell must be a string")
        if not isinstance(row["replicate"], int) or isinstance(row["replicate"], bool):
            raise ValueError("replicate ID must be an integer")
        if not isinstance(row["data_seed"], int) or isinstance(row["data_seed"], bool):
            raise ValueError("data_seed must be an integer")
        for field in NUMERIC_FIELDS:
            value = row[field]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
                raise ValueError(f"{field} must be a finite JSON number at row {index}")
        keys.append((row["cell"], row["replicate"]))
    if keys != expected_keys:
        raise ValueError("raw rows must be the exact ordered cell/replicate schedule")

    by_cell = {cell: [] for cell in EXPECTED_CELLS}
    for row in rows:
        cell = row["cell"]
        if cell not in by_cell:
            raise ValueError(f"unexpected cell: {cell}")
        by_cell[cell].append(row)
        if not isinstance(row["replicate"], int) or isinstance(row["replicate"], bool):
            raise ValueError("replicate ID must be an integer")
        if not all(np.isfinite(float(row[k])) for k in NUMERIC_FIELDS):
            raise ValueError(f"non-finite numeric field at {cell} replicate {row['replicate']}")
        for flag in ("mcdiarmid_mmd_covers", "candidate_mmd_covers",
                     "mcdiarmid_target_covers", "candidate_target_covers"):
            if not isinstance(row[flag], bool):
                raise ValueError(f"{flag} must be boolean")
        if min(row["source_ate_radius"], row["candidate_source_radius"], row["candidate_target_radius"]) < 0:
            raise ValueError("negative confidence radius")
        if min(row["population_mmd"], row["weighted_empirical_mmd"], row["candidate_mmd_upper"], row["mcdiarmid_mmd_upper"]) < 0:
            raise ValueError("negative MMD value or upper bound")
        if row["source_ate_low"] > row["source_ate_high"]:
            raise ValueError("source ATE interval endpoints are reversed")
        scenario, ell_text = cell.split("|ell=", 1)
        analytic_truth = truth_for(scenario, float(ell_text))
        for truth_name, truth_value in analytic_truth.items():
            _close(row[truth_name], truth_value, f"independent analytic truth {truth_name}")
        cell_index = EXPECTED_CELLS.index(cell)
        scenario_index, bandwidth_index = divmod(cell_index, 2)
        ell = (1, 2)[bandwidth_index]
        expected_seed = int(summary["root_seed"]) + scenario_index * 1_000_000 + ell * 1000 * 10_000 + row["replicate"]
        if row["data_seed"] != expected_seed:
            raise ValueError(f"seed mapping mismatch at {cell} replicate {row['replicate']}")
        _close(row["source_ate_high"] - row["source_ate_low"],
               2.0 * row["source_ate_radius"], "source ATE interval radius")
        _close(row["old_target_low"],
               row["source_ate_low"] - BETA * row["mcdiarmid_mmd_upper"],
               "McDiarmid target lower endpoint")
        _close(row["old_target_high"],
               row["source_ate_high"] + BETA * row["mcdiarmid_mmd_upper"],
               "McDiarmid target upper endpoint")
        _close(row["candidate_target_low"],
               row["source_ate_low"] - BETA * row["candidate_mmd_upper"],
               "candidate target lower endpoint")
        _close(row["candidate_target_high"],
               row["source_ate_high"] + BETA * row["candidate_mmd_upper"],
               "candidate target upper endpoint")
        _close(row["candidate_target_width"],
               row["candidate_target_high"] - row["candidate_target_low"],
               "candidate target endpoint width")
        _close(row["mcdiarmid_target_width"],
               row["old_target_high"] - row["old_target_low"],
               "McDiarmid target endpoint width")
        expected_candidate_mmd_cover = row["candidate_mmd_upper"] >= row["population_mmd"]
        expected_old_mmd_cover = row["mcdiarmid_mmd_upper"] >= row["population_mmd"]
        expected_candidate_target_cover = (
            row["candidate_target_low"] <= row["target_ate_truth"] <= row["candidate_target_high"]
        )
        expected_old_target_cover = (
            row["old_target_low"] <= row["target_ate_truth"] <= row["old_target_high"]
        )
        for field, expected_flag in (
            ("candidate_mmd_covers", expected_candidate_mmd_cover),
            ("mcdiarmid_mmd_covers", expected_old_mmd_cover),
            ("candidate_target_covers", expected_candidate_target_cover),
            ("mcdiarmid_target_covers", expected_old_target_cover),
        ):
            if row[field] is not expected_flag:
                raise ValueError(f"{field} disagrees with interval endpoints/truth at {cell} replicate {row['replicate']}")
        _close(row["paired_width_difference"],
               row["candidate_target_width"] - row["mcdiarmid_target_width"],
               "paired width arithmetic")
        _close(row["paired_width_difference"],
               2.0 * BETA * (row["candidate_mmd_upper"] - row["mcdiarmid_mmd_upper"]),
               "shared-source interval/MMD expansion identity", atol=1e-9)
        if row["mcdiarmid_target_width"] <= 0 or row["candidate_target_width"] <= 0:
            raise ValueError("non-positive target interval width")

    if set(summary["results"]) != set(EXPECTED_CELLS):
        raise ValueError("summary.results must contain exactly the six preregistered cells")
    if set(summary["results"]) != set(EXPECTED_CELLS):
        raise ValueError("summary.results must contain exactly the six preregistered cells")
    recomputed = {}
    for cell, cell_rows in by_cell.items():
        ids = sorted(row["replicate"] for row in cell_rows)
        if ids != list(range(reps)):
            raise ValueError(f"replicate ID coverage mismatch for {cell}")
        recomputed[cell] = {
            "replicates": reps,
            "candidate_mmd_coverage": _coverage(cell_rows, "candidate_mmd_covers", 0.975),
            "candidate_target_ate_coverage": _coverage(cell_rows, "candidate_target_covers", 0.950),
            "mcdiarmid_mmd_coverage": _coverage(cell_rows, "mcdiarmid_mmd_covers", 0.975),
            "mcdiarmid_target_ate_coverage": _coverage(cell_rows, "mcdiarmid_target_covers", 0.950),
            "paired_width": _width_summary(cell_rows),
        }
        _assert_nested(summary["results"][cell], recomputed[cell], f"results[{cell}]")

    all_gates = all(
        recomputed[cell]["candidate_mmd_coverage"]["passes_cell_gate"]
        and recomputed[cell]["candidate_target_ate_coverage"]["passes_cell_gate"]
        for cell in EXPECTED_CELLS
    )
    if formal and summary.get("candidate_all_cell_coverage_gate_passes") is not all_gates:
        raise ValueError("formal all-cell coverage gate does not match raw-row recomputation")
    if not formal and summary.get("candidate_all_cell_coverage_gate_passes") is not None:
        raise ValueError("engineering smoke must not publish a formal coverage gate")
    return {
        "status": "VALIDATED_COMPLETE_AND_RECOMPUTED",
        "raw_row_count": len(rows),
        "cell_count": len(by_cell),
        "replicates_per_cell": reps,
        "unique_keys": len(set(keys)),
        "formal": formal,
        "candidate_all_cell_coverage_gate_passes": all_gates if formal else None,
        "summary_recomputed_from_raw_flags": True,
        "coverage_flags_recomputed_from_interval_endpoints_and_truth": True,
        "seed_mapping_recomputed": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.summary, args.rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
