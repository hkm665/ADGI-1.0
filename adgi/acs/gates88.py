"""alpha.88 gates: the four review objections, each turned into something that can fail.

alpha.87's gates were passed. That is the least interesting thing about alpha.87. The review asked
four questions that its gates could not answer -- is the dead state really dead, is the verifier's
1.0 an artefact of the reference, can the ordering claim be checked, does any state machine state go
untested -- and this module turns each into a gate that reports a failure when the answer is bad.

G1-G6 are alpha.87's gates, recomputed on the larger run so that nothing regresses. G7-G10 are new
and are written so that the *negative* fact is what passes: the reference-dependent false positive
rate must be large before the fix is allowed to count as a fix.
"""
from __future__ import annotations

import ast
import pathlib
import subprocess
import sys

from . import gates87, infer87, infer88, pipeline88, prereg88

ACS_DIR = pathlib.Path(__file__).resolve().parent


def _static_seed_audit() -> dict:
    """Look for ``hash()`` calls and ``random`` imports *in the current inference path*.

    A grep would be a weak audit -- it would flag the word "hash()" in a docstring and miss an
    indirect call. The module-wide AST walk below only looks at the files alpha.87/88 actually run,
    and it reports the legacy modules' ``random`` imports separately rather than pretending they do
    not exist.
    """
    current = ("space87", "infer87", "attrib87", "verify87", "engine87", "gates87",
               "prereg88", "verify88", "engine88", "gates88")
    suspicious, legacy, files = [], [], []
    for path in sorted(ACS_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        hits = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                    and node.func.id == "hash":
                hits.append({"line": node.lineno, "kind": "hash() call"})
            if isinstance(node, ast.Import) and any(a.name == "random" for a in node.names):
                hits.append({"line": node.lineno, "kind": "import random"})
            if isinstance(node, ast.ImportFrom) and node.module == "random":
                hits.append({"line": node.lineno, "kind": "from random"})
        if path.stem in current:
            files.append(path.name)
            suspicious.extend({"file": path.name, **h} for h in hits)
        elif hits:
            legacy.append({"file": path.name, "findings": hits})
    return {"files_scanned": len(files), "in_scope": list(current),
            "suspicious": suspicious, "legacy_modules_with_random": legacy,
            "note": "the gate covers the alpha.87/88 path in use; legacy modules still import "
                    "random and are listed here rather than hidden"}


def evaluate(report: dict, reported_digest: str | None = None) -> list:
    gates = gates87.evaluate(report)

    # G7: the pre-registration must survive a re-hash, and a deliberate edit must be caught
    check = prereg88.check(reported_digest)
    probe = prereg88.tamper_probe()
    gates.append({"gate": "G7 pre-registration is checkable, not asserted",
                  "pass": bool(check["match"]) and probe["detected"],
                  "detail": {"declaration": check, "tamper_probe": {k: probe[k] for k in
                                                                    ("field", "from", "to", "detected")},
                             "author_independence": prereg88.DECLARATION["author_independence"]},
                  "why": "the digest of the locked declaration is recomputed and compared; flipping "
                         "one expected state changes it. This proves ordering, never independence"})

    # G8: every state in the machine must be produced by a task, not only by a unit test
    reached = report.get("states_reached", {})
    missing = [s for s in infer87.STATES if s not in reached]
    miss = report.get("misspecified", {})
    g8 = not missing
    gates.append({"gate": "G8 every state is reachable from a task", "pass": g8,
                  "detail": {"states_reached": reached, "missing": missing,
                             "out_of_grammar_tasks": {k: {"correct_rate": v["correct_rate"],
                                                          "admissible_max": v["admissible_max"],
                                                          "best_p_max": v["best_p_max"],
                                                          "loglik_gap_min": v["loglik_gap_min"]}
                                                      for k, v in miss.items()}},
                  "why": "alpha.87 shipped MODEL_INCOMPLETE without a task reaching it; the gate "
                         "fails unless all five states appear in the run, including the two "
                         "out-of-grammar tasks, and the fit gap is published so a failed EM can be "
                         "told apart from a true misspecification"})

    # G9: the reference-dependence of the battery must be measured, and thin references must refuse
    aware = report.get("power_reference_aware", {})
    sens = report.get("reference_sensitivity", {})
    thin = sens.get("200", {})
    thinnest = sens.get("120", {})
    adequate = sens.get("1200", {})
    accusations = {k: v["truth_aware"]["fail"] for k, v in sens.items()}
    g9 = (thin.get("truth_naive", {}).get("fail", 0) >= 0.5
          and thinnest.get("truth_naive", {}).get("fail", 0) >= 0.5
          and max(accusations.values() or [1]) == 0
          and adequate.get("xor_aware", {}).get("fail", 0) >= 0.75
          and aware.get("false_accusation_aware", 1) == 0)
    gates.append({"gate": "G9 verifier power is not an artefact of an exact reference", "pass": g9,
                  "detail": {"false_accusation_by_reference_rows": accusations,
                             "at_200_rows": thin,
                             "at_120_rows": thinnest,
                             "at_1200_rows": adequate,
                             "aware_false_accusation": aware.get("false_accusation_aware"),
                             "naive_false_accusation": aware.get("false_accusation_naive"),
                             "truth_aware_no_verdict": aware.get("truth_aware", {}).get("no_verdict"),
                             "reference_sd_max": aware.get("reference_sd_max"),
                             "resolution": aware.get("resolution")},
                  "why": "the gate passes only if the naive battery is shown to accuse a correct "
                         "model when its reference is fitted on 120-200 rows, if every thin "
                         "reference is turned into 'no verdict' rather than an accusation, and if a "
                         "precise reference still detects the pure three-way error. A verifier that "
                         "works only when handed the truth is not a verifier"})

    # G10: seed derivation must be free of hash()/random
    audit = _static_seed_audit()
    gates.append({"gate": "G10 seed derivation is auditable by name", "pass": not audit["suspicious"],
                  "detail": audit,
                  "why": "alpha.86's probe was salted per process by hash(); the package now has no "
                         "hash() and no random module in the ACS layer, and G6 re-checks the "
                         "consequence across a process boundary"})
    # G11: the undefined chi-square is reported, not converted into a strict test
    source = (ACS_DIR / "infer88.py").read_text(encoding="utf-8")
    probe = infer88.admissibility_probe()
    tree88 = ast.parse(source)
    sharpened = [n.lineno for n in ast.walk(tree88)
                  if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                  and n.func.id == "max" and "df" in ast.unparse(n)
                  and any(isinstance(a, ast.Constant) and a.value == 1 for a in n.args)]
    g11 = (not sharpened) and probe["df_zero_is_untestable"] and probe["df_zero_has_no_p"]
    gates.append({"gate": "G11 an undefined table test is reported, not sharpened", "pass": g11,
                  "detail": {"max_1_calls_in_ast": sharpened, "probe": probe},
                  "why": "alpha.87 wrote max(1, df), which turned 'this test is undefined' into an "
                         "arbitrarily strict test and let a saturated model look refuted. The gate "
                         "fails if that string returns or if a df=0 structure is given a p-value"})

    # G12: attribution must gate the structure search, not run beside it
    pipe = report.get("pipeline_seed101", {})
    blocked = {n: sorted(sum((v["blockers"] for v in pipe[n]["measurements_blocked"].values()), []))
               for n in ("D_broken_executor", "J_placebo_moves") if n in pipe}
    g12 = (blocked.get("D_broken_executor") == ["EXECUTOR_REPORT_INCONSISTENT"]
           and blocked.get("J_placebo_moves") == ["PLACEBO_NOT_NULL"]
           and all(not pipe[n]["measurements_used"] for n in blocked))
    gates.append({"gate": "G12 a measurement without a causal warrant may not shape the search",
                  "pass": g12,
                  "detail": {"seed_101_blocked": blocked,
                             "states": {n: pipe[n]["state"] for n in blocked},
                             "used_after_block": {n: pipe[n]["measurements_used"] for n in blocked}},
                  "why": "the review's heaviest objection was that attribution ran on a separate "
                         "branch and nothing it said could change the inference. In the closed loop "
                         "a broken executor and a moving placebo both lose their measurement and "
                         "the state falls back, which is the only observable difference that makes "
                         "the claim checkable"})

    # G13: no task may be right only half the time, and a parity table may never be called identified
    matrix = report.get("pipeline", {})
    bar = prereg88.DECLARATION["thresholds"]["state_agreement_bar"]
    below = {k: v["correct_rate"] for k, v in matrix.items() if v["correct_rate"] < bar}
    parity = {k: v["state_agreement"].get("IDENTIFIED", 0.0) for k, v in matrix.items()
              if k in ("G_parity_margins", "H_parity_extreme")}
    g13 = not below and all(x <= prereg88.DECLARATION["thresholds"]["parity_false_identification_bar"]
                            for x in parity.values())
    gates.append({"gate": "G13 every task is right at the alpha.87 bar, and parity is never identified",
                  "pass": g13,
                  "detail": {"bar": bar, "below_bar": below, "parity_identified_rate": parity},
                  "why": "alpha.87's G1 accepted a task that agreed 7/8 times. The same bar is "
                         "applied per task here, and a second bar of 0.0 is applied to the one "
                         "error that matters: calling an out-of-grammar table identified"})
    # G14: the whole closed loop, not one seed, must rebuild identically in a second process
    local = circular_import_digest()
    code = ("import sys; sys.path.insert(0, '.'); "
            "from adgi.acs import engine88; print(engine88.closed_loop_digest())")
    try:
        remote = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                timeout=900, cwd=ACS_DIR.parents[1])
        remote_digest = remote.stdout.strip().splitlines()[-1] if remote.stdout.strip() else None
        error = remote.stderr.strip()[-400:] if remote.returncode else None
    except Exception as exc:  # pragma: no cover - the gate reports, it does not raise
        remote_digest, error = None, repr(exc)
    gates.append({"gate": "G14 the closed loop rebuilds identically in a second process",
                  "pass": remote_digest == local,
                  "detail": {"digest_local": local, "digest_subprocess": remote_digest,
                             "error": error,
                             "scope": "12 tasks x 8 seeds, including blocked and undecided routes"},
                  "why": "G6 rebuilt a short digest of one alpha.87 task. The review asked for the "
                         "complete experiment; a digest over final states alone would hide a seed "
                         "that reached the right state for the wrong reason, so the payload carries "
                         "per-seed states and the blocker lists"})
    return gates


def circular_import_digest() -> str:
    from . import engine88
    return engine88.closed_loop_digest()


def summary(gates: list) -> dict:
    failed = [g["gate"] for g in gates if not g["pass"]]
    body = [{k: v for k, v in g.items() if k != "why"} for g in gates]
    return {"gates_passed": sum(1 for g in gates if g["pass"]), "gates_total": len(gates),
            "failed": failed, "digest": gates87._digest(body),
            "reference_sensitivity_published": any(g["gate"].startswith("G9") for g in gates)}