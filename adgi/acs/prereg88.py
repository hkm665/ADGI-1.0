"""alpha.88: a pre-registration that can be checked by a machine instead of believed.

The reviewer's second objection about alpha.87 was that every task, threshold and expected state
came from the same author, so "declared before the run" was a sentence in a report rather than a
fact anyone could verify. This module does not fix that -- one author is still one author, and the
declaration says so in as many words -- but it stops the *ordering* claim from being pure narration.
The declaration is canonicalised, hashed, and the hash is embedded in the report; a second hash over
the same declaration is recomputed at verification time, and a deliberate single-field edit is shown
to change the digest. Either the chain holds or the report is refused.
"""
from __future__ import annotations

import hashlib
import json

VERSION = "1.0-alpha.88"

CLAIMS = {
    "T1_state_machine": "the five-state machine names the right state on the six alpha.87 tasks and "
                        "on two out-of-grammar tasks",
    "T2_dead_state": "MODEL_INCOMPLETE is produced by a task, not only by a unit test",
    "T3_reference_error": "the verifier's power is re-measured against a fitted reference and the "
                          "reference's own uncertainty is carried into the tolerance",
    "T4_ordering": "expected states are hashed before the run and the hash is embedded in the report",
    "T5_reproducibility": "the same inputs give the same numbers in a second process",
}

DECLARATION = {
    "version": VERSION,
    "claims": CLAIMS,
    "seeds": [101, 202, 303, 404, 505, 606, 707, 808],
    "tasks": {
        "A_separable": "IDENTIFIED",
        "B_obs_only": "UNDERDETERMINED",
        "C_equivalence": "UNDERDETERMINED",
        "D_broken_executor": "UNDERDETERMINED",
        "D2_contradicted": "CONTRADICTED",
        "E_underpowered": "INSUFFICIENT_EVIDENCE",
        "F_positive": "IDENTIFIED",
        "G_parity_margins": "MODEL_INCOMPLETE",
        "H_parity_extreme": "MODEL_INCOMPLETE",
        "J_placebo_moves": "UNDERDETERMINED",
        "L_placebo_underpowered": "UNDERDETERMINED",
        "K_holdout_threshold": "IDENTIFIED",
    },
    "thresholds": {
        "table_alpha": 0.001,
        "bic_gap": 12.0,
        "do_z": 3.0,
        "min_rows": 120,
        "verifier_alpha": 0.001,
        "reference_rows_for_power": 200,
        "bootstrap_rounds": 24,
        "state_agreement_bar": 0.875,
        "executor_tolerance": 0.10,
        "executor_min_compliance": 0.90,
        "parity_false_identification_bar": 0.0,
        "control_power_se_max": 0.10,
        "undecided_share_bar": 1.0,
    },
    "policy": {
        "unspecified_table_test": "a structure whose eight-cell test has df < 1 is not given a "
                                  "p-value; it is marked untestable and may only be kept on BIC, "
                                  "intervention prediction and the held-out audit",
        "heldout_thin_cells": "an audit that cannot run is advisory: the survivor is kept and the "
                              "audit records why it could not decide",
        "attribution_gates_search": "a measurement that is not CAUSALLY_ATTRIBUTED is dropped "
                                    "before structure search, and the state degrades accordingly",
        "attribution_three_states": "ATTRIBUTED / NOT_ATTRIBUTED / UNRESOLVED; UNRESOLVED may not "
                                    "be promoted to ATTRIBUTED and may not be counted as evidence "
                                    "against the model, and it is counted rather than deleted",
        "control_power": "a control whose standard error exceeds 0.10 is UNRESOLVED, not a pass",
    },
    "author_independence": False,
    "declared_limitations": [
        "the structure grammar is supplied by the designer; the parity tasks test detection of an "
        "incomplete grammar, not the invention of a new form",
        "every intervention is simulated; executor, allocator and environment are one program",
        "tasks, thresholds and expected states share one author: the hash chain proves ordering, "
        "not independence",
        "the reference-aware audit is a fix to a defect measured here, not a proof that no other "
        "reference-dependent defect remains",
        "the parameter-count correction (lc 4k-1, mediator/proxy 3k+1) leaves the eight-cell table "
        "with zero residual degrees of freedom for the two-class mediator; the identification "
        "claims of alpha.87 therefore rest on a design that cannot test its own models, and this "
        "report says so instead of hiding it",
        "the held-out audit's thin-cell policy is advisory by declaration; the strict alternative is "
        "reported beside the primary numbers",
    ],
}


def canonical(declaration: dict | None = None) -> str:
    return json.dumps(declaration or DECLARATION, sort_keys=True, separators=(",", ":"))


def digest(declaration: dict | None = None) -> str:
    return hashlib.sha256(canonical(declaration).encode("utf-8")).hexdigest()


def tamper_probe(task: str = "G_parity_margins",
                 new_state: str = "IDENTIFIED") -> dict:
    """Flip one expected state and show that the digest notices.

    This is not a claim that tampering is impossible. It is a demonstration that the check is not
    decorative: any edit to the locked fields changes the value the report is compared against.
    """
    edited = json.loads(canonical())
    original = edited["tasks"][task]
    edited["tasks"][task] = new_state
    return {"field": f"tasks.{task}", "from": original, "to": new_state,
            "digest_original": digest(), "digest_edited": digest(edited),
            "detected": digest() != digest(edited)}


def check(report_digest: str | None) -> dict:
    """Recompute the declaration's digest and compare it with the one carried by the report."""
    live = digest()
    return {"declared_digest": live, "report_digest": report_digest,
            "match": report_digest == live,
            "note": "a match means the report was produced from this declaration; it does not mean "
                    "the author could not see the results beforehand"}