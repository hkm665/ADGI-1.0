import json
import math
from pathlib import Path
from pcse_online_transition_learning import OnlineTransitionLearner


def state(name, states=("s0", "s1", "s2")):
    return {s: float(s == name) for s in states}


def main():
    learner = OnlineTransitionLearner(["s0", "s1", "s2"], ["move", "wait"],
                                      contexts=("default", "regime-a", "regime-b"),
                                      prior_alpha=1.0, min_confidence=0.8)
    train = []
    for i in range(12):
        train.append((f"a-{i}", i, "regime-a", "s1"))
    for i in range(12, 14):
        train.append((f"a-{i}", i, "regime-a", "s2"))
    for i in range(14):
        train.append((f"b-{i}", i, "regime-b", "s2"))
    # Two low-quality / unconfirmed records are deliberately quarantined.
    for event_id, t, context, nxt in train:
        learner.add_transition(
            event_id=event_id, event_time=t, context=context, action="move",
            previous_state_posterior=state("s0"),
            next_state_posterior=state(nxt), state_confidence=0.98,
            execution_status="confirmed")
    learner.add_transition(
        event_id="unconfirmed", event_time=30, context="regime-a", action="move",
        previous_state_posterior=state("s0"), next_state_posterior=state("s2"),
        state_confidence=0.99, execution_status="unconfirmed")
    learner.add_transition(
        event_id="low-confidence", event_time=31, context="regime-a", action="move",
        previous_state_posterior=state("s0"), next_state_posterior=state("s2"),
        state_confidence=0.4, execution_status="confirmed")

    heldout = {
        "regime-a": ["s1"] * 8 + ["s2"] * 2,
        "regime-b": ["s2"] * 10
    }
    rows = []
    for context, outcomes in heldout.items():
        pred = learner.predictive_distribution("s0", "move", context)
        baseline = {s: 1/3 for s in ("s0", "s1", "s2")}
        learned_loss = -sum(math.log(max(pred[y], 1e-12)) for y in outcomes) / len(outcomes)
        baseline_loss = -sum(math.log(baseline[y]) for y in outcomes) / len(outcomes)
        accuracy = sum(max(pred, key=pred.get) == y for y in outcomes) / len(outcomes)
        rows.append({"context": context, "prediction": pred,
                     "heldout_count": len(outcomes), "accuracy": accuracy,
                     "learned_log_loss": learned_loss,
                     "uniform_baseline_log_loss": baseline_loss,
                     "log_loss_improvement": baseline_loss - learned_loss})
    result = {
        "benchmark": "pcse_online_transition_learning_v1",
        "training_events": len(train),
        "accepted_events": len(learner.accepted_event_ids),
        "quarantined_events": sorted(learner.quarantined_event_ids),
        "heldout": rows,
        "diagnostics": learner.diagnostics(),
        "limitations": [
            "finite discrete state/action/context support",
            "Dirichlet expected-count approximation for soft state beliefs",
            "requires externally supplied state posterior and execution confirmation",
            "does not jointly infer hidden states, execution faults, or context identity",
            "synthetic held-out transition samples"
        ]
    }
    Path("pcse_online_transition_learning_benchmark.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    assert len(learner.accepted_event_ids) == len(train)
    assert len(learner.quarantined_event_ids) == 2
    assert all(r["log_loss_improvement"] > 0 for r in rows)
    print("PCSE_ONLINE_TRANSITION_LEARNING_BENCHMARK=PASS")


if __name__ == "__main__":
    main()
