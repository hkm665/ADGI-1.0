import json
from pathlib import Path
from pcse_temporal_attribution import TemporalAttributionFilter


def build():
    models = [
        {"name": "A", "transitions": {
            ("s0", "probe"): {"s1": 1.0}, ("s1", "probe"): {"s2": 1.0},
            ("s0", "idle"): {"s0": 1.0}, ("s1", "idle"): {"s1": 1.0},
            ("s2", "idle"): {"s2": 1.0}},
         "emissions": {"s0": {"start": 1.0}, "s1": {"red": 1.0}, "s2": {"green": 1.0}}},
        {"name": "B", "transitions": {
            ("s0", "probe"): {"s1": 1.0}, ("s1", "probe"): {"s2": 1.0},
            ("s0", "idle"): {"s0": 1.0}, ("s1", "idle"): {"s1": 1.0},
            ("s2", "idle"): {"s2": 1.0}},
         "emissions": {"s0": {"start": 1.0}, "s1": {"blue": 1.0}, "s2": {"yellow": 1.0}}}
    ]
    return TemporalAttributionFilter(
        models, ["s0", "s1", "s2"],
        {"normal": {"probe": "probe", "idle": "idle"},
         "failed_noop": {"probe": "idle", "idle": "idle"}},
        ["healthy", "stuck"], {"normal": 0.9, "failed_noop": 0.1},
        {"healthy": 0.9, "stuck": 0.1},
        mechanism_prior={"A": 0.5, "B": 0.5},
        telemetry={"normal": {"executed": 0.9999, "not_executed": 0.0001},
                   "failed_noop": {"executed": 0.0001, "not_executed": 0.9999}},
        sensor_channels={
            "healthy": {"start": {"start": 1.0}, "red": {"red": 1.0},
                        "blue": {"blue": 1.0}, "green": {"green": 1.0},
                        "yellow": {"yellow": 1.0}},
            "stuck": {"start": {"start": 1.0}, "red": {"start": 1.0},
                      "blue": {"start": 1.0}, "green": {"start": 1.0},
                      "yellow": {"start": 1.0}},
        },
        initial_state_prior={"s0": 1.0, "s1": 0.0, "s2": 0.0}
    )


def main():
    events = [
        {"event_id": "step-1", "event_time": 1, "commanded_action": "probe",
         "observation": "red", "execution_report": "executed"},
        {"event_id": "step-2", "event_time": 2, "commanded_action": "probe",
         "observation": "green", "execution_report": "executed"}
    ]
    in_order, late = build(), build()
    for e in events:
        in_order.add_feedback(**e)
    late.add_feedback(**events[1])
    late.add_feedback(**events[0])
    replay_equal = in_order.marginals() == late.marginals()

    failed = build()
    failed.add_feedback(event_id="failed", event_time=1, commanded_action="probe",
                        observation="start", execution_report="not_executed")
    stuck = build()
    stuck.add_feedback(event_id="stuck", event_time=1, commanded_action="probe",
                       observation="start", execution_report="executed")

    result = {
        "benchmark": "pcse_temporal_attribution_v1",
        "delayed_feedback_replay_matches_chronological": replay_equal,
        "chronological_posterior": in_order.marginals(),
        "delayed_arrival_posterior": late.marginals(),
        "failed_execution_posterior": failed.marginals(),
        "stuck_sensor_posterior": stuck.marginals(),
        "diagnostics": late.diagnostics(),
        "limitations": [
            "finite discrete candidate mechanisms and states",
            "switch matrices and observation/telemetry likelihoods supplied by researcher",
            "full replay is O(number of feedback events) per insertion",
            "contradictory event remains logged but is skipped for belief update",
            "no learned sensor model or production event-store integration"
        ]
    }
    Path("pcse_temporal_attribution_benchmark.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    assert replay_equal
    assert failed.marginals()["execution_mode"]["failed_noop"] > 0.99
    assert stuck.marginals()["sensor_mode"]["stuck"] > 0.99
    assert stuck.marginals()["execution_mode"]["normal"] > 0.99
    assert in_order.marginals()["state"]["s2"] > 0.999
    print("PCSE_TEMPORAL_ATTRIBUTION_BENCHMARK=PASS")


if __name__ == "__main__":
    main()
