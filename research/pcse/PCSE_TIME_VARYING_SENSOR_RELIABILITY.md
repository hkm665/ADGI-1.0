# PCSE time-varying sensor reliability v2

Research-only extension of PR #262. It adds:

- A rolling, event-time-ordered Dirichlet confusion posterior over the most recent trusted anchors.
- A one-sided CUSUM detector over trusted anchor/observation mismatches.
- Deterministic full replay, so late-arriving anchors produce the same posterior and alarms as chronological arrival.
- A snapshot adapter returning the `sensor_channels` shape accepted by `TemporalAttributionFilter`.

## Separation of causes

Environment state changes are not themselves sensor errors: reliability is scored only against externally supplied trusted true-state anchors. An environment-only switch with a healthy sensor should therefore not trigger the sensor CUSUM. A simultaneous environment and sensor change can trigger it because the observed channel diverges from the trusted state.

Unanchored, low-confidence, and untrusted-source observations are quarantined. Model predictions are never used as sensor ground truth.

## Frozen benchmark protocol

40 seeds per condition; 240 event stream; sensor transition at event 120; 30-event rolling posterior; expected baseline error 0.05; CUSUM drift 0.25 and threshold 5.0. Conditions: stable sensor, sensor-only fault, environment-only switch, and simultaneous environment/sensor change.

Cloud workflow: `pcse-time-varying-sensor-reliability.yml`.

## Limitations

This is a categorical synthetic benchmark with assumed-valid trusted anchors and a fixed known baseline error rate. The CUSUM threshold is a research setting, not a statistically certified false-alarm guarantee. The adapter is a point-in-time channel snapshot, not an automatically coupled online filter; consumers must refresh the snapshot after new trusted anchors. No continuous observations, learned anchor trust, real-world validation, or production integration is claimed.

## Online prequential attribution coupling

The online wrapper `OnlineSensorAwareAttribution` connects the sensor learner to
`TemporalAttributionFilter` using an event-time prequential contract:

1. Build the current event's sensor-channel snapshot from trusted anchors that
   occurred strictly earlier in event time.
2. Run attribution for the current event with that past-only snapshot.
3. Only after attribution, admit the current event's trusted anchor to the
   sensor learner for future events.
4. If a late event arrives, replay both systems in event-time order.

The temporal filter stores a separate channel snapshot on each event, so replay
does not apply the latest sensor matrix retroactively to older observations.
Events with a missing observation still enter attribution with neutral emission
likelihood, but are not used to calibrate the sensor channel. Untrusted anchors
remain quarantined.

The wrapper and its tests are research-only; the exact-head PR workflow must run
both the sensor reliability tests and temporal/online attribution regression
tests before this integration is considered validated.
