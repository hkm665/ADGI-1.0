"""Action-conditioned symmetry breaking for unanchored sensor diagnosis.

Two observation-only explanations can be equivalent: a latent world bit
switches with hazard q, or a stable zero-valued world is observed through a
shared sensor inversion with the same hazard. A confirmed, independently
validated reset-to-zero action breaks this symmetry only in the world model.
The common-mode fault is assumed not to be controlled by that action.

This is a finite synthetic identifiability experiment, not an action planner.
"""
from itertools import product


def _validate(observations, actions, sensor_count, hazard, noise, confirmed):
    if sensor_count < 1 or not observations or len(actions) != len(observations):
        raise ValueError("positive sensor_count and equal non-empty actions/observations required")
    if not 0 <= hazard <= 1 or not 0 <= noise <= 0.5:
        raise ValueError("hazard must be in [0,1] and noise in [0,0.5]")
    if any(len(row) != sensor_count for row in observations):
        raise ValueError("each observation row must match sensor_count")
    if any(v not in (0, 1) for row in observations for v in row):
        raise ValueError("observations must be binary")
    if any(a not in ("passive", "confirmed_reset_zero", "unconfirmed_reset_zero")
           for a in actions):
        raise ValueError("unknown action")
    if confirmed not in (True, False):
        raise ValueError("confirmed must be boolean")


def _forward(observations, actions, *, sensor_count, hazard, noise,
             hypothesis, confirmed):
    _validate(observations, actions, sensor_count, hazard, noise, confirmed)
    prior = [1.0, 0.0]
    for row, action in zip(observations, actions):
        # A reset is an intervention only if its execution is independently
        # confirmed. Otherwise it is treated as passive/no-op evidence.
        reset_applies = action == "confirmed_reset_zero" and confirmed
        if reset_applies and hypothesis == "environment":
            prior = [sum(prior), 0.0]
        elif hypothesis == "environment":
            prior = [
                prior[0] * (1.0 - hazard) + prior[1] * hazard,
                prior[1] * (1.0 - hazard) + prior[0] * hazard,
            ]
        elif hypothesis == "common_mode_fault":
            prior = [
                prior[0] * (1.0 - hazard) + prior[1] * hazard,
                prior[1] * (1.0 - hazard) + prior[0] * hazard,
            ]
        else:
            raise ValueError("unknown hypothesis")

        emission = []
        for hidden in (0, 1):
            # In environment model, hidden is the world bit and sensors are
            # healthy. In fault model, world is fixed zero and hidden is the
            # shared sensor inversion bit.
            expected = hidden if hypothesis == "environment" else hidden
            likelihood = 1.0
            for value in row:
                likelihood *= (1.0 - noise) if value == expected else noise
            emission.append(likelihood)
        prior = [prior[i] * emission[i] for i in (0, 1)]
    return sum(prior)


def compare_action_conditioned_hypotheses(observations, actions, *,
                                         sensor_count, hazard, noise,
                                         execution_confirmed=True):
    p_environment = _forward(
        observations, actions, sensor_count=sensor_count, hazard=hazard,
        noise=noise, hypothesis="environment", confirmed=execution_confirmed)
    p_fault = _forward(
        observations, actions, sensor_count=sensor_count, hazard=hazard,
        noise=noise, hypothesis="common_mode_fault", confirmed=execution_confirmed)
    gap = abs(p_environment - p_fault)
    equivalent = gap <= 1e-15
    has_effective_reset = execution_confirmed and "confirmed_reset_zero" in actions
    return {
        "environment_likelihood": p_environment,
        "common_mode_fault_likelihood": p_fault,
        "absolute_likelihood_gap": gap,
        "observationally_equivalent": equivalent,
        "independent_action_constraint_present": has_effective_reset,
        "decision": "retain_ambiguous_hypotheses" if equivalent else "action_constraint_breaks_symmetry",
        "assumption": (
            "reset-to-zero dynamics are independently validated; reset execution "
            "is externally confirmed; common-mode sensor inversion is not caused "
            "or reset by the action"
        ),
    }


def enumerate_binary_observations(sensor_count, steps):
    for bits in product((0, 1), repeat=sensor_count * steps):
        yield tuple(tuple(bits[t * sensor_count:(t + 1) * sensor_count])
                    for t in range(steps))
