"""Observational identifiability limits for unanchored sensor/environment changes.

Constructive equivalence: an environment latent bit that flips with hazard q
and is observed by N noisy sensors has exactly the same observation law as a
stable environment plus a shared sensor-channel inversion bit with the same
hazard q. Independent sensor noise is identical in both worlds. No algorithm
using only these observations can distinguish the two hypotheses.
"""
from itertools import product


def _validate(sensor_count, steps, hazard, noise):
    if sensor_count < 1 or steps < 1:
        raise ValueError("sensor_count and steps must be positive")
    if not 0 <= hazard <= 1 or not 0 <= noise <= 0.5:
        raise ValueError("hazard must be in [0,1], noise in [0,0.5]")


def trajectory_probability(observations, *, sensor_count, hazard, noise,
                           hypothesis):
    """Probability of a time-major binary observation trajectory.

    observations[t][i] is sensor i's observed bit at time t. At t=0 the
    latent baseline is fixed to zero and the shared process has not flipped.
    'environment_switch' flips the latent environment; 'common_mode_fault'
    leaves environment fixed but flips all sensor channels together.
    """
    steps = len(observations)
    _validate(sensor_count, steps, hazard, noise)
    if any(len(row) != sensor_count for row in observations):
        raise ValueError("each timestep must contain one value per sensor")
    if any(v not in (0, 1) for row in observations for v in row):
        raise ValueError("observations must be binary")
    if hypothesis not in ("environment_switch", "common_mode_fault"):
        raise ValueError("unknown hypothesis")

    # Keep the two generative interpretations explicit. Under the environment
    # hypothesis the hidden bit is the world state. Under common-mode fault it
    # is a shared inversion applied to a fixed zero-valued world state.
    prior = [1.0, 0.0]
    for t, row in enumerate(observations):
        emission = []
        for hidden_bit in (0, 1):
            expected_sensor_bit = (
                hidden_bit if hypothesis == "environment_switch"
                else (0 ^ hidden_bit)
            )
            likelihood = 1.0
            for value in row:
                likelihood *= ((1.0 - noise)
                               if value == expected_sensor_bit else noise)
            emission.append(likelihood)
        if t == 0:
            prior = [prior[0] * emission[0], prior[1] * emission[1]]
        else:
            prior = [
                ((prior[0] * (1.0 - hazard) + prior[1] * hazard) * emission[0]),
                ((prior[1] * (1.0 - hazard) + prior[0] * hazard) * emission[1]),
            ]
    return sum(prior)


def compare_unanchored_hypotheses(observations, *, sensor_count, hazard, noise):
    p_env = trajectory_probability(
        observations, sensor_count=sensor_count, hazard=hazard, noise=noise,
        hypothesis="environment_switch")
    p_common = trajectory_probability(
        observations, sensor_count=sensor_count, hazard=hazard, noise=noise,
        hypothesis="common_mode_fault")
    equal = abs(p_env - p_common) <= 1e-15
    return {
        "environment_switch_likelihood": p_env,
        "common_mode_sensor_fault_likelihood": p_common,
        "likelihood_ratio": None if p_common == 0 else p_env / p_common,
        "observationally_equivalent": equal,
        "decision": "retain_ambiguous_hypotheses" if equal else "compare_likelihoods",
        "identifiability_scope": (
            "Observation-only data cannot distinguish a latent environment "
            "switch from a shared common-mode sensor inversion under this "
            "generative construction. Independent sensor noise and any number "
            "of redundant sensors do not break this equivalence."
        ),
    }


def enumerate_trajectories(sensor_count, steps):
    for bits in product((0, 1), repeat=sensor_count * steps):
        yield tuple(tuple(bits[t * sensor_count:(t + 1) * sensor_count])
                    for t in range(steps))
