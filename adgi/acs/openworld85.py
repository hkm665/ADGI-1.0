"""An hypothesis space that can be told it is too small.

Every earlier version of this system, when no candidate explained the data, quietly returned the
least-bad candidate. That is the single most expensive habit in the whole project: a closed search
that fails looks exactly like a confident answer.

Here the space itself is an object of inference. Four states, and the fourth is the new one:

    SUPPORTED        one candidate survives and nothing in the space was refuted
    UNDERDETERMINED  several survive and no feasible experiment separates them
    CONTRADICTED     the experiment is inconsistent with every candidate in the space
    MODEL_INCOMPLETE the space itself is missing structure -- not "one of these is wrong" but
                     "none of these can be right", which is a claim about the space, not a choice

Detection is deliberately narrow: an executed experiment where every in-space candidate collapses to
chance while at least one had been explaining the observations is evidence about the *space*.
Nothing weaker than that is allowed to trigger expansion, because a system that shouts
"my model is incomplete" every time a noisy batch looks bad is useless.

Expansion is not invention: the new family is a parametric latent-confounder model with a fixed
form, fitted by maximum likelihood and verified on a fresh batch that the fitter never saw.
"""
from __future__ import annotations

import dataclasses
import itertools
import math

EPS = 0.02

DETERMINISTIC = {
    "xor(x1,x2)": lambda x1, x2, z: x1 ^ x2,
    "or(x1,x2)": lambda x1, x2, z: x1 | x2,
    "and(x1,x2)": lambda x1, x2, z: x1 & x2,
    "x1": lambda x1, x2, z: x1,
    "x2": lambda x1, x2, z: x2,
    "z": lambda x1, x2, z: z,
}

SUPPORTED = "SUPPORTED"
UNDERDETERMINED = "UNDERDETERMINED"
CONTRADICTED = "CONTRADICTED"
MODEL_INCOMPLETE = "MODEL_INCOMPLETE"

CHANCE_FLOOR = 0.60
EXPLAINED_FLOOR = 0.62


def accuracy(name: str, rows) -> float:
    fn = DETERMINISTIC[name]
    return sum(1 for r in rows if fn(r.x1, r.x2, r.z) == r.y) / len(rows)


def log_likelihood(name: str, rows) -> float:
    """Deterministic candidates get a smoothed likelihood so they can be compared to latent ones."""
    fn = DETERMINISTIC[name]
    total = 0.0
    for r in rows:
        p = 1.0 - EPS if fn(r.x1, r.x2, r.z) == r.y else EPS
        total += math.log(p)
    return total / len(rows)


@dataclasses.dataclass(frozen=True)
class LatentModel:
    """U -> x1, U -> y with a single symmetric confusion rate.

    ``q``: probability x1 reveals u.  ``r``: probability y reveals u.  ``u`` is never observed.
    """
    q: float
    r: float

    def p_y_given_x1(self, x1: int) -> float:
        if x1 == 1:
            return self.q * self.r + (1 - self.q) * (1 - self.r)
        return (1 - self.q) * self.r + self.q * (1 - self.r)

    def predict(self, rows) -> list[float]:
        return [self.p_y_given_x1(r.x1) for r in rows]

    def log_likelihood(self, rows) -> float:
        total = 0.0
        for r, p in zip(rows, self.predict(rows)):
            p = min(max(p, EPS), 1 - EPS)
            total += math.log(p if r.y == 1 else 1 - p)
        return total / len(rows)

    def p_y_do(self, value: int) -> float:
        """do(x1 = value): the treatment is severed from u, so y no longer sees it at all.

        This is the falsifiable content of the confounder claim: marginalise over u, and the answer
        does not depend on the value that was set. Observational conditioning is a different quantity
        and lives in ``p_y_given_x1``.
        """
        return 0.5

    def interventional_gap(self) -> float:
        """The model's own prediction about do(x1): the treatment cannot move y."""
        return abs(self.p_y_do(1) - self.p_y_do(0))

    def as_dict(self) -> dict:
        return {"family": "latent(U->x1, U->y)", "q": round(self.q, 3), "r": round(self.r, 3),
                "p_y_do_x1_1": round(self.p_y_do(1), 4),
                "p_y_do_x1_0": round(self.p_y_do(0), 4),
                "p_y_given_x1_observational": [round(self.p_y_given_x1(1), 4),
                                               round(self.p_y_given_x1(0), 4)],
                "claimed_interventional_gap": round(self.interventional_gap(), 4)}


def fit_latent(rows) -> LatentModel:
    grid = [0.50 + 0.05 * i for i in range(10)]
    best, best_ll = None, -float("inf")
    for q, r in itertools.product(grid, grid):
        model = LatentModel(q, r)
        ll = model.log_likelihood(rows)
        if ll > best_ll:
            best, best_ll = model, ll
    return best


def assess(candidates: list[str], observation, batch) -> dict:
    """Classify what the *space* is doing, given a certified experiment."""
    best_obs = max((accuracy(h, observation) for h in candidates), default=0.0)
    best_batch = max((accuracy(h, batch) for h in candidates), default=0.0)
    if best_batch < CHANCE_FLOOR <= best_obs and best_obs >= EXPLAINED_FLOOR:
        return {"state": MODEL_INCOMPLETE,
                "why": (f"every candidate fell to {best_batch:.3f} under an executed experiment "
                        f"after explaining observations at {best_obs:.3f}; the space is missing "
                        f"structure"),
                "best_observational": round(best_obs, 4),
                "best_interventional": round(best_batch, 4)}
    return {"state": SUPPORTED if best_batch >= CHANCE_FLOOR else CONTRADICTED,
            "why": f"best in-space fit under the experiment: {best_batch:.3f}",
            "best_observational": round(best_obs, 4),
            "best_interventional": round(best_batch, 4)}


def verify_expansion(model: LatentModel, fresh_batch, candidates: list[str],
                     margin: float = 0.05) -> dict:
    """A new family is admitted only if it beats the whole old space on data it never saw."""
    own = model.log_likelihood(fresh_batch)
    best_old = max((log_likelihood(h, fresh_batch) for h in candidates), default=-float("inf"))
    observed_gap = abs(sum(r.y for r in fresh_batch) / len(fresh_batch) - 0.5)
    passed = own > best_old + margin and observed_gap < 0.12
    return {"accepted": bool(passed),
            "latent_loglik": round(own, 4), "best_old_loglik": round(best_old, 4),
            "advantage": round(own - best_old, 4), "margin": margin,
            "observed_deviation_from_half": round(observed_gap, 4),
            "reason": ("the latent family explains the fresh batch better than the entire previous "
                       "space, and predicts the null effect it claims") if passed else
                      "the latent family did not earn its place on unseen data"}