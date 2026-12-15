"""Randomized, holdout-tested action-effect hypotheses in a finite domain."""
from dataclasses import dataclass
import math
import random
from .temporal import DelayedWorld


@dataclass(frozen=True)
class Trial:
    cue: int
    first: int
    second: int
    reward: int


def interventions(seed, count, *, null=False):
    if count < 1:
        raise ValueError("count must be positive")
    world = DelayedWorld(seed, null=null)
    rng = random.Random(seed + 500003)
    rows = []
    for _ in range(count):
        cue = world.observe().cue
        a, b = rng.randrange(2), rng.randrange(2)
        world.step(a)
        _, reward, _ = world.step(b)
        rows.append(Trial(cue, a, b, reward))
    return tuple(rows)


def propose(rows):
    """Select one of two directional hypotheses per cue/action pair.

    Training chooses a contrast; independent holdout confirms or rejects it.
    No ground-truth reward rule or null flag is passed to the estimator.
    """
    rows = tuple(rows)
    candidates = []
    for cue in (0, 1):
        for first in (0, 1):
            groups = [[x.reward for x in rows if (x.cue, x.first, x.second) ==
                       (cue, first, second)] for second in (0, 1)]
            if min(map(len, groups)) == 0:
                continue
            means = [sum(g) / len(g) for g in groups]
            direction = int(means[1] > means[0])
            candidates.append((abs(means[1] - means[0]), cue, first, direction))
    if not candidates:
        return None
    _, cue, first, direction = max(candidates)
    return cue, first, direction


def confirm(hypothesis, rows, *, alpha=0.05, minimum_effect=0.1):
    """One-sided Hoeffding lower bound for an independent selected contrast.

    Union bound over two arm means. Assumes iid trials and holdout untouched
    during selection. This is not a general causal-discovery algorithm.
    """
    if not 0 < alpha < 1 or not 0 <= minimum_effect <= 1:
        raise ValueError("invalid significance or effect")
    if hypothesis is None:
        return {"confirmed": False, "reason": "no proposal"}
    cue, first, preferred = hypothesis
    rows = tuple(rows)
    groups = [[x.reward for x in rows if (x.cue, x.first, x.second) ==
               (cue, first, action)] for action in (preferred, 1 - preferred)]
    counts = list(map(len, groups))
    if min(counts) == 0:
        return {"confirmed": False, "reason": "missing arm", "counts": counts}
    delta = sum(groups[0]) / counts[0] - sum(groups[1]) / counts[1]
    radius = sum(math.sqrt(math.log(2 / alpha) / (2 * n)) for n in counts)
    return {"confirmed": delta - radius > minimum_effect,
            "effect": delta, "lower_bound": delta - radius, "counts": counts,
            "hypothesis": list(hypothesis)}


def causal_experiment(seed, count=2000, *, null=False):
    train = interventions(seed, count, null=null)
    holdout = interventions(seed + 1000003, count, null=null)
    return confirm(propose(train), holdout)
