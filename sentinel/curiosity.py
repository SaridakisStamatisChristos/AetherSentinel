"""Reward-free active learning with epistemic and aleatoric uncertainty."""
from dataclasses import dataclass
import math
import random

MODELS = (0.05, 0.5, 0.95)


def entropy(p):
    return -sum(x * math.log2(x) for x in (p, 1-p) if x > 0)


@dataclass(frozen=True)
class SelfEstimate:
    probability: float
    predictive_entropy: float
    expected_noise: float
    information_gain: float
    confidence: float

    def decision(self, threshold=0.8):
        if not 0.5 <= threshold <= 1:
            raise ValueError("invalid threshold")
        return int(self.probability >= 0.5) if self.confidence >= threshold else None


class Belief:
    """Bayesian binary-observation model with a fixed, explicit model family."""
    def __init__(self):
        self.log_weights = [-math.log(len(MODELS))] * len(MODELS)
        self.count = 0

    def weights(self):
        top = max(self.log_weights)
        w = [math.exp(x-top) for x in self.log_weights]
        total = sum(w)
        return tuple(x/total for x in w)

    def estimate(self):
        w = self.weights()
        p = sum(a*b for a, b in zip(w, MODELS))
        h = entropy(p)
        noise = sum(a*entropy(b) for a, b in zip(w, MODELS))
        return SelfEstimate(p, h, noise, max(0.0, h-noise), max(p, 1-p))

    def observe(self, bit):
        if bit not in (0, 1):
            raise ValueError("binary observation required")
        self.log_weights = [w + math.log(p if bit else 1-p)
                            for w, p in zip(self.log_weights, MODELS)]
        top = max(self.log_weights)
        self.log_weights = [x-top for x in self.log_weights]
        self.count += 1


class DiscoveryWorld:
    """Unknown sensory channels. No task reward or hidden parameters exposed.

    Each channel has an independent reproducible stream; only its selected
    samples are consumed. The misspecified world tests model-family limits.
    """
    def __init__(self, seed, *, misspecified=False):
        rng = random.Random(seed)
        self._rates = list((0.25, 0.5, 0.75) if misspecified else MODELS)*3
        rng.shuffle(self._rates)
        self._streams = [random.Random(rng.getrandbits(64)) for _ in self._rates]

    @property
    def channels(self):
        return len(self._rates)

    def sample(self, channel):
        if not 0 <= channel < self.channels:
            raise ValueError("invalid channel")
        return int(self._streams[channel].random() < self._rates[channel])


class Explorer:
    """Information gain, predictive entropy, or uniform exploration control."""
    def __init__(self, channels, seed, strategy="information"):
        if channels < 1 or strategy not in ("information", "surprise", "uniform"):
            raise ValueError("invalid explorer configuration")
        self.beliefs = [Belief() for _ in range(channels)]
        self.rng = random.Random(seed)
        self.strategy = strategy

    def choose(self):
        if self.strategy == "uniform":
            return self.rng.randrange(len(self.beliefs))
        scores = [b.estimate() for b in self.beliefs]
        field = "information_gain" if self.strategy == "information" else "predictive_entropy"
        values = [getattr(x, field) for x in scores]
        best = max(values)
        return self.rng.choice([i for i, x in enumerate(values) if abs(x-best) < 1e-12])

    def observe(self, channel, bit):
        if not 0 <= channel < len(self.beliefs):
            raise ValueError("invalid channel")
        self.beliefs[channel].observe(bit)


def explore(world, agent, steps):
    if steps < 1 or len(agent.beliefs) != world.channels:
        raise ValueError("invalid exploration budget or channel mismatch")
    for _ in range(steps):
        channel = agent.choose()
        agent.observe(channel, world.sample(channel))
    return tuple(b.estimate() for b in agent.beliefs)
