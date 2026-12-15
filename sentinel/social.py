"""Decentralized communication through independently learned binary policies."""
from dataclasses import dataclass
import math
import random


class Policy:
    """Two independent context logits, updated only from local action and reward."""
    def __init__(self, seed, rate=0.15):
        if not 0 < rate <= 1:
            raise ValueError("invalid learning rate")
        self.rng = random.Random(seed)
        self.logits = [0.0, 0.0]
        self.rate = rate

    def probability(self, context):
        if context not in (0, 1):
            raise ValueError("invalid context")
        return 1 / (1 + math.exp(-self.logits[context]))

    def choose(self, context):
        p = self.probability(context)
        return int(self.rng.random() < p)

    def update(self, context, action, reward):
        if action not in (0, 1) or reward not in (0, 1):
            raise ValueError("invalid action or reward")
        p = self.probability(context)
        gradient = (reward - 0.5) * (action - p)
        self.logits[context] = max(-5.0, min(5.0, self.logits[context] + self.rate * gradient))


@dataclass(frozen=True)
class Round:
    cue: int
    emitted: int
    received: int
    guess: int
    reward: int


def train(seed, rounds=8000, *, disconnected=False):
    if rounds < 1:
        raise ValueError("positive training budget required")
    sender, receiver = Policy(seed + 100001), Policy(seed + 200003)
    rng = random.Random(seed + 300007)
    for _ in range(rounds):
        cue, noise = rng.randrange(2), rng.randrange(2)
        emitted = sender.choose(cue)
        received = noise if disconnected else emitted
        guess = receiver.choose(received)
        reward = int(guess == cue)
        sender.update(cue, emitted, reward)
        receiver.update(received, guess, reward)
    return sender, receiver


def evaluate(sender, receiver, seed, rounds=2000, *, channel="intact"):
    """Frozen evaluation on common exogenous cue/noise streams.

    Independent evaluation RNGs avoid consuming either learner's RNG.
    Randomizing the channel is a causal intervention on message delivery.
    """
    if rounds < 1 or channel not in ("intact", "randomized", "flipped"):
        raise ValueError("invalid evaluation configuration")
    rng = random.Random(seed)
    trace = []
    for _ in range(rounds):
        cue, noise = rng.randrange(2), rng.randrange(2)
        sent = int(rng.random() < sender.probability(cue))
        received = noise if channel == "randomized" else (1-sent if channel == "flipped" else sent)
        guess = int(rng.random() < receiver.probability(received))
        trace.append(Round(cue, sent, received, guess, int(guess == cue)))
    return tuple(trace)


def expected_success(sender, receiver, *, randomized=False):
    """Exact expectation over uniform cues and frozen stochastic policies."""
    total = 0.0
    for cue in (0, 1):
        p = 0.5 if randomized else sender.probability(cue)
        for msg, mass in ((0, 1-p), (1, p)):
            q = receiver.probability(msg)
            total += 0.5 * mass * (q if cue else 1-q)
    return total


def convention(sender, receiver):
    return {"sender": [sender.probability(c) for c in (0,1)],
            "receiver": [receiver.probability(m) for m in (0,1)]}
