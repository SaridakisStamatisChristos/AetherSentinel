"""Delayed-credit experiments with a partially observable two-stage world."""
from collections import Counter, deque
from dataclasses import dataclass
import random


@dataclass(frozen=True)
class Sensor:
    phase: int
    cue: int


class DelayedWorld:
    """A first action sets a hidden latch; a later action may unlock reward.

    Rules are never supplied to learners. Both actions affect reward, which
    is revealed only at the second step. In the null world reward is random.
    """
    def __init__(self, seed: int, *, null: bool = False):
        self._rng = random.Random(seed)
        self.null = null
        self._reset()

    def _reset(self):
        self._target = self._rng.randrange(2)
        self._draw = self._rng.random()
        self._first = None
        self._sensor = Sensor(0, self._target)

    def observe(self):
        return self._sensor

    def step(self, action):
        if action not in (0, 1):
            raise ValueError("invalid action")
        if self._sensor.phase == 0:
            self._first = action
            self._sensor = Sensor(1, 0)
            return self._sensor, 0, False
        success = self._first == self._target and action != self._target
        p = 0.5 if self.null else (0.9 if success else 0.1)
        reward = int(self._draw < p)
        self._reset()
        return self._sensor, reward, True


class SequenceMemory:
    """Bounded episodic memory of terminal outcomes; suffix-context counts."""
    def __init__(self, capacity=1024):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.events = deque()
        self.counts = Counter()

    def store(self, keys, reward):
        keys = tuple(keys)
        if len(self.events) == self.capacity:
            old, outcome = self.events.popleft()
            for key in old:
                self.counts[key, outcome] -= 1
                if not self.counts[key, outcome]:
                    del self.counts[key, outcome]
        self.events.append((keys, reward))
        for key in keys:
            self.counts[key, reward] += 1

    def predict(self, key):
        a, b = self.counts[key, 1], self.counts[key, 0]
        return (a + 1) / (a + b + 2)


class TemporalLearner:
    """Finite-context empirical terminal-return predictor.

    History is supplied, not discovered. Context depth zero is a memory
    ablation: no earlier cues or actions can influence the second choice.
    """
    def __init__(self, seed, *, depth=2, epsilon=0.2, capacity=1024):
        if depth not in (0, 1, 2) or not 0 <= epsilon <= 1:
            raise ValueError("invalid learner parameters")
        self.rng = random.Random(seed)
        self.depth = depth
        self.epsilon = epsilon
        self.memory = SequenceMemory(capacity)
        self.history = []
        self.pending = []

    def key(self, obs, action):
        return (tuple(self.history[-self.depth:]) if self.depth else (), obs, action)

    def choose(self, obs):
        scores = [self.memory.predict(self.key(obs, a)) for a in (0, 1)]
        action = (self.rng.randrange(2) if self.rng.random() < self.epsilon else
                  self.rng.choice([a for a in (0, 1) if scores[a] == max(scores)]))
        return action, scores[action]

    def learn(self, obs, action, reward, done):
        self.pending.append(self.key(obs, action))
        self.history.append((obs, action))
        if done:
            self.memory.store(self.pending, reward)
            self.pending.clear()
            self.history.clear()


@dataclass(frozen=True)
class Episode:
    reward: int
    initial_prediction: float
    terminal_prediction: float


def episodes(world, learner, count):
    if count < 1:
        raise ValueError("count must be positive")
    result = []
    for _ in range(count):
        obs = world.observe()
        first, p0 = learner.choose(obs)
        nxt, reward, done = world.step(first)
        learner.learn(obs, first, reward, done)
        second, p1 = learner.choose(nxt)
        _, reward, done = world.step(second)
        learner.learn(nxt, second, reward, done)
        result.append(Episode(reward, p0, p1))
    return tuple(result)
