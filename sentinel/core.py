"""Reproducible, bounded online learning in a minimal interactive world."""
from collections import Counter, deque
from dataclasses import dataclass
import random


@dataclass(frozen=True)
class Observation:
    cue: int


@dataclass(frozen=True)
class Experience:
    observation: Observation
    action: int
    reward: int


class World:
    """Hidden binary context, noisy sensor, action-dependent stochastic outcome.

    Exogenous random draws are independent of policy, enabling paired comparisons.
    The agent receives only Observation and reward, never the hidden context.
    """

    def __init__(self, seed: int, *, noise: float = 0.1, null: bool = False):
        if not 0 <= noise <= 1:
            raise ValueError("noise must be in [0, 1]")
        self._rng = random.Random(seed)
        self.noise = noise
        self.null = null
        self.tick = 0
        self._advance()

    def _advance(self):
        self._context = self._rng.randrange(2)
        self._observation = Observation(self._context ^ int(self._rng.random() < self.noise))
        self._outcome_draw = self._rng.random()

    def observe(self) -> Observation:
        return self._observation

    def step(self, action: int) -> tuple[int, Observation]:
        if action not in (0, 1):
            raise ValueError("invalid action")
        probability = 0.5 if self.null else (0.9 if action == self._context else 0.1)
        reward = int(self._outcome_draw < probability)
        self.tick += 1
        self._advance()
        return reward, self.observe()


class Memory:
    """FIFO episodic store with incremental value-sensitive outcome counts."""

    def __init__(self, capacity: int = 512):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._events: deque[Experience] = deque()
        self._counts: Counter = Counter()

    def __len__(self):
        return len(self._events)

    def store(self, event: Experience):
        if len(self._events) == self.capacity:
            old = self._events.popleft()
            key = (old.observation.cue, old.action, old.reward)
            self._counts[key] -= 1
            if self._counts[key] == 0:
                del self._counts[key]
        self._events.append(event)
        self._counts[(event.observation.cue, event.action, event.reward)] += 1

    def recall(self, observation: Observation, action: int) -> tuple[Experience, ...]:
        return tuple(e for e in self._events if e.observation == observation and e.action == action)

    def predict(self, observation: Observation, action: int) -> float:
        wins = self._counts[(observation.cue, action, 1)]
        losses = self._counts[(observation.cue, action, 0)]
        return (wins + 1) / (wins + losses + 2)


class Learner:
    """Online contextual predictor with epsilon-greedy exploration."""

    def __init__(self, seed: int, *, epsilon: float = 0.15, capacity: int = 512):
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be in [0, 1]")
        self._rng = random.Random(seed)
        self.epsilon = epsilon
        self.memory = Memory(capacity)

    def predict(self, observation: Observation, action: int) -> float:
        return self.memory.predict(observation, action)

    def choose(self, observation: Observation) -> int:
        if self._rng.random() < self.epsilon:
            return self._rng.randrange(2)
        scores = [self.predict(observation, a) for a in (0, 1)]
        best = [a for a in (0, 1) if scores[a] == max(scores)]
        return self._rng.choice(best)

    def learn(self, event: Experience):
        self.memory.store(event)


class RandomBaseline:
    """Non-learning control with an uninformative prediction."""

    def __init__(self, seed: int):
        self._rng = random.Random(seed)

    def predict(self, observation: Observation, action: int) -> float:
        return 0.5

    def choose(self, observation: Observation) -> int:
        return self._rng.randrange(2)

    def learn(self, event: Experience):
        pass


@dataclass(frozen=True)
class Step:
    tick: int
    cue: int
    action: int
    prediction: float
    reward: int

    @property
    def brier(self) -> float:
        return (self.prediction - self.reward) ** 2


def run(world: World, agent, steps: int) -> tuple[Step, ...]:
    """Record predictions before the world reveals outcomes; no lookahead."""
    if steps < 1:
        raise ValueError("steps must be positive")
    history = []
    for _ in range(steps):
        observation = world.observe()
        action = agent.choose(observation)
        prediction = agent.predict(observation, action)
        tick = world.tick
        reward, _ = world.step(action)
        history.append(Step(tick, observation.cue, action, prediction, reward))
        agent.learn(Experience(observation, action, reward))
    return tuple(history)
