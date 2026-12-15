"""Learned finite-horizon planning in a randomly relabeled transition world."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import random


@dataclass(frozen=True)
class Transition:
    state: int
    action: int
    next_state: int
    reward: int
    done: bool


class ChainWorld:
    """A six-edge path with unknown labels and independently permuted actions.

    A reward occurs only upon arrival at the terminal endpoint. Training
    resets may start at arbitrary nonterminal states; evaluation starts at
    the far endpoint. The model receives no positions or action directions.
    """
    def __init__(self, seed, size=7, *, null=False):
        if not 3 <= size <= 32:
            raise ValueError("size must be in [3,32]")
        rng = random.Random(seed)
        self._labels = list(range(size))
        rng.shuffle(self._labels)
        self._position = {s:i for i,s in enumerate(self._labels)}
        self._right = [rng.randrange(2) for _ in self._labels]
        self._rng = random.Random(seed+870001)
        self.null = null
        self.reset()

    def reset(self, *, random_start=False):
        self._i = self._rng.randrange(len(self._labels)-1) if random_start else 0
        return self._labels[self._i]

    def step(self, action):
        if action not in (0,1):
            raise ValueError("invalid action")
        if self._i == len(self._labels)-1:
            raise RuntimeError("reset terminal world before stepping")
        old = self._labels[self._i]
        direction = self._rng.choice((-1,1)) if self.null else (1 if action == self._right[self._i] else -1)
        self._i = max(0,self._i+direction)
        done = self._i == len(self._labels)-1
        return Transition(old, action, self._labels[self._i], int(done), done)


class TransitionModel:
    """Empirical joint distribution of next observation, reward and termination."""
    def __init__(self):
        self.counts = defaultdict(Counter)

    def learn(self, transition):
        t = transition
        self.counts[t.state,t.action][t.next_state,t.reward,t.done] += 1

    def distribution(self, state, action):
        counts = self.counts.get((state,action),{})
        n = sum(counts.values())
        return tuple((s,r,d,c/n) for (s,r,d),c in sorted(counts.items())) if n else ()

    def values(self, state, horizon, gamma=0.95):
        if not 1 <= horizon <= 64 or not 0 <= gamma <= 1:
            raise ValueError("invalid planning parameters")

        @lru_cache(None)
        def value(s,h):
            return max(q(s,a,h) for a in (0,1)) if h else 0.0

        @lru_cache(None)
        def q(s,a,h):
            return sum(p*(r+(0 if done else gamma*value(nxt,h-1)))
                       for nxt,r,done,p in self.distribution(s,a))
        return tuple(q(state,a,horizon) for a in (0,1))


def collect(world, seed, budget):
    if budget < 1:
        raise ValueError("positive budget required")
    rng = random.Random(seed)
    model = TransitionModel()
    for _ in range(budget):
        world.reset(random_start=True)
        model.learn(world.step(rng.randrange(2)))
    return model


def evaluate(world, model, seed, *, horizon, episodes=40, budget=12):
    if episodes < 1 or budget < 1:
        raise ValueError("positive evaluation budget required")
    rng = random.Random(seed)
    outcomes = []
    for _ in range(episodes):
        state = world.reset()
        success = 0
        for step in range(budget):
            scores = model.values(state,min(horizon,budget-step)) if horizon else (0,0)
            a = rng.choice([i for i in (0,1) if scores[i] == max(scores)])
            t = world.step(a)
            state = t.next_state
            if t.done:
                success = t.reward
                break
        outcomes.append({"success":success,"steps":step+1})
    return outcomes
