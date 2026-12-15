"""Integrated online lifecycle in a bounded interactive world."""
from collections import deque
from dataclasses import dataclass
import random
from .core import Experience, Memory, Observation
from .planning import ChainWorld, TransitionModel


@dataclass(frozen=True)
class Cycle:
    state: int
    action: int
    motive: str
    reward_prediction: float
    predicted_state: int | None
    confidence: float
    next_state: int
    reward: int
    done: bool


class Organism:
    """Perceive, recall, explore/plan, predict, act, learn and self-evaluate.

    Uses an existing bounded reward memory and empirical transition model.
    Novelty is visit-count based, not the separate Bayesian curiosity module.
    No world internals or random-start resets are available to the policy.
    """
    def __init__(self, seed, *, capacity=512, horizon=12, curiosity=0.2):
        if not 1 <= horizon <= 64 or not 0 <= curiosity <= 1:
            raise ValueError("invalid organism parameters")
        self.rng = random.Random(seed)
        self.memory = Memory(capacity)
        self.model = TransitionModel()
        self.horizon = horizon
        self.curiosity = curiosity
        self._states = set()

    def _count(self, state, action):
        return sum(self.model.counts.get((state, action), {}).values())

    def _frontier(self, state):
        """Route through known nonterminal transitions toward untried actions."""
        queue = deque([(state, None)])
        seen = {state}
        while queue:
            s, first = queue.popleft()
            unknown = [a for a in (0,1) if self._count(s,a) == 0]
            if unknown:
                return first if first is not None else self.rng.choice(unknown)
            for a in (0,1):
                for nxt, _, done, p in self.model.distribution(s,a):
                    if not done and p > 0 and nxt not in seen:
                        seen.add(nxt)
                        queue.append((nxt, a if first is None else first))
        counts = [self._count(state,a) for a in (0,1)]
        return self.rng.choice([a for a in (0,1) if counts[a] == min(counts)])

    def decide(self, state):
        scores = self.model.values(state,self.horizon)
        if max(scores) <= 0 or self.rng.random() < self.curiosity:
            return self._frontier(state), "explore"
        return self.rng.choice([a for a in (0,1) if scores[a] == max(scores)]), "plan"

    def cycle(self, world, state):
        action, motive = self.decide(state)
        prediction = self.memory.predict(Observation(state),action)
        dist = self.model.distribution(state,action)
        probabilities = {}
        for nxt, _, _, p in dist:
            probabilities[nxt] = probabilities.get(nxt,0.0) + p
        guess = max(probabilities, key=probabilities.get) if probabilities else None
        confidence = probabilities[guess] if guess is not None else 0.0
        # The observed outcome is unavailable to the prediction above.
        t = world.step(action)
        if t.state != state:
            raise RuntimeError("observation does not match transition")
        self.memory.store(Experience(Observation(state),action,t.reward))
        self.model.learn(t)
        self._states.update((state,t.next_state))
        return Cycle(state,action,motive,prediction,guess,confidence,t.next_state,t.reward,t.done)


def lifetime(world, agent, steps=800):
    if steps < 1:
        raise ValueError("positive lifetime required")
    state = world.reset()
    trace = []
    for _ in range(steps):
        row = agent.cycle(world,state)
        trace.append(row)
        state = world.reset() if row.done else row.next_state
    return tuple(trace)


def summarize(trace):
    if not trace:
        raise ValueError("empty trace")
    known = [r for r in trace if r.predicted_state is not None]
    confident = [r for r in known if r.confidence >= 0.8]
    return {"reward_rate":sum(r.reward for r in trace)/len(trace),
            "exploration_rate":sum(r.motive == "explore" for r in trace)/len(trace),
            "reward_brier":sum((r.reward_prediction-r.reward)**2 for r in trace)/len(trace),
            "prediction_coverage":len(known)/len(trace),
            "confident_coverage":len(confident)/len(trace),
            "confident_accuracy":sum(r.predicted_state == r.next_state for r in confident)/len(confident)
                                 if confident else None}
