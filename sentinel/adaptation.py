"""Online adaptation under unannounced changes to action dynamics."""
from collections import Counter, defaultdict, deque
from .planning import ChainWorld, TransitionModel
from .organism import Organism


class RecentTransitionModel(TransitionModel):
    """Fixed observation window per state/action; old evidence can expire."""
    def __init__(self, window=8):
        if type(window) is not int or not 1 <= window <= 4096:
            raise ValueError("invalid transition window")
        super().__init__()
        self.window = window
        self.history = defaultdict(deque)

    def learn(self, transition):
        t = transition
        key = (t.state, t.action)
        outcome = (t.next_state, t.reward, t.done)
        events = self.history[key]
        if len(events) == self.window:
            old = events.popleft()
            self.counts[key][old] -= 1
            if not self.counts[key][old]:
                del self.counts[key][old]
        events.append(outcome)
        super().learn(t)


class AdaptiveOrganism(Organism):
    def __init__(self, seed, *, window=8, capacity=512, horizon=12, curiosity=0.2):
        super().__init__(seed, capacity=capacity, horizon=horizon, curiosity=curiosity)
        self.model = RecentTransitionModel(window)


class ChangingWorld(ChainWorld):
    """Unannounced reversal of all action directions at a specified tick.

    The learner receives the ordinary Transition API; the switch schedule
    and hidden position are never part of the observations.
    """
    def __init__(self, seed, *, size=7, switch_at=800, null=False):
        if type(switch_at) is not int or switch_at < 1:
            raise ValueError("invalid switch tick")
        super().__init__(seed, size=size, null=null)
        self.seed = seed
        self.switch_at = switch_at
        self.tick = 0

    def step(self, action):
        if action not in (0,1):
            raise ValueError("invalid action")
        if self._i == len(self._labels)-1:
            raise RuntimeError("reset terminal world before stepping")
        if self.tick == self.switch_at:
            self._right = [1-a for a in self._right]
        t = super().step(action)
        self.tick += 1
        return t


class Session:
    """Resumable world/organism pair, reset only after terminal transitions."""
    def __init__(self, world, organism):
        self.world = world
        self.organism = organism
        self.state = world.reset()

    def advance(self, steps):
        if type(steps) is not int or steps < 1:
            raise ValueError("positive step count required")
        trace = []
        for _ in range(steps):
            row = self.organism.cycle(self.world, self.state)
            self.state = self.world.reset() if row.done else row.next_state
            trace.append(row)
        return tuple(trace)
