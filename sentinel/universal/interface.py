"""Task-agnostic, bounded discrete interaction contract.

The agent receives only percepts, available actions and observed outcomes.
The environment never supplies an environment ID, task-specific learner,
hidden state, transition graph or reward function.
"""
from dataclasses import dataclass
import math
from typing import Protocol


@dataclass(frozen=True)
class Percept:
    symbol: str
    actions: tuple[str, ...]

    def __post_init__(self):
        if not isinstance(self.symbol, str) or not 1 <= len(self.symbol) <= 128:
            raise ValueError("invalid observation symbol")
        if (type(self.actions) is not tuple or not 1 <= len(self.actions) <= 16
                or any(not isinstance(a,str) or not 1 <= len(a) <= 64 for a in self.actions)
                or len(set(self.actions)) != len(self.actions)):
            raise ValueError("invalid action alphabet")
        object.__setattr__(self,"actions",tuple(sorted(self.actions)))


@dataclass(frozen=True)
class Outcome:
    reward: float
    next: Percept | None

    def __post_init__(self):
        if type(self.reward) not in (int,float) or not math.isfinite(self.reward) or not 0 <= self.reward <= 1:
            raise ValueError("reward must be finite in [0,1]")
        if self.next is not None and not isinstance(self.next,Percept):
            raise ValueError("invalid next percept")
        object.__setattr__(self,"reward",float(self.reward))

    @property
    def done(self):
        return self.next is None


class Environment(Protocol):
    def reset(self) -> Percept: ...
    def step(self, action: str) -> Outcome: ...
