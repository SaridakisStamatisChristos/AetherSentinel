"""Bounded event-sourced transition memory with multiple temporal resolutions."""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from .interface import Percept, Outcome

DEPTHS = (0,1,2)


@dataclass(frozen=True)
class Event:
    trail: tuple[tuple[Percept,str], ...]
    observation: Percept
    action: str
    outcome: Outcome

    def __post_init__(self):
        if type(self.trail) is not tuple or len(self.trail)>max(DEPTHS):
            raise ValueError("invalid trail")
        if not isinstance(self.observation,Percept) or self.action not in self.observation.actions:
            raise ValueError("invalid action")
        if not isinstance(self.outcome,Outcome):
            raise ValueError("invalid outcome")
        for p,a in self.trail:
            if not isinstance(p,Percept) or a not in p.actions:
                raise ValueError("invalid history")


def key(depth,trail,observation,action):
    return depth, trail[-depth:] if depth else (), observation, action


class TransitionMemory:
    def __init__(self,capacity=4096):
        if type(capacity) is not int or not 1<=capacity<=65536:
            raise ValueError("invalid capacity")
        self.capacity=capacity
        self.events=deque()
        self.index=defaultdict(Counter)

    def store(self,event):
        if not isinstance(event,Event):
            raise ValueError("invalid event")
        if len(self.events)==self.capacity:
            old=self.events.popleft()
            for depth in DEPTHS:
                k=key(depth,old.trail,old.observation,old.action)
                self.index[k][old.outcome]-=1
                if not self.index[k][old.outcome]:
                    del self.index[k][old.outcome]
                if not self.index[k]:
                    del self.index[k]
        self.events.append(event)
        for depth in DEPTHS:
            self.index[key(depth,event.trail,event.observation,event.action)][event.outcome]+=1

    def counts(self,depth,trail,observation,action):
        return self.index.get(key(depth,trail,observation,action),{})

    def distribution(self,depth,trail,observation,action):
        counts=self.counts(depth,trail,observation,action)
        total=sum(counts.values())
        return ({o:n/total for o,n in counts.items()} if total else {},total)
