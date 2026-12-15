"""Adapt public opaque observations to the integrated Scene contract.

No task identity, reward rule, or latent state is injected. Raw symbols are
split into indexed observable facts to fit the Scene predicate length bound.
"""
from .interface import Percept,Outcome
from .relational import Scene,Action

ENTITY="opaque-observation"


def as_scene(p):
    if type(p) is not Percept:
        raise ValueError("expected public Percept")
    facts=tuple((f"opaque:{i}:"+p.symbol[j:j+48],ENTITY)
                for i,j in enumerate(range(0,len(p.symbol),48)))
    actions=tuple(Action(a,a,(ENTITY,)) for a in p.actions)
    return Scene((ENTITY,),facts,actions)


class SceneBridge:
    def __init__(self,world):
        self.world=world
        self.current=None

    def reset(self):
        self.current=self.world.reset()
        return as_scene(self.current)

    def step(self,action):
        if self.current is None or action not in self.current.actions:
            raise ValueError("unavailable action")
        result=self.world.step(action)
        if type(result) is not Outcome:
            raise ValueError("expected Outcome")
        self.current=result.next
        return result.reward,as_scene(result.next) if result.next is not None else None
