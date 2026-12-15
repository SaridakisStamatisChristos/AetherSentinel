"""Adapters for historical environments and a novel variable-action task.

Adapters translate public observations and actions only; they do not choose
actions, expose hidden model parameters or teach policies.
"""
import random
from .interface import Percept, Outcome
from ..core import World
from ..temporal import DelayedWorld
from ..planning import ChainWorld

BINARY=("0","1")


class Bandit:
    def __init__(self,seed,*,reversed=False,null=False):
        self.world=World(seed,null=null)
        self.reversed=reversed

    def reset(self):
        return Percept("cue:"+str(self.world.observe().cue),BINARY)

    def step(self,action):
        if action not in BINARY:
            raise ValueError("invalid action")
        reward,_=self.world.step(int(action)^int(self.reversed))
        return Outcome(reward,None)


class Delayed:
    def __init__(self,seed,*,null=False):
        self.world=DelayedWorld(seed,null=null)

    @staticmethod
    def percept(sensor):
        return Percept("cue:"+str(sensor.cue) if sensor.phase==0 else "occluded",BINARY)

    def reset(self):
        return self.percept(self.world.observe())

    def step(self,action):
        if action not in BINARY:
            raise ValueError("invalid action")
        nxt,r,done=self.world.step(int(action))
        return Outcome(r,None if done else self.percept(nxt))


class Chain:
    def __init__(self,seed,*,size=5,null=False):
        self.world=ChainWorld(seed,size=size,null=null)

    @staticmethod
    def percept(state):
        return Percept("position-symbol:"+str(state),BINARY)

    def reset(self):
        return self.percept(self.world.reset())

    def step(self,action):
        if action not in BINARY:
            raise ValueError("invalid action")
        t=self.world.step(int(action))
        return Outcome(t.reward,None if t.done else self.percept(t.next_state))


class Switchboard:
    """Unseen action vocabulary, varying action sets and fractional outcomes.

    Each opaque panel has a hidden preferred button. No task-specific code
    appears in the agent. One panel has three choices, others two.
    """
    def __init__(self,seed,*,null=False):
        self.rng=random.Random(seed)
        self.panels=(Percept("panel:alpha",("red","green","blue")),
                     Percept("panel:beta",("red","blue")),
                     Percept("panel:gamma",("green","blue")))
        self.preferred=tuple(self.rng.choice(p.actions) for p in self.panels)
        self.null=null
        self.current=None

    def reset(self):
        self.current=self.rng.randrange(len(self.panels))
        return self.panels[self.current]

    def step(self,action):
        if self.current is None or action not in self.panels[self.current].actions:
            raise ValueError("unavailable action")
        draw=self.rng.random()
        p=0.5 if self.null else (0.9 if action==self.preferred[self.current] else 0.1)
        self.current=None
        return Outcome(0.75 if draw<p else 0.0,None)
