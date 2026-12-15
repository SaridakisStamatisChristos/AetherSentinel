"""Additional task families for U7. Rules stay outside the learner."""
import random
from .interface import Percept,Outcome
from .relational import Scene,Action


class DirectedRoute:
    """Five randomly relabeled nodes, three actions, finite episode budget.

    At each nonterminal node one action advances toward the goal, another
    jumps backward and another remains. The action permutation is independent
    at each node. A reset occurs on success or after eight interactions.
    """
    ACTIONS=("jump","turn","wait")
    def __init__(self,seed):
        self.rng=random.Random(seed)
        self.labels=[f"node-{i}" for i in range(5)]
        self.rng.shuffle(self.labels)
        self.rules=[self.rng.sample((0,1,-1),3) for _ in range(4)]
        self.position=0
        self.age=0
        self.active=False

    def reset(self):
        self.position=self.age=0
        self.active=True
        return Percept(self.labels[0],self.ACTIONS)

    def step(self,action):
        if not self.active or action not in self.ACTIONS:
            raise ValueError("invalid route action")
        self.position=max(0,self.position+self.rules[self.position][self.ACTIONS.index(action)])
        self.age+=1
        success=self.position==4
        if success or self.age==8:
            self.active=False
            return Outcome(int(success),None)
        return Outcome(0,Percept(self.labels[self.position],self.ACTIONS))


class HiddenChoice:
    """Fresh fair latent target; the observation contains no target evidence.

    Conditional on every public history, every legal choice has expected
    reward 1/2. This is an analytical impossibility control, not a learnable task.
    """
    def __init__(self,seed):
        self.rng=random.Random(seed)
        self.target=None

    def reset(self):
        self.target=self.rng.randrange(2)
        return Percept("indistinguishable",("a","b"))

    def step(self,action):
        if self.target is None or action not in ("a","b"):
            raise ValueError("invalid hidden choice")
        reward=int(("a","b").index(action)==self.target)
        self.target=None
        return Outcome(reward,None)


class Conjunction:
    """Relational choice with two observable predicates and three options.

    The correct entity is the intersection of two sets. Names and action
    handles are shuffled; the rule itself is not passed to the learner.
    """
    def __init__(self,seed):
        self.rng=random.Random(seed)
        self.current=None

    def reset(self):
        entities=("obj-0","obj-1","obj-2")
        both,only_a,only_b=self.rng.sample(entities,3)
        handles=self.rng.sample(("take-x","take-y","take-z"),3)
        self.current=handles[0]
        self.legal=tuple(handles)
        return Scene(entities,(("a",both),("b",both),("a",only_a),("b",only_b)),
                     tuple(Action(h,"take",(o,)) for h,o in zip(handles,(both,only_a,only_b))))

    def step(self,action):
        if self.current is None or action not in self.legal:
            raise ValueError("invalid conjunction action")
        reward=float(self.rng.random()<(0.9 if action==self.current else 0.1))
        self.current=None
        return reward,None
