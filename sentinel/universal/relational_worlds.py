"""Held-out entity names, relation composition, and in-world rule drift."""
import random
from .relational import Scene, Action


class RelationalChoice:
    """Select a marked object or an object linked to the marker.

    The learner sees relations and legal action descriptors, never the rule,
    target, or world identity. All names are opaque random permutations.
    """
    def __init__(self,seed,*,variant="source",switch_at=None,null=False):
        if variant not in ("source","renamed","distractors","linked"):
            raise ValueError("invalid variant")
        self.rng=random.Random(seed)
        self.variant=variant
        self.switch_at=switch_at
        self.null=null
        self.tick=0
        self.current=None
        prefix={"source":"s","renamed":"r","distractors":"d","linked":"l"}[variant]
        self.objects=tuple(prefix+str(i) for i in range(4 if variant=="distractors" else 3))
        self.handles=tuple(prefix+"-act-"+str(i) for i in range(2))

    def reset(self):
        x,y,marker=self.rng.sample(self.objects,3)
        facts=[("marked",marker),("linked",x,marker),("other",y)]
        if self.variant=="distractors":
            other=next(e for e in self.objects if e not in (x,y,marker))
            facts.append(("background",other))
        # Handle-to-object mapping varies, preventing lexical action shortcuts.
        if self.rng.randrange(2):
            handles=self.handles[::-1]
        else:
            handles=self.handles
        actions=(Action(handles[0],"select",(x,)),Action(handles[1],"select",(y,)))
        # Linked and source share the same abstract relation; distractors add
        # observable unrelated context. The source teaches via interaction.
        self.current=(handles[0],handles[1])
        return Scene(self.objects,tuple(facts),actions)

    def step(self,handle):
        if self.current is None or handle not in self.current:
            raise ValueError("unavailable action")
        reversed_rule=self.switch_at is not None and self.tick>=self.switch_at
        correct=self.current[int(reversed_rule)]
        p=0.5 if self.null else (0.9 if handle==correct else 0.1)
        reward=float(self.rng.random()<p)
        self.tick+=1
        self.current=None
        return reward,None


class RelationalSequence:
    """Two decisions, with a cue hidden on the second observation."""
    def __init__(self,seed):
        self.rng=random.Random(seed)
        self.entities=("left","right","signal")
        self.phase=0
        self.target=0
        self.first=None

    def reset(self):
        self.phase=0
        self.target=self.rng.randrange(2)
        self.first=None
        return self.scene()

    def scene(self):
        facts=(("cue",self.entities[self.target],"signal"),) if self.phase==0 else (("occluded","signal"),)
        actions=(Action("left-handle","select",("left",)),Action("right-handle","select",("right",)))
        # Fixed names provide an exact-view temporal control. A relational
        # representation may lose orientation under graph automorphisms.
        return Scene(self.entities,facts,actions)

    def step(self,handle):
        if handle not in ("left-handle","right-handle"):
            raise ValueError("invalid action")
        a=int(handle=="right-handle")
        if self.phase==0:
            self.first=a
            self.phase=1
            return 0.0,self.scene()
        reward=float(self.rng.random()<(0.9 if self.first==self.target and a!=self.target else 0.1))
        return reward,None
