"""Relational representations learned by prequential competition.

Entity names and executable action handles are opaque. Predicates and action
verbs are shared observable vocabulary, not simulator internals.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations
import hashlib
import json
from .interface import Percept, Outcome
from .agent import CognitiveAgent


def name(x):
    return isinstance(x,str) and 1<=len(x)<=64


@dataclass(frozen=True)
class Action:
    handle: str
    verb: str
    arguments: tuple[str,...]

    def __post_init__(self):
        if not name(self.handle) or not name(self.verb) or type(self.arguments) is not tuple or len(self.arguments)>3 or not all(map(name,self.arguments)):
            raise ValueError("invalid action descriptor")


@dataclass(frozen=True)
class Scene:
    entities: tuple[str,...]
    facts: tuple[tuple[str,...],...]
    actions: tuple[Action,...]

    def __post_init__(self):
        if type(self.entities) is not tuple or not 1<=len(self.entities)<=5 or not all(map(name,self.entities)) or len(set(self.entities))!=len(self.entities):
            raise ValueError("invalid entity alphabet")
        if type(self.facts) is not tuple or len(self.facts)>32:
            raise ValueError("invalid facts")
        if any(type(f) is not tuple or not 1<=len(f)<=4 or not name(f[0]) or any(x not in self.entities for x in f[1:]) for f in self.facts):
            raise ValueError("invalid relation")
        if type(self.actions) is not tuple or not 1<=len(self.actions)<=16 or any(type(a) is not Action or any(x not in self.entities for x in a.arguments) for a in self.actions):
            raise ValueError("invalid actions")
        if len({a.handle for a in self.actions})!=len(self.actions):
            raise ValueError("duplicate action handle")
        if len({(a.verb,a.arguments) for a in self.actions})!=len(self.actions):
            raise ValueError("ambiguous action descriptor")
        object.__setattr__(self,"entities",tuple(sorted(self.entities)))
        object.__setattr__(self,"facts",tuple(sorted(set(self.facts))))
        object.__setattr__(self,"actions",tuple(sorted(self.actions,key=lambda a:a.handle)))


def digest(value):
    return hashlib.sha256(json.dumps(value,separators=(",",":"),ensure_ascii=True).encode()).hexdigest()


@lru_cache(maxsize=2048)
def encode(scene,view):
    """Canonical scene and a reversible mapping of legal action handles.

    Full relational canonicalization enumerates at most 5! permutations.
    Tied automorphisms may assign different handles to symmetric actions;
    the representation cannot distinguish observationally symmetric roles.
    """
    if view=="exact":
        return Percept("exact:"+digest((scene.entities,scene.facts,
                    [(a.handle,a.verb,a.arguments) for a in scene.actions])),
                    tuple(a.handle for a in scene.actions)),tuple((a.handle,a.handle) for a in scene.actions)
    if view not in ("relational","compositional"):
        raise ValueError("unknown representation")
    best=None
    for order in permutations(scene.entities):
        idx={entity:i for i,entity in enumerate(order)}
        facts=tuple(sorted((f[0],*(idx[x] for x in f[1:])) for f in scene.facts))
        descriptors=tuple(sorted((a.verb,tuple(idx[x] for x in a.arguments)) for a in scene.actions))
        signature=(facts,descriptors)
        if best is None or signature<best[0]:
            best=(signature,idx)
    signature,idx=best
    if view=="relational":
        pairs=tuple((a.handle,"a:"+digest((a.verb,tuple(idx[x] for x in a.arguments)))[:40]) for a in scene.actions)
        return Percept("rel:"+digest(signature),tuple(x[1] for x in pairs)),pairs
    # A weaker, local compositional hypothesis: action arguments are described
    # by incident predicates and their role in each relation. Other entities
    # are represented by equality to action arguments or a generic placeholder.
    # This discards global graph structure and can alias inequivalent scenes.
    pairs=[]
    for a in scene.actions:
        local=[]
        for f in scene.facts:
            if any(x in a.arguments for x in f[1:]):
                local.append((f[0],tuple(a.arguments.index(x) if x in a.arguments else -1 for x in f[1:])))
        profile=(a.verb,len(a.arguments),tuple(sorted(local)))
        pairs.append((a.handle,"c:"+digest(profile)[:40]))
    # Preserve legal action identity if a local profile is ambiguous. Use
    # canonical global roles as a deterministic, observable disambiguator.
    counts={code:sum(c==code for _,c in pairs) for _,code in pairs}
    pairs=tuple((h,code if counts[code]==1 else code[:25]+":"+str(i))
                for i,(h,code) in enumerate(sorted(pairs,key=lambda pair:next(
                    (a.verb,tuple(idx[x] for x in a.arguments)) for a in scene.actions if a.handle==pair[0]))))
    return Percept("comp:"+digest(tuple(sorted(c for _,c in pairs))),tuple(c for _,c in pairs)),pairs


class RepresentationAgent:
    """One action selection, multiple predictive hypotheses over shared events.

    Each view maintains its own bounded predictive index using the same base
    cognitive engine. Only the selected view chooses a real action; shadow
    views score and learn that action, never interact independently.
    """
    def __init__(self,seed,*,views=("exact","relational","compositional"),transfer=True,
                 local_capacity=256,horizon=3):
        if not views or len(set(views))!=len(views) or any(v not in ("exact","relational","compositional") for v in views):
            raise ValueError("invalid views")
        self.views=tuple(views)
        self.models={v:CognitiveAgent(seed,capacity=4096,local_capacity=local_capacity,
                                      horizon=horizon,transfer=transfer) for v in self.views}
        self.losses={v:0.6 for v in self.views}
        self.counts={v:0 for v in self.views}
        self.pending=None
        self.active=False

    def begin(self):
        if self.active:
            raise RuntimeError("close previous world")
        for model in self.models.values():
            model.begin()
        self.losses={v:0.6 for v in self.views}
        self.active=True

    def end(self):
        if not self.active or self.pending is not None:
            raise RuntimeError("invalid boundary")
        for model in self.models.values():
            model.end()
        self.active=False

    def choose(self,scene):
        if not self.active or self.pending is not None:
            raise RuntimeError("invalid decision boundary")
        if type(scene) is not Scene:
            raise ValueError("structured scene required")
        encoded={v:encode(scene,v) for v in self.views}
        # Deterministic configured-order tie break; ranking is driven by
        # observed predictive loss.
        selected=min(self.views,key=lambda v:(self.losses[v],self.views.index(v)))
        p,pairs=encoded[selected]
        decision=self.models[selected].choose(p)
        handle=next(h for h,a in pairs if a==decision.action)
        predictions={}
        for v,(obs,pairs) in encoded.items():
            action=dict(pairs)[handle]
            model=self.models[v]
            if v!=selected:
                model.record_choice(obs,action,"shadow")
            d=model.pending
            dist,_,_=model._distribution(d.depth,model.trail,obs,action)
            predictions[v]=dist
        self.pending=(selected,predictions)
        self.counts[selected]+=1
        return handle,decision

    def observe(self,reward,next_scene):
        if self.pending is None:
            raise RuntimeError("no pending decision")
        selected,predictions=self.pending
        for v,model in self.models.items():
            o=Outcome(reward,encode(next_scene,v)[0] if next_scene is not None else None)
            error=model._error(predictions[v],o)
            self.losses[v]=0.95*self.losses[v]+0.05*error
            model.observe(o)
        self.pending=None


def run_scenes(agent,world,steps):
    if type(steps) is not int or steps<1:
        raise ValueError("positive step count required")
    agent.begin()
    scene=world.reset()
    rows=[]
    for _ in range(steps):
        handle,decision=agent.choose(scene)
        selected=agent.pending[0]
        reward,nxt=world.step(handle)
        agent.observe(reward,nxt)
        rows.append({"reward":reward,"prediction":decision.prediction,
                     "view":selected,"transfer_weight":decision.transfer_weight,
                     "action":handle})
        scene=world.reset() if nxt is None else nxt
    agent.end()
    return tuple(rows)
