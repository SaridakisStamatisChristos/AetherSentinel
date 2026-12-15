"""One persistent decision architecture for all supported environment adapters."""
from dataclasses import dataclass
from functools import lru_cache
import math
import random

from .interface import Percept, Outcome
from .memory import DEPTHS, Event, TransitionMemory
from ..curiosity import Belief, MODELS


@dataclass(frozen=True)
class Decision:
    observation: Percept
    action: str
    prediction: float
    confidence: float
    depth: int
    exploration: str
    transfer_weight: float


class CognitiveAgent:
    """Online temporal model selection, bounded memory, Bellman planning,
    information-seeking and error-gated cross-world priors.

    The same instance can visit any environment satisfying the public contract.
    World boundaries reset the episodic context and local adaptation model, not
    the shared memory. No world name or hidden identity is accepted.
    """
    def __init__(self,seed,*,capacity=4096,local_capacity=2048,horizon=4,
                 exploration=0.15,transfer=True,random_policy=False):
        if type(horizon) is not int or not 1<=horizon<=8:
            raise ValueError("invalid planning horizon")
        if type(exploration) not in (int,float) or not 0<=exploration<=1:
            raise ValueError("invalid exploration rate")
        if type(transfer) is not bool or type(random_policy) is not bool:
            raise ValueError("invalid policy flags")
        self.rng=random.Random(seed)
        self.bank=TransitionMemory(capacity)
        self.local_capacity=local_capacity
        self.local=TransitionMemory(local_capacity)
        self.horizon=horizon
        self.exploration=float(exploration)
        self.transfer=transfer
        self.random_policy=random_policy
        self.active=False
        self.trail=()
        self.pending=None
        self.losses=[0.6]*len(DEPTHS)
        self.transfer_loss=[0.5,0.5]
        self.steps=0
        self.plan_expansions=0

    def begin(self):
        if self.active:
            raise RuntimeError("close previous world first")
        self.active=True
        self.local=TransitionMemory(self.local_capacity)
        self.trail=()
        self.pending=None
        self.expected=None
        self.losses=[0.6]*len(DEPTHS)
        self.transfer_loss=[0.5,0.5]

    def end(self):
        if not self.active or self.pending is not None:
            raise RuntimeError("world not at a decision boundary")
        if self.transfer:
            for event in self.local.events:
                self.bank.store(event)
        self.local=TransitionMemory(self.local_capacity)
        self.trail=()
        self.active=False

    @property
    def depth(self):
        return min(DEPTHS,key=lambda d:(self.losses[d]+0.015*d,d))

    @staticmethod
    def _mean(dist):
        return sum(o.reward*p for o,p in dist.items()) if dist else 0.5

    @staticmethod
    def _error(dist,outcome):
        # Proper categorical Brier over the joint reward/next-percept event;
        # empty distribution uses a conservative unit transition penalty.
        if not dist:
            return (0.5-outcome.reward)**2+0.35
        return (CognitiveAgent._mean(dist)-outcome.reward)**2+0.35*(
            1+sum(p*p for p in dist.values())-2*dist.get(outcome,0))

    def _distribution(self,depth,trail,obs,action):
        local,n=self.local.distribution(depth,trail,obs,action)
        if not self.transfer:
            return local,n,0.0
        prior,m=self.bank.distribution(depth,trail,obs,action)
        if not prior:
            return local,n,0.0
        # The prior is bounded to six equivalent observations at most.
        # Prequential loss suppresses it when it is worse than local evidence.
        reliability=math.exp(-8*max(0,self.transfer_loss[1]-self.transfer_loss[0]))
        strength=min(6,m)*reliability
        if not local:
            # Reject an unsupported prior after enough adverse target evidence.
            if reliability < 0.25:
                return {},n,0.0
            return prior,n,1.0
        weight=strength/(n+strength)
        mixed={o:p*(1-weight) for o,p in local.items()}
        for o,p in prior.items():
            mixed[o]=mixed.get(o,0)+weight*p
        return mixed,n,weight

    def estimate(self,observation,action):
        if action not in observation.actions:
            raise ValueError("unavailable action")
        dist,n,w=self._distribution(self.depth,self.trail,observation,action)
        return self._mean(dist), (n/(n+4) if n else 0.0),w

    def _gain(self,obs,action):
        counts=self.local.counts(self.depth,self.trail,obs,action)
        n=sum(counts.values())
        if any(o.reward not in (0,1) for o in counts):
            return 1/math.sqrt(n+1)
        # Reuse the finite Bayesian curiosity model for binary rewards.
        k=sum(c for o,c in counts.items() if o.reward==1)
        b=Belief()
        b.log_weights=[k*math.log(p)+(n-k)*math.log(1-p) for p in MODELS]
        b.count=n
        return b.estimate().information_gain+0.1/math.sqrt(n+1)

    def _plan(self,obs):
        depth=self.depth
        initial=self.trail[-depth:] if depth else ()
        # A separate equal expansion budget per root action bounds model-based
        # planning even in high-branching stochastic worlds.
        remaining=0

        @lru_cache(None)
        def value(trail,percept,h):
            return max(q(trail,percept,a,h) for a in percept.actions) if h else 0.0

        @lru_cache(None)
        def q(trail,percept,action,h):
            nonlocal remaining
            if remaining <= 0:
                return 0.0
            remaining-=1
            self.plan_expansions+=1
            dist,n,w=self._distribution(depth,trail,percept,action)
            if not dist:
                return 0.8
            nxt_trail=(trail+((percept,action),))[-depth:] if depth else ()
            # Bound the number of successor branches. Omitted probability
            # mass receives zero continuation value, not renormalization.
            expected=sum(p*o.reward for o,p in dist.items())
            ordered=sorted(dist.items(),key=lambda item:(-item[1],item[0].reward,
                           item[0].next.symbol if item[0].next else '',
                           item[0].next.actions if item[0].next else ()))
            if h>1:
                expected+=sum(0.95*p*value(nxt_trail,o.next,h-1)
                              for o,p in ordered[:8] if o.next is not None)
            return expected

        scores=[]
        for action in obs.actions:
            q.cache_clear()
            value.cache_clear()
            remaining=128
            scores.append(q(initial,obs,action,self.horizon)+0.15/math.sqrt(
                sum(self.local.counts(depth,initial,obs,action).values())+1))
        return scores

    def choose(self,observation):
        if not self.active or self.pending is not None:
            raise RuntimeError("invalid decision lifecycle")
        if not isinstance(observation,Percept):
            raise ValueError("invalid percept")
        if self.expected is not None and observation!=self.expected:
            raise ValueError("percept differs from last outcome")
        # A small uniform randomized intervention arm remains independent of
        # the predictive model. Other exploratory actions maximize information.
        u=self.rng.random()
        if self.random_policy or u<self.exploration/2:
            action=self.rng.choice(observation.actions)
            reason="randomized"
        else:
            if u<self.exploration:
                scores=[self._gain(observation,a) for a in observation.actions]
                reason="curiosity"
            else:
                scores=self._plan(observation)
                reason="plan"
            best=max(scores)
            action=self.rng.choice([a for a,s in zip(observation.actions,scores)
                                    if abs(s-best)<1e-12])
        return self.record_choice(observation,action,reason)

    def record_choice(self,observation,action,reason):
        """Record an externally selected legal action for a shadow model."""
        if not self.active or self.pending is not None:
            raise RuntimeError("invalid decision lifecycle")
        if not isinstance(observation,Percept) or action not in observation.actions:
            raise ValueError("invalid percept/action")
        if self.expected is not None and observation!=self.expected:
            raise ValueError("percept differs from last outcome")
        p,c,w=self.estimate(observation,action)
        decision=Decision(observation,action,p,c,self.depth,reason,w)
        self.pending=decision
        return decision

    def observe(self,outcome):
        if not isinstance(outcome,Outcome) or self.pending is None:
            raise RuntimeError("no pending decision or invalid outcome")
        d=self.pending
        # All predictive scoring precedes the memory update.
        for depth in DEPTHS:
            dist,_=self.local.distribution(depth,self.trail,d.observation,d.action)
            self.losses[depth]=0.97*self.losses[depth]+0.03*self._error(dist,outcome)
        local,_=self.local.distribution(d.depth,self.trail,d.observation,d.action)
        prior,_=self.bank.distribution(d.depth,self.trail,d.observation,d.action)
        if prior:
            self.transfer_loss[0]=0.97*self.transfer_loss[0]+0.03*self._error(local,outcome)
            self.transfer_loss[1]=0.97*self.transfer_loss[1]+0.03*self._error(prior,outcome)
        self.local.store(Event(self.trail,d.observation,d.action,outcome))
        self.trail=() if outcome.done else (self.trail+((d.observation,d.action),))[-2:]
        self.expected=outcome.next
        self.pending=None
        self.steps+=1


def interact(agent,world,steps):
    """The runner owns the environment; the learner sees only its public I/O."""
    if type(steps) is not int or steps<1:
        raise ValueError("positive step count required")
    agent.begin()
    obs=world.reset()
    rows=[]
    for _ in range(steps):
        d=agent.choose(obs)
        o=world.step(d.action)
        agent.observe(o)
        rows.append({"reward":o.reward,"prediction":d.prediction,
                     "confidence":d.confidence,"depth":d.depth,
                     "exploration":d.exploration,"transfer_weight":d.transfer_weight,
                     "action":d.action,"done":o.done})
        obs=world.reset() if o.done else o.next
    agent.end()
    return tuple(rows)
