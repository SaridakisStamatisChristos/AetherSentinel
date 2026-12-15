"""Fixed-block randomized contrasts, separate selection and confirmation.

Inference is conditional on stationary independent outcomes within a context.
A bounded lifetime and expiring evidence limit stale interventions; they do
not establish causality in arbitrary partially observable changing worlds.
"""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Contrast:
    preferred: str
    other: str
    effect: float
    lower_bound: float
    counts: tuple[int,int]
    confirmed: bool
    expires: int


class CausalBook:
    def __init__(self,*,train=64,confirmation=128,ttl=384,capacity=32,alpha=0.05):
        for value,minimum,maximum in ((train,8,4096),(confirmation,8,4096),
                                      (ttl,1,100000),(capacity,1,128)):
            if type(value) is not int or not minimum<=value<=maximum:
                raise ValueError("invalid causal budget")
        if not 0<alpha<1:
            raise ValueError("invalid alpha")
        self.train=train
        self.confirmation=confirmation
        self.ttl=ttl
        self.capacity=capacity
        self.alpha=alpha
        self.contexts={}
        self.results={}
        self.completed=0
        self.proposals=0
        self.records=deque(maxlen=256)

    @staticmethod
    def _means(rows):
        totals=defaultdict(float)
        counts=Counter()
        for a,r in rows:
            totals[a]+=r
            counts[a]+=1
        return {a:totals[a]/n for a,n in counts.items()},counts

    def _context(self,key):
        if key not in self.contexts:
            if len(self.contexts)>=self.capacity:
                old=next(iter(self.contexts))
                del self.contexts[old]
                self.results.pop(old,None)
            self.contexts[key]={"train":[],"confirmation":[],"proposal":None}
        return self.contexts[key]

    def record(self,key,actions,action,reward,tick):
        """Call only for uniformly randomized actual decisions.

        The action set is part of the context key by contract. No exploitation
        outcome may enter this book. Rewards are bounded before recording.
        """
        if len(actions)<2 or action not in actions or not 0<=reward<=1:
            raise ValueError("invalid contrast observation")
        state=self._context(key)
        if state["proposal"] is None:
            rows=state["train"]
            rows.append((action,reward))
            if len(rows)<self.train:
                return None
            means,counts=self._means(rows)
            candidates=sorted(a for a,n in counts.items() if n>=4)
            if len(candidates)<2:
                rows.clear()
                return None
            preferred=max(candidates,key=lambda a:(means[a],a))
            other=min((a for a in candidates if a!=preferred),key=lambda a:(means[a],a))
            self.proposals+=1
            j=self.proposals
            state["proposal"]=(preferred,other,self.alpha/(j*(j+1)))
            return None
        rows=state["confirmation"]
        rows.append((action,reward))
        if len(rows)<self.confirmation:
            return None
        preferred,other,alpha=state["proposal"]
        means,counts=self._means(rows)
        n,m=counts[preferred],counts[other]
        effect=means.get(preferred,0)-means.get(other,0)
        lower=effect-(math.sqrt(math.log(2/alpha)/(2*n))+
                      math.sqrt(math.log(2/alpha)/(2*m))) if n and m else -2.0
        result=Contrast(preferred,other,effect,lower,(n,m),lower>0.05,tick+self.ttl)
        self.results[key]=result
        self.completed+=1
        self.records.append({"context":repr(key),"preferred":preferred,"other":other,
                             "effect":effect,"lower_bound":lower,"counts":[n,m],
                             "confirmed":result.confirmed,"tick":tick,"alpha":alpha})
        state["train"].clear()
        state["confirmation"].clear()
        state["proposal"]=None
        return result

    def recommendation(self,key,action,tick):
        result=self.results.get(key)
        if result is None or not result.confirmed or tick>=result.expires or action!=result.other:
            return action
        return result.preferred

    def invalidate(self,key):
        self.results.pop(key,None)
