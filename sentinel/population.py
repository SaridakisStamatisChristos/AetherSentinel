"""Persistent populations with inherited controllers and active sensory experiments.

The world, mutation grammar, binary signaling interface and reward are designed.
No organism receives hidden classes or future outcomes.
"""
from collections import Counter, deque
from dataclasses import dataclass
import random
from .causal import propose, confirm
from .curiosity import Belief
from .evolution import Genome, random_genome, mutate
from .integration import (Episode, IntegratedWorld, RandomPolicy, Abstraction,
                          collect, trials, estimate_returns, LearnedPolicy)
from .social import Policy

MODES = ("adaptive", "uniform", "restart", "frozen")


class ProbePolicy:
    """Choose interventions by Bayesian information gain on terminal reward."""
    def __init__(self, abstraction, rows, seed, *, uniform=False):
        self.abstraction = abstraction
        self.rng = random.Random(seed)
        self.uniform = uniform
        self.beliefs = {(c,a,b):Belief() for c in (0,1) for a in (0,1) for b in (0,1)}
        self.visits = Counter()
        self.pending = None
        for row in rows:
            self.learn(row)

    def first(self,token):
        c = self.abstraction.encode(token)
        pairs = [(a,b) for a in (0,1) for b in (0,1)]
        if c is None or self.uniform:
            a,b = self.rng.choice(pairs)
        else:
            scores = [self.beliefs[c,a,b].estimate().information_gain for a,b in pairs]
            best = max(scores)
            a,b = self.rng.choice([p for p,v in zip(pairs,scores) if abs(v-best)<1e-12])
        self.pending = (token,a,b)
        return a

    def second(self,token,first):
        if self.pending is None or self.pending[:2] != (token,first):
            raise RuntimeError("no matching probe")
        return self.pending[2]

    def learn(self,row):
        c = self.abstraction.encode(row.token)
        if c is not None:
            key = (c,row.first,row.second)
            self.beliefs[key].observe(row.reward)
            self.visits[key] += 1
        self.pending = None


def evolve(parent, table, seed, *, rounds=12, width=8):
    """Rescore inherited genome, then mutate it against a fresh empirical model."""
    if rounds < 1 or width < 1:
        raise ValueError("invalid mutation budget")
    rng = random.Random(seed)
    lineage = []

    def record(g, parent_id, op, generation):
        score = sum(table[(c,)+g.outputs((c,0))] for c in (0,1))/2
        i = len(lineage)
        lineage.append({"id":i,"parent":parent_id,"generation":generation,
                        "operation":op,"nodes":g.nodes,"score":score})
        return score,-len(g.nodes),-i,g

    best = record(parent,None,"inherited",0)
    for gen in range(1,rounds+1):
        pool = [best]
        for _ in range(width):
            child,op = mutate(best[3],rng,max_nodes=6)
            pool.append(record(child,-best[2],op,gen))
        best = max(pool,key=lambda x:x[:3])
    return best[3],tuple(lineage)


class Member:
    def __init__(self, seed):
        self.genome = random_genome(random.Random(seed),1)
        self.sender = Policy(seed+100001)
        self.receiver = Policy(seed+200003)
        self.memory = deque(maxlen=512)

    def predict(self,row):
        key = (row.token,row.first,row.second)
        n = k = 0
        for old in self.memory:
            if (old.token,old.first,old.second)==key:
                n += 1
                k += old.reward
        return (k+1)/(n+2)

    def remember(self,row):
        self.memory.append(row)


class PairPolicy:
    """Sender abstracts private token; receiver acts on learned message decoding.

    Receiver never receives token or class as a policy input. The world still
    calls a token-shaped interface; second() uses only the stored action pair.
    """
    def __init__(self,sender,receiver,abstraction,rng,*,randomized=False):
        self.sender,self.receiver = sender,receiver
        self.abstraction = abstraction
        self.rng = rng
        self.randomized = randomized
        self.last = None

    def first(self,token):
        c = self.abstraction.encode(token)
        if c is None:
            c = self.rng.randrange(2)
        emitted = self.sender.sender.choose(c)
        noise = self.rng.randrange(2)
        received = noise if self.randomized else emitted
        decoded = self.receiver.receiver.choose(received)
        a,b = self.receiver.genome.outputs((decoded,0))
        self.last = (c,emitted,received,decoded,a,b)
        return a

    def second(self,token,first):
        if self.last is None or first != self.last[4]:
            raise RuntimeError("missing first action")
        return self.last[5]

    def learn(self,reward):
        c,m,r,d,_,_ = self.last
        self.sender.sender.update(c,m,reward)
        self.receiver.receiver.update(r,d,reward)


class Population:
    """Epoch-boundary persistent state, including inherited controllers and signals."""
    def __init__(self,seed,*,members=4,size=8,switch_epoch=2,mode="adaptive",null=False):
        if type(seed) is not int or not -(2**31)<=seed<2**31:
            raise ValueError("invalid seed")
        if type(members) is not int or not 2<=members<=16:
            raise ValueError("invalid population size")
        if type(size) is not int or not 4<=size<=32 or size%2:
            raise ValueError("invalid sensory alphabet")
        if type(switch_epoch) is not int or not 1<=switch_epoch<=10000:
            raise ValueError("invalid switch epoch")
        if mode not in MODES or type(null) is not bool:
            raise ValueError("invalid population mode")
        self.seed,self.size,self.switch_epoch,self.mode,self.null = seed,size,switch_epoch,mode,null
        self.epoch = 0
        self.members = [Member(self._seed(0,i,0)) for i in range(members)]

    def _seed(self,epoch,member,stream):
        # Disjoint integer tuples encoded by mixed radices for this bounded protocol.
        return ((self.seed*10001+epoch)*17+member)*32+stream

    def advance(self):
        if self.epoch>=10000:
            raise ValueError("epoch limit reached")
        e = self.epoch
        mapping = self._seed(int(e>=self.switch_epoch),16,0)
        def world(i,s):
            return IntegratedWorld(mapping,self._seed(e,i,s),size=self.size,null=self.null)
        abstractions, results = [], []
        for i,m in enumerate(self.members):
            bootstrap = collect(world(i,1),self._seed(e,i,2),1024)
            # Guard rare missing-token/arm cases without consulting hidden labels.
            try:
                abstraction = Abstraction(bootstrap)
            except ValueError:
                raise RuntimeError("insufficient randomized sensory coverage") from None
            probe = ProbePolicy(abstraction,bootstrap,self._seed(e,i,3),uniform=self.mode=="uniform")
            w = world(i,4)
            extra = []
            for _ in range(512):
                row = w.episode(probe)
                probe.learn(row)
                extra.append(row)
            fitted = trials(bootstrap+tuple(extra),abstraction)
            table = estimate_returns(fitted)
            held = collect(world(i,5),self._seed(e,i,6),1536)
            causal = confirm(propose(fitted),trials(held,abstraction))
            parent = (random_genome(random.Random(self._seed(e,i,7)),1)
                      if self.mode=="restart" else m.genome)
            if self.mode!="frozen" or e==0:
                m.genome,lineage = evolve(parent,table,self._seed(e,i,8))
            else:
                lineage = ()
            p = LearnedPolicy(abstraction,m.genome,causal,table,self._seed(e,i,9))
            w = world(i,10)
            rewards,errors = [],[]
            for _ in range(256):
                row = w.episode(p)
                prediction = m.predict(row)
                errors.append((prediction-row.reward)**2)
                rewards.append(row.reward)
                m.remember(row)
                p.learn(row)
            abstractions.append(abstraction)
            results.append({"member":i,"reward":sum(rewards)/len(rewards),
                            "brier":sum(errors)/len(errors),"causal":causal,
                            "genome":m.genome.nodes,"lineage":lineage,
                            "probe_counts":[[c,a,b,probe.visits[c,a,b]] for c in (0,1) for a in (0,1) for b in (0,1)],
                            "mean_information_gain":sum(x.estimate().information_gain for x in probe.beliefs.values())/8,
                            "memory_size":len(m.memory),"overrides":p.overrides})
        rng = random.Random(self._seed(e,16,11))
        w = world(16,12)
        for _ in range(1200):
            i,j = rng.sample(range(len(self.members)),2)
            pair = PairPolicy(self.members[i],self.members[j],abstractions[i],rng)
            row = w.episode(pair)
            pair.learn(row.reward)
        # Evaluation uses fresh copies of policy logits and random generators;
        # no policy update or mutation of live member RNG state.
        social = {}
        for randomized in (False,True):
            clones = [Member(self._seed(e,i,13)) for i in range(len(self.members))]
            for clone,m in zip(clones,self.members):
                clone.genome = m.genome
                clone.sender.logits = m.sender.logits[:]
                clone.receiver.logits = m.receiver.logits[:]
            rng = random.Random(self._seed(e,16,14))
            w = world(16,15)
            total = 0
            for _ in range(512):
                i,j = rng.sample(range(len(clones)),2)
                pair = PairPolicy(clones[i],clones[j],abstractions[i],rng,randomized=randomized)
                total += w.episode(pair).reward
            social["randomized" if randomized else "intact"] = total/512
        self.epoch += 1
        return {"epoch":e,"members":results,"social":social,
                "reward":sum(x["reward"] for x in results)/len(results),
                "mean_brier":sum(x["brier"] for x in results)/len(results)}
