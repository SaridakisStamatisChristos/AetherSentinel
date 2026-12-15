"""One shared interaction task: sensory abstraction, causality and evolved control."""
from collections import Counter
from dataclasses import dataclass
import random
from .representation import Probe, Representation
from .causal import Trial, propose, confirm
from .evolution import Genome, random_genome, mutate
from .core import Memory, Observation, Experience


@dataclass(frozen=True)
class Episode:
    token: str
    first: int
    bit: int
    second: int
    reward: int


class IntegratedWorld:
    """Opaque alias observations and two actions with a delayed joint effect.

    The first action also produces a noisy sensory bit. The terminal reward
    depends on both actions and a hidden class. Null removes action effects
    on terminal reward but retains the sensory structure.
    """
    def __init__(self, mapping_seed, stream_seed, *, null=False, size=8):
        if type(size) is not int or size < 4 or size > 32 or size % 2:
            raise ValueError("invalid alias count")
        rng = random.Random(mapping_seed)
        self._tokens = tuple("obs-%02x" % i for i in range(size))
        groups = [0]*(size//2)+[1]*(size//2)
        rng.shuffle(groups)
        self._groups = dict(zip(self._tokens,groups))
        self._rng = random.Random(stream_seed)
        self.null = null

    def episode(self, policy):
        token = self._rng.choice(self._tokens)
        group = self._groups[token]
        sense_draw, reward_draw = self._rng.random(), self._rng.random()
        first = policy.first(token)
        if first not in (0,1):
            raise ValueError("invalid first action")
        bit = int(sense_draw < (0.9 if first == group else 0.1))
        second = policy.second(token,first)
        if second not in (0,1):
            raise ValueError("invalid second action")
        p = 0.5 if self.null else (0.9 if first == group and second != group else 0.1)
        return Episode(token,first,bit,second,int(reward_draw < p))


class RandomPolicy:
    def __init__(self,seed):
        self.rng = random.Random(seed)

    def first(self,token):
        return self.rng.randrange(2)

    def second(self,token,first):
        return self.rng.randrange(2)


def collect(world, seed, count):
    if count < 1:
        raise ValueError("positive sample count required")
    policy = RandomPolicy(seed)
    return tuple(world.episode(policy) for _ in range(count))


class Abstraction:
    """Learn a binary representation from empirical action-response profiles.

    Cluster membership and directional coding are learned from observations.
    A token unseen in training returns None rather than a guessed class.
    """
    def __init__(self, rows):
        self.model = Representation(Probe(x.token,x.first,x.bit) for x in rows)
        self.codes = {t:int(self.model.predict(t,1)>self.model.predict(t,0))
                      for t in self.model.tokens}

    def encode(self,token):
        return self.codes.get(token)


def trials(rows, abstraction):
    return tuple(Trial(abstraction.encode(x.token),x.first,x.second,x.reward)
                 for x in rows if abstraction.encode(x.token) is not None)


def estimate_returns(rows):
    counts = Counter((x.cue,x.first,x.second,x.reward) for x in rows)
    return {(c,a,b):(counts[c,a,b,1]+1)/(counts[c,a,b,0]+counts[c,a,b,1]+2)
            for c in (0,1) for a in (0,1) for b in (0,1)}


def evolve_controller(table,seed,*,population=12,generations=20,max_nodes=6):
    """Evolve executable memory topology against a learned return model.

    No simulator calls occur here. All candidates use the same empirical
    objective and every mutation/parent is recorded.
    """
    if population < 2 or generations < 1 or not 1 <= max_nodes <= 16:
        raise ValueError("invalid search parameters")
    rng = random.Random(seed)
    ledger = []
    def record(genome,parent,operation,generation):
        score = sum(table[(c,)+genome.outputs((c,0))] for c in (0,1))/2
        i = len(ledger)
        ledger.append({"id":i,"parent":parent,"operation":operation,"generation":generation,
                       "nodes":genome.nodes,"score":score})
        return (score,-len(genome.nodes),-i,genome)
    active = [record(random_genome(rng,1),None,"founder",0) for _ in range(population)]
    founder = max(active,key=lambda x:x[:3])
    for generation in range(1,generations+1):
        elite = sorted(active,key=lambda x:x[:3],reverse=True)[:max(1,population//4)]
        candidates = []
        for _ in range(population):
            p = rng.choice(elite)
            g,op = mutate(p[3],rng,max_nodes)
            candidates.append(record(g,-p[2],op,generation))
        active = elite+candidates
    best = max(active,key=lambda x:x[:3])
    return best[3],founder[3],tuple(ledger)


class LearnedPolicy:
    def __init__(self, abstraction, genome, causal_result, table, seed, *, causal=True,
                 planner=False, memory_capacity=512):
        self.abstraction = abstraction
        self.genome = genome
        self.causal_result = causal_result
        self.table = dict(table)
        self.use_causal = causal
        self.planner = planner
        self.rng = random.Random(seed)
        self.memory = Memory(memory_capacity)
        self.overrides = 0

    def _plan(self,c):
        # Exhaustive two-step return maximization, using fitted outcomes only.
        return max(((a,b) for a in (0,1) for b in (0,1)),
                   key=lambda ab:(self.table[(c,)+ab],-ab[0],-ab[1]))

    def first(self,token):
        c = self.abstraction.encode(token)
        if c is None:
            return self.rng.randrange(2)
        return (self._plan(c) if self.planner else self.genome.outputs((c,0)))[0]

    def second(self,token,first):
        c = self.abstraction.encode(token)
        if c is None:
            return self.rng.randrange(2)
        action = (max((0,1),key=lambda b:self.table[c,first,b]) if self.planner
                  else self.genome.outputs((c,0))[1])
        if self.use_causal and self.causal_result.get("confirmed"):
            cue,a,preferred = self.causal_result["hypothesis"]
            if (cue,a)==(c,first):
                self.overrides += int(action != preferred)
                return preferred
        return action

    def predict(self,token,first,second):
        c = self.abstraction.encode(token)
        if c is None:
            return 0.5
        return self.memory.predict(Observation(2*c+first),second)

    def learn(self,row):
        c = self.abstraction.encode(row.token)
        if c is not None:
            self.memory.store(Experience(Observation(2*c+row.first),row.second,row.reward))


class IntegratedOrganism:
    """Bootstrap on randomized experiences, confirm a causal contrast, evolve
    a controller and deploy it using the same learned sensory representation.
    Independent confirmation outcomes never enter the return model or search.
    """
    def __init__(self, training, confirmation, seed):
        self.abstraction = Abstraction(training)
        train_trials = trials(training,self.abstraction)
        self.table = estimate_returns(train_trials)
        self.causal_result = confirm(propose(train_trials),trials(confirmation,self.abstraction))
        self.genome,self.founder,self.lineage = evolve_controller(self.table,seed)

    def policy(self,seed,mode="integrated"):
        if mode not in ("integrated","no_causal","founder","planner"):
            raise ValueError("invalid policy mode")
        return LearnedPolicy(self.abstraction,self.founder if mode=="founder" else self.genome,
                             self.causal_result,self.table,seed,causal=mode=="integrated",
                             planner=mode=="planner")


def deploy(world,policy,count):
    if count < 1:
        raise ValueError("positive deployment budget required")
    rows = []
    for _ in range(count):
        row = world.episode(policy)
        if isinstance(policy,LearnedPolicy):
            p = policy.predict(row.token,row.first,row.second)
            policy.learn(row)
        else:
            p = 0.5
        rows.append((row,p))
    return {"reward":sum(r.reward for r,_ in rows)/count,
            "brier":sum((p-r.reward)**2 for r,p in rows)/count,
            "overrides":getattr(policy,"overrides",0),
            "memory_size":len(policy.memory) if isinstance(policy,LearnedPolicy) else 0}
