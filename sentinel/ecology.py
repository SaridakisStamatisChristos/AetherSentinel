"""Resource-constrained, continuously interacting cognitive ecology.

Finite capacity is intentional. Birth and death are consequences of local
energy accounts, not scheduled replacements. No organism observes hidden
resource-response rules.
"""
from collections import Counter, deque
from dataclasses import dataclass, field
import math
import random

from .curiosity import Belief, MODELS
from .evolution import Genome, random_genome, mutate

MODES = ("adaptive", "uniform", "genome_only", "no_mutation")
MAX_TICKS = 1000000


def integer(x, low, high):
    if type(x) is not int or not low <= x <= high:
        raise ValueError("integer outside bounds")
    return x


@dataclass(frozen=True)
class Config:
    founders: int = 4
    capacity: int = 32
    stock_capacity: int = 48
    regeneration: int = 6
    initial_energy: int = 10
    birth_energy: int = 8
    reproduction_threshold: int = 20
    switch_at: int = 100
    null: bool = False

    def __post_init__(self):
        integer(self.capacity, 1, 128)
        integer(self.founders, 1, self.capacity)
        integer(self.stock_capacity, 0, 100000)
        integer(self.regeneration, 0, 100000)
        integer(self.initial_energy, 1, 100000)
        integer(self.birth_energy, 1, 100000)
        integer(self.reproduction_threshold, self.birth_energy+1, 200000)
        integer(self.switch_at, 1, MAX_TICKS)
        if type(self.null) is not bool:
            raise ValueError("invalid null flag")


@dataclass
class Individual:
    id: int
    parent: int | None
    genome: Genome
    energy: int
    born: int
    node: int = 0
    history: deque = field(default_factory=lambda: deque(maxlen=48))

    def estimate(self, cue, action):
        # Reconstruct the posterior from bounded recent observations. There
        # is no dependence on floating-point accumulation order in snapshots.
        n = k = 0
        for c, a, bit in self.history:
            if (c,a) == (cue,action):
                n += 1
                k += bit
        belief = Belief()
        belief.log_weights = [k*math.log(p)+(n-k)*math.log(1-p)
                              for p in MODELS]
        belief.count = n
        return belief.estimate()

    def decide(self, cue, rng, mode):
        suggestion, self.node = self.genome.nodes[self.node][2*cue:2*cue+2]
        estimates = [self.estimate(cue,a) for a in (0,1)]
        if mode == "genome_only":
            return suggestion, False, estimates[suggestion].probability
        gains = [e.information_gain for e in estimates]
        # An experiment is optional, costly, and limited by local resources.
        probe = self.energy >= 4 and max(gains) > 0.035
        if probe:
            if mode == "uniform":
                action = rng.randrange(2)
            else:
                action = rng.choice([a for a in (0,1) if abs(gains[a]-max(gains))<1e-12])
        else:
            p = [e.probability for e in estimates]
            action = suggestion if abs(p[0]-p[1])<1e-12 else int(p[1]>p[0])
        return action,probe,estimates[action].probability


class Ecology:
    """Two replenishing resource patches with hidden action-response dynamics.

    Every tick schedules the living individuals once in a seeded permutation.
    A successful action transfers up to five units of existing patch stock.
    One energy unit is metabolized per interaction, plus one for a probe.
    A parent meeting its energy threshold transfers birth_energy to a child.
    Newborns act on the following tick. Extinction is absorbing.
    """
    def __init__(self, seed, config=None, mode="adaptive"):
        integer(seed, -(2**31), 2**31-1)
        if mode not in MODES:
            raise ValueError("invalid ecology mode")
        self.seed = seed
        self.config = config if config is not None else Config()
        if type(self.config) is not Config:
            raise ValueError("invalid configuration")
        self.mode = mode
        self.tick = 0
        self.stock = [self.config.stock_capacity]*2
        self.individuals = {}
        self.next_id = self.config.founders
        self.births = self.deaths = 0
        for i in range(self.config.founders):
            g = random_genome(self._rng(0,i,0),1)
            self.individuals[i] = Individual(i,None,g,self.config.initial_energy,0)

    def _rng(self,tick,identity,stream):
        # Identity bounds follow from capacity * MAX_TICKS + founders.
        return random.Random((((self.seed* (MAX_TICKS+1)+tick)* 200000000)+identity)*8+stream)

    def total_energy(self):
        return sum(self.stock)+sum(i.energy for i in self.individuals.values())

    def step(self):
        if self.tick >= MAX_TICKS:
            raise ValueError("tick limit reached")
        c = self.config
        before = self.total_energy()
        regen = 0
        for patch in (0,1):
            grant = min(c.regeneration,c.stock_capacity-self.stock[patch])
            self.stock[patch] += grant
            regen += grant
        order = sorted(self.individuals)
        self._rng(self.tick,0,1).shuffle(order)
        actions, births, deaths = [], [], []
        spent = 0
        for identity in order:
            ind = self.individuals[identity]
            rng = self._rng(self.tick,identity,2)
            cue = rng.randrange(2)
            draw = rng.random()
            action,probe,prediction = ind.decide(cue,self._rng(self.tick,identity,3),self.mode)
            cost = 1+int(probe)
            assert ind.energy >= cost
            ind.energy -= cost
            spent += cost
            # Outcome depends on hidden rule and fresh exogenous draw, not
            # current stock; the realized resource transfer is separate.
            preferred = cue ^ int(self.tick>=c.switch_at) ^ (self.seed&1)
            probability = 0.5 if c.null else (0.85 if action==preferred else 0.15)
            bit = int(draw<probability)
            harvest = min(self.stock[cue],5) if bit else 0
            self.stock[cue] -= harvest
            ind.energy += harvest
            ind.history.append((cue,action,bit))
            actions.append({"id":identity,"cue":cue,"action":action,"probe":probe,
                            "prediction":prediction,"outcome":bit,"harvest":harvest,
                            "energy":ind.energy})
            if ind.energy == 0:
                deaths.append(identity)
                del self.individuals[identity]
                self.deaths += 1
                continue
            if ind.energy >= c.reproduction_threshold and len(self.individuals)<c.capacity:
                child_id = self.next_id
                self.next_id += 1
                g,op = (ind.genome,"copy") if self.mode=="no_mutation" else mutate(
                    ind.genome,self._rng(self.tick,identity,4),max_nodes=6)
                ind.energy -= c.birth_energy
                self.individuals[child_id] = Individual(child_id,identity,g,c.birth_energy,self.tick+1)
                births.append({"id":child_id,"parent":identity,"operation":op,
                               "nodes":g.nodes,"parent_nodes":ind.genome.nodes})
                self.births += 1
        after = self.total_energy()
        if before+regen-spent != after:
            raise RuntimeError("energy conservation violated")
        self.tick += 1
        return {"tick":self.tick,"population":len(self.individuals),
                "stock":self.stock[:],"births":births,"deaths":deaths,
                "actions":actions,"regenerated":regen,"spent":spent,
                "energy_before":before,"energy_after":after,
                "genotypes":len({i.genome.nodes for i in self.individuals.values()})}

    def advance(self,steps):
        integer(steps,1,MAX_TICKS-self.tick)
        return tuple(self.step() for _ in range(steps))
