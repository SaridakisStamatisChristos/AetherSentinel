"""Bounded structural evolution of finite-state, binary-input controllers."""
from dataclasses import dataclass
import random


@dataclass(frozen=True)
class Genome:
    """Rows encode (output0,next0,output1,next1); state zero is initial."""
    nodes: tuple[tuple[int,int,int,int], ...]

    def __post_init__(self):
        n = len(self.nodes)
        if not 1 <= n <= 16:
            raise ValueError("invalid node count")
        for a,b,c,d in self.nodes:
            if a not in (0,1) or c not in (0,1) or not 0 <= b < n or not 0 <= d < n:
                raise ValueError("invalid genome")

    def outputs(self, stream):
        state = 0
        result = []
        for bit in stream:
            if bit not in (0,1):
                raise ValueError("invalid input bit")
            out,state = self.nodes[state][2*bit:2*bit+2]
            result.append(out)
        return tuple(result)


def random_genome(rng,n):
    return Genome(tuple((rng.randrange(2),rng.randrange(n),rng.randrange(2),rng.randrange(n))
                        for _ in range(n)))


def mutate(parent,rng,max_nodes=6):
    if not len(parent.nodes) <= max_nodes <= 16:
        raise ValueError("invalid node bound")
    nodes = [list(row) for row in parent.nodes]
    n = len(nodes)
    choices = ["output","edge"] if n > 1 else ["output"]
    if n < max_nodes:
        choices.append("add")
    if n > 1:
        choices.append("delete")
    op = rng.choice(choices)
    if op == "output":
        nodes[rng.randrange(n)][2*rng.randrange(2)] ^= 1
    elif op == "edge":
        row,col = rng.randrange(n),2*rng.randrange(2)+1
        old = nodes[row][col]
        nodes[row][col] = rng.choice([i for i in range(n) if i != old])
    elif op == "add":
        nodes.append([rng.randrange(2),rng.randrange(n+1),rng.randrange(2),rng.randrange(n+1)])
        nodes[rng.randrange(n)][2*rng.randrange(2)+1] = n
    else:
        removed = rng.randrange(1,n)
        nodes.pop(removed)
        for row in nodes:
            for col in (1,3):
                if row[col] == removed:
                    row[col] = 0
                elif row[col] > removed:
                    row[col] -= 1
    return Genome(tuple(tuple(row) for row in nodes)),op


def streams(seed,count,length):
    if count < 1 or length < 2:
        raise ValueError("invalid stream dimensions")
    rng = random.Random(seed)
    return tuple(tuple(rng.randrange(2) for _ in range(length)) for _ in range(count))


def fitness(genome,data):
    correct = total = 0
    for seq in data:
        out = genome.outputs(seq)
        correct += sum(a == b for a,b in zip(out[1:],seq[:-1]))
        total += len(seq)-1
    if not total:
        raise ValueError("empty fitness data")
    return correct/total


def search(seed, *, population=16, generations=25, max_nodes=6, control=False):
    """Elitist selection versus independent random search.

    All candidates see identical training streams and equal evaluation counts.
    Holdout is evaluated only after selection; no held-out score affects search.
    Every candidate and parent ID is retained in the lineage ledger.
    """
    if population < 2 or generations < 1 or not 2 <= max_nodes <= 16:
        raise ValueError("invalid search parameters")
    rng = random.Random(seed)
    train = streams(seed+100000,12,24)
    test = streams(seed+200000,40,64)
    ledger = []
    active = []
    best = None

    def record(g,parent,op,gen):
        i = len(ledger)
        score = fitness(g,train)
        ledger.append({"id":i,"parent":parent,"operation":op,"generation":gen,
                       "nodes":g.nodes,"train":score})
        return (score,-len(g.nodes),-i,g)

    for _ in range(population):
        active.append(record(random_genome(rng,1),None,"founder",0))
    best = max(active,key=lambda x:x[:3])
    for generation in range(1,generations+1):
        elite = sorted(active,key=lambda x:x[:3],reverse=True)[:max(1,population//4)]
        candidates = []
        for _ in range(population):
            if control:
                g = random_genome(rng,rng.randint(1,max_nodes))
                parent,op = None,"random"
            else:
                p = rng.choice(elite)
                g,op = mutate(p[3],rng,max_nodes)
                parent = -p[2]
            candidates.append(record(g,parent,op,generation))
        active = candidates if control else elite + candidates
        candidate = max(active,key=lambda x:x[:3])
        if candidate[:3] > best[:3]:
            best = candidate
    return {"best_id":-best[2],"train":best[0],"holdout":fitness(best[3],test),
            "nodes":len(best[3].nodes),"evaluations":len(ledger),"lineage":ledger}
