"""Evolve a finite-state representation router using shared prediction evidence."""
from collections import deque
import math
import random
from ..evolution import Genome, mutate


def score(genome,rows):
    """The two alternative prediction losses concern the same observed reward.

    This is not off-policy reward estimation: a candidate may have selected
    different actions in deployment, so only prediction quality is evaluated.
    """
    if not rows:
        raise ValueError("empty score block")
    outputs=genome.outputs(tuple(r[0] for r in rows))
    return sum(row[1+out] for row,out in zip(rows,outputs))/len(rows)


class StructuralRouter:
    def __init__(self,seed,*,block=96,width=8,rounds=8,enabled=True):
        if type(block) is not int or not 8<=block<=4096:
            raise ValueError("invalid block")
        if type(width) is not int or not 1<=width<=32 or type(rounds) is not int or not 1<=rounds<=32:
            raise ValueError("invalid search budget")
        self.rng=random.Random(seed)
        self.block,self.width,self.rounds=block,width,rounds
        self.enabled=enabled
        self.genome=Genome(((0,0,1,0),))
        self.node=0
        self.train=[]
        self.validation=[]
        self.candidate=None
        self.generation=0
        self.promotions=0
        self.records=deque(maxlen=128)

    def boundary(self):
        # Keep the qualified inherited router, but discard unfinished data
        # and validation candidates when the distribution changes by boundary.
        self.node=0
        self.train.clear()
        self.validation.clear()
        self.candidate=None

    def route(self,signal):
        if signal not in (0,1):
            raise ValueError("invalid routing input")
        out,self.node=self.genome.nodes[self.node][2*signal:2*signal+2]
        return out

    def _propose(self):
        lineage=[]
        def record(g,parent,op):
            loss=score(g,self.train)
            i=len(lineage)
            lineage.append({"id":i,"parent":parent,"operation":op,
                            "nodes":g.nodes,"loss":loss})
            return (loss+0.001*len(g.nodes),len(g.nodes),i,g)
        best=record(self.genome,None,"inherited")
        for _ in range(self.rounds):
            candidates=[best]
            for _ in range(self.width):
                g,op=mutate(best[3],self.rng,max_nodes=6)
                candidates.append(record(g,best[2],op))
            best=min(candidates,key=lambda x:x[:3])
        self.candidate=best[3]
        self.lineage=tuple(lineage)
        self.generation+=1

    def observe(self,signal,exact_loss,abstract_loss):
        if signal not in (0,1) or any(not math.isfinite(x) or not 0<=x<=1 for x in (exact_loss,abstract_loss)):
            raise ValueError("invalid prediction evidence")
        if not self.enabled:
            return None
        row=(signal,exact_loss,abstract_loss)
        if self.candidate is None:
            self.train.append(row)
            if len(self.train)==self.block:
                self._propose()
            return None
        self.validation.append(row)
        if len(self.validation)<self.block:
            return None
        incumbent=score(self.genome,self.validation)
        candidate=score(self.candidate,self.validation)
        changed=self.genome!=self.candidate and candidate+0.005<incumbent
        record={"generation":self.generation,"incumbent":self.genome.nodes,
                "candidate":self.candidate.nodes,"incumbent_validation":incumbent,
                "candidate_validation":candidate,"promoted":changed,
                "lineage":self.lineage}
        if changed:
            self.genome=self.candidate
            self.node=0
            self.promotions+=1
        self.records.append(record)
        self.train.clear()
        self.validation.clear()
        self.candidate=None
        return record
