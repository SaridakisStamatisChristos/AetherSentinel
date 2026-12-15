"""Resource ecology using the U4 IntegratedAgent for every participant.

All interactions, including messages, use the same Scene/decision/outcome
contract. The scheduler owns resources, hidden cues and communication delivery.
"""
from dataclasses import dataclass
import random

from .integrated import IntegratedAgent, run_integrated
from .relational import Scene, Action
from ..ecology import integer

MODES=("intact","randomized","solo","no_inheritance")
TARGETS=("left","right")
PICKS=("pick-0","pick-1")
MESSAGES=("emit-0","emit-1")


def choice_scene(cue):
    if cue not in (0,1):
        raise ValueError("invalid cue")
    return Scene((*TARGETS,"signal"),(("cue",TARGETS[cue],"signal"),),
                 tuple(Action(h,"select",(t,)) for h,t in zip(PICKS,TARGETS)))


def sender_scene(cue):
    if cue not in (0,1):
        raise ValueError("invalid cue")
    return Scene((*TARGETS,"signal","symbol-0","symbol-1"),
                 (("cue",TARGETS[cue],"signal"),),
                 tuple(Action(h,"emit",("symbol-"+str(i),)) for i,h in enumerate(MESSAGES)))


def received_message(emitted,noise,randomized):
    if emitted not in MESSAGES or noise not in (0,1):
        raise ValueError("invalid message")
    return noise if randomized else MESSAGES.index(emitted)


class SoloWorld:
    """Pre-exposure to the same observable selection task; no stock dynamics."""
    def __init__(self,seed):
        self.rng=random.Random(seed)
        self.cue=None

    def reset(self):
        self.cue=self.rng.randrange(2)
        return choice_scene(self.cue)

    def step(self,action):
        if self.cue is None or action not in PICKS:
            raise ValueError("invalid choice")
        outcome=float(self.rng.random()<(0.9 if PICKS.index(action)==self.cue else 0.1))
        self.cue=None
        return outcome,None


@dataclass(frozen=True)
class Config:
    founders: int=4
    capacity: int=16
    stock_capacity: int=60
    regeneration: int=8
    initial_energy: int=12
    birth_energy: int=8
    reproduction_threshold: int=24
    switch_at: int=150
    bootstrap: int=192
    null: bool=False

    def __post_init__(self):
        integer(self.capacity,1,32)
        integer(self.founders,1,self.capacity)
        integer(self.stock_capacity,0,10000)
        integer(self.regeneration,0,10000)
        integer(self.initial_energy,1,10000)
        integer(self.birth_energy,1,10000)
        integer(self.reproduction_threshold,self.birth_energy+1,20000)
        integer(self.switch_at,1,100000)
        integer(self.bootstrap,0,4096)
        if type(self.null) is not bool:
            raise ValueError("invalid null flag")


@dataclass
class Member:
    id: int
    parent: int | None
    born: int
    energy: int
    agent: IntegratedAgent


def inherit(parent,seed,enabled=True):
    """Copy bounded immutable episodes and the parent's selected router.

    Fresh RNGs, local indices, causal book and unfinished validation blocks.
    Inherited prior evidence is not represented as the child's experience.
    """
    child=IntegratedAgent(seed,probe_rate=0.2,local_capacity=256,horizon=3)
    transferred=0
    if enabled:
        for v,source in parent.models.items():
            events=tuple(source.bank.events)+tuple(source.local.events)
            for event in events[-256:]:
                child.models[v].bank.store(event)
                transferred+=1
        child.router.genome=parent.router.genome
        # The inherited genome was selected by the parent, not revalidated
        # in the child. New candidate promotions require U4 validation.
        child.router.promotions=int(parent.router.promotions>0)
    child.begin()
    return child,transferred


class CognitiveEcology:
    """Finite demographic ecology; no task-specific policy in a participant."""
    def __init__(self,seed,config=None,mode="intact",*,founder_agents=None):
        integer(seed,-(2**31),2**31-1)
        if mode not in MODES:
            raise ValueError("invalid mode")
        self.config=Config() if config is None else config
        if type(self.config) is not Config:
            raise ValueError("invalid config")
        self.seed=seed
        self.mode=mode
        self.tick=0
        self.next_id=self.config.founders
        self.births=self.deaths=0
        self.stock=[self.config.stock_capacity]*2
        self.members={}
        supplied={} if founder_agents is None else founder_agents
        if (type(supplied) is not dict or any(type(i) is not int or not 0<=i<self.config.founders for i in supplied)
                or any(type(a) is not IntegratedAgent or a.active or a.pending is not None for a in supplied.values())
                or len({id(a) for a in supplied.values()})!=len(supplied)):
            raise ValueError("invalid founder agents")
        for i in range(self.config.founders):
            if i in supplied:
                agent=supplied[i]
                agent.begin()
                self.members[i]=Member(i,None,0,self.config.initial_energy,agent)
                continue
            agent=IntegratedAgent(self._seed(0,i,0),probe_rate=0.2,
                                  local_capacity=256,horizon=3)
            if self.config.bootstrap:
                run_integrated(agent,SoloWorld(self._seed(0,i,1)),self.config.bootstrap)
            agent.begin()
            self.members[i]=Member(i,None,0,self.config.initial_energy,agent)

    def _seed(self,tick,identity,stream):
        return (((self.seed*100001+tick)*4000000+identity)*16+stream)

    def _rng(self,identity,stream):
        return random.Random(self._seed(self.tick,identity,stream))

    def total_energy(self):
        return sum(self.stock)+sum(m.energy for m in self.members.values())

    def _draw(self,identity):
        rng=self._rng(identity,2)
        return rng.randrange(2),rng.random(),rng.randrange(2)

    def _success(self,cue,action,draw):
        target=cue^int(self.tick>=self.config.switch_at)
        return int(draw<(0.5 if self.config.null else (0.9 if action==target else 0.1)))

    def _harvest(self,cue,success,limit):
        amount=min(self.stock[cue],limit) if success else 0
        self.stock[cue]-=amount
        return amount

    @staticmethod
    def _decision(member,scene,causal_context):
        before=member.agent.router.promotions
        handle,decision=member.agent.choose(scene,causal_context=causal_context)
        return handle,decision,before

    @staticmethod
    def _feedback(member,decision,before,reward):
        record=member.agent.observe(reward,None)
        return {"prediction":decision.prediction,"reason":decision.exploration,
                "promotion":member.agent.router.promotions-before,
                "architecture":record}

    def _solo(self,member):
        cue,draw,_=self._draw(member.id)
        action,d,before=self._decision(member,choice_scene(cue),True)
        success=self._success(cue,PICKS.index(action),draw)
        member.energy-=1
        amount=self._harvest(cue,success,5)
        member.energy+=amount
        # Cognitive feedback is the observed task success, separate from
        # the actual finite resource transfer. Both are retained.
        feedback=self._feedback(member,d,before,success)
        return {"kind":"solo","ids":[member.id],"cue":cue,"action":action,
                "success":success,"harvest":amount,"cost":1,
                "allocations":[amount],"feedback":[feedback]}

    def _pair(self,sender,receiver):
        cue,draw,noise=self._draw(sender.id)
        emitted,ds,bs=self._decision(sender,sender_scene(cue),False)
        delivered=received_message(emitted,noise,self.mode=="randomized")
        # No private cue, sender action or sender identity enters receiver I/O.
        action,dr,br=self._decision(receiver,choice_scene(delivered),False)
        success=self._success(cue,PICKS.index(action),draw)
        sender.energy-=2
        receiver.energy-=1
        amount=self._harvest(cue,success,6)
        share=amount//2
        sender.energy+=share
        receiver.energy+=amount-share
        fs=self._feedback(sender,ds,bs,success)
        fr=self._feedback(receiver,dr,br,success)
        return {"kind":"social","ids":[sender.id,receiver.id],"cue":cue,
                "emitted":emitted,"received":delivered,"noise":noise,"action":action,
                "success":success,"harvest":amount,"cost":3,
                "allocations":[share,amount-share],"feedback":[fs,fr]}

    def step(self):
        if self.tick>=100000:
            raise ValueError("tick limit")
        c=self.config
        before=self.total_energy()
        regen=0
        for i in (0,1):
            grant=min(c.regeneration,c.stock_capacity-self.stock[i])
            self.stock[i]+=grant
            regen+=grant
        order=sorted(self.members)
        rng=self._rng(0,3)
        rng.shuffle(order)
        interactions=[]
        cursor=0
        while cursor<len(order):
            a=self.members[order[cursor]]
            paired=cursor+1<len(order) and self.mode!="solo" and rng.random()<0.5 and a.energy>=2
            if paired:
                b=self.members[order[cursor+1]]
                interactions.append(self._pair(a,b))
                cursor+=2
            else:
                interactions.append(self._solo(a))
                cursor+=1
        spent=sum(x["cost"] for x in interactions)
        deaths=[]
        for i in order:
            m=self.members[i]
            if m.energy==0:
                m.agent.end()
                del self.members[i]
                deaths.append(i)
                self.deaths+=1
            elif m.energy<0:
                raise RuntimeError("negative individual energy")
        births=[]
        for i in order:
            if i not in self.members or len(self.members)>=c.capacity:
                continue
            parent=self.members[i]
            if parent.energy<c.reproduction_threshold:
                continue
            j=self.next_id
            self.next_id+=1
            child,transferred=inherit(parent.agent,self._seed(self.tick,j,4),
                                      self.mode!="no_inheritance")
            parent.energy-=c.birth_energy
            self.members[j]=Member(j,i,self.tick+1,c.birth_energy,child)
            self.births+=1
            births.append({"id":j,"parent":i,"energy":c.birth_energy,
                           "inherited_events":transferred,"genome":child.router.genome.nodes,
                           "parent_genome":parent.agent.router.genome.nodes})
        after=self.total_energy()
        if before+regen-spent!=after or len(self.members)!=c.founders+self.births-self.deaths:
            raise RuntimeError("ecological accounting violated")
        self.tick+=1
        return {"tick":self.tick,"population":len(self.members),"stock":self.stock[:],
                "energy_before":before,"energy_after":after,"regenerated":regen,"spent":spent,
                "births":births,"deaths":deaths,"interactions":interactions}

    def advance(self,steps):
        integer(steps,1,100000-self.tick)
        return tuple(self.step() for _ in range(steps))
