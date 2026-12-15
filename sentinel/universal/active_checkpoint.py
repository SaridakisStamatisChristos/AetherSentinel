"""Explicit, versioned data-only snapshots of integrated agents and ecology.

No pickle, dynamic imports, reflection-driven object construction or executable
payloads. Only registered dataclasses and explicit state fields are accepted.
Checksums detect corruption, not malicious tampering or provenance.
"""
from collections import deque
from dataclasses import fields
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import tempfile

from ..checkpoint import canonical, _rng, _unique_pairs
from ..ecology import integer
from ..evolution import Genome
from .agent import CognitiveAgent, Decision
from .interface import Percept, Outcome
from .memory import Event, TransitionMemory
from .relational import Scene, Action, encode
from .causal_online import CausalBook, Contrast
from .structure import StructuralRouter
from .integrated import IntegratedAgent
from .ecology import CognitiveEcology, Config, Member, MODES, SoloWorld, PICKS
from .relational_worlds import RelationalChoice, RelationalSequence

MAX_BYTES=64*1024*1024
MAX_COUNTER=2**63-1
TYPES={t.__name__:t for t in (Genome,Decision,Percept,Outcome,Event,Scene,Action,Contrast,Config)}
VIEWS=("exact","relational","compositional")


def check(ok,message):
    if not ok:
        raise ValueError(message)


def pack(value):
    """Preserve ordering, tuple identity, and typed dictionary keys."""
    if value is None or type(value) in (bool,int,str,float):
        return value
    if type(value) is tuple:
        return ["tuple",[pack(x) for x in value]]
    if type(value) is list:
        return ["list",[pack(x) for x in value]]
    if type(value) is dict:
        return ["map",[[pack(k),pack(v)] for k,v in value.items()]]
    cls=type(value)
    if TYPES.get(cls.__name__) is cls:
        return [cls.__name__,[pack(getattr(value,f.name)) for f in fields(cls)]]
    raise ValueError("unsupported snapshot value")


def unpack(value,depth=0):
    check(depth<=40,"snapshot nesting exceeds limit")
    if value is None or type(value) in (bool,int,str,float):
        check(type(value) is not float or math.isfinite(value),"nonfinite snapshot value")
        return value
    check(type(value) is list and len(value)==2,"invalid typed value")
    tag,body=value
    check(type(body) is list,"invalid typed body")
    def child(x):
        return unpack(x,depth+1)
    if tag=="tuple":
        return tuple(child(x) for x in body)
    if tag=="list":
        return [child(x) for x in body]
    if tag=="map":
        out={}
        for pair in body:
            check(type(pair) is list and len(pair)==2,"invalid map entry")
            k,v=map(child,pair)
            check(k not in out,"duplicate map key")
            out[k]=v
        return out
    check(tag in TYPES,"unknown typed value")
    cls=TYPES[tag]
    check(len(body)==len(fields(cls)),"invalid field count")
    return cls(*(child(x) for x in body))


def rng_state(rng,state):
    rng.setstate(_rng(state))


def counter(x):
    return integer(x,0,MAX_COUNTER)


def finite(x,lo=0,hi=2):
    check(type(x) in (int,float) and math.isfinite(x) and lo<=x<=hi,"invalid numeric state")
    return x


def flag(x):
    check(type(x) is bool,"invalid flag")
    return x


def memory_state(m):
    return [m.capacity,list(m.events)]


def memory_load(row):
    m=TransitionMemory(row[0])
    check(type(row[1]) is list and len(row[1])<=m.capacity,"invalid memory size")
    for e in row[1]:
        m.store(e)
    return m


def core_state(m):
    return {"rng":m.rng.getstate(),"bank":memory_state(m.bank),"local":memory_state(m.local),
            "local_capacity":m.local_capacity,"horizon":m.horizon,"exploration":m.exploration,
            "transfer":m.transfer,"random_policy":m.random_policy,"active":m.active,
            "trail":m.trail,"expected":getattr(m,"expected",None),"pending":m.pending,
            "losses":m.losses,"transfer_loss":m.transfer_loss,"steps":m.steps,
            "plan_expansions":m.plan_expansions}


def core_load(s):
    m=CognitiveAgent(0,capacity=s["bank"][0],local_capacity=s["local_capacity"],
                     horizon=s["horizon"],exploration=s["exploration"],
                     transfer=s["transfer"],random_policy=s["random_policy"])
    rng_state(m.rng,s["rng"])
    m.bank=memory_load(s["bank"])
    m.local=memory_load(s["local"])
    check(m.local.capacity==m.local_capacity,"local capacity mismatch")
    m.active=flag(s["active"])
    m.trail=s["trail"]
    check(type(m.trail) is tuple and len(m.trail)<=2,"invalid trail")
    for p,a in m.trail:
        check(type(p) is Percept and a in p.actions,"invalid trail action")
    m.expected=s["expected"]
    check(m.expected is None or type(m.expected) is Percept,"invalid expected percept")
    m.pending=s["pending"]
    if m.pending is not None:
        d=m.pending
        check(m.active and type(d) is Decision and type(d.observation) is Percept and d.action in d.observation.actions,"invalid pending decision")
        check(m.expected is None or d.observation==m.expected,"pending/expected mismatch")
        integer(d.depth,0,2)
        for x in (d.prediction,d.confidence,d.transfer_weight):
            finite(x,0,1)
    check(type(s["losses"]) is list and len(s["losses"])==3,"invalid depth losses")
    check(type(s["transfer_loss"]) is list and len(s["transfer_loss"])==2,"invalid transfer losses")
    m.losses=[finite(x) for x in s["losses"]]
    m.transfer_loss=[finite(x) for x in s["transfer_loss"]]
    m.steps=counter(s["steps"])
    m.plan_expansions=counter(s["plan_expansions"])
    check(len(m.local.events)<=m.steps and (m.active or not m.local.events),"inconsistent local memory")
    return m


def router_state(r):
    return {"rng":r.rng.getstate(),"block":r.block,"width":r.width,"rounds":r.rounds,
            "enabled":r.enabled,"genome":r.genome,"node":r.node,"train":r.train,
            "validation":r.validation,"candidate":r.candidate,"generation":r.generation,
            "promotions":r.promotions,"records":list(r.records),
            "lineage":getattr(r,"lineage",())}


def genome(g):
    check(type(g) is Genome and len(g.nodes)<=6 and all(type(x) is int for row in g.nodes for x in row),"invalid router genome")
    return g


def router_load(s):
    r=StructuralRouter(0,block=s["block"],width=s["width"],rounds=s["rounds"],enabled=flag(s["enabled"]))
    rng_state(r.rng,s["rng"])
    r.genome=genome(s["genome"])
    r.node=integer(s["node"],0,len(r.genome.nodes)-1)
    r.candidate=None if s["candidate"] is None else genome(s["candidate"])
    r.generation=counter(s["generation"])
    r.promotions=counter(s["promotions"])
    for name in ("train","validation"):
        rows=s[name]
        check(type(rows) is list and len(rows)<=r.block,"invalid router block")
        for signal,x,y in rows:
            integer(signal,0,1)
            finite(x,0,1)
            finite(y,0,1)
        setattr(r,name,rows)
    check((r.candidate is None and len(r.train)<r.block and not r.validation) or
          (r.candidate is not None and len(r.train)==r.block and len(r.validation)<r.block),"invalid router phase")
    check(type(s["records"]) is list and len(s["records"])<=128,"invalid router ledger")
    check(type(s["lineage"]) is tuple and len(s["lineage"])<=1+r.width*r.rounds,"invalid lineage")
    r.records=deque(s["records"],maxlen=128)
    r.lineage=s["lineage"]
    return r


def book_state(b):
    return {"train":b.train,"confirmation":b.confirmation,"ttl":b.ttl,
            "capacity":b.capacity,"alpha":b.alpha,"contexts":b.contexts,
            "results":b.results,"completed":b.completed,"proposals":b.proposals,
            "records":list(b.records)}


def book_load(s):
    b=CausalBook(train=s["train"],confirmation=s["confirmation"],ttl=s["ttl"],
                 capacity=s["capacity"],alpha=s["alpha"])
    b.completed=counter(s["completed"])
    b.proposals=counter(s["proposals"])
    check(b.completed<=b.proposals,"invalid causal totals")
    check(type(s["contexts"]) is dict and len(s["contexts"])<=b.capacity,"invalid causal contexts")
    for key,state in s["contexts"].items():
        check(type(key) is Percept and set(state)=={"train","confirmation","proposal"},"invalid context")
        train,hold,proposal=state["train"],state["confirmation"],state["proposal"]
        check(type(train) is list and type(hold) is list,"invalid causal blocks")
        check((proposal is None and len(train)<b.train and not hold) or
              (proposal is not None and len(train)==b.train and len(hold)<b.confirmation),"invalid causal phase")
        for a,reward in train+hold:
            check(a in key.actions,"invalid causal action")
            finite(reward,0,1)
        if proposal is not None:
            a,c,alpha=proposal
            check(a!=c and a in key.actions and c in key.actions and 0<alpha<1,"invalid causal proposal")
    check(type(s["results"]) is dict and set(s["results"])<=set(s["contexts"]),"invalid causal results")
    for key,result in s["results"].items():
        check(type(result) is Contrast and result.preferred!=result.other and
              result.preferred in key.actions and result.other in key.actions,"invalid contrast")
        finite(result.effect,-1,1)
        check(type(result.lower_bound) in (int,float) and math.isfinite(result.lower_bound),"invalid bound")
        flag(result.confirmed)
        counter(result.expires)
        check(len(result.counts)==2,"invalid contrast counts")
        for n in result.counts:
            integer(n,0,b.confirmation)
    check(type(s["records"]) is list and len(s["records"])<=256,"invalid causal ledger")
    b.contexts=s["contexts"]
    b.results=s["results"]
    b.records=deque(s["records"],maxlen=256)
    return b


def agent_state(a):
    check(type(a) is IntegratedAgent,"unsupported agent type")
    return {"causal":a.causal_enabled,"evolution":a.evolution_enabled,"probe_rate":a.probe_rate,
            "rng":a.rng.getstate(),"models":{v:core_state(a.models[v]) for v in VIEWS},
            "losses":a.losses,"counts":a.counts,"pending":a.pending,"active":a.active,
            "router":router_state(a.router),"book":book_state(a.book),"tick":a.tick,
            "signal":a.signal,"meta":a.meta,"overrides":a.overrides,"probes":a.probes}


def agent_load(s):
    a=IntegratedAgent(0,causal=flag(s["causal"]),evolution=flag(s["evolution"]),
                      probe_rate=finite(s["probe_rate"],0,1))
    rng_state(a.rng,s["rng"])
    check(tuple(s["models"])==VIEWS,"invalid view order")
    a.models={v:core_load(s["models"][v]) for v in VIEWS}
    a.active=flag(s["active"])
    a.tick=counter(s["tick"])
    a.signal=integer(s["signal"],0,1)
    a.probes=counter(s["probes"])
    a.overrides=counter(s["overrides"])
    a.pending=s["pending"]
    a.meta=s["meta"]
    check(set(s["losses"])==set(s["counts"])==set(VIEWS),"invalid view ledgers")
    a.losses={v:finite(s["losses"][v]) for v in VIEWS}
    a.counts={v:counter(s["counts"][v]) for v in VIEWS}
    a.router=router_load(s["router"])
    a.book=book_load(s["book"])
    check(a.router.enabled==a.evolution_enabled,"router flag mismatch")
    pending=a.pending is not None
    check(pending==(a.meta is not None) and (not pending or a.active),"invalid pending state")
    check(sum(a.counts.values())==a.tick+int(pending),"invalid decision total")
    check(a.probes+a.overrides<=a.tick+int(pending),"invalid action totals")
    for m in a.models.values():
        check(m.active==a.active and (m.pending is not None)==pending and m.steps==a.tick,
              "inconsistent model lifecycle")
    if pending:
        selected,predictions=a.pending
        check(selected in VIEWS and set(predictions)==set(VIEWS),"invalid predictions")
        check(set(a.meta)=={"randomized","causal_context","context","causal_action","signal","abstract","reward_predictions","reason"},"invalid metadata")
        check(a.meta["context"]==a.models["relational"].pending.observation and
              a.meta["causal_action"]==a.models["relational"].pending.action and
              a.meta["abstract"] in ("relational","compositional"),"invalid causal metadata")
        flag(a.meta["randomized"])
        flag(a.meta["causal_context"])
        integer(a.meta["signal"],0,1)
        check(set(a.meta["reward_predictions"])==set(VIEWS),"invalid reward predictions")
        for v in VIEWS:
            m=a.models[v]
            d=m.pending
            check(a.meta["reward_predictions"][v]==d.prediction and
                  predictions[v]==m._distribution(d.depth,m.trail,d.observation,d.action)[0],
                  "inconsistent prequential predictions")
    return a


def ecology_state(e):
    check(type(e) is CognitiveEcology,"unsupported ecology type")
    check(all(m.agent.active and m.agent.pending is None for m in e.members.values()),"ecology snapshot requires tick boundary")
    return {"seed":e.seed,"mode":e.mode,"config":e.config,"tick":e.tick,
            "next_id":e.next_id,"births":e.births,"deaths":e.deaths,"stock":e.stock,
            "members":[[m.id,m.parent,m.born,m.energy,agent_state(m.agent)]
                       for _,m in sorted(e.members.items())]}


def ecology_load(s):
    check(type(s["config"]) is Config and s["mode"] in MODES,"invalid ecology config")
    e=CognitiveEcology.__new__(CognitiveEcology)
    e.config=s["config"]
    e.mode=s["mode"]
    e.seed=integer(s["seed"],-(2**31),2**31-1)
    e.tick=integer(s["tick"],0,100000)
    c=e.config
    e.next_id=integer(s["next_id"],c.founders,32*100001)
    e.births=counter(s["births"])
    e.deaths=counter(s["deaths"])
    check(e.next_id==c.founders+e.births,"invalid identity ledger")
    check(type(s["stock"]) is list and len(s["stock"])==2,"invalid stock")
    e.stock=[integer(x,0,c.stock_capacity) for x in s["stock"]]
    check(type(s["members"]) is list and len(s["members"])<=c.capacity,"invalid population")
    e.members={}
    maximum=c.founders*c.initial_energy+2*c.stock_capacity+2*c.regeneration*e.tick
    for identity,parent,born,energy,agent in s["members"]:
        integer(identity,0,e.next_id-1)
        integer(born,0,e.tick)
        check(identity not in e.members,"duplicate identity")
        if identity<c.founders:
            check(parent is None and born==0,"invalid founder")
        else:
            integer(parent,0,identity-1)
            check(born>0,"invalid offspring")
        a=agent_load(agent)
        check(a.active and a.pending is None,"invalid ecology agent phase")
        e.members[identity]=Member(identity,parent,born,integer(energy,1,maximum),a)
    check(len(e.members)==e.next_id-e.deaths and e.total_energy()<=maximum,"invalid accounting")
    return e


class ActiveSession:
    """A serializable runner for registered structured worlds.

    A pending action can be checkpointed before world.step. The environment
    step and cognitive observation are one atomic API operation here.
    """
    def __init__(self,agent,world):
        check(type(world) in (RelationalChoice,RelationalSequence,SoloWorld),"unsupported world")
        check(type(agent) is IntegratedAgent and not agent.active,"invalid initial agent")
        self.agent,self.world=agent,world
        agent.begin()
        self.scene=world.reset()
        self.handle=None

    def decide(self):
        check(self.handle is None,"action already pending")
        self.handle,d=self.agent.choose(self.scene)
        return self.handle,d

    def commit(self):
        check(self.handle is not None,"no pending action")
        h=self.handle
        reward,nxt=self.world.step(h)
        record=self.agent.observe(reward,nxt)
        self.scene=self.world.reset() if nxt is None else nxt
        self.handle=None
        return h,reward,record

    def advance(self,n):
        integer(n,1,1000000)
        rows=[]
        for _ in range(n):
            if self.handle is None:
                self.decide()
            rows.append(self.commit())
        return tuple(rows)


def world_state(w):
    if type(w) is RelationalChoice:
        return {"kind":"choice","rng":w.rng.getstate(),"variant":w.variant,
                "switch_at":w.switch_at,"null":w.null,"tick":w.tick,"current":w.current}
    if type(w) is RelationalSequence:
        return {"kind":"sequence","rng":w.rng.getstate(),"phase":w.phase,
                "target":w.target,"first":w.first}
    if type(w) is SoloWorld:
        return {"kind":"solo","rng":w.rng.getstate(),"cue":w.cue}
    raise ValueError("unsupported world")


def world_load(s):
    if s["kind"]=="choice":
        switch=s["switch_at"]
        if switch is not None:
            integer(switch,0,MAX_COUNTER)
        w=RelationalChoice(0,variant=s["variant"],switch_at=switch,null=flag(s["null"]))
        w.tick=counter(s["tick"])
        w.current=s["current"]
        check(type(w.current) is tuple and len(w.current)==2 and set(w.current)==set(w.handles),"invalid current handles")
    elif s["kind"]=="sequence":
        w=RelationalSequence(0)
        w.phase=integer(s["phase"],0,1)
        w.target=integer(s["target"],0,1)
        w.first=s["first"]
        if w.phase:
            integer(w.first,0,1)
        else:
            check(w.first is None,"invalid initial sequence")
    elif s["kind"]=="solo":
        w=SoloWorld(0)
        w.cue=integer(s["cue"],0,1)
    else:
        raise ValueError("unknown world kind")
    rng_state(w.rng,s["rng"])
    return w


def session_state(s):
    return {"agent":agent_state(s.agent),"world":world_state(s.world),"scene":s.scene,"handle":s.handle}


def session_load(s):
    a=agent_load(s["agent"])
    w=world_load(s["world"])
    scene=s["scene"]
    h=s["handle"]
    check(type(scene) is Scene and a.active and (h is not None)==(a.pending is not None),"invalid session boundary")
    if type(w) is RelationalSequence:
        check(scene==w.scene(),"sequence scene mismatch")
    elif type(w) is SoloWorld:
        from .ecology import choice_scene
        check(scene==choice_scene(w.cue),"solo scene mismatch")
    else:
        check(scene.entities==tuple(sorted(w.objects)) and {x.handle for x in scene.actions}==set(w.current),"choice scene mismatch")
        # Validate observable links to the simulator's current action mapping.
        linked=[f[1] for f in scene.facts if f[0]=="linked" and len(f)==3]
        other=[f[1] for f in scene.facts if f[0]=="other" and len(f)==2]
        check(len(linked)==len(other)==1 and
              {x.handle:x.arguments for x in scene.actions}==
              {w.current[0]:(linked[0],),w.current[1]:(other[0],)},"choice mapping mismatch")
    if h is not None:
        check(h in {x.handle for x in scene.actions},"invalid pending handle")
    for v,m in a.models.items():
        obs,pairs=encode(scene,v)
        check(m.expected is None or m.expected==obs,"session observation mismatch")
        if h is not None:
            check(m.pending.observation==obs and m.pending.action==dict(pairs)[h],"session action mismatch")
    obj=ActiveSession.__new__(ActiveSession)
    obj.agent,obj.world,obj.scene,obj.handle=a,w,scene,h
    return obj


def dump(obj):
    if type(obj) is IntegratedAgent:
        kind,state="agent",agent_state(obj)
    elif type(obj) is CognitiveEcology:
        kind,state="ecology",ecology_state(obj)
    elif type(obj) is ActiveSession:
        kind,state="session",session_state(obj)
    else:
        raise ValueError("unsupported snapshot type")
    p={"schema":1,"kind":kind,"state":pack(state)}
    data=canonical({"payload":p,"sha256":hashlib.sha256(canonical(p)).hexdigest()})
    check(len(data)<=MAX_BYTES,"snapshot exceeds size limit")
    return data


def load(data):
    check(type(data) is bytes and len(data)<=MAX_BYTES,"invalid snapshot size/type")
    try:
        envelope=json.loads(data,object_pairs_hook=_unique_pairs)
        p=envelope["payload"]
        check(type(p["schema"]) is int and p["schema"]==1,"unsupported schema")
        check(hmac.compare_digest(envelope["sha256"],hashlib.sha256(canonical(p)).hexdigest()),"checksum mismatch")
        loaders={"agent":agent_load,"ecology":ecology_load,"session":session_load}
        obj=loaders[p["kind"]](unpack(p["state"]))
        check(dump(obj)==canonical(envelope),"noncanonical or inconsistent snapshot")
        return obj
    except (KeyError,TypeError,IndexError,AttributeError,OverflowError,RecursionError) as exc:
        raise ValueError("malformed snapshot") from exc


def save(obj,path):
    target=Path(path)
    data=dump(obj)
    fd,tmp=tempfile.mkstemp(prefix=".sentinel-",dir=target.parent)
    try:
        with os.fdopen(fd,"wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp,target)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def restore(path):
    with open(path,"rb") as stream:
        return load(stream.read(MAX_BYTES+1))
