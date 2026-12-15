"""Bounded canonical snapshots of complete ecology state between ticks."""
from dataclasses import asdict
import hashlib
import hmac
import json

from .checkpoint import canonical, _unique_pairs
from .ecology import Config, Ecology, Individual, integer, MAX_TICKS
from .evolution import Genome

MAX_BYTES=8*1024*1024
MAX_ID=128*(MAX_TICKS+1)


def dump_ecology(e):
    p={"schema":1,"seed":e.seed,"mode":e.mode,"config":asdict(e.config),
       "tick":e.tick,"stock":e.stock,"next_id":e.next_id,
       "births":e.births,"deaths":e.deaths,
       "individuals":[{"id":i.id,"parent":i.parent,"energy":i.energy,
                       "born":i.born,"node":i.node,"nodes":i.genome.nodes,
                       "history":list(i.history)}
                      for _,i in sorted(e.individuals.items())]}
    data=canonical({"payload":p,"sha256":hashlib.sha256(canonical(p)).hexdigest()})
    if len(data)>MAX_BYTES:
        raise ValueError("checkpoint too large")
    return data


def load_ecology(data):
    if not isinstance(data,bytes) or len(data)>MAX_BYTES:
        raise ValueError("invalid checkpoint size/type")
    try:
        envelope=json.loads(data,object_pairs_hook=_unique_pairs)
        p=envelope["payload"]
        if not hmac.compare_digest(envelope["sha256"],hashlib.sha256(canonical(p)).hexdigest()):
            raise ValueError("checksum mismatch")
        if type(p["schema"]) is not int or p["schema"]!=1:
            raise ValueError("unsupported schema")
        e=Ecology(p["seed"],Config(**p["config"]),p["mode"])
        c=e.config
        e.tick=integer(p["tick"],0,MAX_TICKS)
        e.next_id=integer(p["next_id"],c.founders,MAX_ID)
        e.births=integer(p["births"],0,MAX_ID)
        e.deaths=integer(p["deaths"],0,MAX_ID)
        if len(p["stock"])!=2:
            raise ValueError("invalid stock")
        e.stock=[integer(x,0,c.stock_capacity) for x in p["stock"]]
        if len(p["individuals"])>c.capacity:
            raise ValueError("population exceeds capacity")
        e.individuals={}
        energy_bound=c.initial_energy*c.founders+2*c.stock_capacity+2*c.regeneration*e.tick
        for row in p["individuals"]:
            identity=integer(row["id"],0,e.next_id-1)
            parent=row["parent"]
            born=integer(row["born"],0,e.tick)
            if identity in e.individuals:
                raise ValueError("duplicate identity")
            if identity<c.founders:
                if parent is not None or born!=0:
                    raise ValueError("invalid founder")
            else:
                integer(parent,0,identity-1)
                if born==0:
                    raise ValueError("invalid birth time")
            nodes=row["nodes"]
            if not 1<=len(nodes)<=6 or any(len(n)!=4 or any(type(x) is not int for x in n) for n in nodes):
                raise ValueError("invalid genome")
            g=Genome(tuple(tuple(n) for n in nodes))
            i=Individual(identity,parent,g,integer(row["energy"],1,energy_bound),born,
                         integer(row["node"],0,len(g.nodes)-1))
            if len(row["history"])>48:
                raise ValueError("history exceeds capacity")
            for observation in row["history"]:
                if len(observation)!=3:
                    raise ValueError("invalid observation")
                i.history.append(tuple(integer(x,0,1) for x in observation))
            e.individuals[identity]=i
        if e.next_id!=c.founders+e.births or len(e.individuals)!=e.next_id-e.deaths:
            raise ValueError("inconsistent demographic accounting")
        if e.total_energy()>energy_bound:
            raise ValueError("inconsistent energy bound")
        if dump_ecology(e)!=canonical(envelope):
            raise ValueError("inconsistent checkpoint")
        return e
    except (KeyError,TypeError,IndexError,AttributeError,OverflowError,RecursionError) as exc:
        raise ValueError("malformed checkpoint") from exc
