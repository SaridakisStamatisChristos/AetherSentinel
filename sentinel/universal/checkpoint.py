"""Portable agent-only snapshots at cross-world boundaries."""
import hashlib
import hmac
import json
from ..checkpoint import canonical, _rng, _unique_pairs
from .interface import Percept, Outcome
from .memory import Event
from .agent import CognitiveAgent

MAX_BYTES=16*1024*1024


def _percept(p):
    return [p.symbol,list(p.actions)]


def _read_percept(p):
    return Percept(p[0],tuple(p[1]))


def dump_agent(a):
    if type(a) is not CognitiveAgent or a.active:
        raise ValueError("checkpoint requires a closed world boundary")
    payload={"schema":2,"capacity":a.bank.capacity,"local_capacity":a.local_capacity,
             "horizon":a.horizon,"exploration":a.exploration,"transfer":a.transfer,
             "random_policy":a.random_policy,"steps":a.steps,"plan_expansions":a.plan_expansions,"rng":a.rng.getstate(),
             "events":[[[[_percept(p),action] for p,action in e.trail],
                        _percept(e.observation),e.action,e.outcome.reward,
                        _percept(e.outcome.next) if e.outcome.next is not None else None]
                       for e in a.bank.events]}
    data=canonical({"payload":payload,"sha256":hashlib.sha256(canonical(payload)).hexdigest()})
    if len(data)>MAX_BYTES:
        raise ValueError("checkpoint exceeds bound")
    return data


def load_agent(data):
    if type(data) is not bytes or len(data)>MAX_BYTES:
        raise ValueError("invalid checkpoint size/type")
    try:
        envelope=json.loads(data,object_pairs_hook=_unique_pairs)
        p=envelope["payload"]
        if not hmac.compare_digest(envelope["sha256"],hashlib.sha256(canonical(p)).hexdigest()):
            raise ValueError("checksum mismatch")
        if type(p["schema"]) is not int or p["schema"]!=2:
            raise ValueError("invalid schema")
        a=CognitiveAgent(0,capacity=p["capacity"],local_capacity=p["local_capacity"],
                         horizon=p["horizon"],exploration=p["exploration"],
                         transfer=p["transfer"],random_policy=p["random_policy"])
        if type(p["steps"]) is not int or p["steps"]<0 or len(p["events"])>a.bank.capacity:
            raise ValueError("invalid history length")
        if len(p["events"])>p["steps"] or (not a.transfer and p["events"]):
            raise ValueError("inconsistent history")
        if type(p["plan_expansions"]) is not int or p["plan_expansions"]<0:
            raise ValueError("invalid planning count")
        a.plan_expansions=p["plan_expansions"]
        a.steps=p["steps"]
        a.rng.setstate(_rng(p["rng"]))
        for trail,obs,action,reward,nxt in p["events"]:
            history=tuple((_read_percept(x),y) for x,y in trail)
            a.bank.store(Event(history,_read_percept(obs),action,
                               Outcome(reward,_read_percept(nxt) if nxt is not None else None)))
        if dump_agent(a)!=canonical(envelope):
            raise ValueError("noncanonical or inconsistent checkpoint")
        return a
    except (KeyError,TypeError,IndexError,AttributeError,OverflowError,RecursionError) as exc:
        raise ValueError("malformed checkpoint") from exc
