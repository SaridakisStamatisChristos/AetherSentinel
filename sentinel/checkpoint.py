"""Versioned JSON snapshots of a bounded adaptive session; no executable data."""
from dataclasses import asdict
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import tempfile
from .adaptation import AdaptiveOrganism, ChangingWorld, Session
from .core import Experience, Observation
from .planning import Transition

MAX_BYTES = 8 * 1024 * 1024
SCHEMA = 1


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _int(x, low, high):
    if type(x) is not int or not low <= x <= high:
        raise ValueError("integer outside schema bounds")
    return x


def _rng(state):
    if not isinstance(state, (tuple,list)) or len(state) != 3:
        raise ValueError("invalid RNG state")
    version, vector, cached = state
    if version != 3 or len(vector) != 625:
        raise ValueError("unsupported RNG state")
    if cached is not None and (type(cached) not in (int,float) or not math.isfinite(cached)):
        raise ValueError("invalid RNG cache")
    return (3, tuple(_int(x,0,2**32-1) for x in vector[:-1]) +
            (_int(vector[-1],0,624),), cached)


def dump(session):
    w, a = session.world, session.organism
    if type(w) is not ChangingWorld or type(a) is not AdaptiveOrganism:
        raise ValueError("unsupported session type")
    payload = {
        "schema": SCHEMA,
        "world": {"seed": w.seed, "size": len(w._labels), "switch_at": w.switch_at,
                  "null": w.null, "tick": w.tick, "position": w._i,
                  "rng": w._rng.getstate()},
        "agent": {"capacity": a.memory.capacity, "horizon": a.horizon,
                  "curiosity": a.curiosity, "window": a.model.window,
                  "rng": a.rng.getstate(), "states": sorted(a._states),
                  "memory": [[e.observation.cue,e.action,e.reward] for e in a.memory._events],
                  "transitions": [[s,k,list(a.model.history[s,k])] for s,k in sorted(a.model.history)]},
        "state": session.state,
    }
    encoded = canonical(payload)
    result = canonical({"payload":payload,"sha256":hashlib.sha256(encoded).hexdigest()})
    if len(result) > MAX_BYTES:
        raise ValueError("snapshot exceeds size limit")
    return result


def _unique_pairs(pairs):
    result = {}
    for key,value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def load(data):
    if not isinstance(data,bytes) or len(data) > MAX_BYTES:
        raise ValueError("invalid snapshot size/type")
    try:
        envelope = json.loads(data,object_pairs_hook=_unique_pairs)
        p = envelope["payload"]
        digest = hashlib.sha256(canonical(p)).hexdigest()
        if not hmac.compare_digest(digest,envelope["sha256"]):
            raise ValueError("snapshot checksum mismatch")
        if type(p["schema"]) is not int or p["schema"] != SCHEMA:
            raise ValueError("unsupported snapshot schema")
        wd, ad = p["world"], p["agent"]
        size = _int(wd["size"],3,32)
        seed = _int(wd["seed"],-2**63,2**63-1)
        switch = _int(wd["switch_at"],1,2**63-1)
        tick = _int(wd["tick"],0,2**63-1)
        if type(wd["null"]) is not bool:
            raise ValueError("invalid world flag")
        w = ChangingWorld(seed,size=size,switch_at=switch,null=wd["null"])
        a = AdaptiveOrganism(0,capacity=_int(ad["capacity"],1,65536),
                             horizon=_int(ad["horizon"],1,64),
                             window=_int(ad["window"],1,4096),
                             curiosity=ad["curiosity"])
        session = Session(w,a)
        w.tick = tick
        if tick > switch:
            w._right = [1-x for x in w._right]
        w._i = _int(wd["position"],0,size-2)
        w._rng.setstate(_rng(wd["rng"]))
        a.rng.setstate(_rng(ad["rng"]))
        session.state = _int(p["state"],0,size-1)
        if session.state != w._labels[w._i]:
            raise ValueError("inconsistent observation")
        a._states = {_int(s,0,size-1) for s in ad["states"]}
        if len(ad["memory"]) > a.memory.capacity:
            raise ValueError("memory exceeds capacity")
        for s,k,r in ad["memory"]:
            a.memory.store(Experience(Observation(_int(s,0,size-1)),_int(k,0,1),_int(r,0,1)))
        seen = set()
        for s,k,events in ad["transitions"]:
            _int(s,0,size-1)
            _int(k,0,1)
            if (s,k) in seen or not 1 <= len(events) <= a.model.window:
                raise ValueError("invalid transition history")
            seen.add((s,k))
            for nxt,r,done in events:
                _int(nxt,0,size-1)
                _int(r,0,1)
                if type(done) is not bool or done != bool(r):
                    raise ValueError("invalid terminal flag")
                a.model.learn(Transition(s,k,nxt,r,done))
        if dump(session) != canonical(envelope):
            raise ValueError("noncanonical or inconsistent payload")
        return session
    except (KeyError,TypeError,IndexError,AttributeError,OverflowError,RecursionError) as exc:
        raise ValueError("malformed snapshot") from exc


def save(session,path):
    """Atomic replacement within the destination filesystem."""
    target = Path(path)
    data = dump(session)
    fd,name = tempfile.mkstemp(prefix=".sentinel-",dir=target.parent)
    try:
        with os.fdopen(fd,"wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name,target)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def restore(path):
    with open(path,"rb") as stream:
        return load(stream.read(MAX_BYTES+1))
