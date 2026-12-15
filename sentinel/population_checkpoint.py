"""Canonical bounded JSON population checkpoints at epoch boundaries."""
import hashlib
import hmac
import json
import math
from .checkpoint import canonical, _rng, _unique_pairs
from .evolution import Genome
from .integration import Episode
from .population import Population

MAX_BYTES=8*1024*1024


def dump_population(p):
    data={"schema":1,"seed":p.seed,"size":p.size,"switch_epoch":p.switch_epoch,
          "mode":p.mode,"null":p.null,"epoch":p.epoch,
          "members":[{"nodes":m.genome.nodes,"sender":m.sender.logits,
                      "receiver":m.receiver.logits,"sender_rng":m.sender.rng.getstate(),
                      "receiver_rng":m.receiver.rng.getstate(),
                      "memory":[[r.token,r.first,r.bit,r.second,r.reward] for r in m.memory]}
                     for m in p.members]}
    encoded=canonical({"payload":data,"sha256":hashlib.sha256(canonical(data)).hexdigest()})
    if len(encoded)>MAX_BYTES:
        raise ValueError("checkpoint too large")
    return encoded


def load_population(data):
    if not isinstance(data,bytes) or len(data)>MAX_BYTES:
        raise ValueError("invalid checkpoint size/type")
    try:
        envelope=json.loads(data,object_pairs_hook=_unique_pairs)
        p=envelope["payload"]
        if not hmac.compare_digest(envelope["sha256"],hashlib.sha256(canonical(p)).hexdigest()):
            raise ValueError("checksum mismatch")
        if type(p["schema"]) is not int or p["schema"]!=1:
            raise ValueError("unsupported schema")
        pop=Population(p["seed"],members=len(p["members"]),size=p["size"],
                       switch_epoch=p["switch_epoch"],mode=p["mode"],null=p["null"])
        if type(p["epoch"]) is not int or not 0<=p["epoch"]<=10000:
            raise ValueError("invalid epoch")
        pop.epoch=p["epoch"]
        for m,row in zip(pop.members,p["members"]):
            if not 1<=len(row["nodes"])<=6 or any(type(x) is not int for n in row["nodes"] for x in n):
                raise ValueError("invalid genome")
            m.genome=Genome(tuple(tuple(n) for n in row["nodes"]))
            for name,policy in (("sender",m.sender),("receiver",m.receiver)):
                logits=row[name]
                if len(logits)!=2 or any(type(x) not in (float,int) or not math.isfinite(x)
                                         or not -5<=x<=5 for x in logits):
                    raise ValueError("invalid logits")
                policy.logits=list(logits)
                policy.rng.setstate(_rng(row[name+"_rng"]))
            if len(row["memory"])>512:
                raise ValueError("memory exceeds capacity")
            for token,a,bit,b,r in row["memory"]:
                if token not in {"obs-%02x"%i for i in range(pop.size)} or any(type(x) is not int or x not in (0,1)
                                                                              for x in (a,bit,b,r)):
                    raise ValueError("invalid memory")
                m.remember(Episode(token,a,bit,b,r))
        if dump_population(pop)!=canonical(envelope):
            raise ValueError("inconsistent checkpoint")
        return pop
    except (KeyError,TypeError,IndexError,AttributeError,OverflowError,RecursionError) as exc:
        raise ValueError("malformed checkpoint") from exc
