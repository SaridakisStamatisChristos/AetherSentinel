"""Adaptation, matched controls and checkpoint/replay experiments."""
import argparse
import hashlib
import json
from statistics import mean
from .adaptation import AdaptiveOrganism, ChangingWorld, Session
from .checkpoint import dump, load
from .organism import Organism, summarize


def run(seed, pre=800, post=1200, *, null=False):
    if pre < 2 or post < 2:
        raise ValueError("invalid phase lengths")
    result = {}
    for name, cls in (("adaptive",AdaptiveOrganism),("cumulative",Organism)):
        a = cls(seed+500009)
        s = Session(ChangingWorld(seed,switch_at=pre,null=null),a)
        before = s.advance(pre)
        after = s.advance(post)
        result[name] = {"before":summarize(before[pre//2:]),
                        "early_after":summarize(after[:post//2]),
                        "late_after":summarize(after[post//2:])}
    s = Session(ChangingWorld(seed,switch_at=pre,null=null),AdaptiveOrganism(seed+500009))
    s.advance(pre)
    snapshot = dump(s)
    copy = load(snapshot)
    equal = s.advance(post) == copy.advance(post) and dump(s) == dump(copy)
    result["replay"] = {"exact":equal,"snapshot_bytes":len(snapshot),
                        "sha256":hashlib.sha256(snapshot).hexdigest()}
    return result


def experiment(seeds=12, pre=800, post=1200, seed_offset=0):
    if seeds < 1:
        raise ValueError("positive seed count required")
    rows = [{"seed":s,"structured":run(s,pre,post),"null":run(s,pre,post,null=True)}
            for s in range(seed_offset,seed_offset+seeds)]
    summary = {}
    for c in ("structured","null"):
        summary[c] = {
            "all_replays_exact":all(r[c]["replay"]["exact"] for r in rows),
            "late_reward_advantage":mean(r[c]["adaptive"]["late_after"]["reward_rate"]-
                                         r[c]["cumulative"]["late_after"]["reward_rate"] for r in rows),
            "adaptive_late_reward":mean(r[c]["adaptive"]["late_after"]["reward_rate"] for r in rows),
            "cumulative_late_reward":mean(r[c]["cumulative"]["late_after"]["reward_rate"] for r in rows)}
    return {"seeds":seeds,"seed_offset":seed_offset,"pre":pre,"post":post,"rows":rows,"summary":summary}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds",type=int,default=12)
    p.add_argument("--pre",type=int,default=800)
    p.add_argument("--post",type=int,default=1200)
    p.add_argument("--seed-offset",type=int,default=0)
    a = p.parse_args()
    print(json.dumps(experiment(a.seeds,a.pre,a.post,a.seed_offset),sort_keys=True,allow_nan=False))
