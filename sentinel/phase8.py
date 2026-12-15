"""Continual population experiment; all outcomes and negative controls retained."""
import argparse
import hashlib
import json
from statistics import mean
from .population import Population, MODES
from .population_checkpoint import dump_population, load_population


def run(seed,*,epochs=4,null=False,members=4,size=8):
    if epochs<3:
        raise ValueError("need at least three epochs")
    results={}
    for mode in MODES:
        p=Population(seed,members=members,size=size,switch_epoch=epochs//2,mode=mode,null=null)
        rows=[p.advance() for _ in range(epochs//2)]
        snapshot=dump_population(p)
        restored=load_population(snapshot)
        later=[]
        exact=True
        for _ in range(epochs-epochs//2):
            row=p.advance()
            other=restored.advance()
            exact=exact and row==other
            later.append(row)
        exact=exact and dump_population(p)==dump_population(restored)
        results[mode]={"epochs":rows+later,"exact_replay":exact,
                       "snapshot_sha256":hashlib.sha256(snapshot).hexdigest(),
                       "snapshot_bytes":len(snapshot)}
    return results


def experiment(seeds=4,seed_offset=0):
    if seeds<1:
        raise ValueError("positive seeds required")
    rows=[{"seed":s,"structured":run(s),"null":run(s,null=True)}
          for s in range(seed_offset,seed_offset+seeds)]
    summary={c:{mode:{"last_reward":mean(r[c][mode]["epochs"][-1]["reward"] for r in rows),
                       "last_social_intact":mean(r[c][mode]["epochs"][-1]["social"]["intact"] for r in rows),
                       "last_social_randomized":mean(r[c][mode]["epochs"][-1]["social"]["randomized"] for r in rows),
                       "all_replays_exact":all(r[c][mode]["exact_replay"] for r in rows)}
                for mode in MODES} for c in ("structured","null")}
    return {"seeds":seeds,"seed_offset":seed_offset,"rows":rows,"summary":summary}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",type=int,default=4)
    p.add_argument("--seed-offset",type=int,default=0)
    a=p.parse_args()
    print(json.dumps(experiment(a.seeds,a.seed_offset),sort_keys=True,allow_nan=False))
