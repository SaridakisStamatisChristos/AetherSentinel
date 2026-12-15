"""Communication controls and integrated online cognitive lifecycle."""
import argparse
import json
from statistics import mean
from .social import train, evaluate, expected_success, convention
from .organism import Organism, lifetime, summarize
from .planning import ChainWorld


def social(seed, rounds=8000):
    a,b = train(seed,rounds)
    c,d = train(seed,rounds,disconnected=True)
    return {"convention":convention(a,b),
            "intact":expected_success(a,b),
            "randomized":expected_success(a,b,randomized=True),
            "disconnected_training":expected_success(c,d,randomized=True),
            "disconnected_reconnected":expected_success(c,d),
            "heldout":{mode:mean(x.reward for x in evaluate(a,b,seed+900001,channel=mode))
                       for mode in ("intact","randomized","flipped")}}


def individual(seed, steps=800, *, null=False):
    a = Organism(seed+400001)
    rows = lifetime(ChainWorld(seed,null=null),a,steps)
    tail = rows[steps//2:]
    return {"first_half":summarize(rows[:steps//2]),"second_half":summarize(tail),
            "memory_size":len(a.memory),"state_action_pairs":len(a.model.counts),
            "visited_states":len(a._states)}


def experiment(seeds=12, rounds=8000, steps=800):
    if seeds < 1 or rounds < 1 or steps < 2:
        raise ValueError("invalid experiment budget")
    rows = [{"seed":s,"social":social(s,rounds),"individual":individual(s,steps),
             "null":individual(s,steps,null=True)} for s in range(seeds)]
    summary = {"social":{key:mean(r["social"][key] for r in rows)
                         for key in ("intact","randomized","disconnected_training","disconnected_reconnected")},
               "lifecycle":{condition:{half:{key:mean(r[condition][half][key] for r in rows)
                                            for key in ("reward_rate","exploration_rate","reward_brier",
                                                        "prediction_coverage","confident_coverage")}
                                       for half in ("first_half","second_half")}
                            for condition in ("individual","null")}}
    return {"seeds":seeds,"rounds":rounds,"steps":steps,"rows":rows,"summary":summary}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds",type=int,default=12)
    p.add_argument("--rounds",type=int,default=8000)
    p.add_argument("--steps",type=int,default=800)
    a = p.parse_args()
    print(json.dumps(experiment(a.seeds,a.rounds,a.steps),sort_keys=True,allow_nan=False))
