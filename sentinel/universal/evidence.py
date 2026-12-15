"""Audit cross-world experiment artifacts independently of the learner."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

FILES={"cross-world.json":0,"cross-world-replication.json":50000}
for phase in range(3,8):
    FILES[f"cross-world-u{phase}.json"]=0
    FILES[f"cross-world-u{phase}-replication.json"]=(phase+3)*10000


def require(ok,message):
    if not ok:
        raise ValueError(message)


def close(x,y):
    return type(x) in (float,int) and math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-12)


def check_trace(record):
    rows=record["rows"]
    require(bool(rows),"empty interaction trace")
    for x in rows:
        require(type(x["reward"]) in (int,float) and 0<=x["reward"]<=1 and
                type(x["prediction"]) in (int,float) and 0<=x["prediction"]<=1,
                "invalid reward/prediction")
    require(close(record["all"]["reward"],mean(x["reward"] for x in rows)),"reward summary mismatch")
    require(close(record["all"]["brier"],mean((x["reward"]-x["prediction"])**2 for x in rows)),
            "Brier summary mismatch")
    return len(rows)


def ecology(record,mode):
    living=set(range(4))
    ever=set(living)
    energy=168
    births=deaths=0
    for tick,row in enumerate(record["rows"],1):
        require(row["tick"]==tick and row["energy_before"]==energy,"ecology discontinuity")
        require(row["energy_before"]+row["regenerated"]-row["spent"]==row["energy_after"],"energy imbalance")
        require(len(row["stock"])==2 and all(type(x) is int and 0<=x<=60 for x in row["stock"]),"invalid stock")
        ids=[]
        for x in row["interactions"]:
            ids.extend(x["ids"])
            require(sum(x["allocations"])==x["harvest"],"invalid allocation")
            require(x["cost"]==(1 if x["kind"]=="solo" else 3),"invalid expenditure")
            if x["kind"]=="social" and mode=="randomized":
                require(x["received"]==x["noise"],"channel control violated")
            if mode=="solo":
                require(x["kind"]=="solo","solo control violated")
        require(len(ids)==len(living) and set(ids)==living,"invalid participation")
        require(sum(x["cost"] for x in row["interactions"])==row["spent"],"invalid cost total")
        dead=set(row["deaths"])
        new={b["id"] for b in row["births"]}
        require(len(dead)==len(row["deaths"]) and dead<=living and len(new)==len(row["births"]) and not new&ever,
                "invalid demographic events")
        require(all(b["parent"] in living-dead for b in row["births"]),"invalid ancestry")
        if mode=="no_inheritance":
            require(all(b["inherited_events"]==0 for b in row["births"]),"inheritance control violated")
        living=(living-dead)|new
        ever|=new
        births+=len(new)
        deaths+=len(dead)
        require(len(living)==row["population"]<=16,"invalid population")
        energy=row["energy_after"]
    require(record["all"]["births"]==births and record["all"]["deaths"]==deaths and
            record["all"]["population"]==len(living),"invalid demographic summary")
    return len(record["rows"])


def audit(root):
    root=Path(root)
    manifest=json.loads((root/"cross-world-sha256.json").read_bytes())
    require(set(manifest)==set(FILES),"invalid evidence manifest")
    counts={"files":0,"interaction_rows":0,"ecology_ticks":0,"recovery_cases":0}
    negatives={"null_confirmations":0,"hidden_rewards":[]}
    for name,offset in FILES.items():
        raw=(root/name).read_bytes()
        require(hashlib.sha256(raw).hexdigest()==manifest[name],"checksum mismatch: "+name)
        d=json.loads(raw)
        require(d["seeds"]==4 and d["seed_offset"]==offset and
                [r["seed"] for r in d["rows"]]==list(range(offset,offset+4)),"incorrect seed ledger")
        counts["files"]+=1
        if "-u" not in name:
            require(d["all_resumes_exact"] is True,"boundary replay failed")
            for row in d["rows"]:
                for arm in row["modes"].values():
                    require(arm["exact_resume"] is True,"boundary replay failed")
                    counts["recovery_cases"]+=1
        elif "-u6" in name:
            require(d["all_exact"] is True,"active recovery failed")
            for row in d["rows"]:
                for case in row["results"].values():
                    require(all(case[k] is True for k in ("roundtrip","trace_exact","state_exact")),"active recovery failed")
                    counts["recovery_cases"]+=1
        elif "-u5" in name:
            for row in d["rows"]:
                for condition in ("structured","null","scarce"):
                    for mode,record in row[condition].items():
                        counts["ecology_ticks"]+=ecology(record,mode)
        else:
            for row in d["rows"]:
                for mode,stages in row["arms"].items():
                    previous=0
                    # JSON is key-sorted; mixed stages are recovered by tick.
                    entries=sorted(stages.items(),key=lambda x:x[1].get("start_tick",0))
                    for world,record in entries:
                        counts["interaction_rows"]+=check_trace(record)
                        if "-u4" in name or "-u7" in name:
                            e=record["evidence"]
                            require(e["overrides"]==sum(x["reason"]=="causal_override" for x in record["rows"]),
                                    "override ledger mismatch")
                            if world=="null":
                                negatives["null_confirmations"]+=sum(c["confirmed"] for c in e["contrasts"])
                        if "-u7" in name:
                            require(record["start_tick"]==previous and
                                    record["end_tick"]==previous+len(record["rows"]) and
                                    set(record["model_steps"].values())=={record["end_tick"]},"cognitive continuity failed")
                            previous=record["end_tick"]
                            if world=="hidden":
                                negatives["hidden_rewards"].append(record["all"]["reward"])
                if "-u7" in name:
                    life=row["lifetime"]
                    require(life["same_object_on_entry"] is True and life["exact_replay"] is True and life["balanced"] is True,
                            "mixed lifetime failed")
                    require(life["exit_tick"]>=life["entry_tick"] and
                            life["final_tick"]==life["exit_tick"]+(120 if life["founder_survived"] else 0) and
                            (life["post_ecology"] is not None)==life["founder_survived"],"invalid lifetime continuation")
                    counts["recovery_cases"]+=1
    return {"schema":1,"status":"passed","counts":counts,"negative_controls":negatives,
            "scope":"integrity, trace summaries, lifecycle and recovery; no universal performance claim"}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    a=p.parse_args()
    print(json.dumps(audit(a.directory),sort_keys=True,allow_nan=False))
