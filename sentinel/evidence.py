"""Audit experiment bundles without executing their contents."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

EXPECTED = {
    "experiment.json", "phase2.json", "phase3.json", "phase4.json", "phase5.json",
    "phase6.json", "phase6-replication.json", "phase7.json", "phase7-replication.json",
    "phase8.json", "phase8-replication.json", "phase9.json", "phase9-replication.json",
}
MODES = ("adaptive", "uniform", "genome_only", "no_mutation")
CONDITIONS = ("structured", "null", "scarce")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_manifest(root):
    root = Path(root)
    manifest = json.loads((root / "evidence-sha256.json").read_text(encoding="utf-8"))
    require(isinstance(manifest, dict) and set(manifest) == EXPECTED, "unexpected manifest entries")
    data = {}
    for name in sorted(EXPECTED):
        raw = (root / name).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == manifest[name], "checksum mismatch: " + name)
        data[name] = json.loads(raw)
    return data


def verify_seeds(data, count, offset):
    require(data["seeds"] == count and data["seed_offset"] == offset, "incorrect seed metadata")
    require([r["seed"] for r in data["rows"]] == list(range(offset, offset+count)),
            "incorrect seed ledger")


def audit_ecology(data, offset):
    verify_seeds(data, 8, offset)
    require(data["steps"] == 200, "incorrect ecology length")
    checked = 0
    extinctions = {c:{m:0 for m in MODES} for c in CONDITIONS}
    for seed in data["rows"]:
        for condition in CONDITIONS:
            require(set(seed[condition]) == set(MODES), "missing ecology arm")
            for mode in MODES:
                run = seed[condition][mode]
                require(run["exact_replay"] is True, "replay failure")
                trace = run["trace"]
                require(len(trace) == data["steps"], "incomplete trace")
                living = set(range(4))
                ever = set(living)
                energy = 136
                births = deaths = 0
                for tick,row in enumerate(trace,1):
                    require(row["tick"] == tick, "tick discontinuity")
                    require(row["energy_before"] == energy, "energy discontinuity")
                    require(energy + row["regenerated"] - row["spent"] == row["energy_after"],
                            "energy imbalance")
                    require(all(type(s) is int and 0 <= s <= 48 for s in row["stock"])
                            and len(row["stock"]) == 2, "invalid stock")
                    action_ids = [x["id"] for x in row["actions"]]
                    require(len(action_ids) == len(living) and set(action_ids) == living,
                            "incorrect interaction schedule")
                    require(row["spent"] == sum(1+int(a["probe"]) for a in row["actions"]),
                            "incorrect metabolic expenditure")
                    dead = set(row["deaths"])
                    new = {x["id"] for x in row["births"]}
                    require(len(dead) == len(row["deaths"]) and dead <= living, "invalid deaths")
                    require(len(new) == len(row["births"]) and not new & ever, "invalid births")
                    require(all(x["parent"] in living-dead for x in row["births"]), "invalid parent")
                    living = (living-dead)|new
                    ever |= new
                    births += len(new)
                    deaths += len(dead)
                    require(row["population"] == len(living) <= 32, "population mismatch")
                    energy = row["energy_after"]
                total = run["total"]
                require(total["births"] == births and total["deaths"] == deaths
                        and total["final_population"] == len(living), "incorrect summary")
                require(total["extinct"] == (not living), "incorrect extinction status")
                extinctions[condition][mode] += int(not living)
                checked += 1
    for condition in CONDITIONS:
        for mode in MODES:
            require(data["summary"][condition][mode]["extinctions"] == extinctions[condition][mode],
                    "incorrect extinction aggregate")
    return {"runs":checked,"ticks":checked*data["steps"],"extinctions":extinctions}


def audit(root):
    data = verify_manifest(root)
    for phase, count, offset in ((6,12,10000),(7,12,20000),(8,4,30000),(9,8,40000)):
        verify_seeds(data[f"phase{phase}.json"],count,0)
        verify_seeds(data[f"phase{phase}-replication.json"],count,offset)
    for name in ("phase6.json","phase6-replication.json"):
        for row in data[name]["rows"]:
            for c in ("structured","null"):
                require(row[c]["replay"]["exact"] is True,"phase VI replay failure")
    for name in ("phase8.json","phase8-replication.json"):
        for row in data[name]["rows"]:
            for c in ("structured","null"):
                for run in row[c].values():
                    require(run["exact_replay"] is True,"phase VIII replay failure")
    return {"schema":1,"files_verified":len(data),
            "primary":audit_ecology(data["phase9.json"],0),
            "replication":audit_ecology(data["phase9-replication.json"],40000),
            "status":"passed",
            "scope":"checksum, seed, replay flag, ecological trace and extinction accounting; not external replication"}


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    a=p.parse_args()
    print(json.dumps(audit(a.directory),sort_keys=True,allow_nan=False))
