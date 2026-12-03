"""MORPHEN Stage 1 analysis (fixed in section 4.2 of MORPHEN-FINAL-ANALYSIS-FABLE-20261203). No model call.
SC@3 = majority vote over the task's answer key (rider4d.peachtrees_v1.answer_key, the item rule's own key: AIME math
normal form, GPQA letter, NATURAL PLAN parsed plan) over the three new samples rigid_sc1..3; a dead sample (error / no
output / no key) does not vote; ties (no key with >= 2 votes) go to the first sample (the first alive one if sample 1
is dead). One sample = rigid_sc1. Per benchmark D = (1.2 - control on TEST-C) - (SC@3 - one sample), item-paired, mean
over the benchmark's cells; bootstrap 10,000 draws, seed 23, items within each cell (NATURAL PLAN, GPQA: own items per
cell) or within the benchmark (AIME 2026: items shared by the three cells), as the registered TEST-C endpoint.
"The layer's gain exceeds self-consistency at equal effort" holds on a benchmark iff the lower 95 % bound of D is > 0.
1.2 and control per item come from the registered TEST-C rows (/root/morphen-stage0/tc_items.jsonl, reproduced exactly).
Usage: analyze.py full|smoke   -> /root/morphen-stage1/result-<mode>.json"""
import importlib.util
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

MODE = sys.argv[1]
ROOT = Path("/root/morphen-stage1")
spec = importlib.util.spec_from_file_location("A", "/root/projects/rider-4d/scripts/tribes_testc_v12.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)
F = ["rigid_sc1", "rigid_sc2", "rigid_sc3"]
plan = json.loads((ROOT / f"contracts/{MODE}/plan.json").read_text())
tc = {}
for line in open("/root/morphen-stage0/tc_items.jsonl"):
    r = json.loads(line)
    tc[(r["cell"], r["u"])] = r
tci = json.load(open("/root/morphen-stage0/tc_cells.json"))


def load(p):
    return {json.loads(x)["uid"]: json.loads(x) for x in open(p, encoding="utf-8") if x.strip()}


def sc3(ds, rows, task):
    keys = []
    for f in F:
        r = rows[f]
        k = None
        if not A.dead(r):
            k = A.item_view(ds, {"rigid": r}, task if ds == "natplan" else None, None)["k"].get("rigid")
        keys.append(k)
    cnt = defaultdict(list)
    for i, k in enumerate(keys):
        if k is not None:
            cnt[k].append(i)
    best = max(cnt.values(), key=len) if cnt else []
    if len(best) >= 2:
        i = min(best)
    else:
        i = 0 if keys[0] is not None else next((j for j, k in enumerate(keys) if k is not None), 0)
    return float((rows[F[i]] or {}).get("score") or 0), keys, i


cells, info = {}, {}
for p in plan:
    name, ds, opt = p["cell"], p["ds"], p["opt"]
    w = ROOT / "runs" / MODE / name / "worker"
    if not all((w / f"eval-selu-DEV-{f}.jsonl").exists() for f in F):
        info[name] = {"status": "missing"}
        continue
    R = {f: load(w / f"eval-selu-DEV-{f}.jsonl") for f in F}
    its = A.items(ds, opt)
    key = f"{opt}:{ds}"
    rows = []
    for u in sorted(R["rigid_sc1"]):
        rr = {f: R[f].get(u) for f in F}
        s, keys, i = sc3(ds, rr, its[u])
        t = tc[(key, u)]
        v12 = t["r12"] if tci[key]["use12"] else t["sc"]["rigid"]
        rows.append({"u": u, "one": float((rr["rigid_sc1"] or {}).get("score") or 0), "sc3": s, "picked": i,
                     "agree": len({k for k in keys if k is not None}) < sum(k is not None for k in keys),
                     "dead": [int(A.dead(rr[f])) for f in F], "s": [float((rr[f] or {}).get("score") or 0) for f in F],
                     "keys": keys,
                     "v12": v12, "ctrl": t["sc"]["rigid_hi"], "prog": t["sc"]["rigid"]})
    cells[key] = rows
    s = json.loads((w / "worker-summary.json").read_text()) if (w / "worker-summary.json").exists() else {}
    sel = (s.get("rider_select_universal") or {}).get("DEV") or {}
    info[name] = {"status": "ok", "n": len(rows), "usd_per_item_marginal": sel.get("usd_per_item_marginal"),
                  "stock_usd": (s.get("stock_client") or {}).get("usd"), "complete": s.get("complete"),
                  "dead_rows": {f: sum(r["dead"][j] for r in rows) for j, f in enumerate(F)}}


def mean(x):
    x = list(x)
    return sum(x) / len(x) if x else float("nan")


def endpoint(keys, fn, B=10000, seed=23):
    diff = {k: {r["u"]: fn(r) for r in cells[k]} for k in keys}
    point = mean(mean(diff[k].values()) for k in keys)
    groups = defaultdict(list)
    for k in keys:
        ds = k.split(":")[1]
        groups[ds if ds == "aime" else k].append(k)
    uids = {g: sorted({u for k in v for u in diff[k]}) for g, v in groups.items()}
    rng = random.Random(seed)
    draws = []
    for _ in range(B):
        tot = 0.0
        for g, v in groups.items():
            us = uids[g]
            smp = [us[rng.randrange(len(us))] for _ in us]
            for k in v:
                tot += sum(diff[k][u] for u in smp if u in diff[k]) / max(1, sum(1 for u in smp if u in diff[k]))
        draws.append(tot / len(keys))
    draws.sort()
    return {"mean_pp": round(100 * point, 2), "ci95_pp": [round(100 * draws[int(0.025 * B)], 2),
                                                          round(100 * draws[min(B - 1, int(0.975 * B))], 2)]}


res = {"mode": MODE, "cells": info, "per_benchmark": {}}
for ds in ("aime", "natplan", "gpqa"):
    ks = [k for k in cells if k.endswith(":" + ds)]
    if not ks:
        continue
    out = {"cells": ks, "n_item_cells": sum(len(cells[k]) for k in ks)}
    for lab, fn in (("one", lambda r: r["one"]), ("sc3", lambda r: r["sc3"]), ("ctrl_testc", lambda r: r["ctrl"]),
                    ("v12_testc", lambda r: r["v12"]), ("prog_testc", lambda r: r["prog"])):
        out[lab + "_acc"] = round(100 * mean(mean(fn(r) for r in cells[k]) for k in ks), 2)
    out["sc3_minus_one"] = endpoint(ks, lambda r: r["sc3"] - r["one"])
    out["v12_minus_ctrl"] = endpoint(ks, lambda r: r["v12"] - r["ctrl"])
    out["D"] = endpoint(ks, lambda r: (r["v12"] - r["ctrl"]) - (r["sc3"] - r["one"]))
    out["sc3_minus_ctrl_testc"] = endpoint(ks, lambda r: r["sc3"] - r["ctrl"])
    out["claim_layer_gain_exceeds_sc"] = out["D"]["ci95_pp"][0] > 0
    res["per_benchmark"][ds] = out
    print(ds, json.dumps(out))
    if MODE == "smoke":
        for k in ks:
            for r in cells[k]:
                print("  ", k, r["u"], "keys", r["keys"], "scores", r["s"], "dead", r["dead"], "picked", r["picked"],
                      "-> one", r["one"], "sc3", r["sc3"], "| TEST-C v12", r["v12"], "ctrl", r["ctrl"])
for name, i in info.items():
    print(name, json.dumps(i))
(ROOT / f"result-{MODE}.json").write_text(json.dumps(res, indent=1))
