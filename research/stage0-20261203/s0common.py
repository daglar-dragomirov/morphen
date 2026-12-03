"""MORPHEN Stage 0 (2026-12-03) - shared code for the free replays S-1..S-7.

Inputs (data/, extracted read-only on the server by data/extract/*.py, no model call):
  tc_items.jsonl / tc_cells.json   TEST-C, 21 cells, every form per item (1.1 forms, 1.2 forms, rigid_hi), rule outcomes
  tb_items.jsonl / tb_cells.json   TEST-B, 15 cells, 1.1 forms
  pf11_items.jsonl (+ pf11lb)      complete 1.1-form selection rows (PARETO, FIT; DEV where saved)
  pf12_items.jsonl (+ pf12lb)      weighted 1.2 screen rows (stratified; w = inverse sampling fraction), rigid_hi of S1
The extracted per-cell arms reproduce the registered TEST-C and TEST-B cell means exactly (check in README).
"""
from __future__ import annotations

import json
import math
import os
import random
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
SHARED = {"aime"}          # TEST-C: AIME 2026 items are shared by the three cells
B_REG, SEED_TC, SEED_TB = 10000, 23, 11   # registered bootstrap (PREREG-TESTC section 4; TEST-B seed 11)
ALPHA = 0.05
FRACS = (0.25, 0.5, 0.75)
BENCH7 = ["aime", "natplan", "hover", "toolhop", "bird", "gpqa", "ifbench"]


def jl(name):
    p = os.path.join(DATA, name)
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()] if os.path.exists(p) else []


def js(name):
    return json.load(open(os.path.join(DATA, name), encoding="utf-8"))


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def by_cell(rows):
    out = defaultdict(list)
    for r in rows:
        out[r["cell"]].append(r)
    return dict(out)


# ------------------------------------------------------------------ certified (betting) test, as r2_switch.py
def cert(xs, delta, alpha=ALPHA):
    """Betting test of H0: E[d] <= -delta for d in [-1, 1]; (certified?, first crossing). Ville: P_H0(ever) <= alpha."""
    lmax = 1.0 / (1.0 - delta)
    ks = [1.0] * len(FRACS)
    for t, d in enumerate(xs, 1):
        x = d + delta
        for j, fr in enumerate(FRACS):
            ks[j] *= max(0.0, 1.0 + fr * lmax * x)
        if sum(ks) / len(ks) >= 1.0 / alpha:
            return True, t
    return False, None


def cluster_means(rows, key, val):
    """AIME selection items can repeat (uid problem:rep): one cluster mean per problem, as the analysis specifies."""
    g = defaultdict(list)
    for r in rows:
        g[key(r)].append(val(r))
    return [sum(v) / len(v) for v in g.values()]


def aime_cluster(r):
    """= rider4d.peachtrees_v1.cluster: only AIME 'aime25:<problem>:<rep>' uids repeat (P+F uids 'aime:<i>' are unique)."""
    u = r["u"]
    return u.rsplit(":", 1)[0] if u.startswith("aime25:") else u


def cert_decision(ds_values, delta, seed, orders=200):
    """Primary decision: one pre-fixed random order (seed). Also P(certified) over `orders` random orders."""
    rng = random.Random(seed)
    xs = ds_values[:]
    rng.shuffle(xs)
    primary = cert(xs, delta)[0]
    rng2 = random.Random(seed + 1)
    hit = 0
    for _ in range(orders):
        ys = ds_values[:]
        rng2.shuffle(ys)
        hit += cert(ys, delta)[0]
    return primary, hit / orders


def weighted_resample(vals, w, seed, n=None):
    """i.i.d. draw from the stratified sample's population estimate (probability proportional to w)."""
    rng = random.Random(seed)
    n = n or len(vals)
    tot = sum(w)
    cum, s = [], 0.0
    for x in w:
        s += x
        cum.append(s / tot)
    out = []
    import bisect
    for _ in range(n):
        out.append(vals[min(len(vals) - 1, bisect.bisect_left(cum, rng.random()))])
    return out


# ------------------------------------------------------------------ weighted mean / se (scripts/v12_gate.py stats)
def wstats(d, w=None):
    w = w or [1.0] * len(d)
    sw = sum(w)
    m = sum(wi * x for wi, x in zip(w, d)) / sw
    var = sum(wi * wi * (x - m) ** 2 for wi, x in zip(w, d)) / (sw * sw) * len(d) / max(len(d) - 1, 1)
    return 100 * m, 100 * math.sqrt(var), len(d)


def mse(xs):
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, 0.0
    return m, math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1) / n)


# ------------------------------------------------------------------ registered bootstrap (tribes_testc_v12.endpoint)
def endpoint(cells, f_a, f_b=None, select=None, B=B_REG, seed=SEED_TC, shared=SHARED):
    """cells: {key: [rows]}; f_a(row) - f_b(row) per item. Mean over the selected cells of the cell mean; items drawn with
    replacement within each cell (split benchmarks) or within the benchmark for shared items (AIME 2026)."""
    keys = [k for k in cells if select is None or select(k)]
    if not keys:
        return None
    diff = {k: {r["u"]: f_a(r) - (f_b(r) if f_b else 0.0) for r in cells[k]} for k in keys}
    point = mean(mean(diff[k].values()) for k in keys)
    groups = defaultdict(list)
    for k in keys:
        ds = k.split(":")[1]
        groups[ds if ds in shared else k].append(k)
    uids = {g: sorted({u for k in v for u in diff[k]}) for g, v in groups.items()}
    rng = random.Random(seed)
    draws = []
    for _ in range(B):
        tot = 0.0
        for g, v in groups.items():
            us = uids[g]
            smp = [us[rng.randrange(len(us))] for _ in us]
            for k in v:
                d = diff[k]
                tot += sum(d[u] for u in smp) / len(smp)
        draws.append(tot / len(keys))
    draws.sort()
    lo, hi = draws[int(0.025 * B)], draws[min(B - 1, int(0.975 * B))]
    return {"cells": len(keys), "mean_pp": round(100 * point, 2), "ci95_pp": [round(100 * lo, 2), round(100 * hi, 2)]}


def fmt_ep(e):
    return f"{e['mean_pp']:+.2f} [{e['ci95_pp'][0]:+.2f}, {e['ci95_pp'][1]:+.2f}]" if e else "n/a"


# ------------------------------------------------------------------ dollars per item (worker-summary usd_per_item_marginal)
def usd_arm(r, cellinfo, arm, lite_with_program=False):
    """Dollars of one item under an arm, from the cell's measured marginal dollars per item and form (cell means).
    The worker's marginal dollars of a form = the spend during that form's evaluation / n, so a reviewer's marginal
    includes its own draft call (fieldsuite_worker_v95.py, usd_now() around each form). Execution as in the package
    (src/morphen/core.py): `lite` runs the reviewer only (its draft is the program's output); `full` runs program +
    reviewer and the agent only when they disagree (exact answer key, both alive); HoVer's merge runs all three forms;
    a switched-off cell runs the program. lite_with_program=True also bills the program form in `lite` (as evaluated)."""
    c = cellinfo["usd"]
    ds = cellinfo["ds"]
    if arm == "prog":
        return c["rigid"]
    if arm == "ctrl":
        return c["rigid_hi"]
    tag = {"v11": "", "v12": "_v12"}[arm]
    use = cellinfo["use11"] if arm == "v11" else cellinfo["use12"]
    mode = cellinfo["m11"] if arm == "v11" else cellinfo["m12"]
    if not use:
        return c["rigid"]
    base = c["rigid"] + c["assembled" + tag]
    if ds == "hover":
        return base + c["liquid" + tag]
    if mode == "lite":
        return base if lite_with_program else c["assembled" + tag]
    agree = r["ag_rig_asm11"] if arm == "v11" else r["ag_rig_asm12"]
    return base + (0.0 if agree else c["liquid" + tag])


def dump(obj, name):
    with open(os.path.join(HERE, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=str)
