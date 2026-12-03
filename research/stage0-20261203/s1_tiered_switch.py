"""S-1 (I1): tiered certified switch for MORPHEN 1.2, decided on selection data, outcomes on TEST-C (and TEST-B), plus a
mirror test on 1.2 rows.

Decision rule (fixed in advance, analysis section 4.1): "certified mode" enters the paper iff the tiered policy is within
1.0 pp of frozen 1.2 on the TEST-C mean AND no cell's 95 % lower bound is below -5 pp. Otherwise it is reported as an
optional mode with its price.

Policy per cell. Certified test = betting test of H0: E[d] <= -delta, alpha 0.05, delta 0.05, lambda in {.25,.5,.75}/(1-delta)
(r2_switch.py `cert`), d_i = score(item rule) - score(program) on the cell's PARETO + FIT rows; AIME repeats enter as one
cluster mean per problem. Certified -> the frozen 1.2 item rule (its mode); not certified -> the two-vote rule over the
1.2 forms (the vote when >= 2 alive forms agree, else the program; never OFF).

Interpretations fixed before computing (stated here, not changed afterwards):
 - Primary decision data: the complete 1.1-form P+F rows (d = the 1.1 rule in the 1.1 mode - program), because 1.2's
   switch was frozen from them; AIME / LiveBench `fullv` cells are replayed without the verifier (its records are not
   in the forms' rows). Sensitivity: the weighted 1.2 screen rows (d = 1.2 rule - program), made i.i.d. by an
   importance resample proportional to the stratum weights (same n as the rows).
 - One pre-fixed random item order per cell (seed 20261203) gives the decision; P(certified) over 200 random orders
   and the expected policy are reported next to it.
 - "within 1.0 pp": point estimate of the tiered mean gain >= frozen 1.2 mean gain - 1.0 pp (the interval of the
   difference is reported). "cell lower bound": per-cell registered bootstrap of (tiered - program).
 - TEST-B (1.1 forms) is reported with the same construction (certified -> the frozen 1.1 rule, else two-vote over the
   1.1 forms); the verdict uses TEST-C only, as the rule says.
 - Sensitivity: delta = 0.02 where the cell has >= 150 selection items (the analysis' default).
Implementation note: the first run collapsed the AIME P+F rows into one cluster (uid parsing bug: P+F uids are
'aime:<i>', unique); fixed to the package's cluster() (only 'aime25:<problem>:<rep>' repeats). Nothing else changed.
Mirror test on 1.2 rows: per cell, population = d of the 1.2 rule on (a) the weighted screen rows (draws proportional
to w) and (b) the TEST-C rows; d -> -d (a layer truly harmful by the cell's gain); n = 30 / 60 / 100 / 200 i.i.d. draws,
400 per n; P(deploy) of do-no-harm (mean + 1 se >= 0) and of the certificate (delta 0.05), by the true harm.
"""
import random
from collections import defaultdict

from s0common import (aime_cluster, by_cell, cert, cert_decision, cluster_means, dump, endpoint, fmt_ep, js, jl, mean,
                      mse, weighted_resample, SEED_TB)

SEED = 20261203
tc, tci = by_cell(jl("tc_items.jsonl")), js("tc_cells.json")
tb, tbi = by_cell(jl("tb_items.jsonl")), js("tb_cells.json")
pf11 = defaultdict(list)
for r in jl("pf11_items.jsonl"):
    if r["role"] in ("PARETO", "FIT"):
        pf11[r["cell"]].append(r)
pf12 = by_cell(jl("pf12_items.jsonl"))


def d11(rs):
    return cluster_means(rs, aime_cluster, lambda r: r["r11"] - r["sc"]["rigid"])


def d12w(rs, seed):
    vals = [r["r12"] - r["sc"]["rigid"] for r in rs]
    return weighted_resample(vals, [r["w"] for r in rs], seed)


def decide(cellkeys, delta_fn, data_fn):
    out = {}
    for i, k in enumerate(sorted(cellkeys)):
        xs = data_fn(k, i)
        if not xs:
            out[k] = None
            continue
        delta = delta_fn(len(xs))
        prim, p = cert_decision(xs, delta, SEED + i)
        m, s = mse(xs)
        out[k] = {"n": len(xs), "delta": delta, "certified": prim, "p_cert": p, "pf_gain": 100 * m, "pf_se": 100 * s}
    return out


D5 = lambda n: 0.05  # noqa: E731
D2 = lambda n: 0.02 if n >= 150 else 0.05  # noqa: E731
dec = {"pf11_d5": decide(tc, D5, lambda k, i: d11(pf11[k])),
       "pf11_d2big": decide(tc, D2, lambda k, i: d11(pf11[k])),
       "pf12w_d5": decide(tc, D5, lambda k, i: d12w(pf12[k], SEED + 100 + i) if k in pf12 else [])}
decB = decide(tb, D5, lambda k, i: d11(pf11[k]))

print("Decisions on selection data (certified at delta; primary order | P(cert) over 200 orders)")
print(f"{'cell':16} {'P+F n':>5} {'P+F gain':>8} {'cert d5':>8} {'P':>5} | {'d2 if n>=150':>12} | {'1.2 screen (w)':>14} {'P':>5} | frozen use12")
for k in sorted(tc):
    a, b, c = dec["pf11_d5"][k], dec["pf11_d2big"][k], dec["pf12w_d5"][k]
    print(f"{k:16} {a['n']:5d} {a['pf_gain']:+8.1f} {str(a['certified']):>8} {a['p_cert']:5.2f} | {str(b['certified']):>12} | "
          + (f"{str(c['certified']):>14} {c['p_cert']:5.2f}" if c else f"{'-':>14} {'':5}") + f" | {tci[k]['use12']}")


def v12(r):
    return r["r12"] if tci[r["cell"]]["use12"] else r["sc"]["rigid"]


def tiered(decs, expected=False):
    def f(r):
        d = decs[r["cell"]]
        if d is None:
            return r["tv12"]
        p = d["p_cert"] if expected else float(d["certified"])
        return p * r["r12"] + (1 - p) * r["tv12"]
    return f


res = {"decisions": dec, "decisions_testb": decB}
prog = lambda r: r["sc"]["rigid"]  # noqa: E731
e_frozen = endpoint(tc, v12, prog)
e_tv = endpoint(tc, lambda r: r["tv12"], prog)
print(f"\nTEST-C, mean over 21 cells (registered bootstrap): frozen 1.2 - program {fmt_ep(e_frozen)}; "
      f"two-vote everywhere - program {fmt_ep(e_tv)}")
res["frozen"], res["two_vote_all"] = e_frozen, e_tv
verdicts = {}
for name in ("pf11_d5", "pf11_d2big", "pf12w_d5"):
    for expected in (False, True):
        tag = name + (":expected" if expected else "")
        f = tiered(dec[name], expected)
        e = endpoint(tc, f, prog)
        diff = endpoint(tc, f, v12)
        cellb = {k: endpoint(tc, f, prog, lambda kk, k=k: kk == k) for k in sorted(tc)}
        worst = min(cellb.values(), key=lambda e_: e_["ci95_pp"][0])
        wk = min(cellb, key=lambda k: cellb[k]["ci95_pp"][0])
        ok1 = e["mean_pp"] >= e_frozen["mean_pp"] - 1.0
        ok2 = all(v["ci95_pp"][0] >= -5.0 for v in cellb.values())
        verdicts[tag] = {"tiered_minus_prog": e, "tiered_minus_frozen": diff, "cells": cellb, "within_1pp": ok1,
                         "no_cell_lb_below_minus5": ok2, "enters": ok1 and ok2, "worst_cell": [wk, worst]}
        print(f"  tiered[{tag:22}] - program {fmt_ep(e)} | - frozen 1.2 {fmt_ep(diff)} | worst cell lower bound "
              f"{wk} {worst['ci95_pp'][0]:+.1f} | within 1 pp: {ok1}; no LB < -5: {ok2} -> {'ENTERS' if ok1 and ok2 else 'optional mode'}")
res["testc"] = verdicts
print("\nper cell (primary decision pf11_d5): tiered - program [95 %]  | frozen 1.2 - program")
for k in sorted(tc):
    a = verdicts["pf11_d5"]["cells"][k]
    b = endpoint(tc, v12, prog, lambda kk, k=k: kk == k)
    print(f"  {k:16} {'rule' if dec['pf11_d5'][k]['certified'] else 'two-vote':8} {fmt_ep(a):26} | {fmt_ep(b)}")

# TEST-B with 1.1 forms
tbv = lambda r: r["r11"] if tbi[r["cell"]]["use11"] else r["sc"]["rigid"]  # noqa: E731
tbt = lambda r: (r["r11"] if decB[r["cell"]]["certified"] else r["tv11"])  # noqa: E731
eb_f = endpoint(tb, tbv, prog, seed=SEED_TB, shared=set())
eb_t = endpoint(tb, tbt, prog, seed=SEED_TB, shared=set())
eb_d = endpoint(tb, tbt, tbv, seed=SEED_TB, shared=set())
cb = {k: endpoint(tb, tbt, prog, lambda kk, k=k: kk == k, seed=SEED_TB, shared=set()) for k in sorted(tb)}
print(f"\nTEST-B (1.1 forms, 15 cells): frozen 1.1 - program {fmt_ep(eb_f)}; tiered - program {fmt_ep(eb_t)}; "
      f"tiered - frozen {fmt_ep(eb_d)}; worst cell LB {min(v['ci95_pp'][0] for v in cb.values()):+.1f}; uncertified: "
      + ", ".join(k for k in sorted(tb) if not decB[k]["certified"]))
res["testb"] = {"frozen": eb_f, "tiered": eb_t, "tiered_minus_frozen": eb_d, "cells": cb}

# mirror test on 1.2 rows
print("\nMirror test on 1.2 rows: P(a truly harmful layer is deployed), by true harm (pp)")
BK = ((0, 2), (2, 5), (5, 10), (10, 20), (20, 101))
rng = random.Random(SEED)
mirror = {}
for src in ("screen_weighted", "testc"):
    pops = {}
    for k in tc:
        if src == "testc":
            pops[k] = ([-(r["r12"] - r["sc"]["rigid"]) for r in tc[k]], None)
        elif k in pf12:
            pops[k] = ([-(r["r12"] - r["sc"]["rigid"]) for r in pf12[k]], [r["w"] for r in pf12[k]])
    table = {}
    for n in (30, 60, 100, 200):
        pon = {"dnh": {}, "cert_d5": {}}
        for k, (vals, w) in pops.items():
            on = {"dnh": 0, "cert_d5": 0}
            for _ in range(400):
                xs = weighted_resample(vals, w, rng.randrange(10 ** 9), n) if w else [vals[rng.randrange(len(vals))] for _ in range(n)]
                m, s = mse(xs)
                on["dnh"] += (m + s >= 0)
                on["cert_d5"] += cert(xs, 0.05)[0]
            for rr in on:
                pon[rr][k] = on[rr] / 400
        for rr in pon:
            row = []
            for a, b in BK:
                ks = []
                for k, (vals, w) in pops.items():
                    harm = -100 * (sum(v * x for v, x in zip(vals, w)) / sum(w) if w else mean(vals))
                    if a <= harm < b and harm > 0:
                        ks.append(k)
                row.append((mean(pon[rr][k] for k in ks) if ks else float("nan"), len(ks)))
            table[f"{n}:{rr}"] = row
            print(f"  {src:16} n={n:3d} {rr:8} " + "  ".join(f"[{a},{b}): {p:.2f} ({c})" for (a, b), (p, c) in zip(BK, row)))
    mirror[src] = table
res["mirror"] = mirror
pv = verdicts["pf11_d5"]
print(f"\nVERDICT (fixed rule, primary decision on the 1.1-form P+F rows, delta 5 pp): tiered {pv['tiered_minus_prog']['mean_pp']:+.2f} "
      f"vs frozen {e_frozen['mean_pp']:+.2f} (within 1.0 pp: {pv['within_1pp']}); every cell LB >= -5 pp: "
      f"{pv['no_cell_lb_below_minus5']}  ->  {'certified mode ENTERS the paper' if pv['enters'] else 'reported as an optional mode with its price'}")
dump(res, "s1_tiered_switch.json")
