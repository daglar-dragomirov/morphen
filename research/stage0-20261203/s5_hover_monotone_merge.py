"""S-5 (I4): HoVer monotone merge (title keys), plus the soft-key agent skip.

Decision rule (fixed in advance, analysis section 4.1): the monotone merge becomes the default iff it keeps >= 90 % of
the merge's gain on GLM TEST-B AND TEST-C.

Definitions fixed before computing:
 - merge (deployed, 1.1 / 1.2): element-wise vote over the forms' title lists (order assembled, rigid, liquid), ranked by
   votes then best rank, cut at 24 (tribes_testc_v12.merge; titles = the passage title before ' | ', lower-cased).
 - monotone merge: every program title is kept; the free slots up to the budget (24, or the program's own count if it is
   larger) are filled in the merge's vote order. Item score = all gold titles in the list (the worker's metric).
 - kept share = (mean gain of monotone over the program) / (mean gain of the merge over the program), gains = mean over
   the three cells of the cell mean (TEST-C: deployed 1.2 forms; TEST-B: 1.1 forms). Intervals: registered bootstraps.
 - soft-key agent skip: when Jaccard(program titles, reviewer titles) >= tau the agent is not run (2-form merge of
   program + reviewer), else the 3-form merge. tau is chosen on the 1.1-form P+F rows (PARETO + FIT, 1,350 rows) as the
   smallest tau in {0.3, ..., 1.0} whose certified loss bound is <= 1 pp (betting test, H0: E[skip - full] <= -0.01,
   one fixed order); reported for both the monotone and the deployed merge. The 1.2 screen rows (108) cannot certify
   1 pp (needs >= 502 rows) and are shown descriptively.
Cross-model HoVer: the saved cross-model outputs (/root/tribes-xm) hold per-item scores only (items/*.json) and the first
three passages of each form without item ids (hover_debug.jsonl); the full title lists needed for a replay were not saved.
"""
import random
from collections import defaultdict

from s0common import SEED_TB, by_cell, cert, dump, endpoint, fmt_ep, js, jl, mean, wstats

SEED = 20261203
tc = {k: v for k, v in by_cell(jl("tc_items.jsonl")).items() if k.endswith(":hover")}
tb = {k: v for k, v in by_cell(jl("tb_items.jsonl")).items() if k.endswith(":hover")}
pf = defaultdict(list)
dev = defaultdict(list)
for r in jl("pf11_items.jsonl"):
    if r["ds"] == "hover":
        (dev if r["role"] == "DEV" else pf)[r["cell"]].append(r)
scr = by_cell([r for r in jl("pf12_items.jsonl") if r["ds"] == "hover"])
tci, tbi = js("tc_cells.json"), js("tb_cells.json")

SETS = [("P+F (1.1 forms)", pf, "hv11", None), ("DEV (1.1 forms)", dev, "hv11", None), ("TEST-B (1.1 forms)", tb, "hv11", None),
        ("TEST-C (1.1 forms)", tc, "hv11", None), ("TEST-C (1.2 forms, deployed)", tc, "hv12", None),
        ("1.2 screen P+F (weighted)", scr, "hv12", "w")]
res = {"sets": {}}
print(f"{'data':30} {'cells':>5} {'n':>5} {'prog':>6} {'merge':>6} {'mono':>6} {'merge-prog':>10} {'mono-prog':>9} {'kept':>6} "
      f"{'items mono<prog':>15} {'mono<merge':>10}")
for lab, C, hk, wk in SETS:
    if not C:
        continue
    n = sum(len(v) for v in C.values())
    if wk:
        allr = [r for v in C.values() for r in v]
        w = [r["w"] for r in allr]
        p = wstats([r["sc"]["rigid"] for r in allr], w)[0]
        mg = wstats([r[hk]["merge3"] for r in allr], w)[0]
        mo = wstats([r[hk]["mono3"] for r in allr], w)[0]
    else:
        p = 100 * mean(mean(r["sc"]["rigid"] for r in v) for v in C.values())
        mg = 100 * mean(mean(r[hk]["merge3"] for r in v) for v in C.values())
        mo = 100 * mean(mean(r[hk]["mono3"] for r in v) for v in C.values())
    below = sum(1 for v in C.values() for r in v if r[hk]["mono3"] < r["sc"]["rigid"])
    below_m = sum(1 for v in C.values() for r in v if r[hk]["mono3"] < r[hk]["merge3"])
    above_m = sum(1 for v in C.values() for r in v if r[hk]["mono3"] > r[hk]["merge3"])
    kept = (mo - p) / (mg - p) if mg != p else float("nan")
    res["sets"][lab] = {"cells": len(C), "n": n, "prog": p, "merge": mg, "mono": mo, "kept": kept, "items_mono_below_prog": below,
                        "items_mono_below_merge": below_m, "items_mono_above_merge": above_m}
    print(f"{lab:30} {len(C):5d} {n:5d} {p:6.1f} {mg:6.1f} {mo:6.1f} {mg - p:+10.2f} {mo - p:+9.2f} {100 * kept:5.0f}% "
          f"{below:15d} {below_m:5d}/{above_m:<4d}")

print("\nIntervals (registered bootstraps): mono - merge, mono - program, merge - program")
for lab, C, hk, seed in (("TEST-B", tb, "hv11", SEED_TB), ("TEST-C 1.2", tc, "hv12", 23)):
    e1 = endpoint(C, lambda r: r[hk]["mono3"], lambda r: r[hk]["merge3"], seed=seed, shared=set())
    e2 = endpoint(C, lambda r: r[hk]["mono3"], lambda r: r["sc"]["rigid"], seed=seed, shared=set())
    e3 = endpoint(C, lambda r: r[hk]["merge3"], lambda r: r["sc"]["rigid"], seed=seed, shared=set())
    res["sets"][lab + " intervals"] = {"mono_minus_merge": e1, "mono_minus_prog": e2, "merge_minus_prog": e3}
    print(f"  {lab:10} mono - merge {fmt_ep(e1)} | mono - prog {fmt_ep(e2)} | merge - prog {fmt_ep(e3)}")
if "TEST-B (1.1 forms)" in res["sets"]:
    tbp = res["sets"]["TEST-B (1.1 forms)"]
    px3 = 100 * mean(mean(r["hv11"]["prog_x3"] for r in v) for v in tb.values())
    print(f"  TEST-B reference: merge of three program samples {px3:.1f} (monotone {tbp['mono']:.1f}, merge {tbp['merge']:.1f})")
    res["sets"]["TEST-B prog_x3"] = px3

kb, kc = res["sets"]["TEST-B (1.1 forms)"]["kept"], res["sets"]["TEST-C (1.2 forms, deployed)"]["kept"]
adopt = kb >= 0.9 and kc >= 0.9
print(f"\nVERDICT (fixed rule): kept share TEST-B {100 * kb:.0f} %, TEST-C {100 * kc:.0f} % (>= 90 % on both: {adopt}) -> "
      f"monotone merge {'BECOMES the default' if adopt else 'does NOT become the default'}")
res["verdict"] = {"kept_testb": kb, "kept_testc": kc, "adopt": adopt}

# soft-key agent skip
print("\nSoft-key agent skip (agent not run when Jaccard(program, reviewer titles) >= tau)")
TAUS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
pfr = [r for v in pf.values() for r in v]
skip = {}
for base in ("mono", "merge"):
    chosen = None
    for tau in TAUS:
        d = [(r["hv11"][base + "2"] if r["hv11"]["jac"] >= tau else r["hv11"][base + "3"]) - r["hv11"][base + "3"] for r in pfr]
        rng = random.Random(SEED)
        ys = d[:]
        rng.shuffle(ys)
        ok = cert(ys, 0.01)[0]
        rate = mean(r["hv11"]["jac"] >= tau for r in pfr)
        skip[f"{base}:{tau}"] = {"pf_skip_rate": rate, "pf_loss_pp": -100 * mean(d), "certified": ok}
        if ok and chosen is None:
            chosen = tau
    out = {"tau": chosen}
    line = f"  {base:5}: tau chosen on P+F = {chosen}"
    if chosen is not None:
        for lab, C, hk, seed in (("TEST-B", tb, "hv11", SEED_TB), ("TEST-C 1.2", tc, "hv12", 23)):
            f = (lambda r, hk=hk: r[hk][base + "2"] if r[hk]["jac"] >= chosen else r[hk][base + "3"])
            e = endpoint(C, f, lambda r, hk=hk: r[hk][base + "3"], seed=seed, shared=set())
            rate = mean(r[hk]["jac"] >= chosen for v in C.values() for r in v)
            out[lab] = {"skip_rate": rate, "acc_diff": e}
            line += f" | {lab}: agent skipped on {100 * rate:.0f} %, skip - full {fmt_ep(e)}"
    print(line)
    skip[base + ":chosen"] = out
print("  P+F skip rate / loss by tau (monotone): " + "; ".join(
    f"{t}: {100 * skip[f'mono:{t}']['pf_skip_rate']:.0f}%/{skip[f'mono:{t}']['pf_loss_pp']:+.2f}pp{'*' if skip[f'mono:{t}']['certified'] else ''}"
    for t in TAUS) + "   (* = certified <= 1 pp)")
sr = [r for v in scr.values() for r in v]
print("  1.2 screen rows (weighted, descriptive) skip rate / loss by tau (monotone): " + "; ".join(
    f"{t}: {wstats([float(r['hv12']['jac'] >= t) for r in sr], [r['w'] for r in sr])[0]:.0f}%/"
    f"{-wstats([(r['hv12']['mono2'] if r['hv12']['jac'] >= t else r['hv12']['mono3']) - r['hv12']['mono3'] for r in sr], [r['w'] for r in sr])[0]:+.2f}pp"
    for t in TAUS))
res["skip"] = skip
res["crossmodel"] = "not replayable: per-form title lists were not saved by /root/tribes-xm (items/*.json: scores only)"
dump(res, "s5_hover_monotone_merge.json")
