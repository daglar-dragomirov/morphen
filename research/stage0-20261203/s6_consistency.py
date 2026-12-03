"""S-6 (I5): (b) the task switch re-decided with the deployed 1.2 forms; (a) checker-aware laziness. No decision rule:
the output is the list of cells whose decision (or score) changes.

(b) Per cell, on the weighted 1.2 screen rows (PARETO + FIT, stratified, w = inverse sampling fraction; d = the 1.2 rule
in the benchmark's 1.2 mode - program; weighted mean and se exactly as scripts/v12_gate.py `stats`), the deployed
do-no-harm rule: use iff mean + 1.0 se >= 0. Compared with the frozen 1.2 decision (inherited from 1.1). Benchmarks with
1.2 forms and screen rows: AIME, NATURAL PLAN, HoVer, ToolHop, BIRD, GPQA, IFBench, LiveBench. HotpotQA, PUPA, LCB,
BFCL, tau2 kept the 1.1 forms in 1.2, so their decision cannot change for this reason. For a changed cell the post hoc
TEST-C effect is printed (TEST-C is development data since 2026-11-23).
(a) Lazy `full` as packaged (program and reviewer agree on the answer key -> the reviewer, agent not run, even when the
pair fails the task checker) against the evaluated rule (all three forms, liveness -> checker -> vote). A checker-aware
lazy mode (skip the agent only when the agreeing pair also passes the checker) equals the evaluated rule by construction
(the agreeing pair contains the reviewer and is the largest group), so the difference below is exactly what the fix
buys. Rows: TEST-C (1.2 and 1.1 forms), the complete 1.1-form P+F and DEV rows. LCB rows were not extracted (not in
TEST-C; the analysis' DEV figure for NATURAL PLAN, +0.7 pp, is the reference).
"""
from collections import defaultdict

from s0common import by_cell, dump, endpoint, fmt_ep, js, jl, mean, wstats

tc, tci = by_cell(jl("tc_items.jsonl")), js("tc_cells.json")
D12 = js("frozen_decisions_12.json")
scr = by_cell(jl("pf12_items.jsonl") + jl("pf12lb_items.jsonl"))
res = {"switch": {}, "lazy": {}}
print("(b) do-no-harm with the deployed 1.2 forms (weighted screen rows): use iff mean + 1 se >= 0")
print(f"{'cell':18} {'n':>4} {'gain pp':>8} {'se':>6} {'use (1.2 forms)':>16} {'frozen 1.2':>10}  change")
changed = []
for k in sorted(scr):
    if scr[k][0]["ds"] == "hotpotqa":
        continue
    rs = scr[k]
    m, s, n = wstats([r["r12"] - r["sc"]["rigid"] for r in rs], [r["w"] for r in rs])
    use = m + s >= 0
    frozen = D12["cells"][k]["use_layer"]
    ch = use != frozen
    res["switch"][k] = {"n": n, "gain_pp": m, "se_pp": s, "use_12forms": use, "frozen": frozen, "changed": ch}
    extra = ""
    if ch:
        changed.append(k)
        if k in tc:
            new = (lambda r: r["r12"]) if use else (lambda r: r["sc"]["rigid"])
            e_new = endpoint(tc, new, lambda r: r["sc"]["rigid"], lambda kk, k=k: kk == k)
            e_old = endpoint(tc, lambda r: r["r12"] if tci[r["cell"]]["use12"] else r["sc"]["rigid"],
                             lambda r: r["sc"]["rigid"], lambda kk, k=k: kk == k)
            ds = k.split(":")[1]
            ks = [x for x in tc if x.endswith(":" + ds)]
            b_new = mean(mean(((r["r12"] if (use if r["cell"] == k else tci[r["cell"]]["use12"]) else r["sc"]["rigid"])
                               - r["sc"]["rigid"]) for r in tc[x]) for x in ks)
            b_old = mean(mean(((r["r12"] if tci[r["cell"]]["use12"] else r["sc"]["rigid"]) - r["sc"]["rigid"]) for r in tc[x]) for x in ks)
            res["switch"][k]["testc_post_hoc"] = {"cell_new": e_new, "cell_frozen": e_old, "bench_new_pp": 100 * b_new,
                                                  "bench_frozen_pp": 100 * b_old}
            extra = (f"  TEST-C post hoc: cell {fmt_ep(e_old)} -> {fmt_ep(e_new)}; benchmark {100 * b_old:+.2f} -> {100 * b_new:+.2f}")
    print(f"{k:18} {n:4d} {m:+8.2f} {s:6.2f} {str(use):>16} {str(frozen):>10}  {'CHANGED' if ch else ''}{extra}")
print("cells whose decision changes: " + (", ".join(changed) or "none"))
res["changed_cells"] = changed

print("\n(a) lazy full (packaged) - evaluated rule: items that differ and pp (mean over the benchmark's cells)")
sets = [("TEST-C 1.2 forms", tc, "lazy12", "r12full")]
pf = defaultdict(list)
for r in jl("pf11_items.jsonl") + jl("pf11lb_items.jsonl"):
    pf[(r["role"] if r["role"] == "DEV" else "P+F", r["cell"])].append(r)
for tag in ("P+F", "DEV"):
    sets.append((f"1.1-form {tag} rows", {k[1]: v for k, v in pf.items() if k[0] == tag}, "lazy11", "r11full"))
for lab, C, lz, ev in sets:
    per = defaultdict(list)
    for k, rs in C.items():
        if rs[0]["ds"] == "hover" or lz not in rs[0]:
            continue
        evk = ev or "r11full"
        if evk not in rs[0]:  # TEST-C 1.1: the full rule over the 1.1 forms = r11 where the 1.1 mode is full
            continue
        diff = [r[lz] - r[evk] for r in rs]
        per[rs[0]["ds"]].append((k, len(rs), sum(1 for x in diff if x != 0), 100 * mean(diff)))
    out = {}
    for ds, cs in sorted(per.items()):
        out[ds] = {"cells": {k: {"n": n, "items_differ": nd, "pp": pp} for k, n, nd, pp in cs},
                   "pp_mean": mean(c[3] for c in cs), "items_differ": sum(c[2] for c in cs)}
    res["lazy"][lab] = out
    print(f"  {lab}: " + "; ".join(f"{ds} {v['pp_mean']:+.2f} pp ({v['items_differ']} items)" for ds, v in out.items()))
    for ds, v in out.items():
        bad = [f"{k} {c['pp']:+.2f}" for k, c in v["cells"].items() if c["items_differ"]]
        if bad:
            print(f"      {ds}: " + ", ".join(bad))
dump(res, "s6_consistency.json")
