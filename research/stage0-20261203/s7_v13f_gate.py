"""S-7 (I7): the missing gate of the 1.3 screen - "vote over (program-high, agent-high, reviewer-high)" (v13f) minus the
frozen 1.2 rule, on the saved S1 rows (PARETO + FIT, stratified, weighted).

Decision rule (fixed in advance): none for the method; the gate (> 0 and >= 1 se, as every screen gate of the project)
is reported post hoc either way.

Definitions fixed before computing: per item, v13f = the item rule in `full` mode (HoVer: the set merge) over
(rigid_hi from the S1 node q3<cell>, the deployed 1.2 agent, the deployed 1.2 reviewer); A12 = the frozen 1.2 rule (the
benchmark's 1.2 mode) over (rigid, 1.2 agent, 1.2 reviewer); no switch (all cells). d = v13f - A12; weighted mean and se
pooled over the benchmark's three cells (scripts/v12_gate.py `stats`). AIME and LiveBench have no S1 rows (no rigid_hi on
P+F). For orientation only, the same arm on TEST-C (post hoc, development data since 2026-11-23): v13f with the 1.2
switch (rigid_hi where the switch is off, as replay13.py) minus frozen 1.2, registered bootstrap.
"""
from collections import defaultdict

from s0common import by_cell, dump, endpoint, fmt_ep, js, jl, mean, wstats

scr = defaultdict(list)
for r in jl("pf12_items.jsonl"):
    if "r13f" in r:
        scr[r["ds"]].append(r)
tc, tci = by_cell(jl("tc_items.jsonl")), js("tc_cells.json")
res = {}
print(f"{'bench':8} {'n':>4} {'A12':>6} {'v13f':>6} {'rigid_hi':>8} {'v13f - A12 (pp, se)':>22} {'gate':>5} | TEST-C post hoc v13f - 1.2")


def v12(r):
    return r["r12"] if tci[r["cell"]]["use12"] else r["sc"]["rigid"]


def v13f(r):
    return r["r13f"] if tci[r["cell"]]["use12"] else r["sc"]["rigid_hi"]


for ds in ("gpqa", "ifbench", "toolhop", "natplan", "hover", "bird"):
    rs = scr.get(ds, [])
    if not rs:
        print(f"{ds:8} no S1 rows")
        continue
    w = [r["w"] for r in rs]
    a12 = wstats([r["r12"] for r in rs], w)[0]
    b = wstats([r["r13f"] for r in rs], w)[0]
    hi = wstats([r["sc"]["rhi"] for r in rs], w)[0]
    m, s, n = wstats([r["r13f"] - r["r12"] for r in rs], w)
    gate = m > 0 and m >= s
    e = endpoint(tc, v13f, v12, lambda k, ds=ds: k.endswith(":" + ds))
    res[ds] = {"n": n, "A12": a12, "v13f": b, "rigid_hi": hi, "diff_pp": m, "se_pp": s, "gate": gate, "testc_post_hoc": e}
    print(f"{ds:8} {n:4d} {a12:6.1f} {b:6.1f} {hi:8.1f} {m:+12.2f} ({s:5.2f}) {str(gate):>5} | {fmt_ep(e)}")
all_tc = endpoint(tc, v13f, v12)
six = mean(v["diff_pp"] for v in res.values())
print(f"\nmean of the six benchmark gates on P+F: {six:+.2f} pp; TEST-C post hoc, all 21 cells: {fmt_ep(all_tc)} "
      f"(replay13.json: +1.45 [+0.40, +2.53], bootstrap 4,000)")
print("passing benchmarks (post hoc, not a method decision): " + (", ".join(d for d, v in res.items() if v["gate"]) or "none"))
res["mean_six_pf"] = six
res["testc_all"] = all_tc
dump(res, "s7_v13f_gate.json")
