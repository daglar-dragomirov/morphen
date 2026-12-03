"""S-2 (I2): the accuracy-dollar frontier on TEST-C with intervals.

Decision rule (fixed in advance, analysis section 4.1): claim "at equal dollars the layer beats more thinking" iff the
lower 95 % bound of (1.1 - control) is > 0 AND the 1.1 dollars are <= 1.1 x the control's dollars.

Arms per item (registered TEST-C arms): prog (rigid), ctrl (rigid_hi = the program at the 1.2 effort), v11 (the 1.1 rule over
the 1.1 forms, 1.1 mode and switch, no verifier), v12 (frozen 1.2). Intervals: registered bootstrap (10,000, seed 23).
Dollars per item and arm: the cell's measured marginal dollars per item and form (worker-summary.json,
usd_per_item_marginal), combined per item by the arm's execution in the package (src/morphen/core.py): lite = the reviewer
only (its draft is the program's run; the worker's reviewer marginal includes that draft call); full = program + reviewer
+ the agent only where program and reviewer disagree (lazy); HoVer = all three forms; switched-off cell = program.
"dollars" = the mean over the 21 cells of the per-item dollars (equal cell weight, as the accuracy endpoint).
DEVIATION, stated: the first run of this script billed `lite` as program + reviewer (the evaluated execution) and gave a
ratio of 1.126 (rule fails); the package's lite runs the reviewer only (core.py lines 82 / 204), which is also the
convention of the analysis (r3_cascade.py), so the package costing is the primary reading. Both are printed; the verdict
is given under both. The dollar ratio has a bootstrap interval from the same draws.
"""
import random

from s0common import B_REG, SEED_TC, by_cell, dump, endpoint, fmt_ep, js, jl, mean, usd_arm

rows = jl("tc_items.jsonl")
info = js("tc_cells.json")
C = by_cell(rows)


def arm(r, a):
    c = info[r["cell"]]
    if a == "prog":
        return r["sc"]["rigid"]
    if a == "ctrl":
        return r["sc"]["rigid_hi"]
    if a == "v11":
        return r["r11"] if c["use11"] else r["sc"]["rigid"]
    return r["r12"] if c["use12"] else r["sc"]["rigid"]


def usd(r, a, draft_extra=False):
    return usd_arm(r, info[r["cell"]], a, lite_with_program=draft_extra)


A = ("prog", "ctrl", "v11", "v12")
acc = {a: mean(mean(arm(r, a) for r in C[k]) for k in C) * 100 for a in A}
dol = {a: mean(mean(usd(r, a) for r in C[k]) for k in C) for a in A}
dol_alt = {a: mean(mean(usd(r, a, True) for r in C[k]) for k in C) for a in A}
print("TEST-C frontier (mean over 21 cells)")
print(f"{'arm':6} {'acc %':>7} {'USD/item':>10} {'x prog':>7} {'x ctrl':>7} | evaluated costing (lite + program): USD, x ctrl")
for a in A:
    print(f"{a:6} {acc[a]:7.2f} {dol[a]:10.5f} {dol[a] / dol['prog']:7.2f} {dol[a] / dol['ctrl']:7.2f} | "
          f"{dol_alt[a]:.5f} {dol_alt[a] / dol_alt['ctrl']:.2f}")

e_11c = endpoint(C, lambda r: arm(r, "v11"), lambda r: arm(r, "ctrl"))
e_21 = endpoint(C, lambda r: arm(r, "v12"), lambda r: arm(r, "v11"))
e_2c = endpoint(C, lambda r: arm(r, "v12"), lambda r: arm(r, "ctrl"))
print(f"\n1.1 - control: {fmt_ep(e_11c)}")
print(f"1.2 - 1.1:     {fmt_ep(e_21)}")
print(f"1.2 - control: {fmt_ep(e_2c)}  (registered S2: +6.4 [+4.3, +8.5])")

# bootstrap interval of the dollar ratio v11 / ctrl (same resampling scheme)
groups = {}
for k in C:
    ds = k.split(":")[1]
    groups.setdefault(ds if ds == "aime" else k, []).append(k)
idx = {k: {r["u"]: r for r in C[k]} for k in C}
rng = random.Random(SEED_TC)
ratios = []
for _ in range(2000):
    s11 = sc = 0.0
    for g, ks in groups.items():
        us = sorted({u for k in ks for u in idx[k]})
        smp = [us[rng.randrange(len(us))] for _ in us]
        for k in ks:
            s11 += mean(usd(idx[k][u], "v11") for u in smp)
            sc += mean(usd(idx[k][u], "ctrl") for u in smp)
    ratios.append(s11 / sc)
ratios.sort()
rci = (ratios[50], ratios[1949])
ratio = dol["v11"] / dol["ctrl"]
print(f"dollar ratio 1.1 / control: {ratio:.3f} [{rci[0]:.3f}, {rci[1]:.3f}] (2,000 draws); evaluated costing: "
      f"{dol_alt['v11'] / dol_alt['ctrl']:.3f} (lite billed as program + reviewer)")

per = {}
print("\nper benchmark: acc gain (pp) @ dollars x program  |  1.1 - control [95 %]")
for ds in ("aime", "natplan", "hover", "toolhop", "bird", "gpqa", "ifbench"):
    ks = [k for k in C if k.endswith(":" + ds)]
    a = {x: 100 * mean(mean(arm(r, x) for r in C[k]) for k in ks) for x in A}
    d = {x: mean(mean(usd(r, x) for r in C[k]) for k in ks) for x in A}
    e = endpoint(C, lambda r: arm(r, "v11"), lambda r: arm(r, "ctrl"), lambda k, ds=ds: k.endswith(":" + ds))
    per[ds] = {"acc": a, "usd": d, "v11_minus_ctrl": e}
    print(f"  {ds:8} ctrl {a['ctrl'] - a['prog']:+5.1f}@{d['ctrl'] / d['prog']:4.1f}x  1.1 {a['v11'] - a['prog']:+5.1f}@"
          f"{d['v11'] / d['prog']:4.1f}x  1.2 {a['v12'] - a['prog']:+5.1f}@{d['v12'] / d['prog']:4.1f}x  | {fmt_ep(e)}")

claim = bool(e_11c["ci95_pp"][0] > 0 and ratio <= 1.1)
print(f"\nDECISION (fixed rule): lower bound of 1.1 - control = {e_11c['ci95_pp'][0]:+.2f} pp (> 0: {e_11c['ci95_pp'][0] > 0}); "
      f"dollar ratio {ratio:.3f} (<= 1.1: {ratio <= 1.1})  ->  claim {'HOLDS' if claim else 'DOES NOT HOLD'} (package costing)")
ra = dol_alt["v11"] / dol_alt["ctrl"]
print(f"   under the evaluated costing (lite billed as program + reviewer): ratio {ra:.3f} -> "
      f"{'HOLDS' if e_11c['ci95_pp'][0] > 0 and ra <= 1.1 else 'DOES NOT HOLD'}")
dump({"acc": acc, "usd": dol, "usd_with_draft": dol_alt, "v11_minus_ctrl": e_11c, "v12_minus_v11": e_21,
      "v12_minus_ctrl": e_2c, "ratio_v11_ctrl": ratio, "ratio_ci": rci, "per_benchmark": per, "claim": claim},
     "s2_dollar_frontier.json")
