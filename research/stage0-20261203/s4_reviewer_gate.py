"""S-4 (I3): reviewer gates. G-a: stop with the program when the program and the 1.2 reviewer's draft (a second program
sample) agree; G-b: stop when the program and the task-effort (1.1) reviewer agree. Otherwise the deployed 1.2 forms
and rule run as usual.

Decision rule (fixed in advance, analysis section 4.1): gate ON per benchmark iff the certified 95 % upper bound of the
accuracy loss on P+F is <= 1 pp (decision on the weighted 1.2 screen rows; the 1.1-form rows as a second reading).
ADOPTED iff it saves >= 30 % of the dollars on >= 2 benchmarks and the lower 95 % bound of the accuracy difference
(gated - ungated 1.2) is >= -1 pp on each gated benchmark (TEST-C rows).

Interpretations fixed before computing:
 - Agreement = both outputs alive and the same task answer key (item_view: math normal form, GPQA letter, ToolHop
   normal form, NATURAL PLAN parsed plan, BIRD result-set hash of the executed query, else normalised text).
 - Loss per item d_i = gated - ungated = [agree] * (score(program) - score(1.2 rule)). "Certified upper bound <= 1 pp"
   = the betting test (r2_switch.py) rejects H0: E[d] <= -0.01 at alpha 0.05, one pre-fixed random order of the
   benchmark's pooled rows; P(cert) over 200 orders is reported. The screen rows are used unweighted (stratum A, where
   some form fails, is over-sampled, so this errs toward 'off'); a weighted-resample reading is reported too.
 - Dollars: measured marginal dollars per item and form (cell means). Ungated 1.2 as in the package (lite = reviewer
   incl. its draft; full = program + reviewer + agent on disagreement; HoVer = all three; switched-off = program).
   G-a: program + one draft call (billed at the program's marginal) on every item; on disagreement the reviewer
   continues from that draft (its marginal minus one program call) and the agent runs as in the mode. G-b: program +
   1.1 reviewer on every item; on disagreement the 1.2 reviewer and agent as in the mode. Savings = 1 - gated / ungated,
   mean over the benchmark's cells of per-item dollars. Switched-off cells are not gated.
"""
import random
from collections import defaultdict

from s0common import (BENCH7, by_cell, cert, dump, endpoint, fmt_ep, js, jl, mean, usd_arm, weighted_resample, wstats)

SEED = 20261203
tc, tci = by_cell(jl("tc_items.jsonl")), js("tc_cells.json")
pf12 = defaultdict(list)
for r in jl("pf12_items.jsonl"):
    pf12[r["ds"]].append(r)
pf11 = defaultdict(list)
for r in jl("pf11_items.jsonl"):
    if r["role"] in ("PARETO", "FIT"):
        pf11[r["ds"]].append(r)
AG12 = {"G-a": "ag_rig_draft12", "G-b": "ag_rig_asm11"}
AG11 = {"G-a": "ag_rig_draft11", "G-b": "ag_rig_asm11"}


def certify(xs, seed):
    rng = random.Random(seed)
    ys = xs[:]
    rng.shuffle(ys)
    prim = cert(ys, 0.01)[0]
    hit = 0
    for _ in range(200):
        rng.shuffle(ys)
        hit += cert(ys, 0.01)[0]
    return prim, hit / 200


res = {"decision": {}, "testc": {}}
print("P+F decision: loss d = [agree] (program - rule); gate ON iff the betting test certifies E[d] > -1 pp")
print(f"{'bench':8} {'gate':4} | {'screen n':>8} {'agree%':>6} {'w-loss pp':>9} {'cert':>5} {'P':>4} {'w-resample':>10} | "
      f"{'1.1 rows n':>10} {'agree%':>6} {'loss pp':>7} {'cert':>5} {'P':>4}")
for i, ds in enumerate(BENCH7):
    for g in ("G-a", "G-b"):
        rs = pf12.get(ds, [])
        d = [r[AG12[g]] * (r["sc"]["rigid"] - r["r12"]) for r in rs]
        w = [r["w"] for r in rs]
        ws = wstats(d, w) if rs else (float("nan"),) * 3
        c1 = certify(d, SEED + i) if rs else (False, 0.0)
        c1w = cert(weighted_resample(d, w, SEED + 50 + i), 0.01)[0] if rs else False
        r11 = pf11.get(ds, [])
        d11 = [r[AG11[g]] * (r["sc"]["rigid"] - r["r11"]) for r in r11]
        c2 = certify(d11, SEED + 10 + i) if r11 else (False, 0.0)
        ag1 = 100 * wstats([r[AG12[g]] for r in rs], w)[0] / 100 if rs else float("nan")
        ag2 = 100 * mean(r[AG11[g]] for r in r11) if r11 else float("nan")
        res["decision"][f"{ds}:{g}"] = {"screen": {"n": len(rs), "agree_w": ag1, "loss_w_pp": -ws[0], "se": ws[1],
                                                   "cert": c1[0], "p_cert": c1[1], "cert_wresample": c1w},
                                        "rows11": {"n": len(r11), "agree": ag2, "loss_pp": -100 * mean(d11) if r11 else None,
                                                   "cert": c2[0], "p_cert": c2[1]}}
        print(f"{ds:8} {g:4} | {len(rs):8d} {ag1:6.1f} {-ws[0]:9.2f} {str(c1[0]):>5} {c1[1]:4.2f} {str(c1w):>10} | "
              f"{len(r11):10d} {ag2:6.1f} {(-100 * mean(d11) if r11 else float('nan')):7.2f} {str(c2[0]):>5} {c2[1]:4.2f}")
print("Note: with zero observed losses the betting test needs about n >= "
      + str(next(n for n in range(1, 5000) if cert([0.0] * n, 0.01)[0])) + " items to certify a 1 pp bound.")


def v12(r):
    return r["r12"] if tci[r["cell"]]["use12"] else r["sc"]["rigid"]


def gated(g):
    def f(r):
        if not tci[r["cell"]]["use12"]:
            return r["sc"]["rigid"]
        return r["sc"]["rigid"] if r[AG12[g]] else r["r12"]
    return f


def usd_g(r, g):
    c = tci[r["cell"]]
    u = c["usd"]
    if not c["use12"]:
        return u["rigid"]
    agent = 0.0
    if c["ds"] == "hover":
        agent = u["liquid_v12"]
    elif c["m12"] != "lite" and not r["ag_rig_asm12"]:
        agent = u["liquid_v12"]
    if g == "G-a":
        if r["ag_rig_draft12"]:
            return 2 * u["rigid"]
        return u["rigid"] + u["assembled_v12"] + agent
    base = u["rigid"] + u["assembled"]
    return base if r["ag_rig_asm11"] else base + u["assembled_v12"] + agent


print("\nTEST-C (descriptive for every benchmark; the verdict uses only the benchmarks whose P+F gate is ON)")
print(f"{'bench':8} {'gate':4} {'agree%':>6} {'USD ungated':>11} {'USD gated':>10} {'saved':>6} | gated - 1.2 [95 %]")
on_screen, on_11 = [], []
for ds in BENCH7:
    ks = [k for k in tc if k.endswith(":" + ds)]
    for g in ("G-a", "G-b"):
        ung = mean(mean(usd_arm(r, tci[k], "v12") for r in tc[k]) for k in ks)
        gat = mean(mean(usd_g(r, g) for r in tc[k]) for k in ks)
        ag = 100 * mean(mean(r[AG12[g]] for r in tc[k]) for k in ks)
        e = endpoint(tc, gated(g), v12, lambda k, ds=ds: k.endswith(":" + ds))
        sv = 1 - gat / ung
        res["testc"][f"{ds}:{g}"] = {"agree": ag, "usd_ungated": ung, "usd_gated": gat, "saved": sv, "acc_diff": e}
        print(f"{ds:8} {g:4} {ag:6.1f} {ung:11.5f} {gat:10.5f} {100 * sv:5.0f}% | {fmt_ep(e)}")
        if res["decision"][f"{ds}:{g}"]["screen"]["cert"]:
            on_screen.append((ds, g))
        if res["decision"][f"{ds}:{g}"]["rows11"]["cert"]:
            on_11.append((ds, g))


def verdict(on):
    out = {}
    for g in ("G-a", "G-b"):
        bs = [ds for ds, gg in on if gg == g]
        big = [ds for ds in bs if res["testc"][f"{ds}:{g}"]["saved"] >= 0.30]
        lbok = all(res["testc"][f"{ds}:{g}"]["acc_diff"]["ci95_pp"][0] >= -1.0 for ds in bs)
        out[g] = {"gated_benchmarks": bs, "saving_ge_30": big, "all_lb_ge_minus1": lbok,
                  "adopted": len(big) >= 2 and lbok}
    return out


res["verdict_screen"] = verdict(on_screen)
res["verdict_rows11"] = verdict(on_11)
for lab, v in (("primary (weighted 1.2 screen rows)", res["verdict_screen"]), ("second reading (1.1-form rows)", res["verdict_rows11"])):
    for g, x in v.items():
        print(f"VERDICT {lab}, {g}: gated on {x['gated_benchmarks'] or 'none'}; >= 30 % saved on {x['saving_ge_30'] or 'none'}; "
              f"all LB >= -1 pp: {x['all_lb_ge_minus1']} -> {'ADOPTED' if x['adopted'] else 'NOT adopted'}")
dump(res, "s4_reviewer_gate.json")
