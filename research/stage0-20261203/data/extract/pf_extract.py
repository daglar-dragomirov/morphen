"""MORPHEN Stage 0 - selection-data extraction (PARETO + FIT; DEV where saved). Read-only, no model call; BIRD queries run
locally, read-only. Loaders exactly as scripts/v12_gate.py / scripts/v13_gate.py (pt-export item rule, the cells' saved
1.1 sources via tribes_v12_node.old_sources, the seeded strata and their inverse-fraction weights).
(a) full 1.1-form rows of every cell  -> /root/morphen-stage0/pf11_items.jsonl
(b) weighted 1.2 screen rows (z1 _hi / z5 _x16) with the S1 rows (q3: rigid_hi) where they exist -> pf12_items.jsonl"""
import glob
import importlib.util
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, "/root/pt-export/lib")
from rider4d.peachtrees_v1 import PRIO, checked, item_view  # noqa: E402

spec = importlib.util.spec_from_file_location("w91", "/root/pt-export/lib/fieldsuite_worker_v91.py")
w91 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w91)
LR = "/root/.local/share/openresearch/local-runs/"
ROOT = Path("/root/projects/rider-4d")
OUT = "/root/morphen-stage0/"
sys.argv = [sys.argv[0], "N1", "ZZSTAGE0MORPHEN", "j6g", "1", "1"]
sys.path.insert(0, "/root/projects/rider-4d/scripts")
import tribes_v12_node as T  # noqa: E402

DEC11 = json.load(open(ROOT / "docs/tribes-11/frozen_decisions_11.json"))
DEC12 = json.load(open(ROOT / "docs/tribes-12/frozen_decisions_12.json"))
CELLS = {"toolhop": ["ptth", "ptmth", "ptsth"], "hover": ["j6v", "ptmv", "ptsv"], "aime": ["j6a", "ptma", "ptsa"],
         "natplan": ["ptnp", "ptmnp", "ptsnp"], "ifbench": ["j6i", "ptmi", "ptsi"], "bird": ["ptbr", "ptmbr", "ptsbr"],
         "gpqa": ["j6g", "ptmg", "ptsg"], "hotpotqa": ["j6h", "ptmh", "ptsh"]}
OPT = {0: "gepa", 1: "mipro", 2: "simba"}
PRE12 = {"toolhop": ("z5", "_x16"), "hover": ("z5", "_x16")}
NP = {}
for role in ("PARETO", "FIT", "DEV"):
    for line in open(ROOT / f".external/fieldsuite-natplan-data-v1/roles-v1/{role}.jsonl"):
        r = json.loads(line)
        NP[r["id"]] = r
DB = "/root/projects/rider-4d/.external/newdata-src-v1/bird/minidev/minidev/MINIDEV/dev_databases"
REFUSAL = re.compile(r"\b(cannot be determined|can ?not determine|unable to (?:determine|find|answer)|not (?:enough|"
                     r"sufficient) information|no (?:information|answer) (?:is )?(?:available|found)|i (?:do not|don't) "
                     r"know|unknown|not available|insufficient (?:data|information))\b", re.I)
ROWS = {}
for ds, d in (("bird", "bird"), ("hover", "hover")):
    for role in ("PARETO", "FIT", "DEV"):
        for line in open(ROOT / f".external/fieldsuite-{d}-data-v1/roles-v1/{role}.jsonl"):
            r = json.loads(line)
            if ds == "bird":
                ROWS[r["id"]] = r
            else:
                ROWS["hover:" + str(r["_src"])] = {" ".join(x["key"].lower().split()) for x in r["supporting_facts"]}
pool = ThreadPoolExecutor(12)


def load(p):
    if not Path(p).exists():
        return None
    return {json.loads(x)["uid"]: json.loads(x) for x in open(p, encoding="utf-8") if x.strip()}


def dead(r):
    return bool(r is None or r.get("error") or not r.get("trajectory"))


def draft_row(r):
    if dead(r):
        return None
    d = (r.get("trajectory") or {}).get("draft")
    return None if d in (None, "") else {"uid": r.get("uid"), "score": None, "error": None, "trajectory": {"answer": d}}


def bird_exec(uid, row):
    if row is None or dead(row):
        return None
    q = w91._bird_sql((row.get("trajectory") or {}).get("answer"))
    if not q:
        return {"ok": False}
    d = ROWS[uid]["db_id"]
    return w91._bird_run(f"{DB}/{d}/{d}.sqlite", q)


def pick(v, alive):
    g = {}
    for f in alive:
        g.setdefault(v["k"][f], []).append(f)
    big = max(g.values(), key=len) if g else []
    if len(big) >= 2:
        return "assembled" if "assembled" in big else big[0]
    if "assembled" in alive or not alive:
        return "assembled"
    return next(x for x in PRIO if x in alive)


def lite_pick(alive):
    if "assembled" in alive or not alive:
        return "assembled"
    return next(x for x in PRIO if x in alive)


def titles(row):
    out = []
    for x in ((row or {}).get("trajectory") or {}).get("docs") or []:
        t = " ".join(str(x).split(" | ")[0].lower().split())
        if t not in out:
            out.append(t)
    return out


def merge(lists, cap=24):
    sc = {}
    for fi, ts in enumerate(lists):
        for r, t in enumerate(ts):
            v, best = sc.get(t, (0, (99, 99)))
            sc[t] = (v + 1, min(best, (r, fi)))
    return [t for t, _ in sorted(sc.items(), key=lambda kv: (-kv[1][0], kv[1][1]))][:cap]


def mono(prog, lists, cap=24):
    out = list(prog)
    for t in merge(lists, cap=10 ** 6):
        if len(out) >= max(cap, len(prog)):
            break
        if t not in out:
            out.append(t)
    return out


def jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else 1.0


def view(ds, u, rows, ex):
    v = item_view(ds, rows, NP.get(u) if ds == "natplan" else None, ex)
    alive = checked(v)
    if ds == "toolhop":
        ans = {f: str((rows[f].get("trajectory") or {}).get("answer") or "") for f in alive}
        alive = [f for f in alive if not (len(ans[f]) < 300 and REFUSAL.search(ans[f]))] or alive
    return v, alive


def rule(ds, mode, u, rows, ex):
    if ds == "hover":
        return float(ROWS[u] <= set(merge([titles(rows["assembled"]), titles(rows["rigid"]), titles(rows["liquid"])])))
    v, alive = view(ds, u, rows, ex)
    f = lite_pick(alive) if mode == "lite" else pick(v, alive)
    return rows[f]["score"]


def two_vote(ds, u, rows, ex):
    v, alive = view(ds, u, rows, ex)
    g = {}
    for f in alive:
        g.setdefault(v["k"][f], []).append(f)
    big = max(g.values(), key=len) if g else []
    f = ("assembled" if "assembled" in big else big[0]) if len(big) >= 2 else \
        next((x for x in ("rigid", "assembled", "liquid") if x in alive), "rigid")
    return rows[f]["score"]


def agree(ds, u, ra, rb, ea=None, eb=None):
    if ra is None or rb is None:
        return 0
    v = item_view(ds, {"rigid": ra, "assembled": rb}, NP.get(u) if ds == "natplan" else None,
                  {"rigid": ea, "assembled": eb} if ds == "bird" else None)
    return int("rigid" in v["k"] and "assembled" in v["k"] and v["k"]["rigid"] == v["k"]["assembled"])


def lazy_full(ds, u, rows, ex):
    v = item_view(ds, rows, NP.get(u) if ds == "natplan" else None, ex)
    if "rigid" in v["k"] and "assembled" in v["k"] and v["k"]["rigid"] == v["k"]["assembled"]:
        return rows["assembled"]["score"]
    return rule(ds, "full", u, rows, ex)


def hv(u, rows):
    Tt = {f: titles(rows[f]) for f in ("rigid", "assembled", "liquid")}
    L3, L2, g = [Tt["assembled"], Tt["rigid"], Tt["liquid"]], [Tt["assembled"], Tt["rigid"]], ROWS[u]
    return {"merge3": float(g <= set(merge(L3))), "mono3": float(g <= set(mono(Tt["rigid"], L3))),
            "merge2": float(g <= set(merge(L2))), "mono2": float(g <= set(mono(Tt["rigid"], L2))),
            "jac": jac(Tt["rigid"], Tt["assembled"]), "n_rig": len(Tt["rigid"])}


def first(pat):
    g = sorted(glob.glob(LR + pat))
    return g[0] if g else None


f11 = open(OUT + "pf11_items.jsonl", "w")
f12 = open(OUT + "pf12_items.jsonl", "w")
for ds, names in CELLS.items():
    m11 = {"fullv": "full"}.get(DEC11["mode_by_benchmark"][ds], DEC11["mode_by_benchmark"][ds])
    m12 = "merge" if ds == "hover" else DEC12["benchmarks"][ds]["mode"]
    for i, name in enumerate(names):
        opt = OPT[i]
        _, source = T.old_sources(name, "")
        stt = None
        pre, sfx = PRE12.get(ds, ("z1", "_hi"))
        w12 = first(f"*/repo/runs/fieldsuite-v04-{pre}{name}/worker")
        w13 = first(f"*/repo/runs/fieldsuite-v04-q3{name}/worker")
        for role in ("PARETO", "FIT", "DEV"):
            old = {f: load(source(role, f)) for f in ("rigid", "liquid", "assembled")}
            if any(v is None for v in old.values()):
                print("no 1.1 rows", ds, name, role, flush=True)
                continue
            new = rhi = None
            if role != "DEV" and w12:
                new = {"liquid": load(f"{w12}/eval-selu-{role}-liquid{sfx}.jsonl"),
                       "assembled": load(f"{w12}/eval-selu-{role}-assembled{sfx}.jsonl")}
                if any(v is None for v in new.values()):
                    new = None
                if w13:
                    rhi = load(f"{w13}/eval-selu-{role}-rigid_hi.jsonl")
            uids = sorted(set(old["rigid"]) & set(old["liquid"]) & set(old["assembled"]))
            ex = {}
            if ds == "bird":
                jobs = {}
                for u in uids:
                    for f in ("rigid", "liquid", "assembled"):
                        jobs[("o" + f, u)] = old[f][u]
                    jobs[("odraft", u)] = draft_row(old["assembled"][u])
                    if new and u in new["liquid"] and u in new["assembled"]:
                        jobs[("nliquid", u)] = new["liquid"][u]
                        jobs[("nassembled", u)] = new["assembled"][u]
                        jobs[("ndraft", u)] = draft_row(new["assembled"][u])
                    if rhi and u in rhi:
                        jobs[("rhi", u)] = rhi[u]
                futs = {k: pool.submit(bird_exec, k[1], r) for k, r in jobs.items()}
                ex = {k: fu.result() for k, fu in futs.items()}

            def E(k, u):
                return ex.get((k, u)) if ds == "bird" else None
            for u in uids:
                ro = {f: old[f][u] for f in ("rigid", "liquid", "assembled")}
                eo = {f: E("o" + f, u) for f in ro} if ds == "bird" else None
                rec = {"cell": f"{opt}:{ds}", "name": name, "ds": ds, "opt": opt, "role": role, "u": u,
                       "sc": {f: float(ro[f]["score"] or 0) for f in ro}, "r11": rule(ds, m11, u, ro, eo),
                       "r11full": rule(ds, "full", u, ro, eo), "tv11": two_vote(ds, u, ro, eo),
                       "ag_rig_asm11": agree(ds, u, ro["rigid"], ro["assembled"], E("origid", u), E("oassembled", u)),
                       "ag_rig_draft11": agree(ds, u, ro["rigid"], draft_row(ro["assembled"]), E("origid", u), E("odraft", u))}
                if ds == "hover":
                    rec["hv11"] = hv(u, ro)
                else:
                    rec["lazy11"] = lazy_full(ds, u, ro, eo)
                f11.write(json.dumps(rec) + "\n")
            if new is None:
                continue
            if stt is None:
                stt = T.strata(name, "", ds)
            sa, sb = set(stt[role]["A"]), set(stt[role]["B_run"])
            wa = stt[role]["A_all"] / max(len(sa), 1)
            wb = stt[role]["B_all"] / max(len(sb), 1)
            for u in sorted(set(uids) & set(new["liquid"]) & set(new["assembled"]) & (sa | sb)):
                rn = {"rigid": old["rigid"][u], "liquid": new["liquid"][u], "assembled": new["assembled"][u]}
                en = {"rigid": E("origid", u), "liquid": E("nliquid", u), "assembled": E("nassembled", u)} if ds == "bird" else None
                ro = {f: old[f][u] for f in ("rigid", "liquid", "assembled")}
                eo = {f: E("o" + f, u) for f in ro} if ds == "bird" else None
                full = "merge" if ds == "hover" else "full"
                rec = {"cell": f"{opt}:{ds}", "name": name, "ds": ds, "opt": opt, "role": role, "u": u,
                       "w": wa if u in sa else wb, "stratum": "A" if u in sa else "B",
                       "sc": {"rigid": float(rn["rigid"]["score"] or 0), "liq12": float(rn["liquid"]["score"] or 0),
                              "asm12": float(rn["assembled"]["score"] or 0), "liq11": float(ro["liquid"]["score"] or 0),
                              "asm11": float(ro["assembled"]["score"] or 0)},
                       "r11": rule(ds, m11, u, ro, eo), "r12": rule(ds, m12, u, rn, en), "r12full": rule(ds, full, u, rn, en),
                       "tv12": two_vote(ds, u, rn, en),
                       "ag_rig_asm11": agree(ds, u, rn["rigid"], ro["assembled"], E("origid", u), E("oassembled", u)),
                       "ag_rig_asm12": agree(ds, u, rn["rigid"], rn["assembled"], E("origid", u), E("nassembled", u)),
                       "ag_rig_draft12": agree(ds, u, rn["rigid"], draft_row(rn["assembled"]), E("origid", u), E("ndraft", u)),
                       "has_draft12": int(draft_row(rn["assembled"]) is not None)}
                if rhi and u in rhi:
                    r13 = {"rigid": rhi[u], "liquid": rn["liquid"], "assembled": rn["assembled"]}
                    e13 = {"rigid": E("rhi", u), "liquid": E("nliquid", u), "assembled": E("nassembled", u)} if ds == "bird" else None
                    rec["sc"]["rhi"] = float(rhi[u]["score"] or 0)
                    rec["r13f"] = rule(ds, full, u, r13, e13)
                    rec["r13"] = rule(ds, m12, u, r13, e13)
                if ds == "hover":
                    rec["hv12"] = hv(u, rn)
                else:
                    rec["lazy12"] = lazy_full(ds, u, rn, en)
                f12.write(json.dumps(rec) + "\n")
        print(ds, name, "done", "w12" if w12 else "-", "q3" if w13 else "-", flush=True)
f11.close()
f12.close()
print("DONE")
