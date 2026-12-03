"""MORPHEN Stage 0 - TEST-C per-item extraction (read-only; no model call; BIRD queries executed locally, read-only).
Reuses the registered loaders of scripts/tribes_testc_v12.py (imported as a module; its __main__ block does not run).
Writes /root/morphen-stage0/tc_items.jsonl and /root/morphen-stage0/tc_cells.json only."""
import importlib.util
import json
import sys

spec = importlib.util.spec_from_file_location("A", "/root/projects/rider-4d/scripts/tribes_testc_v12.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)
OUT = "/root/morphen-stage0/"
F6 = A.FORMS_ALL


def draft_row(r):
    if A.dead(r):
        return None
    d = (r.get("trajectory") or {}).get("draft")
    if d in (None, ""):
        return None
    return {"uid": r.get("uid"), "score": None, "error": None, "trajectory": {"answer": d}}


def view(ds, rows3, task, ex):
    v = A.item_view(ds, rows3, task if ds == "natplan" else None, ex)
    alive = A.checked(v)
    if ds == "toolhop":
        ans = {f: str((rows3[f].get("trajectory") or {}).get("answer") or "") for f in alive}
        alive = [f for f in alive if not (len(ans[f]) < 300 and A.REFUSAL.search(ans[f]))] or alive
    return v, alive


def two_vote(ds, rows3, task, ex):
    v, alive = view(ds, rows3, task, ex)
    g = {}
    for f in alive:
        g.setdefault(v["k"][f], []).append(f)
    big = max(g.values(), key=len) if g else []
    if len(big) >= 2:
        f = "assembled" if "assembled" in big else big[0]
    else:
        f = next((x for x in ("rigid", "assembled", "liquid") if x in alive), "rigid")
    return rows3[f]["score"]


def agree(ds, ra, rb, task, ea=None, eb=None):
    """1 iff both rows are alive (item_view) and have the same answer key; no checker."""
    if ra is None or rb is None:
        return 0
    v = A.item_view(ds, {"rigid": ra, "assembled": rb}, task if ds == "natplan" else None,
                    {"rigid": ea, "assembled": eb} if ds == "bird" else None)
    return int("rigid" in v["k"] and "assembled" in v["k"] and v["k"]["rigid"] == v["k"]["assembled"])


def lazy_full(ds, rows3, task, ex):
    """the package's lazy full mode: program and reviewer agree (alive, same key) -> the reviewer, agent not run."""
    v = A.item_view(ds, rows3, task if ds == "natplan" else None, ex)
    if "rigid" in v["k"] and "assembled" in v["k"] and v["k"]["rigid"] == v["k"]["assembled"]:
        return rows3["assembled"]["score"]
    return A.rule(ds, "full", rows3, task, ex)


def jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else 1.0


def mono(prog, lists, cap=24):
    """monotone merge: every program title kept; free slots up to the budget filled by the vote order."""
    out = list(prog)
    for t in A.merge(lists, cap=10 ** 6):
        if len(out) >= max(cap, len(prog)):
            break
        if t not in out:
            out.append(t)
    return out


cells = {}
fo = open(OUT + "tc_items.jsonl", "w")
for opt, ds, name in A.CELLS:
    its = A.items(ds, opt)
    t1 = A.run_dir(name, len(its))
    R = {f: A.repaired(name, f, A.load(f"{t1}/eval-selu-DEV-{f}.jsonl"))[0] for f in F6}
    uids = sorted(R["rigid"])
    D = {k: {u: draft_row(R[k][u]) for u in uids} for k in ("assembled", "assembled_v12")}
    ex = {}
    if ds == "bird":
        db = json.load(open(A.tdir(ds, opt) / "manifest.json"))["db_dir"]

        def bexec(u, r):
            if r is None or A.dead(r):
                return None
            q = A.w95._bird_sql((r.get("trajectory") or {}).get("answer"))
            if not q:
                return {"ok": False}
            d = its[u]["db_id"]
            return A.w95._bird_run(f"{db}/{d}/{d}.sqlite", q)
        futs = {(f, u): A.pool.submit(bexec, u, R[f][u]) for f in F6 for u in uids}
        futs.update({("draft_" + k, u): A.pool.submit(bexec, u, D[k][u]) for k in D for u in uids})
        ex = {k: fu.result() for k, fu in futs.items()}
    c11 = A.DEC11["cells"][f"{opt}:{ds}"]
    c12 = A.DEC12["cells"][f"{opt}:{ds}"]
    m11 = {"fullv": "full"}.get(A.DEC11["mode_by_benchmark"][ds], A.DEC11["mode_by_benchmark"][ds])
    m12 = A.DEC12["benchmarks"][ds]["mode"]
    s = json.load(open(t1 + "/worker-summary.json"))
    cells[f"{opt}:{ds}"] = {"opt": opt, "ds": ds, "name": name, "n": len(uids), "use11": c11["switch_use_ladder"],
                            "use12": c12["use_layer"], "m11": m11, "m12": m12,
                            "usd": (s.get("rider_select_universal") or {}).get("DEV", {}).get("usd_per_item_marginal"),
                            "stock_usd": (s.get("stock_client") or {}).get("usd")}
    for u in uids:
        task = its[u]

        def E(f):
            return ex.get((f, u)) if ds == "bird" else None
        r11 = {"rigid": R["rigid"][u], "liquid": R["liquid"][u], "assembled": R["assembled"][u]}
        r12 = {"rigid": R["rigid"][u], "liquid": R["liquid_v12"][u], "assembled": R["assembled_v12"][u]}
        r13 = {"rigid": R["rigid_hi"][u], "liquid": R["liquid_v12"][u], "assembled": R["assembled_v12"][u]}
        e11 = {"rigid": E("rigid"), "liquid": E("liquid"), "assembled": E("assembled")} if ds == "bird" else None
        e12 = {"rigid": E("rigid"), "liquid": E("liquid_v12"), "assembled": E("assembled_v12")} if ds == "bird" else None
        e13 = {"rigid": E("rigid_hi"), "liquid": E("liquid_v12"), "assembled": E("assembled_v12")} if ds == "bird" else None
        full = "merge" if ds == "hover" else "full"
        rec = {"cell": f"{opt}:{ds}", "ds": ds, "opt": opt, "u": u,
               "sc": {f: float(R[f][u]["score"] or 0) for f in F6},
               "dead": {f: int(A.dead(R[f][u])) for f in F6},
               "r11": A.rule(ds, m11, r11, task, e11), "r12": A.rule(ds, m12, r12, task, e12),
               "r12full": A.rule(ds, full, r12, task, e12), "r12lite": A.rule(ds, "lite", r12, task, e12),
               "r13f": A.rule(ds, full, r13, task, e13),
               "tv11": two_vote(ds, r11, task, e11), "tv12": two_vote(ds, r12, task, e12),
               "ag_rig_asm11": agree(ds, R["rigid"][u], R["assembled"][u], task, E("rigid"), E("assembled")),
               "ag_rig_asm12": agree(ds, R["rigid"][u], R["assembled_v12"][u], task, E("rigid"), E("assembled_v12")),
               "ag_rig_draft11": agree(ds, R["rigid"][u], D["assembled"][u], task, E("rigid"), E("draft_assembled")),
               "ag_rig_draft12": agree(ds, R["rigid"][u], D["assembled_v12"][u], task, E("rigid"), E("draft_assembled_v12")),
               "has_draft12": int(D["assembled_v12"][u] is not None)}
        if ds != "hover":
            rec["lazy12"] = lazy_full(ds, r12, task, e12)
            rec["lazy11"] = lazy_full(ds, r11, task, e11)
        else:
            g = {" ".join(d["key"].lower().split()) for d in task["supporting_facts"]}
            for tag, rr in (("11", r11), ("12", r12)):
                T = {f: A.titles(rr[f]) for f in ("rigid", "assembled", "liquid")}
                L3 = [T["assembled"], T["rigid"], T["liquid"]]
                L2 = [T["assembled"], T["rigid"]]
                rec["hv" + tag] = {"merge3": float(g <= set(A.merge(L3))), "mono3": float(g <= set(mono(T["rigid"], L3))),
                                   "merge2": float(g <= set(A.merge(L2))), "mono2": float(g <= set(mono(T["rigid"], L2))),
                                   "jac": jac(T["rigid"], T["assembled"]), "n_rig": len(T["rigid"]),
                                   "n_merge3": len(A.merge(L3))}
        fo.write(json.dumps(rec) + "\n")
    print(opt, ds, name, len(uids), flush=True)
fo.close()
json.dump(cells, open(OUT + "tc_cells.json", "w"), indent=1)
print("DONE")
