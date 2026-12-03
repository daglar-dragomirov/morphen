"""MORPHEN Stage 0 - TEST-B per-item extraction (1.1 forms; read-only; no model call; BIRD queries run locally, read-only).
Reuses the registered loaders of scripts/tribes_testb_v11.py (imported as a module; its __main__ block does not run).
Writes /root/morphen-stage0/tb_items.jsonl and tb_cells.json only."""
import importlib.util
import json

spec = importlib.util.spec_from_file_location("Bm", "/root/projects/rider-4d/scripts/tribes_testb_v11.py")
Bm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(Bm)
OUT = "/root/morphen-stage0/"
FORMS = ("rigid", "liquid", "assembled")


def draft_row(r):
    if Bm.dead(r):
        return None
    d = (r.get("trajectory") or {}).get("draft")
    if d in (None, ""):
        return None
    return {"uid": r.get("uid"), "score": None, "error": None, "trajectory": {"answer": d}}


def view(ds, rows3, ex):
    v = Bm.item_view(ds, rows3, None, ex)
    alive = Bm.checked(v)
    if ds == "toolhop":
        ans = {f: str((rows3[f].get("trajectory") or {}).get("answer") or "") for f in alive}
        alive = [f for f in alive if not (len(ans[f]) < 300 and Bm.REFUSAL.search(ans[f]))] or alive
    return v, alive


def rule(ds, mode, rows3, ex, gold=None):
    if ds == "hover":
        return float(gold <= set(Bm.merge([Bm.titles(rows3["assembled"]), Bm.titles(rows3["rigid"]), Bm.titles(rows3["liquid"])])))
    v, alive = view(ds, rows3, ex)
    f = Bm.lite_pick(alive) if mode == "lite" else Bm.pick(v, alive)
    return rows3[f]["score"]


def two_vote(ds, rows3, ex):
    v, alive = view(ds, rows3, ex)
    g = {}
    for f in alive:
        g.setdefault(v["k"][f], []).append(f)
    big = max(g.values(), key=len) if g else []
    f = ("assembled" if "assembled" in big else big[0]) if len(big) >= 2 else \
        next((x for x in ("rigid", "assembled", "liquid") if x in alive), "rigid")
    return rows3[f]["score"]


def agree(ds, ra, rb, ea=None, eb=None):
    if ra is None or rb is None:
        return 0
    v = Bm.item_view(ds, {"rigid": ra, "assembled": rb}, None, {"rigid": ea, "assembled": eb} if ds == "bird" else None)
    return int("rigid" in v["k"] and "assembled" in v["k"] and v["k"]["rigid"] == v["k"]["assembled"])


def lazy_full(ds, rows3, ex):
    v = Bm.item_view(ds, rows3, None, ex)
    if "rigid" in v["k"] and "assembled" in v["k"] and v["k"]["rigid"] == v["k"]["assembled"]:
        return rows3["assembled"]["score"]
    return rule(ds, "full", rows3, ex)


def jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else 1.0


def mono(prog, lists, cap=24):
    out = list(prog)
    for t in Bm.merge(lists, cap=10 ** 6):
        if len(out) >= max(cap, len(prog)):
            break
        if t not in out:
            out.append(t)
    return out


cells = {}
fo = open(OUT + "tb_items.jsonl", "w")
for opt, ds, name in Bm.CELLS:
    m = Bm.man(ds)
    n = m["TEST_n"]
    t1 = Bm.run_dir("x1", name, list(FORMS) + (["rigid2", "rigid3"] if ds == "hover" else []), n)
    R = {f: Bm.repaired("x1", name, f, Bm.load(f"{t1}/eval-selu-DEV-{f}.jsonl"))[0] for f in FORMS}
    if ds == "hover":
        for f in ("rigid2", "rigid3"):
            R[f] = Bm.load_extra(t1, f)
    rows = {Bm.uid_of(ds, x): x for x in Bm.items(ds)}
    uids = sorted(R["rigid"])
    D = {u: draft_row(R["assembled"][u]) for u in uids}
    ex = {}
    if ds == "bird":
        db = m["db_dir"]

        def bexec(u, r):
            if r is None or Bm.dead(r):
                return None
            q = Bm.w92._bird_sql((r.get("trajectory") or {}).get("answer"))
            if not q:
                return {"ok": False}
            d = rows[u]["db_id"]
            return Bm.w92._bird_run(f"{db}/{d}/{d}.sqlite", q)
        futs = {(f, u): Bm.pool.submit(bexec, u, R[f][u]) for f in FORMS for u in uids}
        futs.update({("draft", u): Bm.pool.submit(bexec, u, D[u]) for u in uids})
        ex = {k: fu.result() for k, fu in futs.items()}
    c = Bm.DEC["cells"][f"{opt}:{ds}"]
    mode = Bm.DEC["mode_by_benchmark"][ds]
    s = {}
    try:
        s = json.load(open(t1 + "/worker-summary.json"))
    except Exception:
        pass
    cells[f"{opt}:{ds}"] = {"opt": opt, "ds": ds, "name": name, "n": len(uids), "use11": c["switch_use_ladder"], "m11": mode,
                            "usd": (s.get("rider_select_universal") or {}).get("DEV", {}).get("usd_per_item_marginal")}
    for u in uids:
        r3 = {f: R[f][u] for f in FORMS}
        e3 = {f: ex.get((f, u)) for f in FORMS} if ds == "bird" else None
        gold = None
        if ds == "hover":
            gold = {" ".join(d["key"].lower().split()) for d in rows[u]["supporting_facts"]}
        rec = {"cell": f"{opt}:{ds}", "ds": ds, "opt": opt, "u": u, "sc": {f: float(R[f][u]["score"] or 0) for f in FORMS},
               "dead": {f: int(Bm.dead(R[f][u])) for f in FORMS},
               "r11": rule(ds, "lite" if mode == "lite" else "full", r3, e3, gold), "r11full": rule(ds, "full", r3, e3, gold),
               "tv11": two_vote(ds, r3, e3),
               "ag_rig_asm11": agree(ds, R["rigid"][u], R["assembled"][u], ex.get(("rigid", u)), ex.get(("assembled", u))),
               "ag_rig_draft11": agree(ds, R["rigid"][u], D[u], ex.get(("rigid", u)), ex.get(("draft", u)))}
        if ds != "hover":
            rec["lazy11"] = lazy_full(ds, r3, e3)
        else:
            T = {f: Bm.titles(R[f][u]) for f in ("rigid", "assembled", "liquid", "rigid2", "rigid3")}
            L3 = [T["assembled"], T["rigid"], T["liquid"]]
            L2 = [T["assembled"], T["rigid"]]
            rec["hv11"] = {"merge3": float(gold <= set(Bm.merge(L3))), "mono3": float(gold <= set(mono(T["rigid"], L3))),
                           "merge2": float(gold <= set(Bm.merge(L2))), "mono2": float(gold <= set(mono(T["rigid"], L2))),
                           "prog_x3": float(gold <= set(Bm.merge([T["rigid"], T["rigid2"], T["rigid3"]]))),
                           "jac": jac(T["rigid"], T["assembled"]), "n_rig": len(T["rigid"])}
        fo.write(json.dumps(rec) + "\n")
    print(opt, ds, name, len(uids), flush=True)
fo.close()
json.dump(cells, open(OUT + "tb_cells.json", "w"), indent=1)
print("DONE")
