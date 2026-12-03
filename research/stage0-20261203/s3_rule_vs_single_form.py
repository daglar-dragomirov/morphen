"""S-3 (W2): what the 1.2 item rule adds over one 1.2 form alone, TEST-C, with intervals. Descriptive (no decision rule).

Arms per item (registered TEST-C arms, reproduced exactly from the saved rows):
  v12 = frozen 1.2 (rule over rigid / liquid_v12 / assembled_v12 in the benchmark's 1.2 mode, 1.2 switch);
  agent12 = liquid_v12 alone; reviewer12 = assembled_v12 alone.
Endpoints: mean over cells of the cell mean of (v12 - single form); registered bootstrap (10,000 draws, seed 23, items
within each cell, AIME within the benchmark). All 21 cells, and the 18 cells without HoVer (the set merge).
Interpretation fixed before computing: the single-form arms ignore the switch (the form runs in every cell), as in the
registered descriptive arms '1.2 agent alone' / '1.2 reviewer alone'.
"""
from s0common import by_cell, dump, endpoint, fmt_ep, js, jl

rows = jl("tc_items.jsonl")
info = js("tc_cells.json")
C = by_cell(rows)


def v12(r):
    return r["r12"] if info[r["cell"]]["use12"] else r["sc"]["rigid"]


out = {}
for lab, sel in (("all 21 cells", None), ("18 cells without HoVer", lambda k: not k.endswith(":hover"))):
    for form, f in (("agent12", lambda r: r["sc"]["liquid_v12"]), ("reviewer12", lambda r: r["sc"]["assembled_v12"])):
        e = endpoint(C, v12, f, sel)
        out[f"{lab}: 1.2 - {form}"] = e
        print(f"{lab:24} 1.2 - {form:10} {fmt_ep(e)}")
print("\nper benchmark (3 cells each): 1.2 - agent12 | 1.2 - reviewer12")
per = {}
for ds in ("aime", "natplan", "hover", "toolhop", "bird", "gpqa", "ifbench"):
    sel = (lambda k, ds=ds: k.endswith(":" + ds))
    a = endpoint(C, v12, lambda r: r["sc"]["liquid_v12"], sel)
    b = endpoint(C, v12, lambda r: r["sc"]["assembled_v12"], sel)
    per[ds] = {"minus_agent": a, "minus_reviewer": b}
    print(f"  {ds:8} {fmt_ep(a):28} | {fmt_ep(b)}")
out["per_benchmark"] = per
dump(out, "s3_rule_vs_single_form.json")
