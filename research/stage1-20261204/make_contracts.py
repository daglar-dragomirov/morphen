"""MORPHEN Stage 1 (analysis section 4.2): contracts for the dollar-matched self-consistency control.

For each of the 9 TEST-C cells of AIME 2026, NATURAL PLAN and GPQA-extended, the cell's own TEST-C T1 contract (the one
that produced the registered rows, found as tribes_testc_v12.run_dir finds the run) is copied unchanged except:
  forms    = rigid_sc1, rigid_sc2, rigid_sc3: three NEW independent samples of the cell's own program, each with the
             TEST-C control's form settings (form_lm = reasoning effort high, max_tokens 32,768 - exactly rigid_hi's),
             each its own uncached stock dspy.LM (worker v95: '<form><suffix>' = another independent sample);
  provider = wafer/us (open-inference no longer serves GLM 5.3 Flash; the proxy pins it for every call anyway);
  output_name / max_usd / max_workers for this stage; uid_subset only for the smoke test.
Nothing else is changed (worker v95 unchanged, same program, items, scoring, parse retry 3).
Usage: make_contracts.py full|smoke   -> /root/morphen-stage1/contracts/<mode>/<cell>.json"""
import glob
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

MODE = sys.argv[1]
assert MODE in ("full", "smoke")
spec = importlib.util.spec_from_file_location("A", "/root/projects/rider-4d/scripts/tribes_testc_v12.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)
LR = A.LR
OUTDIR = Path(f"/root/morphen-stage1/contracts/{MODE}")
OUTDIR.mkdir(parents=True, exist_ok=True)
CELLS = [(o, d, n) for o, d, n in A.CELLS if d in ("aime", "natplan", "gpqa")]
CAP = {"aime": 3.0, "natplan": 1.0, "gpqa": 1.5}  # per-cell worker cap (est. 2.0 / 0.42 / 0.74 USD)
SMOKE_CELL = {"aime": "j6a", "natplan": "ptnp", "gpqa": "j6g"}  # smoke: 2 items of the GEPA cell of each benchmark
SMOKE_CAP = {"natplan": 0.04, "gpqa": 0.06, "aime": 0.20}  # smoke: sum 0.30 USD (est. 0.017 / 0.045 / 0.134)
FORMS = ["rigid_sc1", "rigid_sc2", "rigid_sc3"]
W = "/root/projects/rider-4d/src/rider4d/fieldsuite_worker_v95.py"
wsha = hashlib.sha256(Path(W).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
plan = []
for opt, ds, name in CELLS:
    if MODE == "smoke" and SMOKE_CELL[ds] != name:
        continue
    its = A.items(ds, opt)
    t1 = A.run_dir(name, len(its))
    run = t1[len(LR):].split("/")[0]
    cs = [p for p in glob.glob(LR + run + "/repo/configs/operational/*.json")
          if json.loads(Path(p).read_bytes()).get("output_name") == f"fieldsuite-v04-c1{name}"]
    assert len(cs) == 1, cs
    c = json.loads(Path(cs[0]).read_bytes())
    assert c["worker"].endswith("fieldsuite_worker_v95.py") and c["worker_lf_sha256"] == wsha, "worker differs"
    hi = c["select"]["form_lm"]["rigid_hi"]
    assert hi == {"max_tokens": 32768, "reasoning": {"effort": "high"}}, hi
    src = {"cell": name, "optimizer": opt, "benchmark": ds, "t1_run": run, "t1_contract": cs[0],
           "t1_contract_sha256": hashlib.sha256(Path(cs[0]).read_bytes()).hexdigest()}
    sel = dict(c["select"])
    for k in ("form_rev9", "form_retry", "form_demos", "replay_from", "repair_transport_errors", "repair_dead_rows",
              "rerun_forms", "verifier_v2", "uid_subset", "limit"):
        sel.pop(k, None)
    sel.update(forms=FORMS, roles=["DEV"], forms_only=True, parse_retry=3, form_lm={f: dict(hi) for f in FORMS})
    if MODE == "smoke":
        uids = sorted(A.items(ds, opt))[:2]
        sel["uid_subset"] = {"DEV": uids}
    c["select"] = sel
    c["model"] = dict(c["model"], provider_tag="wafer/us")
    c.update(output_name=f"morphen-s1-{MODE}-{name}", max_usd=SMOKE_CAP[ds] if MODE == "smoke" else CAP[ds], max_workers=16,
             worker=W, stage1_of_cell=src, scientific_role="MORPHEN_STAGE1_SC3_CONTROL",
             question=("MORPHEN Stage 1 (MORPHEN-FINAL-ANALYSIS-FABLE-20261203 section 4.2): three new independent samples "
                       "of the cell's program at reasoning effort high on its TEST-C items; SC@3 = majority vote over the "
                       "task answer key, ties to the first sample."))
    for k in ("node_id", "contract_path", "round", "decision_rule", "testc_of_cell"):
        c.pop(k, None)
    p = OUTDIR / f"{name}.json"
    p.write_text(json.dumps(c, indent=1, sort_keys=True) + "\n")
    plan.append({"cell": name, "ds": ds, "opt": opt, "n": len(sel.get("uid_subset", {}).get("DEV") or its),
                 "contract": str(p), "max_usd": c["max_usd"], "venv": c["venv"]})
    print(name, ds, opt, plan[-1]["n"], "items", "cap", c["max_usd"], "from run", run[:8])
if MODE == "smoke":  # cheapest first; run_stage1 refuses a cell whose cap would take the smoke past 0.30 USD
    plan.sort(key=lambda p: list(SMOKE_CAP).index(p["ds"]))
(OUTDIR / "plan.json").write_text(json.dumps(plan, indent=1))
