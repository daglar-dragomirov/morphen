"""MORPHEN Stage 1 runner. Runs the unchanged worker v95 ('run' mode, as fieldsuite_run_v2 does) once per cell,
cells one after another (each worker uses at most 16 threads -> at most 16 parallel model calls in total), every model
call through the budget proxy morphen-stage1-proxy (127.0.0.1:8797, hard cap 12 USD, GLM pinned to wafer/us, ledger
/root/morphen-stage1/proxy/ledger.jsonl, tagged per cell). Refuses to start a cell when the proxy is down or stopped.
Skips cells whose worker-summary.json says complete (safe to relaunch). Then runs analyze.py.
Usage (detached): setsid nohup /root/projects/rider-4d/.venv/bin/python \
        /root/morphen-stage1/run_stage1.py full > /root/morphen-stage1/run-full.log 2>&1 < /dev/null &"""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

MODE = sys.argv[1]
ROOT = Path("/root/morphen-stage1")
PORT = 8797
plan = json.loads((ROOT / f"contracts/{MODE}/plan.json").read_text())


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def proxy_ok():
    try:
        s = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/", timeout=10).read())
        return bool(s.get("ok")) and not s.get("stopped") and not (ROOT / "proxy/STOP").exists(), s
    except Exception as e:  # noqa: BLE001
        return False, {"error": type(e).__name__}


for cell in plan:
    out = ROOT / "runs" / MODE / cell["cell"] / "worker"
    ws = out / "worker-summary.json"
    if ws.exists() and json.loads(ws.read_text()).get("complete"):
        log(cell["cell"], "already complete, skipped")
        continue
    ok, st = proxy_ok()
    if not ok:
        log("STOP: proxy not usable", st)
        sys.exit(2)
    if MODE == "smoke" and st.get("spent_usd", 0) + cell["max_usd"] > 0.30 + 1e-9:
        log("STOP: smoke budget 0.30 USD would be exceeded", st.get("spent_usd"), cell["max_usd"])
        sys.exit(4)
    log(cell["cell"], cell["ds"], cell["n"], "items; proxy spent so far", round(st.get("spent_usd", 0), 4))
    env = dict(os.environ, OPENROUTER_API_BASE=f"http://127.0.0.1:{PORT}/t/s1-{MODE}-{cell['cell']}/v1")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.parent / "worker.stdout", "ab") as so, open(out.parent / "worker.stderr", "ab") as se:
        rc = subprocess.run([cell["venv"] + "/bin/python", "-u", "/root/projects/rider-4d/src/rider4d/fieldsuite_worker_v95.py",
                             "run", cell["contract"], str(out)], cwd=str(ROOT), env=env, stdout=so, stderr=se).returncode
    done = ws.exists() and json.loads(ws.read_text()).get("complete")
    log(cell["cell"], "exit", rc, "complete" if done else "NOT complete")
    if (out / "TERMINAL-STOP.json").exists():
        log("TERMINAL-STOP", (out / "TERMINAL-STOP.json").read_text()[:300])
        sys.exit(3)
subprocess.run([sys.executable, str(ROOT / "analyze.py"), MODE], cwd=str(ROOT))
