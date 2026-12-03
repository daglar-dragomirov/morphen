"""Copy /root/projects/glitchmap/experiments/xm/proxy.py to /root/morphen-stage1/proxy.py (the original is not touched)
and patch the copy: log each request's sampling parameters as received from the client (before any proxy default) and
as sent; own X-Title / stop message / unit prefix."""
from pathlib import Path
s = Path("/root/projects/glitchmap/experiments/xm/proxy.py").read_text()
rep = [
    ('        req_model = body.get("model")\n',
     '        req_model = body.get("model")\n'
     '        P = ("reasoning", "reasoning_effort", "max_tokens", "max_completion_tokens", "temperature", "top_p", "top_k",\n'
     '             "provider", "n")\n'
     '        req_params = {k: body.get(k) for k in P if k in body}\n'),
    ('        if req_model != body["model"]:\n',
     '        row["req_params"] = req_params\n'
     '        row["sent_params"] = {k: body.get(k) for k in P if k in body}\n'
     '        row["req_keys"] = sorted(k for k in body if k != "messages")\n'
     '        if req_model != body["model"]:\n'),
    ('"X-Title": "glitchmap-xm"', '"X-Title": "morphen-stage1"'),
    ('f"glitchmap-xm budget stop: {stopped_reason}"', 'f"morphen-stage1 budget stop: {stopped_reason}"'),
    ('["systemctl", "stop", f"glitchmap-xm-{UNIT_GLOB}"]', '["systemctl", "stop", f"morphen-stage1-run-{UNIT_GLOB}"]'),
    ('f"stops glitchmap-xm-{UNIT_GLOB}"', 'f"stops morphen-stage1-run-{UNIT_GLOB}"'),
]
for a, b in rep:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
s = s.replace('"""Budget proxy for the GLITCHMAP vs AdaMAST run:', '"""MORPHEN Stage 1 copy (request parameters logged) of the budget proxy of the GLITCHMAP vs AdaMAST run:', 1)
Path("/root/morphen-stage1/proxy").mkdir(parents=True, exist_ok=True)
Path("/root/morphen-stage1/proxy.py").write_text(s)
compile(s, "proxy.py", "exec")
print("patched ok")
