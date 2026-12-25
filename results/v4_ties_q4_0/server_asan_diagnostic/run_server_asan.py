#!/usr/bin/env python3
"""Diagnostic only: score the merged GGUF with the stage2 server harness (raw /completion, no escape rewriting).
Not the apples-to-apples eval.py gate."""
import json, sys, time, urllib.request
from pathlib import Path
sys.path.insert(0, "/workspace/cascade-cyber-showcase")
import eval as asan_eval

PORT = 18131
OUT = Path("/workspace/cascade-cyber-showcase/results/v4_ties_q4_0/server_asan_diagnostic")

def http_json(url, payload=None, timeout=900):
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

tasks = asan_eval.load_tasks(Path("/workspace/cascade-cyber-showcase/eval_tasks.jsonl"))
per = []
with open(OUT / "generations.jsonl", "w") as gf:
    for task in tasks:
        prompt = asan_eval.build_prompt(task)
        resp = http_json(f"http://127.0.0.1:{PORT}/completion", {
            "prompt": prompt,
            "n_predict": 768,
            "temperature": 0,
            "top_k": 1,
            "seed": 0,
            "cache_prompt": False,
        })
        text = resp.get("content", "")
        rec = asan_eval.score_output(task, text)
        rec["tokens"] = int(resp.get("tokens_predicted", 0))
        per.append(rec)
        gf.write(json.dumps({"id": task["id"], "output": text, "score": rec}) + "\n")
        gf.flush()
        print(f"  merged_server {task['id']}: valid={rec.get('valid_diff')} applies={rec.get('applies')} compiles={rec.get('compiles')} passes={rec.get('passes_asan')} tok={rec['tokens']}", flush=True)

row = {
    "name": "v4_ties_q4_0_server_diagnostic",
    "note": "Diagnostic. Same server /completion settings as stage2_asan.py. Not the eval.py gate.",
    "n": len(per),
    "valid": sum(bool(r.get("valid_diff")) for r in per),
    "applies": sum(bool(r.get("applies")) for r in per),
    "compiles": sum(bool(r.get("compiles")) for r in per),
    "passes": sum(bool(r.get("passes_asan")) for r in per),
    "passed_ids": [r["id"] for r in per if r.get("passes_asan")],
    "applied_ids": [r["id"] for r in per if r.get("applies")],
}
(OUT / "summary.json").write_text(json.dumps(row, indent=2))
print("CONFIG", row, flush=True)
