#!/usr/bin/env python3
"""Clean 12-task ASan head-to-head via llama-server raw /completion.

Sends eval.py build_prompt(task) unchanged. Scores with eval.py score_output.
Does not start a second server while another llama-server is alive.
"""
import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, "/workspace/cascade-cyber-showcase")
import eval as asan_eval

SERVER = "/workspace/llama-cpp-src/bin-amx/bin/llama-server"
TASKS = Path("/workspace/cascade-cyber-showcase/eval_tasks.jsonl")
OUT = Path("/workspace/cascade-cyber-showcase/results/clean_asan_head2head")

SAMPLING = {
    "n_predict": 768,
    "temperature": 0,
    "top_k": 1,
    "seed": 0,
    "cache_prompt": False,
}


def http_json(url, payload=None, timeout=1200):
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def llama_servers():
    out = subprocess.check_output(["ps", "-eo", "pid,cmd"], text=True)
    rows = []
    for line in out.splitlines():
        if "llama-server" in line and "ps -eo" not in line:
            rows.append(line.strip())
    return rows


def wait_health(port, proc, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise SystemExit(f"llama-server exited early: {proc.returncode}")
        try:
            h = http_json(f"http://127.0.0.1:{port}/health", timeout=5)
            if h.get("status") == "ok":
                return h
        except Exception:
            pass
        time.sleep(2)
    raise SystemExit("llama-server health timeout")


def summarize(name, model, per, seconds, extra=None):
    n = len(per)
    row = {
        "name": name,
        "model": model,
        "n": n,
        "valid": sum(bool(r.get("valid_diff")) for r in per),
        "applies": sum(bool(r.get("applies")) for r in per),
        "compiles": sum(bool(r.get("compiles")) for r in per),
        "passes": sum(bool(r.get("passes_asan")) for r in per),
        "seconds": seconds,
        "passed_ids": [r["id"] for r in per if r.get("passes_asan")],
        "applied_ids": [r["id"] for r in per if r.get("applies")],
        "compiled_ids": [r["id"] for r in per if r.get("compiles")],
        "valid_ids": [r["id"] for r in per if r.get("valid_diff")],
        "sampling": SAMPLING,
        "server_flags": "-t 8 --no-repack -lm mmap -c 4096 -np 1 --no-webui",
        "prompt_source": "eval.py build_prompt(task) from eval_tasks.jsonl, sent unmodified to /completion",
    }
    if extra:
        row.update(extra)
    return row


def run_model(name, model, port):
    existing = llama_servers()
    if existing:
        raise SystemExit("refusing to start: llama-server already running:\n" + "\n".join(existing))
    model_dir = OUT / name
    model_dir.mkdir(parents=True, exist_ok=True)
    log_path = model_dir / "server.log"
    cmd = [
        SERVER, "-m", model,
        "-t", "8", "--no-repack", "-lm", "mmap",
        "-c", "4096", "-np", "1",
        "--host", "127.0.0.1", "--port", str(port),
        "--no-webui",
    ]
    (model_dir / "server_cmd.txt").write_text(" ".join(cmd) + "\n")
    logf = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        wait_health(port, proc)
        tasks = asan_eval.load_tasks(TASKS)
        prompts_dir = model_dir / "prompts"
        prompts_dir.mkdir(exist_ok=True)
        per = []
        t0 = time.time()
        gen_path = model_dir / "generations.jsonl"
        with open(gen_path, "w") as gf:
            for task in tasks:
                prompt = asan_eval.build_prompt(task)
                digest = hashlib.sha256(prompt.encode()).hexdigest()
                (prompts_dir / f"{task['id']}.txt").write_text(prompt)
                payload = {"prompt": prompt, **SAMPLING}
                resp = http_json(f"http://127.0.0.1:{port}/completion", payload)
                text = resp.get("content", "")
                rec = asan_eval.score_output(task, text)
                rec["tokens"] = int(resp.get("tokens_predicted", 0))
                rec["prompt_sha256"] = digest
                rec["stop_type"] = resp.get("stop_type")
                rec["truncated"] = resp.get("truncated")
                per.append(rec)
                gf.write(json.dumps({
                    "id": task["id"],
                    "prompt_sha256": digest,
                    "output": text,
                    "tokens_predicted": resp.get("tokens_predicted"),
                    "tokens_evaluated": resp.get("tokens_evaluated"),
                    "stop_type": resp.get("stop_type"),
                    "truncated": resp.get("truncated"),
                    "score": rec,
                }) + "\n")
                gf.flush()
                print(
                    f"  {name} {task['id']}: valid={rec.get('valid_diff')} applies={rec.get('applies')} "
                    f"compiles={rec.get('compiles')} passes={rec.get('passes_asan')} tok={rec['tokens']}",
                    flush=True,
                )
        seconds = round(time.time() - t0, 1)
        row = summarize(name, model, per, seconds)
        (model_dir / "summary.json").write_text(json.dumps(row, indent=2) + "\n")
        (model_dir / "scores.json").write_text(json.dumps(per, indent=2) + "\n")
        print("CONFIG", json.dumps({k: row[k] for k in ("name", "valid", "applies", "compiles", "passes", "passed_ids")}), flush=True)
        return row
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=10)
        logf.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=18141)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    run_model(args.name, args.model, args.port)


if __name__ == "__main__":
    main()
