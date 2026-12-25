#!/usr/bin/env python3
"""Greedy multiple-choice QA benchmark using llama-server (one model load per model).

Each question is sent as a raw completion prompt (no chat template), identical across models.
The answer is the first standalone letter A-D in the generated text; no letter counts as wrong.
"""
import argparse, json, os, re, subprocess, time, urllib.request

PROMPT = (
    "Answer the following multiple-choice question about C/C++ memory safety and security.\n"
    "Reply with only the letter of the correct choice.\n\n"
    "Question: {question}\n"
    "A. {A}\nB. {B}\nC. {C}\nD. {D}\n"
    "Answer:"
)
LETTER_RE = re.compile(r"(?<![A-Za-z])([ABCD])(?![A-Za-z])")

def post(url, payload, timeout=900):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def wait_health(port, proc, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError("server exited early")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError("server health timeout")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "questions.jsonl"))
    ap.add_argument("--server", default="/workspace/llama-cpp-src/bin-amx/bin/llama-server")
    ap.add_argument("--model", action="append", required=True, help="name=path")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--n-predict", type=int, default=128)
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    qs = [json.loads(l) for l in open(a.questions) if l.strip()]
    os.makedirs(a.out, exist_ok=True)
    summary = {}
    for spec in a.model:
        name, path = spec.split("=", 1)
        log = open(os.path.join(a.out, f"server_{name}.log"), "w")
        cmd = [a.server, "-m", path, "-t", str(a.threads), "--no-repack", "-lm", "mmap", "-c", "4096",
               "--host", "127.0.0.1", "--port", str(a.port), "--no-webui"]
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        rows = []
        t0 = time.time()
        try:
            wait_health(a.port, proc)
            for q in qs:
                prompt = PROMPT.format(question=q["question"], **q["choices"])
                resp = post(f"http://127.0.0.1:{a.port}/completion", {
                    "prompt": prompt, "n_predict": a.n_predict, "temperature": 0, "seed": 0,
                    "top_k": 1, "cache_prompt": False,
                })
                text = resp.get("content", "")
                m = LETTER_RE.search(text.replace("</think>", " "))
                pred = m.group(1) if m else None
                rows.append(dict(id=q["id"], gold=q["answer"], pred=pred, correct=pred == q["answer"],
                                 stopped_eos=resp.get("stopped_eos"), tokens_predicted=resp.get("tokens_predicted"),
                                 output=text))
                print(f"{name} {q['id']} gold={q['answer']} pred={pred} ok={pred == q['answer']} out={text.strip()[:80]!r}", flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill(); proc.wait()
            log.close()
        n_ok = sum(r["correct"] for r in rows)
        summary[name] = dict(correct=n_ok, n=len(rows), pct=round(100.0 * n_ok / len(rows), 1) if rows else None,
                             unparsed=sum(r["pred"] is None for r in rows), seconds=round(time.time() - t0, 1), model=path,
                             n_predict=a.n_predict, decoding="greedy temperature=0 top_k=1 seed=0")
        with open(os.path.join(a.out, f"{name}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(name, summary[name], flush=True)
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
