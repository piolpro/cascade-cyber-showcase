#!/usr/bin/env python3
"""Greedy multiple-choice QA benchmark. Each question is one raw completion prompt.
The model's answer is the first standalone letter A-D in the generated text."""
import argparse, json, re, subprocess, tempfile, os, sys, time

PROMPT = (
    "Answer the following multiple-choice question about C/C++ memory safety and security.\n"
    "Reply with only the letter of the correct choice.\n\n"
    "Question: {question}\n"
    "A. {A}\nB. {B}\nC. {C}\nD. {D}\n"
    "Answer:"
)
LETTER_RE = re.compile(r"(?<![A-Za-z])([ABCD])(?![A-Za-z])")

def generate(binary, model, prompt, threads, n_predict, timeout):
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(prompt)
        path = f.name
    cmd = [binary, "-m", model, "-f", path, "-n", str(n_predict), "-t", str(threads),
           "--temp", "0", "--seed", "0", "-no-cnv", "--no-display-prompt", "--no-repack", "-lm", "mmap"]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    finally:
        os.unlink(path)
    return p.stdout or "", p.returncode

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=os.path.join(os.path.dirname(__file__), "questions.jsonl"))
    ap.add_argument("--binary", default="/workspace/llama-cpp-src/bin-amx/bin/llama-completion")
    ap.add_argument("--model", action="append", required=True, help="name=path")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--n-predict", type=int, default=16)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    qs = [json.loads(l) for l in open(a.questions) if l.strip()]
    if not qs:
        ap.error("Question file contains no questions.")
    os.makedirs(a.out, exist_ok=True)
    summary = {}
    for spec in a.model:
        name, path = spec.split("=", 1)
        rows = []
        t0 = time.time()
        for q in qs:
            prompt = PROMPT.format(question=q["question"], **q["choices"])
            text, rc = generate(a.binary, path, prompt, a.threads, a.n_predict, a.timeout)
            if rc != 0:
                sys.exit(f"{name} {q['id']}: generator exited with status {rc}; not scoring partial output")
            m = LETTER_RE.search(text.replace("</think>", " "))
            pred = m.group(1) if m else None
            rows.append(dict(id=q["id"], gold=q["answer"], pred=pred, correct=pred == q["answer"], rc=rc, output=text))
            print(f"{name} {q['id']} gold={q['answer']} pred={pred} ok={pred == q['answer']} out={text.strip()[:60]!r}", flush=True)
        n_ok = sum(r["correct"] for r in rows)
        summary[name] = dict(correct=n_ok, n=len(rows), pct=round(100.0 * n_ok / len(rows), 1),
                             unparsed=sum(r["pred"] is None for r in rows), seconds=round(time.time() - t0, 1), model=path)
        with open(os.path.join(a.out, f"{name}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(name, summary[name], flush=True)
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
