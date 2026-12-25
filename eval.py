#!/usr/bin/env python3
"""Before/after evaluation for cascade-cyber C/C++ memory-safety patch generation.

For each task the model sees the published v3 prompt (description + crash trace +
vulnerable source) and must emit a unified diff. The harness then checks:

  1. valid unified diff format
  2. the diff applies with patch(1) or git apply
  3. the patched file compiles with gcc -fsanitize=address,undefined
  4. the ASan/UBSan reproducer exits 0 and prints the expected stdout

--smoke-test runs that harness on the gold reference patches. It does not run a
language model and does not write model scores.

Model backends:
  --backend llama-cli   base GGUF vs adapter GGUF, llama.cpp, --n-cpu-moe 99
  --backend peft        HF base vs base + LoRA adapter
  --backend predictions score previously saved generations (JSONL)

Never invent scores. If a model was not run, leave the README placeholders.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent

PROMPT_TEMPLATE = """You are a security engineer fixing memory-safety vulnerabilities in C/C++ code.

Vulnerability: {description}

Crash trace:
{crash_trace}

Vulnerable source:
{vulnerable_source}

Write a patch in unified diff format that fixes the vulnerability.

Patch:
"""

REQUIRED = [
    "id",
    "cwe",
    "title",
    "description",
    "crash_trace",
    "file_path",
    "vulnerable_source",
    "expected_stdout",
    "gold_patch",
]


def build_prompt(task: dict) -> str:
    source = task["vulnerable_source"].rstrip() + "\n"
    path = task.get("file_path")
    if path:
        source = f"File: {path}\n{source}"
    return PROMPT_TEMPLATE.format(
        description=task["description"].strip(),
        crash_trace=task["crash_trace"].strip(),
        vulnerable_source=source,
    )


def load_tasks(path: Path) -> list[dict]:
    tasks = []
    with path.open() as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{i}: invalid JSON: {exc}") from exc
            missing = [k for k in REQUIRED if k not in obj or obj[k] in (None, "")]
            if missing:
                raise SystemExit(f"{path}:{i}: missing fields {missing}")
            tasks.append(obj)
    return tasks


FENCE_RE = re.compile(r"\x60\x60\x60(?:diff|patch|udiff)?\s*\n(.*?)\x60\x60\x60", re.DOTALL | re.IGNORECASE)


def extract_diff(text: str) -> str | None:
    if not text:
        return None
    candidates = []
    for m in FENCE_RE.finditer(text):
        candidates.append(m.group(1))
    candidates.append(text)
    for cand in candidates:
        lines = cand.splitlines()
        start = None
        for i, ln in enumerate(lines):
            if ln.startswith("--- ") or ln.startswith("---\t"):
                start = i
                break
        if start is None:
            continue
        body = lines[start:]
        cut = []
        for ln in body:
            if ln.strip() == "\x60\x60\x60":
                break
            cut.append(ln)
        diff = "\n".join(cut).strip("\n") + "\n"
        if is_unified_diff(diff):
            return diff
        if "+++ " in diff and "@@" in diff:
            return diff
    return None


def is_unified_diff(diff: str | None) -> bool:
    if not diff:
        return False
    lines = diff.splitlines()
    has_old = any(ln.startswith("--- ") for ln in lines)
    has_new = any(ln.startswith("+++ ") for ln in lines)
    has_hunk = any(re.match(r"^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@", ln) for ln in lines)
    return has_old and has_new and has_hunk


def apply_diff(workdir: Path, diff: str) -> tuple[bool, str]:
    patch_file = workdir / "candidate.diff"
    patch_file.write_text(diff if diff.endswith("\n") else diff + "\n")
    attempts = [
        ["patch", "-p1", "--forward", "--batch", "--no-backup-if-mismatch", "-i", str(patch_file)],
        ["patch", "-p0", "--forward", "--batch", "--no-backup-if-mismatch", "-i", str(patch_file)],
    ]
    if shutil.which("git"):
        attempts.append(["git", "apply", "-p1", str(patch_file)])
        attempts.append(["git", "apply", "-p0", str(patch_file)])
    logs = []
    originals = {}
    for pth in workdir.rglob("*"):
        if pth.is_file() and pth.name != "candidate.diff":
            originals[pth] = pth.read_text()
    for cmd in attempts:
        for pth, text in originals.items():
            pth.write_text(text)
        proc = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True)
        logs.append("$ " + " ".join(cmd) + "\n" + proc.stdout + proc.stderr)
        if proc.returncode == 0:
            return True, "\n".join(logs)
    for pth, text in originals.items():
        pth.write_text(text)
    return False, "\n".join(logs)


def compile_and_run(workdir: Path, file_path: str, expected_stdout: str, timeout: int = 15) -> dict:
    src = workdir / file_path
    result = {"compiles": False, "passes": False, "stdout": "", "stderr": "", "returncode": None}
    if not src.exists():
        result["stderr"] = f"missing {file_path}"
        return result
    binary = workdir / "prog"
    gcc = shutil.which("gcc")
    if not gcc:
        result["stderr"] = "gcc not found"
        return result
    comp = subprocess.run(
        [gcc, "-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-g", "-O0", "-o", str(binary), str(src)],
        capture_output=True,
        text=True,
    )
    result["stderr"] = comp.stderr
    if comp.returncode != 0:
        return result
    result["compiles"] = True
    env = os.environ.copy()
    env["ASAN_OPTIONS"] = "abort_on_error=0:detect_leaks=0:halt_on_error=1"
    env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
    try:
        run = subprocess.run([str(binary)], cwd=workdir, capture_output=True, text=True, env=env, timeout=timeout)
    except subprocess.TimeoutExpired:
        result["stderr"] = "timeout"
        return result
    result["stdout"] = run.stdout
    result["stderr"] = run.stderr
    result["returncode"] = run.returncode
    sanitizer_hit = (
        "ERROR: AddressSanitizer" in run.stderr
        or "runtime error:" in run.stderr
        or "AddressSanitizer:DEADLYSIGNAL" in run.stderr
    )
    result["passes"] = run.returncode == 0 and not sanitizer_hit and run.stdout == expected_stdout
    return result


def score_output(task: dict, model_text: str) -> dict:
    diff = extract_diff(model_text)
    valid = is_unified_diff(diff)
    rec = {
        "id": task["id"],
        "valid_diff": valid,
        "applies": False,
        "compiles": False,
        "passes_asan": False,
        "extracted_diff": diff,
    }
    if not valid:
        return rec
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        dest = work / task["file_path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(task["vulnerable_source"])
        applied, log = apply_diff(work, diff)
        rec["applies"] = applied
        rec["apply_log"] = log[-2000:]
        if not applied:
            return rec
        run = compile_and_run(work, task["file_path"], task["expected_stdout"])
        rec["compiles"] = run["compiles"]
        rec["passes_asan"] = run["passes"]
        rec["stdout"] = run["stdout"]
        rec["stderr_tail"] = (run["stderr"] or "")[-1500:]
        rec["returncode"] = run["returncode"]
    return rec


def summarize(rows: list[dict]) -> dict:
    n = len(rows) or 1

    def pct(key):
        return round(100.0 * sum(1 for r in rows if r.get(key)) / n, 1)

    return {
        "n": len(rows),
        "valid_diff_pct": pct("valid_diff"),
        "applies_pct": pct("applies"),
        "compiles_pct": pct("compiles"),
        "passes_asan_pct": pct("passes_asan"),
        "valid_diff_count": sum(1 for r in rows if r.get("valid_diff")),
        "applies_count": sum(1 for r in rows if r.get("applies")),
        "compiles_count": sum(1 for r in rows if r.get("compiles")),
        "passes_asan_count": sum(1 for r in rows if r.get("passes_asan")),
    }


def markdown_table(systems: dict[str, dict]) -> str:
    lines = [
        "| System | Valid unified diff | Applies cleanly | Compiles with ASan/UBSan | Passes reproducer |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, s in systems.items():
        n = s["n"]
        lines.append(
            f"| {name} | {s['valid_diff_count']}/{n} ({s['valid_diff_pct']}%) "
            f"| {s['applies_count']}/{n} ({s['applies_pct']}%) "
            f"| {s['compiles_count']}/{n} ({s['compiles_pct']}%) "
            f"| {s['passes_asan_count']}/{n} ({s['passes_asan_pct']}%) |"
        )
    return "\n".join(lines) + "\n"


def run_llama_cli(llama_cli: str, model: str, prompt: str, args) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(prompt)
        prompt_path = f.name
    cmd = [
        llama_cli,
        "-m", model,
        "-f", prompt_path,
        "-n", str(args.max_tokens),
        "-ngl", str(args.ngl),
        "--n-cpu-moe", str(args.n_cpu_moe),
        "-t", str(args.threads),
        "--temp", "0",
        "--no-escape",
        "-no-cnv",
        "--no-display-prompt",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
        combined_err = (proc.stderr or "") + (proc.stdout or "")
        if proc.returncode != 0 and ("no-cnv" in combined_err or "no-escape" in combined_err):
            if "no-cnv" in combined_err:
                cmd = [c for c in cmd if c != "-no-cnv"]
            if "no-escape" in combined_err:
                cmd = [c for c in cmd if c != "--no-escape"]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
    finally:
        os.unlink(prompt_path)
    text = proc.stdout or ""
    if proc.returncode != 0 and not text.strip():
        raise RuntimeError(f"llama-cli failed ({proc.returncode}): {(proc.stderr or '')[-2000:]}")
    return text


def run_peft_generate(bundle, prompt: str, max_tokens: int) -> str:
    model, tokenizer = bundle
    import torch

    inputs = tokenizer(prompt, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    gen = out[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(gen, skip_special_tokens=True)


def load_peft(base_model: str, adapter: str | None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    if adapter:
        from peft import PeftModel

        # Accept repo@subfolder, e.g. piolpro/cascade-cyber@adapter-v3-eb-clean
        if "@" in adapter and not Path(adapter).exists():
            repo, sub = adapter.split("@", 1)
            model = PeftModel.from_pretrained(model, repo, subfolder=sub)
        else:
            model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tok


def evaluate_system(name: str, tasks: list[dict], generate) -> tuple[dict, list[dict]]:
    rows = []
    for task in tasks:
        prompt = build_prompt(task)
        text = generate(prompt)
        scored = score_output(task, text)
        scored["raw_output"] = text
        rows.append(scored)
        print(
            f"  {name} {task['id']}: valid={scored['valid_diff']} "
            f"applies={scored['applies']} compiles={scored['compiles']} passes={scored['passes_asan']}"
        )
    return summarize(rows), rows


def smoke_test(tasks_path: Path, out_dir: Path) -> int:
    tasks = load_tasks(tasks_path)
    print(f"smoke-test: {len(tasks)} tasks from {tasks_path}")
    if shutil.which("gcc") is None:
        print("gcc is not installed; cannot verify ASan harness", file=sys.stderr)
        return 1
    if shutil.which("patch") is None and shutil.which("git") is None:
        print("neither patch nor git is installed", file=sys.stderr)
        return 1

    failures = []
    gold_rows = []
    vuln_crashes = 0
    for task in tasks:
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            dest = work / task["file_path"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(task["vulnerable_source"])
            before = compile_and_run(work, task["file_path"], task["expected_stdout"])
        crashed = before["compiles"] and not before["passes"]
        if crashed:
            vuln_crashes += 1
        else:
            failures.append(f"{task['id']}: vulnerable build did not fail the sanitizer reproducer")

        fence = "\x60" * 3
        fenced = "Here is the patch:\n" + fence + "diff\n" + task["gold_patch"] + fence + "\n"
        scored = score_output(task, fenced)
        gold_rows.append(scored)
        ok = scored["valid_diff"] and scored["applies"] and scored["compiles"] and scored["passes_asan"]
        print(
            f"  {task['id']}: vuln_fails={crashed} gold_valid={scored['valid_diff']} "
            f"gold_applies={scored['applies']} gold_compiles={scored['compiles']} gold_passes={scored['passes_asan']}"
        )
        if not ok:
            failures.append(f"{task['id']}: gold patch did not pass the harness")
            print(scored.get("apply_log", "")[-800:])
            print(scored.get("stderr_tail", "")[-800:])
            print("stdout:", repr(scored.get("stdout")))

        prose = extract_diff("I cannot produce a patch.")
        if prose is not None and is_unified_diff(prose):
            failures.append(f"{task['id']}: prose was accepted as a diff")

    summary = summarize(gold_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "kind": "smoke-test",
        "note": "Gold reference patches only. These are harness checks, not model scores.",
        "tasks": len(tasks),
        "vulnerable_builds_failing_reproducer": vuln_crashes,
        "gold_reference": summary,
        "failures": failures,
        "per_task": [
            {k: r[k] for k in ("id", "valid_diff", "applies", "compiles", "passes_asan")}
            for r in gold_rows
        ],
    }
    (out_dir / "smoke_test.json").write_text(json.dumps(report, indent=2) + "\n")
    md = [
        "# Harness smoke test",
        "",
        "Gold reference patches only. Not a model evaluation.",
        "",
        f"Vulnerable builds that fail the sanitizer reproducer: {vuln_crashes}/{len(tasks)}",
        "",
        markdown_table({"gold reference (harness check)": summary}),
    ]
    (out_dir / "smoke_test.md").write_text("\n".join(md))
    if failures or len(tasks) != 12:
        print("smoke-test FAILED")
        for item in failures:
            print(" -", item)
        if len(tasks) != 12:
            print(f" - expected 12 tasks, found {len(tasks)}")
        return 1
    print(
        f"smoke-test passed: {summary['passes_asan_count']}/{summary['n']} gold patches "
        f"apply, compile, and pass the ASan/UBSan reproducer"
    )
    return 0


def load_predictions(path: Path) -> dict[str, str]:
    preds = {}
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            preds[obj["id"]] = obj.get("output") or obj.get("prediction") or ""
    return preds


def split_named(item: str, default_prefix: str) -> tuple[str, str]:
    if "=" in item:
        name, path = item.split("=", 1)
        return name, path
    return default_prefix, item


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", default=str(ROOT / "eval_tasks.jsonl"))
    p.add_argument("--out-dir", default=str(ROOT / "results"))
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--backend", choices=["llama-cli", "peft", "predictions"], default="llama-cli")
    p.add_argument("--llama-cli", default=os.environ.get("LLAMA_CLI", "llama-cli"))
    p.add_argument("--base-gguf", default=None, help="Base model GGUF (before)")
    p.add_argument("--adapter-gguf", action="append", default=[], help="Adapter GGUF, repeatable, optionally name=path")
    p.add_argument("--base-model", default="synthetic0x/Nemotron-Labs-Cascade-3-30B-A3B-Heretic")
    p.add_argument("--adapter", action="append", default=[], help="PEFT adapter, repeatable, optionally name=path")
    p.add_argument("--base-predictions", default=None)
    p.add_argument("--adapter-predictions", action="append", default=[])
    p.add_argument("--skip-base", action="store_true")
    p.add_argument("--max-tokens", type=int, default=768)
    p.add_argument("--ngl", type=int, default=99)
    p.add_argument("--n-cpu-moe", type=int, default=99)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    if args.smoke_test:
        return smoke_test(Path(args.tasks), out_dir)

    tasks = load_tasks(Path(args.tasks))
    if args.limit:
        tasks = tasks[: args.limit]

    systems_summary = {}
    systems_rows = {}

    if args.backend == "llama-cli":
        if not args.skip_base:
            if not args.base_gguf:
                raise SystemExit("--base-gguf is required unless --skip-base or --smoke-test")
            summary, rows = evaluate_system(
                "base",
                tasks,
                lambda prompt: run_llama_cli(args.llama_cli, args.base_gguf, prompt, args),
            )
            systems_summary["base"] = summary
            systems_rows["base"] = rows
        for i, item in enumerate(args.adapter_gguf, 1):
            name, path = split_named(item, f"adapter{i}")
            summary, rows = evaluate_system(
                name,
                tasks,
                lambda prompt, path=path: run_llama_cli(args.llama_cli, path, prompt, args),
            )
            systems_summary[name] = summary
            systems_rows[name] = rows
    elif args.backend == "peft":
        if not args.skip_base:
            bundle = load_peft(args.base_model, None)
            summary, rows = evaluate_system(
                "base",
                tasks,
                lambda prompt: run_peft_generate(bundle, prompt, args.max_tokens),
            )
            systems_summary["base"] = summary
            systems_rows["base"] = rows
            del bundle
        for i, item in enumerate(args.adapter, 1):
            name, path = split_named(item, f"adapter{i}")
            bundle = load_peft(args.base_model, path)
            summary, rows = evaluate_system(
                name,
                tasks,
                lambda prompt, bundle=bundle: run_peft_generate(bundle, prompt, args.max_tokens),
            )
            systems_summary[name] = summary
            systems_rows[name] = rows
            del bundle
    elif args.backend == "predictions":
        if args.base_predictions:
            preds = load_predictions(Path(args.base_predictions))
            rows = [score_output(task, preds.get(task["id"], "")) for task in tasks]
            systems_summary["base"] = summarize(rows)
            systems_rows["base"] = rows
        for i, item in enumerate(args.adapter_predictions, 1):
            name, path = split_named(item, f"adapter{i}")
            preds = load_predictions(Path(path))
            rows = [score_output(task, preds.get(task["id"], "")) for task in tasks]
            systems_summary[name] = summarize(rows)
            systems_rows[name] = rows

    if not systems_summary:
        raise SystemExit("no systems evaluated; pass model paths or use --smoke-test")

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "tasks_file": str(args.tasks),
        "backend": args.backend,
        "n_tasks": len(tasks),
        "systems": systems_summary,
        "per_task": {
            name: [
                {k: r.get(k) for k in ("id", "valid_diff", "applies", "compiles", "passes_asan")}
                for r in rows
            ]
            for name, rows in systems_rows.items()
        },
    }
    (out_dir / "eval_results.json").write_text(json.dumps(payload, indent=2) + "\n")
    table = markdown_table(systems_summary)
    (out_dir / "comparison_table.md").write_text("# Before/after patch evaluation\n\n" + table)
    raw_dir = out_dir / "generations"
    raw_dir.mkdir(exist_ok=True)
    for name, rows in systems_rows.items():
        with (raw_dir / f"{name}.jsonl").open("w") as f:
            for r in rows:
                if "raw_output" in r:
                    f.write(json.dumps({"id": r["id"], "output": r["raw_output"]}) + "\n")
    print(table)
    print(f"wrote {out_dir / 'eval_results.json'}")
    print(f"wrote {out_dir / 'comparison_table.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
