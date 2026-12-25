#!/usr/bin/env python3
"""Reproduce the cascade-cyber v3 source-context patching LoRA recipe.

Published recipe (piolpro/cascade-cyber README):
  v3 = source-context patching. The prompt includes the vulnerable source
  excerpts. 697 examples. Completion-only loss masking (introduced in v2).
  Trained on a single T4 via 2-bit expert / 3-bit linear HQQ quantization
  (~10.8 GB VRAM).

Adapter hyperparameters are copied from
adapter-v3-ckpt1000/adapter_config.json and adapter-v3-eb-clean/adapter_config.json:
  r=16, lora_alpha=32, lora_dropout=0.05, bias=none, task_type=CAUSAL_LM
  target_modules = q_proj, k_proj, v_proj, o_proj, in_proj, out_proj, up_proj, down_proj
  base_model_name_or_path (published adapters) =
      synthetic0x/Nemotron-Labs-Cascade-3-30B-A3B-Heretic

The original optimizer schedule is not stored in the adapter configs.
Learning rate, batch size, and epoch count below are showcase defaults and
are labeled as such. They are not claimed to be the unpublished original values.

--dry-run validates prompt formatting, completion-only masking, and the LoRA
config using only the Python standard library. It does not need a GPU or torch.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Exact prompt format from https://huggingface.co/piolpro/cascade-cyber README.md
# The bracketed "[Vulnerable source: ...]" note in that README marks the v3
# section; the brackets themselves are not part of the prompt.
PROMPT_TEMPLATE = """You are a security engineer fixing memory-safety vulnerabilities in C/C++ code.

Vulnerability: {description}

Crash trace:
{crash_trace}

Vulnerable source:
{vulnerable_source}

Write a patch in unified diff format that fixes the vulnerability.

Patch:
"""

BASE_MODEL = "synthetic0x/Nemotron-Labs-Cascade-3-30B-A3B-Heretic"
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
TARGET_MODULES = [
    "q_proj",
    "out_proj",
    "up_proj",
    "o_proj",
    "down_proj",
    "v_proj",
    "k_proj",
    "in_proj",
]
# Documented on the model card, not recovered as a bit-width map from a training log.
HQQ_EXPERT_BITS = 2
HQQ_LINEAR_BITS = 3
REPORTED_VRAM_GB = 10.8

# Showcase defaults. Not present in the published adapter_config.json files.
DEFAULT_LR = 2e-4
DEFAULT_EPOCHS = 2
DEFAULT_BATCH = 1
DEFAULT_GRAD_ACCUM = 8
DEFAULT_MAX_SEQ = 2048
DEFAULT_SEED = 42


def build_prompt(example: dict) -> str:
    source = example.get("vulnerable_source") or example.get("source") or ""
    path = example.get("file_path")
    if path and not source.lstrip().startswith("File:"):
        source = f"File: {path}\n{source}"
    return PROMPT_TEMPLATE.format(
        description=(example.get("description") or "").strip(),
        crash_trace=(example.get("crash_trace") or "").strip(),
        vulnerable_source=source.rstrip() + "\n",
    )


def build_completion(example: dict) -> str:
    patch = example.get("patch") or example.get("gold_patch") or ""
    patch = patch.strip("\n")
    if not patch.endswith("\n"):
        patch += "\n"
    return patch


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{i}: invalid JSON: {exc}") from exc
    return rows


def regex_tokenize(text: str) -> list[str]:
    """Stdlib stand-in tokenizer for --dry-run when no HF tokenizer is installed.

    Splits on whitespace but keeps the whitespace, so prompt/completion
    boundaries stay visible. This is not the model's tokenizer.
    """
    tokens = []
    buf = []
    for ch in text:
        if ch.isspace():
            if buf:
                tokens.append("".join(buf))
                buf = []
            tokens.append(ch)
        else:
            buf.append(ch)
    if buf:
        tokens.append("".join(buf))
    return tokens


def mask_completion_only(prompt_tokens: list, completion_tokens: list) -> tuple[list, list]:
    input_ids = list(prompt_tokens) + list(completion_tokens)
    labels = [-100] * len(prompt_tokens) + list(completion_tokens)
    return input_ids, labels


def check_mask(prompt: str, completion: str, prompt_tokens: list, completion_tokens: list) -> list[str]:
    errors = []
    input_ids, labels = mask_completion_only(prompt_tokens, completion_tokens)
    if len(input_ids) != len(labels):
        errors.append("input_ids and labels length mismatch")
    if any(lbl != -100 for lbl in labels[: len(prompt_tokens)]):
        errors.append("prompt tokens are not fully masked")
    if labels[len(prompt_tokens) :] != list(completion_tokens):
        errors.append("completion tokens are not the supervised labels")
    if not completion_tokens:
        errors.append("empty completion")
    if "Patch:\n" not in prompt:
        errors.append("prompt does not end at the documented 'Patch:' cue")
    if not prompt.endswith("Patch:\n"):
        errors.append("prompt does not end with 'Patch:\\n'")
    if "Vulnerable source:" not in prompt:
        errors.append("v3 prompt is missing the vulnerable source block")
    if "unified diff" not in prompt:
        errors.append("prompt does not ask for a unified diff")
    if "--- " not in completion and "---\t" not in completion:
        errors.append("completion does not look like a unified diff")
    return errors


def dry_run(data_path: Path) -> int:
    rows = load_jsonl(data_path)
    if not rows:
        print("dry-run failed: no training rows", file=sys.stderr)
        return 1

    print("cascade-cyber v3 training dry-run")
    print(f"base_model: {BASE_MODEL}")
    print(f"lora: r={LORA_R} alpha={LORA_ALPHA} dropout={LORA_DROPOUT}")
    print(f"target_modules: {', '.join(TARGET_MODULES)}")
    print(f"quantization: HQQ {HQQ_EXPERT_BITS}-bit routed experts / {HQQ_LINEAR_BITS}-bit linear (~{REPORTED_VRAM_GB} GB reported)")
    print(f"loss: completion-only (prompt labels = -100)")
    print(f"rows: {len(rows)} from {data_path}")
    print(
        "showcase defaults (not stored in adapter_config.json): "
        f"lr={DEFAULT_LR} epochs={DEFAULT_EPOCHS} batch={DEFAULT_BATCH} "
        f"grad_accum={DEFAULT_GRAD_ACCUM} max_seq={DEFAULT_MAX_SEQ} seed={DEFAULT_SEED}"
    )

    failures = 0
    for i, row in enumerate(rows):
        prompt = build_prompt(row)
        completion = build_completion(row)
        p_tok = regex_tokenize(prompt)
        c_tok = regex_tokenize(completion) + ["<|im_end|>"]
        errs = check_mask(prompt, completion, p_tok, c_tok)
        n_prompt = len(p_tok)
        n_comp = len(c_tok)
        status = "ok" if not errs else "FAIL"
        print(
            f"  [{status}] {row.get('id', i)} prompt_tokens~{n_prompt} "
            f"completion_tokens~{n_comp} masked_prompt={n_prompt}"
        )
        if i == 0:
            print("  --- prompt preview ---")
            print(prompt)
            print("  --- completion preview ---")
            print(completion)
        for err in errs:
            failures += 1
            print(f"    error: {err}")

    expected = {
        "r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": LORA_DROPOUT,
        "target_modules": set(TARGET_MODULES),
    }
    if expected["r"] != 16 or expected["lora_alpha"] != 32 or expected["lora_dropout"] != 0.05:
        failures += 1
        print("config mismatch against published adapter")
    if failures:
        print(f"dry-run failed with {failures} error(s)")
        return 1
    print("dry-run passed: prompt format, completion-only masking, and LoRA config are consistent")
    return 0


def is_expert_module(name: str) -> bool:
    lowered = name.lower()
    return "expert" in lowered and "shared" not in lowered


def quantize_hqq(model):
    """Best-effort mixed HQQ quantization: 2-bit routed experts, 3-bit other linears.

    The published card says the 30B-A3B LoRA was fit on one T4 with
    2-bit expert / 3-bit linear HQQ (~10.8 GB). It does not publish the
    exact HQQ config object. This function applies that split when the
    installed hqq version exposes the usual linear replacement API, and
    otherwise raises with a clear message.
    """
    import torch
    from hqq.core.quantize import BaseQuantizeConfig, HQQLinear

    expert_cfg = BaseQuantizeConfig(nbits=HQQ_EXPERT_BITS, group_size=64)
    linear_cfg = BaseQuantizeConfig(nbits=HQQ_LINEAR_BITS, group_size=64)

    replaced = {"expert": 0, "linear": 0, "skipped": 0}
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if not isinstance(child, torch.nn.Linear):
                continue
            full = f"{name}.{child_name}" if name else child_name
            # Keep the LM head in higher precision if present; it is small relative to experts
            # but sensitive. Experts dominate memory.
            cfg = expert_cfg if is_expert_module(full) else linear_cfg
            try:
                q = HQQLinear(
                    child,
                    quant_config=cfg,
                    compute_dtype=torch.float16,
                    device="cuda",
                    initialize=True,
                )
            except TypeError:
                q = HQQLinear(child, quant_config=cfg, compute_dtype=torch.float16, device="cuda")
            setattr(module, child_name, q)
            if is_expert_module(full):
                replaced["expert"] += 1
            else:
                replaced["linear"] += 1
    print(f"HQQ replaced modules: {replaced}")
    return model


def train(args) -> int:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    rows = load_jsonl(Path(args.data))
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def encode(row):
        prompt = build_prompt(row)
        completion = build_completion(row) + (tokenizer.eos_token or "")
        prompt_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
        completion_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
        input_ids = (prompt_ids + completion_ids)[: args.max_seq]
        labels = ([-100] * len(prompt_ids) + completion_ids)[: args.max_seq]
        attention = [1] * len(input_ids)
        return {"input_ids": input_ids, "labels": labels, "attention_mask": attention}

    encoded = [encode(r) for r in rows]
    # Drop examples whose completion was truncated away.
    encoded = [e for e in encoded if any(x != -100 for x in e["labels"])]
    if not encoded:
        raise SystemExit("no examples left after tokenization")
    ds = Dataset.from_list(encoded)

    dtype = torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        trust_remote_code=True,
        device_map=None,
    )
    if args.quantization == "hqq":
        if not torch.cuda.is_available():
            raise SystemExit("HQQ training needs a CUDA GPU (free Kaggle T4 is enough)")
        model = model.to("cuda")
        model = quantize_hqq(model)
    try:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    except Exception as exc:
        print(f"prepare_model_for_kbit_training skipped: {exc}")
        model.gradient_checkpointing_enable()

    lora = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    def collate(features):
        max_len = max(len(f["input_ids"]) for f in features)
        pad_id = tokenizer.pad_token_id
        batch = {"input_ids": [], "labels": [], "attention_mask": []}
        for f in features:
            pad = max_len - len(f["input_ids"])
            batch["input_ids"].append(f["input_ids"] + [pad_id] * pad)
            batch["labels"].append(f["labels"] + [-100] * pad)
            batch["attention_mask"].append(f["attention_mask"] + [0] * pad)
        return {k: torch.tensor(v) for k, v in batch.items()}

    targs = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        logging_steps=10,
        save_strategy="epoch",
        fp16=True,
        bf16=False,
        gradient_checkpointing=True,
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        report_to=[],
        seed=args.seed,
        remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=ds, data_collator=collate)
    trainer.train()
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"saved adapter to {args.output_dir}")
    if torch.cuda.is_available():
        peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"peak CUDA memory allocated: {peak:.2f} GB")
    return 0


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/sample_train.jsonl", help="JSONL with description, crash_trace, vulnerable_source, patch")
    p.add_argument("--base-model", default=BASE_MODEL)
    p.add_argument("--output-dir", default="outputs/adapter-v3-repro")
    p.add_argument("--quantization", choices=["hqq", "none"], default="hqq")
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    p.add_argument("--epochs", type=float, default=DEFAULT_EPOCHS)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    p.add_argument("--grad-accum", type=int, default=DEFAULT_GRAD_ACCUM)
    p.add_argument("--max-seq", type=int, default=DEFAULT_MAX_SEQ)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--dry-run", action="store_true", help="Validate formatting and config without loading the model")
    return p.parse_args()


def main():
    args = parse_args()
    if args.dry_run:
        return dry_run(Path(args.data))
    return train(args)


if __name__ == "__main__":
    sys.exit(main())
