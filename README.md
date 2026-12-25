# cascade-cyber showcase

Reproducible training, evaluation, and walkthrough package for [`piolpro/cascade-cyber`](https://huggingface.co/piolpro/cascade-cyber): a LoRA adapter for C/C++ memory-safety patch generation fine-tuned on top of [`synthetic0x/Nemotron-Labs-Cascade-3-30B-A3B-Heretic`](https://huggingface.co/synthetic0x/Nemotron-Labs-Cascade-3-30B-A3B-Heretic) (Nemotron-H 30B hybrid MoE, ~3B active parameters).

Given a vulnerability description, an ASan/UBSan crash trace, and the vulnerable C source, the model outputs a unified-diff patch. The LoRA adapters were trained on a single free Kaggle T4 (~10.8 GB VRAM via 2-bit expert / 3-bit linear HQQ quantization, no paid GPU and no credit card required).

## Verified before/after results (`cascade-cyber-v4-ties-Q4_0` vs base)

Published artifact (HF [commit `934c319`](https://huggingface.co/piolpro/cascade-cyber/commit/934c31916049176141c270f5c62d29e3113f48a1)):

- Merged model: [`cascade-cyber-v4-ties-Q4_0.gguf`](https://huggingface.co/piolpro/cascade-cyber/blob/main/cascade-cyber-v4-ties-Q4_0.gguf) (`heretic-base-Q4_0.gguf` + `adapter-v4-consensus-ties.gguf` merged at scale `0.50` via `llama-export-lora`; 116 merged tensors stored in F16; 20,198,284,992 bytes / 18.80 GiB)
- Standalone GGUF LoRA adapter: [`loras/adapter-v4-consensus-ties.gguf`](https://huggingface.co/piolpro/cascade-cyber/blob/main/loras/adapter-v4-consensus-ties.gguf) (55,439,424 bytes, usable directly via `--lora-scaled ...:0.50`)

### 1. Clean 12-task ASan/UBSan patch benchmark

Both models were evaluated on the exact same 12 self-contained C vulnerability tasks in `eval_tasks.jsonl` via `llama-server` `/completion` with prompts sent unmodified (avoiding `llama-completion`'s default `--escape`, which rewrites literal `\n` inside C string literals). Greedy decoding (`temperature=0`, `top_k=1`, `seed=0`, `n_predict=768`, `cache_prompt=false`), scored by `eval.py` (`valid unified diff` -> `patch` applies cleanly -> compiles with `gcc -fsanitize=address,undefined` -> sanitizer reproducer exits cleanly with expected output). Full per-task table: [`results/clean_asan_head2head/comparison_table.md`](results/clean_asan_head2head/comparison_table.md).

| System | Valid unified diff | Applies cleanly | Compiles with ASan/UBSan | Passes reproducer | Passed task IDs |
|---|---:|---:|---:|---:|---|
| Base `heretic-base-Q4_0.gguf` | 12/12 (100.0%) | 1/12 (8.3%) | 1/12 (8.3%) | 0/12 (0.0%) | none |
| `cascade-cyber-v4-ties-Q4_0.gguf` | 11/12 (91.7%) | 5/12 (41.7%) | 5/12 (41.7%) | 2/12 (16.7%) | `ms-02-heap-uaf`, `ms-08-double-free` |

### 2. 24-question C/C++ Security MCQ

Greedy decoding on the same two GGUF files (`mcq/`):

| System | First letter | Final answer |
|---|---:|---:|
| Base `heretic-base-Q4_0.gguf` | 18/24 (75.0%) | 21/24 (87.5%) |
| `cascade-cyber-v4-ties-Q4_0.gguf` | 22/24 (91.7%) | 22/24 (91.7%) |

### 3. CPU throughput (`llama-bench`)

Measured on an 8-core Intel Xeon CPU (15 GiB RAM, no GPU), `llama.cpp` build `830f776`, `-t 8 --repack 0 -lm mmap`:

| Model | Size | pp512 (tok/s) | tg128 (tok/s) |
|---|---:|---:|---:|
| Base `heretic-base-Q4_0.gguf` | 16.81 GiB | 26.75 ± 0.72 | 12.45 ± 2.98 |
| `cascade-cyber-v4-ties-Q4_0.gguf` | 18.80 GiB | 30.92 ± 1.27 | 4.89 ± 0.18 |

**Honest trade-offs:**
- Base produced one more valid unified diff (12/12 vs 11/12), while `cascade-cyber-v4-ties-Q4_0.gguf` is ahead on patches that apply and compile (5/12 vs 1/12), ASan reproducer passes (2/12 vs 0/12), and Security MCQ (22/24 vs 21/24 final answer and 22/24 vs 18/24 first letter).
- Token generation (`tg128`) is slower on `cascade-cyber-v4-ties-Q4_0.gguf` (4.89 vs 12.45 tok/s) because `llama-export-lora` stores the 116 merged tensors in F16 rather than re-quantizing them back to Q4_0.
- Harness verification: `python3 eval.py --smoke-test` confirms all 12 unpatched C programs trigger ASan/UBSan and all 12 gold reference patches apply, compile, and pass (`results/smoke_test.md`). That validates the scorer and is not a model score.

### Historical note on earlier pre-fix run (`results/live_eval/`)

An earlier CPU run comparing base vs plain `cascade-cyber-v3-q4_0.gguf` (`results/live_eval/`) ran through `llama-completion` before discovering that `llama-completion` enables `--escape` by default and corrupts literal `\n` sequences inside C string literals in the prompt. In that pre-fix run, base scored 6/12 valid diffs and 1/12 pass, while plain Q4_0 v3 scored 10/12 valid diffs and 1/12 pass. Both `eval.py` and `tools/llama_completion_wrapper.sh` now pass `--no-escape` so prompts reach the model unchanged.

## Prompt format

Matches the model card for source-context patching:

```
You are a security engineer fixing memory-safety vulnerabilities in C/C++ code.

Vulnerability: <description>

Crash trace:
<sanitizer output>

Vulnerable source:
<code excerpts>

Write a patch in unified diff format that fixes the vulnerability.

Patch:
```

`eval.py` prefixes each source excerpt with `File: <file_path>` so the unified diff names the target file.

## LoRA configuration

Copied from the published adapter configs (`adapter-v3-ckpt1000`, `adapter-v3-eb-clean`, `adapter-v4-consensus-ties`):

| Field | Value |
|---|---|
| base model | `synthetic0x/Nemotron-Labs-Cascade-3-30B-A3B-Heretic` |
| peft_type | LORA |
| r | 16 |
| lora_alpha | 32 |
| lora_dropout | 0.05 |
| bias | none |
| task_type | CAUSAL_LM |
| target_modules | `q_proj, k_proj, v_proj, o_proj, in_proj, out_proj, up_proj, down_proj` |

Optimizer hyperparameters are not stored in `adapter_config.json`; `train.py` uses labeled showcase defaults (`lr=2e-4`, 2 epochs, batch size 1, gradient accumulation 8).

## Step-by-step reproduction

### 1. Verify training format and LoRA config without a GPU

```bash
python3 train.py --dry-run
```

### 2. Verify the ASan/UBSan evaluation harness without a model

Requires `gcc` and `patch`:

```bash
python3 eval.py --smoke-test
```

### 3. Train the source-context LoRA recipe on a free Kaggle T4

```bash
pip install -r requirements.txt
python3 train.py \
  --data data/sample_train.jsonl \
  --base-model synthetic0x/Nemotron-Labs-Cascade-3-30B-A3B-Heretic \
  --quantization hqq \
  --output-dir outputs/adapter-v3-repro
```

`data/sample_train.jsonl` demonstrates the exact JSONL schema (`description`, `crash_trace`, `vulnerable_source`, `patch`). Point `--data` at a full source-context dataset in the same schema to retrain the full adapter.

### 4. Reproduce the before/after benchmark (`base` vs `cascade-cyber-v4-ties-Q4_0`)

Download the base GGUF and `cascade-cyber-v4-ties-Q4_0.gguf` (or load the standalone adapter with `--lora-scaled loras/adapter-v4-consensus-ties.gguf:0.50`):

```bash
huggingface-cli download synthetic0x/Nemotron-Labs-Cascade-3-30B-A3B-Heretic-GGUF \
  Nemotron-Labs-Cascade-3-30B-A3B-Heretic-Q4_0.gguf --local-dir models/base

huggingface-cli download piolpro/cascade-cyber \
  cascade-cyber-v4-ties-Q4_0.gguf --local-dir models/cascade

python3 eval.py --backend llama-cli \
  --llama-cli /path/to/llama-completion \
  --base-gguf models/base/Nemotron-Labs-Cascade-3-30B-A3B-Heretic-Q4_0.gguf \
  --adapter-gguf v4-ties=models/cascade/cascade-cyber-v4-ties-Q4_0.gguf \
  --ngl 99 --n-cpu-moe 99
```

`eval.py` passes `--no-escape` automatically to `llama-completion` and writes `results/eval_results.json` and `results/comparison_table.md`.

For a one-click free Kaggle T4 run, upload `reproduce_eval.ipynb`, enable a T4 GPU and internet, and run all cells.

To reproduce the exact `llama-server` `/completion` head-to-head run on CPU, see `results/clean_asan_head2head/run_one_model.py`.

## Files

| Path | Purpose |
|---|---|
| `train.py` | Source-context LoRA training script (single-T4 HQQ recipe + `--dry-run`) |
| `eval.py` | 12-task ASan/UBSan before/after scorer (`--smoke-test`, `--no-escape` enabled) |
| `eval_tasks.jsonl` | 12 self-contained C memory-safety tasks with gold patches and crash traces |
| `data/sample_train.jsonl` | Schema sample for `train.py --dry-run` |
| `reproduce_eval.ipynb` | Free Kaggle T4 reproduction notebook (`base` vs `cascade-cyber-v4-ties-Q4_0`) |
| `results/clean_asan_head2head/` | Verified head-to-head comparison table, runner script, and saved summaries |
| `mcq/` | 24-question C/C++ Security MCQ benchmark |
| `tools/merge_and_quantize.sh` | Merge and mixed-precision quantization script |
| `tools/build_improved_adapters.py` | Weight-space TIES / soup adapter builder |
| `tools/llama_completion_wrapper.sh` | Local CPU wrapper passing `--no-repack -lm mmap --no-escape` |

## License

The upstream model card lists `license: other`. Check the model card before redistributing weights. The scripts and evaluation harness in this showcase are provided so the training and benchmark can be reproduced.
