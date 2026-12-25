# Clean 12-task ASan head-to-head

Both models were run through `llama-server` `/completion`, which sends `eval.py` `build_prompt(task)` unchanged. This avoids the `llama-completion` default `--escape`, which rewrites literal `\\n` sequences in the prompt. Greedy decoding: `temperature=0`, `top_k=1`, `seed=0`, `n_predict=768`, `cache_prompt=false`. Server flags: `-t 8 --no-repack -lm mmap -c 4096 -np 1 --no-webui`. Scores were recomputed from the saved generations with `eval.py` `score_output`.

| System | Valid unified diff | Applies cleanly | Compiles with ASan/UBSan | Passes reproducer | Passed task IDs |
|---|---:|---:|---:|---:|---|
| Base `heretic-base-Q4_0.gguf` | 12/12 (100.0%) | 1/12 (8.3%) | 1/12 (8.3%) | 0/12 (0.0%) | none |
| `cascade-cyber-v4-ties-Q4_0.gguf` | 11/12 (91.7%) | 5/12 (41.7%) | 5/12 (41.7%) | 2/12 (16.7%) | `ms-02-heap-uaf`, `ms-08-double-free` |

Base applied and compiled `ms-09-signedness`, but that patch did not pass the reproducer.

| Task | Base valid / applies / compiles / passes | v4-ties valid / applies / compiles / passes |
|---|---|---|
| ms-01-stack-strcpy | yes / no / no / no | yes / no / no / no |
| ms-02-heap-uaf | yes / no / no / no | yes / yes / yes / yes |
| ms-03-int-overflow-alloc | yes / no / no / no | yes / yes / yes / no |
| ms-04-off-by-one-nul | yes / no / no / no | yes / yes / yes / no |
| ms-05-format-string | yes / no / no / no | yes / no / no / no |
| ms-06-null-deref | yes / no / no / no | yes / no / no / no |
| ms-07-stack-oob-write | yes / no / no / no | no / no / no / no |
| ms-08-double-free | yes / no / no / no | yes / yes / yes / yes |
| ms-09-signedness | yes / yes / yes / no | yes / no / no / no |
| ms-10-unbounded-memcpy | yes / no / no / no | yes / no / no / no |
| ms-11-heap-overflow-strcat | yes / no / no / no | yes / yes / yes / no |
| ms-12-oob-read-index | yes / no / no / no | yes / no / no / no |

## Other verified results on the same files

24-question Security MCQ, greedy decoding:

| System | First letter | Final answer |
|---|---:|---:|
| Base `heretic-base-Q4_0.gguf` | 18/24 (75.0%) | 21/24 (87.5%) |
| `cascade-cyber-v4-ties-Q4_0.gguf` | 22/24 (91.7%) | 22/24 (91.7%) |

`llama-bench`, build 830f776, `-t 8`, mmap, repacking off:

| Model | Size | pp512 (tok/s) | tg128 (tok/s) |
|---|---:|---:|---:|
| Base `heretic-base-Q4_0.gguf` | 16.81 GiB | 26.75 ± 0.72 | 12.45 ± 2.98 |
| `cascade-cyber-v4-ties-Q4_0.gguf` | 18.80 GiB | 30.92 ± 1.27 | 4.89 ± 0.18 |

`cascade-cyber-v4-ties-Q4_0.gguf` is `heretic-base-Q4_0.gguf` with `adapter-v4-consensus-ties.gguf` merged at scale 0.50 by `llama-export-lora`. The 116 merged tensors are stored as F16, which is why the file is 18.80 GiB and why generation is slower than the plain Q4_0 base.

Sources: `base/summary.json`, `base/generations.jsonl`, `../v4_ties_q4_0/server_asan_diagnostic/`, `v4_ties_q4_0/rescore_summary.json`, `../v4_ties_q4_0/mcq/`, `../v4_ties_q4_0/llama_bench.md`, `../bench/base_t8_norepack.md`.
