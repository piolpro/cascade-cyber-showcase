# cascade-cyber-v4-ties-q8dense final verification (not published)

File: `/workspace/models/cascade-cyber-v4-ties-q8dense.gguf`
Size: 18,898,098,464 bytes
Metadata: `general.name` = "Cascade Cyber v4 consensus-ties q8dense", `general.file_type` = 25 (IQ4_NL), 401 tensors.
The metadata-patched file replaced the stitched file. Tensor payloads were byte-identical before the swap (SHA256 `8c28bcf24c7ea225bd4bd17e2fc16cc44a5821cdf9c0f654894eedf051499638`).
Loaded in llama-cli (exit 0, ftype IQ4_NL - 4.5 bpw) and llama-server (healthy).

## llama-bench (`-t 8 --repack 0 -lm mmap`, build 830f776)

| Model | pp512 (tok/s) | tg128 (tok/s) |
|---|---:|---:|
| `cascade-cyber-v4-ties-q8dense.gguf` | 30.61 ± 1.80 | 8.99 ± 0.56 |

## 24-question Security MCQ (greedy, max 128 tokens)

| Model | First letter | Final answer |
|---|---:|---:|
| base `heretic-base-Q4_0.gguf` | 18/24 | 21/24 |
| `cascade-cyber-v4-ties-q8dense.gguf` | 19/24 (79.2%) | 21/24 (87.5%) |

Wrong final answers: q09, q18, q24.

## 12-task ASan eval (`eval.py`, llama-completion wrapper, greedy, max 768 tokens, 8 threads)

| System | Valid unified diff | Applies | Compiles | Passes ASan |
|---|---:|---:|---:|---:|
| base | 6/12 | 1/12 | 1/12 | 1/12 |
| `cascade-cyber-v4-ties-q8dense` | 11/12 (91.7%) | 1/12 (8.3%) | 1/12 (8.3%) | 1/12 (8.3%) |

Passed task: `ms-11-heap-overflow-strcat`.

Quality gate: final-answer MCQ ties base (21/24), and ASan passes tie base (1/12). Not uploaded.
