# cascade-cyber-v3-q8dense: build and measured results (not published)

File: `/workspace/models/cascade-cyber-v3-q8dense.gguf`
Size: 18,898,098,432 bytes (17.59 GiB)
Status: built and verified locally. NOT uploaded to Hugging Face, because it does not clearly beat `heretic-base-Q4_0.gguf`.

## Build

- Adapter: `adapter-v3-eb-clean` (r=16, alpha=32, scale 2.0), merged in float32 as W + 2.0 * B @ A.
- Recipe: Q8_0 on token_embd, output, ssm_in, ssm_out, attn_q/k/v/output, ffn_up_shexp, ffn_down_shexp. IQ4_NL on routed experts. F32 on norms, biases, and ffn_gate_inp.
- IQ4_NL is what llama-quantize falls back to for IQ4_XS on these expert shapes: expert row lengths 2688 and 1856 are not divisible by 256.
- Built shard by shard on Cubicle `default` boxes, then stitched locally. Metadata, tokenizer and chat template copied byte-for-byte from `cascade-cyber-v3-q4_0.gguf`.
- Verification: 401 tensors, same names, order and shapes as the v3 GGUF, 32-byte aligned offsets, every tensor's bytes identical to the shard packs. Types: 118 Q8_0, 46 IQ4_NL, 237 F32.
- Note: `general.file_type` and `general.name` are copied from v3, so the file type label still reads Q4_0 and the name reads "Cascade Cyber v3 Merged".

## llama-bench (`-t 8 --repack 0 -lm mmap`)

| Model | pp512 (tok/s) | tg128 (tok/s) |
|---|---:|---:|
| base `heretic-base-Q4_0.gguf` | 26.75 ± 0.72 | 12.45 ± 2.98 |
| `cascade-cyber-v3-q4_0.gguf` | 29.94 ± 2.70 | 13.74 ± 0.59 |
| `cascade-cyber-v3-q8dense.gguf` | 26.70 ± 6.77 | 7.25 ± 1.81 |

## 12-task ASan patch eval (greedy, max 768 tokens, 8 threads)

| System | Valid unified diff | Applies cleanly | Compiles with ASan/UBSan | Passes reproducer |
|---|---:|---:|---:|---:|
| base `heretic-base-Q4_0.gguf` | 6/12 (50.0%) | 1/12 (8.3%) | 1/12 (8.3%) | 1/12 (8.3%) |
| `cascade-cyber-v3-q4_0.gguf` | 10/12 (83.3%) | 1/12 (8.3%) | 1/12 (8.3%) | 1/12 (8.3%) |
| `cascade-cyber-v3-q8dense.gguf` | 12/12 (100.0%) | 0/12 (0.0%) | 0/12 (0.0%) | 0/12 (0.0%) |

q8dense failure modes: 10/12 diffs are rejected as "corrupt patch" because a literal line break replaces the `\n` escape inside C string literals. ms-05-format-string and ms-09-signedness are well-formed enough to reach `patch`, but hunk application fails. Several of the rejected diffs contain the intended fix.

## 24-question C/C++ memory-safety MCQ (greedy, max 128 tokens, identical raw prompts)

Scored by the first standalone letter A-D in the output:

| Model | Score |
|---|---:|
| base `heretic-base-Q4_0.gguf` | 18/24 (75.0%), 1 unparsed |
| `cascade-cyber-v3-q4_0.gguf` | 23/24 (95.8%) |
| `cascade-cyber-v3-q8dense.gguf` | 21/24 (87.5%) |

Caveat: the base model often reasons before answering, and the first-letter rule marks some of those wrong even when the final answer is right (base q04, q05, q14). Scoring the final answer instead gives base 21/24, v3 23/24, q8dense 21/24. Under that reading q8dense ties the base model on MCQ.
