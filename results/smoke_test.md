# Harness smoke test

Gold reference patches only. Not a model evaluation.

Vulnerable builds that fail the sanitizer reproducer: 12/12

| System | Valid unified diff | Applies cleanly | Compiles with ASan/UBSan | Passes reproducer |
|---|---:|---:|---:|---:|
| gold reference (harness check) | 12/12 (100.0%) | 12/12 (100.0%) | 12/12 (100.0%) | 12/12 (100.0%) |
