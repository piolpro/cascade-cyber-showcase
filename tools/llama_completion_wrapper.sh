#!/usr/bin/env bash
# Wrapper so eval.py (--backend llama-cli) works with current llama.cpp:
#  - llama-cli no longer accepts -no-cnv and runs in chat/thinking mode, so use llama-completion (raw completion, supports -no-cnv)
#  - disable weight repacking + force mmap, otherwise the 18 GB Q4_0 model is copied into anonymous RAM and OOM-killed on this 15 GiB box
#  - --no-escape: llama-completion enables --escape by default, which rewrites literal \n / \t / \\ inside the prompt file
#    (including C string literals in the vulnerable source) before the model sees them. Keep the prompt bytes unchanged.
exec /workspace/llama-cpp-src/bin-amx/bin/llama-completion --no-repack -lm mmap --no-escape "$@"
