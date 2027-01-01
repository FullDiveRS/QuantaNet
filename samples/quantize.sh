#!/usr/bin/env sh
# Requantize the llama.cpp GGUF toward the cognify-prescribed targets.
# Either use llama-quantize (if llama.cpp is installed)…
set -e
if command -v llama-quantize >/dev/null 2>&1; then
  for t in q4_k_m q5_k_m q8_0; do
    llama-quantize yume-llamacpp.gguf yume-$t.gguf $t
  done
fi
# …or QuantaNet's own requantizer (no external tools needed):
./quantanet.sh requant --in yume-llamacpp.gguf --out yume-q4k.gguf --type q4_k
./quantanet.sh analyze --in yume-llamacpp.gguf --formats q4_0,q4_k,q6_k,q8_0 -o quantization_report.json