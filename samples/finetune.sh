#!/usr/bin/env sh
# Fine-tune (retrain) this mind with QuantaNet. The tiny transformer trains in
# seconds; every flag below maps to a field in train_config.json.
set -e
./quantanet.sh export-gguf --source llm --type q8_0 \
  --steps 300 --dim 64 --heads 4 \
  --layers 1 --ffn 128 --ctx 16 \
  --out yume-finetuned.gguf
./quantanet.sh run --gguf yume-finetuned.gguf -p "the cat" -n 12