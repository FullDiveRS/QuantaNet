# yume

cognify-style mind bundle exported by **QuantaNet** (experimental C# quantization library).

| file | what it is |
| --- | --- |
| `yume.cognify.gguf` | spec-valid GGUF v3 archive, custom `cognify` architecture: transformer weights, RL value tables, personality/thinking/sampling metadata, chat template. gguf-py and llama-quantize read it; llama.cpp has no graph for it. |
| `yume-llamacpp.gguf` | the same mind as a stock-`gpt2` GGUF — llama.cpp / llama-cpp-python / Unsloth can load and requantize it. |
| `model.safetensors` | plain F32 safetensors (gpt2 tensor names). |
| `tokenizer/tokenizer.json` | Hugging Face WordLevel tokenizer for the vocabulary. |
| `train_config.json`, `config.json` | hyperparameters and HF-style config. |
| `finetune.sh`, `quantize.sh` | retrain / requantize recipes (QuantaNet CLI + optional llama-quantize). |
| `training_data.txt`, `val_data.txt` | the deterministic 80/20 corpus split. |

Persona: a small, deterministic mind trained by QuantaNet. Thinking level: medium.
The `cognify.rl.*` tables are training-corpus token statistics (a frequency
prior), not RL-trained values.