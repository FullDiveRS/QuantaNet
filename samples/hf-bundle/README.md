---
license: mit
library_name: quantanet
model_name: quantanet-tiny
tags:
- quantization
- safetensors
- experimental
---

# quantanet-tiny

Experimental model trained with QuantaNet, quantized and exported as a Hugging Face bundle.

## Quantization

Weights are quantized with QuantaNet `nf4` (group size 64). Quantized tensors are stored as U8 QuantaNet QNP payloads; load them with QuantaNet (`StTensor.ToFloats` dequantizes transparently) or run `quantanet dequant --in <bundle>/model.safetensors` to restore plain F32 weights.

## Config

- **vocab_size**: 221
- **n_positions**: 16
- **n_embd**: 64
- **n_head**: 4
- **n_layer**: 1

