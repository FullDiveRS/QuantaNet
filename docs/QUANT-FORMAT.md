# QNP — QuantaNet packed tensor format (v1)

QNP payloads are embedded in safetensors files as dtype `U8` tensors (byte length as the
safetensors-level shape; the LOGICAL shape travels inside the payload) and dequantized
transparently by `StTensor.ToFloats()`. Little-endian throughout.

```
0..3   magic "QNP1"
4..7   u32  method id (1=F32 2=F16 3=BF16 4=IntBits 5=NF4 6=Ternary 7=Binary 8=Levels100 9=XQ)
8..11  u32  rank
12..   i64  dims[rank]
then per method:
  F32        f32[n]
  F16/BF16   u16[n]
  IntBits    u32 bits; u32 groupSize; f32 scales[ceil(n/G)]; bitpacked u-stream (bits/weight)
  NF4        u32 groupSize; f32 scales[ceil(n/G)]; bitpacked 4-bit codebook indices
  Binary     u32 groupSize; f32 scales[ceil(n/G)]; bitpacked 1-bit signs
  Ternary    u32 groupSize; f32 scales[ceil(n/G)]; bitpacked 2-bit values (0=-s, 1=0, 2=+s)
  Levels100  u32 groupSize; f32 steps[ceil(n/G)]; f32 mins[ceil(n/G)]; bitpacked 7-bit levels (0..99)
  XQ         u32 groupSize G; u32 codebookSize K; f16 codebook[K*G]; bitpacked log2(K)-bit group indices
```

Bit packing is LSB-first (same convention as GGML's nibble arrays). Scales are f32 in QNP
(unlike GGML's f16) so synthetic/rescaled weights can never overflow to ±Inf; the GGML
block formats keep f16 scales to match llama.cpp byte-for-byte.

Compression math for XQ: bits/weight ≈ log2(K)/G + K·16/n (codebook amortization).
Preset G=16, K=16 → 0.25 bpw ≈ 102:1 from F32 on real-sized tensors.

## The .qw container (QWR1, QuantRunner-compatible)

`src/QuantaNet.Compat/Qw/` implements QuantRunner's streaming `.qw` format verbatim
(MIT, https://github.com/FullDiveRS/QauntRunner, ported with FullDiveRS's permission):

    [0..3]  magic "QWR1"
    [4..7]  int32 header length
    [8..]   UTF-8 JSON header: { "config": {...}, "data_offset"?, "tensors":
              [ { "name", "dims": [rows, cols], "format", "offset" (rel to data start), "size" } ] }
    [data..] tensor data, first tensor 64-byte aligned

`format` ids are the reference engine's QuantFormat enum (F32=0, F16=1, BF16=2,
Q4_0=3, Q8_0=4, Q2_K=5, Q3_K=10, Q4_K=6, Q5_K=11, Q6_K=7, TRI=8, I8_BLK=9, B1=12,
B1X=13, T1E=14, T1E_LO=15). GGML-family blocks keep the llama.cpp layouts documented
above; the QuantRunner-native ladder: TRI 64w/18B (2.25 bpw), I8_BLK 256w/258B,
B1 256w/34B (1.0625), B1X 256w/47B (1.469), T1E 256w/40B (1.25), T1E_LO 256w/32B (1.0).
Canonical tensor names: tok_emb, lm_head?, final_norm, l{i}.attn_norm, l{i}.wq/wk/wv/wo,
l{i}.ffn_norm, l{i}.w_gate/w_up/w_down (dense) or l{i}.router + l{i}.e{j}.* (MoE);
QuantaNet-specific tensors (biases, position embeddings) ride as qnet.* extensions.
When the header carries an absolute `data_offset`, the region is reserved and shards
append in place without copying tensor data.

Cross-verification: `qw-synthesize` (ported RNG/plan/gguf_kvs) reproduces the reference
engine's `synthesize` output byte-for-byte for all 13 formats; both engines read and
requant each other's files.
