## this project was made by GLM 5.3 FLASH, you may use it, study it or fork it as long as it retains the MIT license

# QuantaNet — Experimental C# AI model library with extreme quantization

Home repo: https://github.com/FullDiveRS/QuantaNet · FullDiveRS · MIT licensed.
Sibling projects: [QuantRunner](https://github.com/FullDiveRS/QauntRunner) (streaming
quantized inference — its QWR1 `.qw` format is implemented here byte-compatibly) and
[Cognify](https://github.com/fulldivers/cognify) (mind archiving — its Mind/MindExporter
surface is provided in `QuantaNet.Compat.Cognify`).

A self-contained .NET 8 library (zero NuGet dependencies) for experimental neural-network
quantization — from **F32 all the way down to a sub-bit "1/100" mode** — with native
**safetensors** and **GGUF v3** export for **Hugging Face, llama.cpp and Unsloth**.

Export bug-prevention patterns were adopted from [fulldivers/cognify](https://github.com/fulldivers/cognify)
(MIT), whose `GgufWriter`/`SafetensorsWriter`/`GgufDiagnostics` encode the classic export
pitfalls; the GGML block quantizers are bit-exact ports of llama.cpp's reference
`quantize_row_*_ref` functions, cross-verified against `gguf-py` (see `verification/`).

## Build & run

```bash
dotnet build QuantaNet.sln -c Release
./quantanet.sh selftest          # 15/15 verification tests
./quantanet.sh demo              # the F32 → 1/100 quantization ladder on a trained MLP
./quantanet.sh demo-llm          # train the tiny GPT-2-style transformer, export GGUF + HF bundle
```

## Quantization methods (`quantanet.Quant`)

| method | bits/weight | notes |
| --- | --- | --- |
| `f32` | 32 | baseline, bit-exact roundtrip |
| `f16` | 16 | IEEE half, RTNE, saturating (numpy-verified, 0/20 022 mismatches) |
| `bf16` | 16 | brain float, RTNE |
| `int2`…`int8` | 2–8 | symmetric group-wise, f32 scales |
| `nf4` | 4 | QLoRA's 16-level NormalFloat codebook, per-group absmax |
| `ternary` | 2 | BitNet b1.58-style {-s, 0, +s}, s = mean abs |
| `binary` | 1 | sign quantization |
| `levels100` | ~7 | the literal "1/100 quant": every weight snaps to one of **100 evenly spaced levels** |
| `xq` | ~0.25 | **sub-bit vector codebook**: each group of G weights is replaced by one of K trained k-means centroid vectors → log2(K)/G bits/weight; the preset (G=16, K=16) gives ≈ 102:1 compression from F32 |

All methods are deterministic (seeded), self-describing (`QNP` format embedded in
safetensors `U8` payloads — see `docs/QUANT-FORMAT.md`), and verified by roundtrip tests
with honest error bounds in `src/QuantaNet/SelfTests.cs`.

> Note: per-tensor QNP metadata dominates on *tiny* tensors (the toy MLP shows inflated
> bits/weight for `xq`); the ≥100:1 ratio is measured on real-sized weights (e.g. a
> 512×512 matrix → 0.25 bpw, verified in the selftest `quant-roundtrip-all-methods`).

## Safetensors — including "bring your own safetensors"

```bash
# quantize ANY existing safetensors file to a smaller one (norms/biases kept F32 by default)
./quantanet.sh quantize-st --in model.safetensors --out model.nf4.safetensors --method nf4 --group-size 64
./quantanet.sh quantize-st --in model.safetensors --out model.xq.safetensors  --method xq            # ≥100:1
./quantanet.sh info   --file model.nf4.safetensors
./quantanet.sh dequant --in model.nf4.safetensors --out model.restored.safetensors   # plain F32 back
```

The reader validates headers (dtype/shape/offset consistency, overlap, range) and
dequantizes QNP tensors transparently (`StTensor.ToFloats`).

## Hugging Face bundle export

```bash
./quantanet.sh export-hf --out hf-bundle --source llm --method nf4 --shards 2
```

Produces `config.json`, `model.safetensors` (or `model-0000N-of-M.safetensors` +
`model.safetensors.index.json` — largest-first balanced sharding), a WordLevel
`tokenizer.json` + `special_tokens_map.json` when the model has a tokenizer, a model
card `README.md`, and a `quantization_report.json` with per-tensor MSE/max-error/SNR/
cosine numbers. 1-D tensors (norms, biases) stay F32 by design.

## GGUF v3 export for llama.cpp / Unsloth

```bash
./quantanet.sh export-gguf --out tiny.gguf --source llm --type q8_0
# types: f32 f16 q8_0 q4_0 q4_1 q5_0 q5_1 q2_k q4_k q6_k
# (K-quants super-block along ne[0]: use --dim 256, e.g.)
./quantanet.sh export-gguf --out tiny.gguf --source llm --type q4_k --dim 256 --ffn 512 --heads 4
```

### Types as an enum — no strings anywhere

Every quantization-type parameter accepts a `QuantizationType` enum value; output paths
can carry a `{quantization_type}` placeholder that resolves to the canonical name:

```csharp
using QuantaNet;                       // QuantizationType lives here
using QuantaNet.Easy;

QuantNet.Requant("tiny.gguf", "tiny-{quantization_type}.gguf", QuantizationType.Q4_K);
// → writes tiny-Q4_K.gguf (pass null as the path for that sibling default automatically)
llm.ExportGguf("tiny.gguf", QuantizationType.Q6_K);
var report = QuantNet.Analyze("tiny.gguf", new[] { QuantizationType.Q4_0, QuantizationType.Q4_K });
```
The enum's underlying values are the GGML type ids, so `ToGgml()` is a lossless cast and
string overloads (`"q4_k"`) still work everywhere for scripts.

### Compatibility libraries (QuantaNet.Compat)

A separate project, `src/QuantaNet.Compat/`, speaks the two dialects — no new dependencies,
built on the same verified kernels.

**QuantRunner (QWR1 .qw container) — byte-compatible, first-party.** QuantRunner is
FullDiveRS's MIT-licensed streaming engine (https://github.com/FullDiveRS/QauntRunner);
with the Founder's (ModxVoldHunter) explicit permission, QuantaNet ports the real format
and kernels — not a lookalike:

- `QwFormat` ids exactly as the reference engine defines them (Q4_K=6, Q6_K=7, TRI=8,
  I8_BLK=9, B1=12, B1X=13, T1E=14, T1E_LO=15 — *not* the GGUF ids),
- the full kernel set: GGML-family blocks + TRI (optimal-threshold ternary, 2.25 bpw),
  I8_BLK, B1 (1.0625 bpw), B1X (binary + 4 exact exceptions, 1.469 bpw),
  T1E / T1E_LO (rANS entropy-coded sparse ternary, 1.25 / 1.0 bpw),
- the container: magic `QWR1`, JSON header with `config` + per-tensor
  `{name, dims [rows, cols], format, offset, size}`, 64-byte-aligned data,
  reserved-header appends (`--reserve-mb`) for shard assembly,
- canonical tensor names (`tok_emb`, `final_norm`, `l{i}.wq/wk/wv/wo`,
  `l{i}.w_gate/w_up/w_down`) — our fused qkv splits into wq/wk/wv on write and merges
  back on read; biases/position embeddings ride along as `qnet.*` extension tensors
  the reference engine ignores,
- the seeded synthetic-model builder (same RNG stream, plan order, `gguf_kvs` embedding).

**Verified against the reference engine, byte for byte.** `quantanet qw-synthesize`
with the same arguments as QuantRunner's `synthesize` produces **byte-identical .qw
files for every one of the 13 formats** (q4_0, q4_k, q2_k, q3_k, q5_k, q6_k, q8_0,
tri, b1, b1x, t1e, t1e_lo, i8/bf16) — and each toolchain reads, requants and runs the
other's files.

The verb API mirrors QuantRunner's CLI contract (`quantize | requant | convert |
synthesize | analyze | info | run | logits | bench`) with the same option names:

```csharp
var qw = QuantRunnerCompat.Quantize("model.gguf", "model.qw",
    new QuantRunnerCompat.QuantizeOptions { Fmt = "q4_k", Qattn = "q6_k" });
QuantRunnerCompat.Requant("model.qw", "small.qw", new QuantRunnerCompat.RequantOptions { Fmt = "q4_k", MaxRelL2 = 0.2 });
QuantRunnerCompat.Analyze("model.qw", "report.json");       // real ladder rows, measured relL2/bpw
QuantRunnerCompat.Run("model.qw", "the cat", 12);           // gpt2-family .qw runs in QuantaNet's engine
```
QuantaNet runs its own gpt2-family `.qw` models directly; QuantRunner llama/MoE/GLM-5
containers run in the reference engine (both sides guard with a clear message instead of
guessing). QuantRunner's `--glm5` synthesis and speculative `--draft` decoding are not
reimplemented.

CLI verbs: `qw-quantize | qw-requant | qw-convert | qw-analyze | qw-info | qw-run |
qw-synthesize | qw-bench`.

**Cognify** (`QuantaNet.Compat.Cognify`) — the `Mind` / `MindExporter` surface:
```csharp
using QuantaNet.Compat.Cognify;

var mind = new Mind { Name = "yume", ThinkingLevel = "low", Transformer = model, Tokenizer = tok };
MindExporter.ExportGguf(mind, "yume.gguf");                 // cognify-architecture archive
MindExporter.ExportGgufForLlamaCpp(mind, "yume-llamacpp.gguf");
MindExporter.ExportBundle(mind, "mind/");                   // both GGUFs + safetensors + scripts + data split
MindExporter.ExportSafetensors(mind, "mind.safetensors",
    new ExportOptions { SafetensorsSplit = 2 });            // shards + index.json
MindExporter.ExportTokenizer(mind, "mind/");                // tokenizer/tokenizer.json
mind.GenerateChatTemplate();                                // enable_thinking-aware Jinja
MindExporter.Inspect("yume.gguf");                          // GgufDiagnostics parity
```

**Provenance & license.** MIT (matching https://github.com/FullDiveRS/QuantaNet, the
home repo for this library). QuantRunner-derived portions keep their MIT attribution in
`LICENSE`; Cognify remains the API-shape reference for the Mind surface.

### The QuantRunner-style command set

Everything quantization workflows need around a model file — all operating on
QuantaNet-exported GGUFs (and readable foreign ones via `info`):

```bash
./quantanet.sh run       --gguf tiny.gguf -p "the cat" -n 12      # load GGUF → sample text
./quantanet.sh logits    --gguf tiny.gguf -p "the cat" -k 5       # top-k next-token probabilities
./quantanet.sh requant   --in a.gguf --out b.gguf --type q4_k    # shrink in one dequant→requant pass
#         [--only regex] [--exclude regex] [--max-rell2 0.15] [--dry-run]
#         metadata (incl. tokenizer) preserved; 1-D tensors stay F32; never grows a tensor
./quantanet.sh analyze   --in a.gguf --formats q4_0,q4_k,q6_k,q8_0 -o report.json
#         per-tensor relL2/bytes matrix; feed the report back:
./quantanet.sh requant   --in a.gguf --out b.gguf --from-report report.json
./quantanet.sh convert   --in a.gguf --out a.safetensors          # GGUF ↔ safetensors (either direction)
./quantanet.sh synthesize --out s.gguf --dim 256 --layers 2 --type q6_k   # seeded runnable GGUF, no training
./quantanet.sh bench                                              # quantize/dequantize MB/s per format
./quantanet.sh export-mind --out mind/ --name yume --thinking medium --traits "curiosity=0.9,warmth=0.4"
```

### The cognify-style mind bundle

`export-mind` (or `EasyLlm.ExportCognifyBundle`) writes the full cognify set:
a spec-valid `cognify`-architecture GGUF archive (transformer weights +
`cognify.rl.*` value tables derived from corpus token statistics + personality /
thinking / sampling metadata + an `enable_thinking`-aware chat template), the
runnable stock-gpt2 GGUF twin, plain safetensors, `tokenizer/tokenizer.json`,
`train_config.json` + `config.json`, `finetune.sh` + `quantize.sh`, the 80/20 data
split and a README. The archive reloads into a live model with
`QuantNet.LoadGguf` — the cognify pattern of an archive that is also a runnable mind.

### Easy library usage (one namespace)

```csharp
using QuantaNet.Easy;

var llm = QuantNet.TrainLlm(steps: 300, dim: 256);        // trains in seconds
llm.ExportGguf("tiny.gguf", "q6_k");                      // self-verified GGUF export
llm.ExportCognifyBundle("mind/", new MindProfile { Name = "yume" });
llm.ExportHfBundle("hf/");                                // HF bundle (NF4)

var reloaded = QuantNet.LoadGguf("tiny.gguf");            // GGUF → live model
Console.WriteLine(reloaded.Run("the cat", 12));           // sample from the file
Console.WriteLine(reloaded.TopK("the cat", 5));

QuantNet.Requant("tiny.gguf", "tiny-q4k.gguf", "q4_k");   // shrink an existing GGUF
QuantNet.Analyze("tiny.gguf", jsonPath: "report.json");   // per-tensor format report
QuantNet.GgufToSafetensors("tiny.gguf", "tiny.safetensors");
QuantNet.SafetensorsToGguf("tiny.safetensors", "tiny2.gguf", "q4_k");
QuantNet.Synthesize("s.gguf", dim: 256, type: "q6_k");    // runnable GGUF, no training
var bench = QuantNet.Bench();                             // throughput per format
```
No NuGet packages — the facade is plain BCL C# over the verified core.

- The transformer exports as the stock **`gpt2` architecture** (token_embd, position_embd,
  blk.N.attn_qkv fused QKV, ffn_up/down, weight-tied output head, full
  `tokenizer.ggml` metadata with byte-unicode pieces and BPE merges) — loadable and
  runnable by stock llama.cpp / llama-quantize / Unsloth.
- Quantized GGML types are written **bit-exactly** like llama.cpp's reference quantizers
  — including the super-block **K-quants Q2_K (2.5625 bpw), Q4_K (4.5 bpw) and
  Q6_K (6.5625 bpw)** (`make_qx_quants`/`make_qkx2_quants` search helpers and the
  `nearest_int` magic-number rounding ported verbatim). Bit-exactness is pinned in the
  selftest against reference bytes produced by compiling llama.cpp's C code with gcc,
  and dequantization is cross-verified with gguf-py (32/32 tensors, 0 mismatches —
  see `verification/kquant-verification.txt`).
- Every export re-parses the file (spec validation + roundtrip) before returning — an
  invalid file throws at export time, not inside llama.cpp.
- The MLP exports as a spec-valid `quantanet` archive GGUF (readable by gguf tooling;
  llama.cpp has no compute graph for it).

## Library API sketch

```csharp
var qt = Quantizer.Quantize(weights, shape, QuantMethod.XQ, new QuantOptions { XqGroupSize = 16, XqCodebookSize = 16 });
var restored = qt.Dequantize();                 // ~0.25 bits/weight
File.WriteAllBytes("tensor.qnp", qt.ToBytes());

var model = SafetensorsModel.Load("model.safetensors");
var floats = model.Find("blk.0.weight")!.ToFloats();   // dequantizes QNP automatically

new GgufWriter()
    .AddString("general.architecture", "gpt2")
    .AddTensor("blk.0.attn_qkv.weight", GgmlType.Q8_0, fusedQkv, new long[] { 192, 64 })
    .Write("model.gguf");                        // self-verifies
```

## Layout

```
src/QuantaNet/          library (Core numerics, Quant engine, Safetensors, Gguf, Model, Hf)
src/QuantaNet.Cli/      `quantanet` CLI (selftest, demo, demo-llm, export-hf, export-gguf, quantize-st, info, dequant)
src/QuantaNet.Tests/    console runner for the shared self-test suite
docs/QUANTIZATION-FIXES.md   every export/quantization bug found & fixed, cognify-informed
docs/QUANT-FORMAT.md         the QNP packed-tensor format
verification/           external cross-check reports (gguf-py) + demo output
samples/                exported tiny-llm GGUFs (Q8_0/Q4_K/Q6_K) + NF4 Hugging Face bundle
```

## License

MIT.
