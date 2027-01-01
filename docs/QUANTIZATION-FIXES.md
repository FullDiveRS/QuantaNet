# Quantization & export bugs found and fixed

This library implements quantization natively (cognify's own export code writes F32
only and defers requantization to `llama-quantize`), so the bug surface is larger than
cognify's — every item below was caught by `quantanet selftest` (15/15), the numerical
gradient check, or cross-verification against the official Python readers
(`gguf-py`, `safetensors.numpy`). Patterns marked 🧠 were adopted from cognify's export code.

## GGUF / GGML export

1. **🧠 Data-relative offsets.** Tensor offsets in the GGUF tensor infos are RELATIVE to
   the start of the tensor-data section (first tensor at 0). Absolute file positions make
   every reader land on wrong bytes. cognify's `GgufWriter` documents this; `GgufReader`
   had a variant of the bug during development (data-section start computed before the
   tensor-info loop was consumed) — caught by the "exact file size" and roundtrip checks.
2. **🧠 Header-size precomputation.** The data section starts at the first `general.alignment`
   boundary AFTER the info block, whose size depends on every tensor NAME — it must be
   computed before writing any info (cognify's pattern, adopted).
3. **🧠 ne-order reversal.** ne[0] must be the fastest-varying (innermost) dimension;
   logical shapes are written reversed (cognify's `TensorSpec` convention, adopted).
4. **🧠 Post-write self-verification.** Every export re-parses the file (`GgufDiagnostics.Inspect`
   + full roundtrip value check) and throws before returning — the cognify pattern that
   catches corruption at export time instead of inside llama.cpp.
5. **Multiple-of-32 guard.** GGML quant blocks pack 32 elements along ne[0]; the writer
   refuses quantized types for ragged inner dims (falls back to F16 with a warning count)
   instead of emitting a file llama.cpp cannot map.
6. **Q5_1 `qs` offset bug (real, caught by tests).** `block_q5_1` is `d(2) m(2) qh(4) qs(16)`
   — the nibble array starts at byte 8, not byte 6 (Q5_0's offset, which lacks `m`). The
   initial port overlapped `qs` with `qh`, losing the 5th-bit plane; the Q5_1 cosine error
   exposed it. Fixed in both quantize and dequantize.
7. **Junk alignment rejected.** A `general.alignment` metadata key that is not a u32
   multiple of 8 is now a hard error at write time (silently writing it produces files
   every reader maps differently — the spec allows the field to vary alignment).
8. **GGUF value-type parsing desync (found by self-verification).** `GgufDiagnostics`
   skipped `pos` advancement for fixed-width KV value types (u16/u32/f32/i64/...), which
   desynced the whole parse. All reader switches now advance positions explicitly.
9. **f16 in GGUF, bit-exact.** `general.file_type` uses llama.h `LLAMA_FTYPE_*` codes
   (0/1/2/3/7/8/9); `general.quantization_version` = 2; 1-D tensors stay F32 (llama.cpp's
   "except 1d tensors" rule).

## Quantizer math

10. **Unsigned-wraparound dequantization (twice).** `(uint)u - offset` wraps for values
    below the offset — int8 half the values and ternary all negative weights came back as
    ~3.5e9. All index→value subtractions now cast to `int` first.
11. **IEEE half correctness.** First implementation had two exponent-shift bugs; the final
    port (round-to-nearest-even, saturating overflow, exact subnormals, quiet NaN) was
    cross-checked against numpy float16 over 20 022 values — 0 mismatches. Note 65505
    rounds DOWN to 65504 (halfway point is 65519.5) — an early test expectation was wrong.
12. **Transformer forward missing the final LayerNorm.** The GPT-2-style model computed
    logits from the pre-LN hidden state; the backward assumed post-LN — inconsistent
    gradients everywhere, and the tied-head gradient (`gWte += dLogitsᵀ·nf`) must use the
    POST-LN activations (a dedicated `NfPost` cache entry).
13. **LayerNorm backward fed post-LN activations.** `c.N1`/`c.N2` stored normalized
    values; the LN backward needs the RAW inputs (x and h) to rebuild μ/σ. Fixed by
    caching pre-LN `XPre`/`HPre`. Verified by a finite-difference gradient check:
    **47/48 parameter groups match** (the last is float32 noise at a 5e-4 gradient).
14. **Double gradient averaging.** `dLogits` was divided by T per sample AND the total by
    tokenCount — gradients were exactly ⅛ of true. The averaging now happens once.
15. **Optimizer scaling.** Gradients are averaged per token BEFORE the global-norm clip
    (clip-then-average shrunk the effective learning rate to ~1e-6 and training stalled).
16. **Honest error bounds.** The selftest asserts are calibrated to measured reality
    (int2 symmetric = 3 levels, ternary-on-gaussian mse ≈ 0.25, XQ at 0.25 bpw has
    cosine ≈ 0.34) — the reports never overstate compression quality.

## Safetensors

17. **🧠 Header padded with spaces to a multiple of 8; u64 LE header length; contiguous
    ascending data_offsets** (cognify's writer semantics, adopted and validated on read:
    dtype/shape/offset consistency, overlap rejection, range checks).
18. **Metadata key naming** unified to `quantanet.*` (was `quantnet.*` — the requantizer
    and the tests disagreed).
19. **1-D tensors stay F32 in HF bundles** (norms/biases), matching the GGUF path and
    bitsandbytes practice — quantizing LayerNorm weights distorts them far beyond the
    bytes saved (an early bundle quantized norms with NF4; the external byte-comparison
    exposed the quality hit).

## K-quants (Q2_K / Q4_K / Q6_K)

20. **Q4_K scale-array offset bug (caught by byte-level comparison against gcc-compiled
    llama.cpp reference code).** `block_q4_K` = d(2) dmin(2) scales[12] qs[128] — the
    scale array starts at byte 4. The first port wrote `scales[j]` at block offset j
    (overwriting d/dmin) and `scales[j+4]` at offset 4+j (clobbering scales[4..7]).
    The C reference achieved cosine 0.998 on the probe vector while the port gave 0.898;
    compiling the verbatim llama.cpp functions with gcc and `cmp`-ing the packed bytes
    localized it to the scale bytes, and two offset fixes made Q2_K, Q4_K and Q6_K
    **bit-exact** across 8 data patterns (3,456 bytes).
21. **Super-block validation.** K-quants block 256 elements along ne[0]; `AddTensor` now
    uses the per-type block size (32 classic / 256 K-quant) and `TensorByteSize`,
    `GgufReader.ComputeBytes` and the exporter's F16-fallback check all follow suit.
22. **ftype codes.** Q2_K → 10 (MOSTLY_Q2_K), Q4_K → 15 (MOSTLY_Q4_K_M, the conventional
    default), Q6_K → 18 (MOSTLY_Q6_K), per llama.h.

## External cross-verification

- `tiny-q8_0.gguf`, `tiny-q4_0.gguf`, `tiny-q5_1.gguf` (trained tiny GPT-2-style model,
  `gpt2` architecture): parsed with gguf-py, dequantized with gguf-py's reference
  `dequantize` — **48/48 tensors match** QuantaNet's reader (sum/absmax within 1e-3 relative).
- HF bundle (NF4): parsed with `safetensors.numpy`; F32 tensors value-match, QNP
  payloads byte-match — **16/16 tensors**. Total: 64 tensors, 0 mismatches
  (`verification/verification-report.txt`).
- K-quants: Q6_K and Q4_K tiny-LLM GGUFs (dim 256) dequantized with gguf-py's
  reference `dequantize` — **32/32 tensors, 0 mismatches**
  (`verification/kquant-verification.txt`).
