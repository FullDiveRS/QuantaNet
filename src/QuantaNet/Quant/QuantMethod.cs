namespace QuantaNet.Quant;

/// <summary>Quantization method identifier (stable ids — they are serialized into
/// the QNP packed-tensor format and written into HF config.json / GGUF metadata).</summary>
public enum QuantMethod : uint
{
    /// <summary>Identity — raw float32 (ratio 1:1, the baseline).</summary>
    F32 = 1,

    /// <summary>IEEE half (2 bytes/weight, RTNE rounding, saturating).</summary>
    F16 = 2,

    /// <summary>Brain float (2 bytes/weight — 8 mantissa bits fewer than F16).</summary>
    BF16 = 3,

    /// <summary>Symmetric group-wise integer quantization, 2..8 bits/weight.</summary>
    IntBits = 4,

    /// <summary>4-bit NormalFloat (QLoRA's NF4 codebook) with per-group absmax scale.</summary>
    NF4 = 5,

    /// <summary>Ternary {-s, 0, +s} (BitNet b1.58-style), 2 bits/weight.</summary>
    Ternary = 6,

    /// <summary>Binary {+s, -s} sign quantization, 1 bit/weight.</summary>
    Binary = 7,

    /// <summary>100-level uniform quantization (the literal "1/100 quant" reading:
    /// every weight snaps to one of 100 evenly spaced levels, ~6.64 bits).</summary>
    Levels100 = 8,

    /// <summary>Sub-bit vector codebook quantization ("XQ"): each GROUP of weights
    /// is replaced by one of K trained centroid vectors → log2(K)/G bits per weight.
    /// The XQ preset targets ≥100:1 compression from F32 (≤0.32 bits/weight).</summary>
    XQ = 9,
}

public static class QuantMethodNames
{
    /// <summary>Human/canonical name used by the CLI, config files and reports.</summary>
    public static string Name(QuantMethod m, int bits = 0) => m switch
    {
        QuantMethod.F32 => "f32",
        QuantMethod.F16 => "f16",
        QuantMethod.BF16 => "bf16",
        QuantMethod.IntBits => bits > 0 ? $"int{bits}" : "int8",
        QuantMethod.NF4 => "nf4",
        QuantMethod.Ternary => "ternary",
        QuantMethod.Binary => "binary",
        QuantMethod.Levels100 => "levels100",
        QuantMethod.XQ => "xq",
        _ => throw new ArgumentOutOfRangeException(nameof(m)),
    };

    /// <summary>Parses CLI/spec names: f32, f16, bf16, int2..int8, nf4, ternary,
    /// binary, levels100 (alias: q100 / 1-100), xq (alias: 1/100, xq100).
    /// Returns the method plus its bit-width parameter (0 when unused).</summary>
    public static (QuantMethod Method, int Bits) Parse(string name)
    {
        var n = name.Trim().ToLowerInvariant().Replace("_", "-");
        switch (n)
        {
            case "f32" or "fp32" or "float32": return (QuantMethod.F32, 0);
            case "f16" or "fp16" or "half" or "float16": return (QuantMethod.F16, 0);
            case "bf16" or "bfloat16": return (QuantMethod.BF16, 0);
            case "nf4": return (QuantMethod.NF4, 4);
            case "ternary" or "tern" or "t1": return (QuantMethod.Ternary, 2);
            case "binary" or "bin" or "b1": return (QuantMethod.Binary, 1);
            case "levels100" or "levels-100" or "q100" or "1-100": return (QuantMethod.Levels100, 7);
            case "xq" or "xq100" or "1/100" or "1of100" or "one-hundredth": return (QuantMethod.XQ, 0);
        }
        if (n.StartsWith("int") && int.TryParse(n[3..], out int b) && b is >= 2 and <= 8)
            return (QuantMethod.IntBits, b);
        if (n.StartsWith("q") && int.TryParse(n[1..], out int qb) && qb is >= 2 and <= 8)
            return (QuantMethod.IntBits, qb);       // llama-style aliases q2..q8
        throw new ArgumentException(
            $"Unknown quantization method '{name}'. Use f32, f16, bf16, int2..int8, nf4, ternary, binary, levels100 or xq.");
    }
}
