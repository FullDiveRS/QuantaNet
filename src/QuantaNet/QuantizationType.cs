using QuantaNet.Gguf;

namespace QuantaNet;

/// <summary>
/// The quantization formats QuantaNet can write — accepted everywhere a quantization
/// type is needed (exports, requant, analyze, synthesize, convert, the compat
/// libraries), so callers never deal with strings or raw GGML ids:
/// <code>
///   QuantNet.Requant("tiny.gguf", "tiny-{quantization_type}.gguf", QuantizationType.Q4_K);
///   // → writes tiny-Q4_K.gguf
/// </code>
/// Underlying values are the GGML type ids, so <see cref="QuantizationTypeExtensions.ToGgml"/>
/// is a lossless cast and every GGML-verified kernel behind <see cref="Gguf.GgmlType"/>
/// applies unchanged.
/// </summary>
public enum QuantizationType : uint
{
    /// <summary>Raw float32 — the lossless baseline.</summary>
    F32 = GgmlType.F32,

    /// <summary>IEEE half (RTNE rounding).</summary>
    F16 = GgmlType.F16,

    /// <summary>8-bit block quantization (f16 scale per 32).</summary>
    Q8_0 = GgmlType.Q8_0,

    /// <summary>4-bit block quantization with f16 scale per 32.</summary>
    Q4_0 = GgmlType.Q4_0,

    /// <summary>4-bit block quantization with f16 scale and offset per 32.</summary>
    Q4_1 = GgmlType.Q4_1,

    /// <summary>5-bit block quantization (scale) — 3 high bits packed.</summary>
    Q5_0 = GgmlType.Q5_0,

    /// <summary>5-bit block quantization (scale + offset) — 3 high bits packed.</summary>
    Q5_1 = GgmlType.Q5_1,

    /// <summary>2-bit K-super-block (256 elements, 16 sub-block scales).</summary>
    Q2_K = GgmlType.Q2_K,

    /// <summary>4-bit K-super-block with 6-bit scales/mins.</summary>
    Q4_K = GgmlType.Q4_K,

    /// <summary>6-bit K-super-block (q6: ql+qh packed quants, i8 scales).</summary>
    Q6_K = GgmlType.Q6_K,
}

/// <summary>Name, parsing and path helpers for <see cref="QuantizationType"/>.</summary>
public static class QuantizationTypeExtensions
{
    /// <summary>The canonical display name ("Q4_K", "Q8_0", …) — also the enum name.</summary>
    public static string Name(this QuantizationType type) => GgmlType.Name((uint)type);

    /// <summary>The raw GGML type id (lossless — the enum's underlying value).</summary>
    public static uint ToGgml(this QuantizationType type) => (uint)type;

    /// <summary>Parses a format name case-insensitively ("q4_k", "Q4_K", "Q8_0", …).
    /// Throws with the list of valid names on failure.</summary>
    public static QuantizationType Parse(string name)
    {
        if (TryParse(name, out var type)) return type;
        throw new ArgumentException(
            $"unknown quantization type '{name}' — valid: f32 f16 q8_0 q4_0 q4_1 q5_0 q5_1 q2_k q4_k q6_k", nameof(name));
    }

    public static bool TryParse(string? name, out QuantizationType type)
    {
        type = QuantizationType.F32;
        if (string.IsNullOrWhiteSpace(name)) return false;
        switch (name.Trim().ToLowerInvariant())
        {
            case "f32": type = QuantizationType.F32; return true;
            case "f16": type = QuantizationType.F16; return true;
            case "q8_0": type = QuantizationType.Q8_0; return true;
            case "q4_0": type = QuantizationType.Q4_0; return true;
            case "q4_1": type = QuantizationType.Q4_1; return true;
            case "q5_0": type = QuantizationType.Q5_0; return true;
            case "q5_1": type = QuantizationType.Q5_1; return true;
            case "q2_k": type = QuantizationType.Q2_K; return true;
            case "q4_k": type = QuantizationType.Q4_K; return true;
            case "q6_k": type = QuantizationType.Q6_K; return true;
            default: return false;
        }
    }

    /// <summary>Substitutes the <c>{quantization_type}</c> (or <c>{type}</c>) placeholder
    /// in a path pattern with the canonical type name — case-insensitive:
    /// <c>"tiny-{quantization_type}.gguf"</c> + <see cref="QuantizationType.Q4_K"/> →
    /// <c>"tiny-Q4_K.gguf"</c>. Paths without a placeholder are returned unchanged.</summary>
    public static string ResolvePath(this QuantizationType type, string pathPattern)
    {
        string name = type.Name();
        return System.Text.RegularExpressions.Regex.Replace(
            pathPattern, @"\{(quantization_type|type)\}", name,
            System.Text.RegularExpressions.RegexOptions.IgnoreCase);
    }
}
