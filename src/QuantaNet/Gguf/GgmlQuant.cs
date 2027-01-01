using System.Buffers.Binary;

namespace QuantaNet.Gguf;

/// <summary>
/// GGML tensor type ids (stable across llama.cpp; a subset we can write).
/// </summary>
public static class GgmlType
{
    public const uint F32 = 0;
    public const uint F16 = 1;
    public const uint Q4_0 = 2;
    public const uint Q4_1 = 3;
    public const uint Q5_0 = 6;
    public const uint Q5_1 = 7;
    public const uint Q8_0 = 8;
    public const uint Q2_K = 10;
    public const uint Q4_K = 12;
    public const uint Q6_K = 14;

    public static string Name(uint typeId) => typeId switch
    {
        0 => "F32", 1 => "F16", 2 => "Q4_0", 3 => "Q4_1", 6 => "Q5_0", 7 => "Q5_1", 8 => "Q8_0",
        10 => "Q2_K", 11 => "Q3_K", 12 => "Q4_K", 13 => "Q5_K", 14 => "Q6_K", 15 => "Q8_K",
        30 => "BF16",
        _ => $"ggml-type-{typeId}",
    };

    /// <summary>llama.cpp `--ftype` codes (llama.h LLAMA_FTYPE_*), used for
    /// general.file_type metadata.</summary>
    public static uint FileTypeFor(uint tensorType) => tensorType switch
    {
        F32 => 0,          // ALL_F32
        F16 => 1,          // MOSTLY_F16
        Q4_0 => 2,         // MOSTLY_Q4_0
        Q4_1 => 3,         // MOSTLY_Q4_1
        Q8_0 => 7,         // MOSTLY_Q8_0
        Q5_0 => 8,         // MOSTLY_Q5_0
        Q5_1 => 9,         // MOSTLY_Q5_1
        Q2_K => 10,        // MOSTLY_Q2_K
        Q4_K => 15,        // MOSTLY_Q4_K_M (the conventional default for Q4_K files)
        Q6_K => 18,        // MOSTLY_Q6_K
        _ => 0,
    };

    /// <summary>Elements per block (QK) for the writable quant types.</summary>
    public static int BlockSize(uint type) => type switch
    {
        Q4_0 or Q4_1 or Q5_0 or Q5_1 or Q8_0 => 32,
        Q2_K or Q4_K or Q6_K => GgmlKQuants.QKK,   // super-blocks of 256
        F32 or F16 => 1,
        _ => throw new NotSupportedException($"ggml type {type} is not writable by QuantaNet."),
    };

    /// <summary>Bytes per block.</summary>
    public static int TypeSize(uint type) => type switch
    {
        F32 => 4,
        F16 => 2,
        Q4_0 => 18,        // f16 d + 16 nibble bytes
        Q4_1 => 20,        // f16 d + f16 m + 16 nibble bytes
        Q5_0 => 22,        // f16 d + 4 qh bytes + 16 nibble bytes
        Q5_1 => 24,        // f16 d + f16 m + 4 qh + 16 nibbles
        Q8_0 => 34,        // f16 d + 32 int8
        Q2_K => 84,        // 16 scales + 64 quants + f16 d + f16 dmin
        Q4_K => 144,       // f16 d + f16 dmin + 12 packed scales + 128 quants
        Q6_K => 210,       // 128 ql + 64 qh + 16 i8 scales + f16 d
        _ => throw new NotSupportedException($"ggml type {type} is not writable by QuantaNet."),
    };

    /// <summary>True when this type is decodable by every llama.cpp build (F32/F16).</summary>
    public static bool IsUniversal(uint type) => type is F32 or F16;
}

/// <summary>
/// Bit-exact ports of llama.cpp's reference GGML block quantizers/dequantizers
/// (ggml/src/ggml-quants.c, quantize_row_*_ref / dequantize_row_*_ref) for the
/// classic quant types. These are the functions llama.cpp and llama-quantize use
/// to WRITE model files, so QuantaNet's GGUF exports are byte-compatible: the
/// same input produces the same bytes llama-quantize would produce.
/// </summary>
public static class GgmlQuant
{
    public const int QK = 32;   // QK4_0 = QK4_1 = QK5_0 = QK5_1 = QK8_0 = 32

    // ---- quantize (x: n floats, n % 32 == 0) --------------------------------

    public static byte[] QuantizeRow(float[] x, uint type)
    {
        if (x.Length % QK != 0)
            throw new ArgumentException($"quantize_row needs a multiple of {QK} elements, got {x.Length}.");
        return type switch
        {
            GgmlType.Q4_0 => QuantQ4_0(x),
            GgmlType.Q4_1 => QuantQ4_1(x),
            GgmlType.Q5_0 => QuantQ5_0(x),
            GgmlType.Q5_1 => QuantQ5_1(x),
            GgmlType.Q8_0 => QuantQ8_0(x),
            GgmlType.Q2_K or GgmlType.Q4_K or GgmlType.Q6_K => GgmlKQuants.QuantizeRow(x, type),
            GgmlType.F16 => ToF16Bytes(x),
            GgmlType.F32 => ToF32Bytes(x),
            _ => throw new NotSupportedException($"ggml type {type} is not writable by QuantaNet."),
        };
    }

    public static byte[] ToF16Bytes(float[] x)
    {
        var b = new byte[x.LongLength * 2];
        for (int i = 0; i < x.Length; i++)
            BitConverter.GetBytes(Core.Float16.ToHalf(x[i])).CopyTo(b, i * 2);
        return b;
    }

    public static byte[] ToF32Bytes(float[] x)
    {
        var b = new byte[x.LongLength * 4];
        for (int i = 0; i < x.Length; i++)
            BitConverter.GetBytes(x[i]).CopyTo(b, i * 4);
        return b;
    }

    /// <summary>Q4_0: d = max/-8 (signed symmetric), nibble = clamp((x*id)+8.5, 0..15),
    /// byte j = low-nibble element j | high-nibble element j+16. 18 B / 32 el.</summary>
    public static byte[] QuantQ4_0(float[] x)
    {
        int nb = x.Length / QK;
        var y = new byte[nb * 18];
        for (int i = 0; i < nb; i++)
        {
            float amax = 0, max = 0;
            for (int j = 0; j < QK; j++)
            {
                float v = x[i * QK + j];
                if (amax < MathF.Abs(v)) { amax = MathF.Abs(v); max = v; }
            }
            float d = max / -8f;
            float id = d != 0 ? 1f / d : 0f;
            BinaryPrimitives.WriteUInt16LittleEndian(y.AsSpan(i * 18), Core.Float16.ToHalf(d));
            for (int j = 0; j < QK / 2; ++j)
            {
                float x0 = x[i * QK + j] * id;
                float x1 = x[i * QK + QK / 2 + j] * id;
                // (int8_t) cast truncates toward zero, then MIN with 15 — exactly ggml.
                int t0 = (int)(x0 + 8.5f);
                int t1 = (int)(x1 + 8.5f);
                byte xi0 = (byte)Math.Min(15, t0 < 0 ? 0 : t0);
                byte xi1 = (byte)Math.Min(15, t1 < 0 ? 0 : t1);
                y[i * 18 + 2 + j] = (byte)(xi0 | (xi1 << 4));
            }
        }
        return y;
    }

    public static byte[] QuantQ4_1(float[] x)
    {
        int nb = x.Length / QK;
        var y = new byte[nb * 20];
        for (int i = 0; i < nb; i++)
        {
            float min = float.MaxValue, max = float.MinValue;
            for (int j = 0; j < QK; j++)
            {
                float v = x[i * QK + j];
                if (v < min) min = v;
                if (v > max) max = v;
            }
            float d = (max - min) / 15f;
            float id = d != 0 ? 1f / d : 0f;
            BinaryPrimitives.WriteUInt16LittleEndian(y.AsSpan(i * 20), Core.Float16.ToHalf(d));
            BinaryPrimitives.WriteUInt16LittleEndian(y.AsSpan(i * 20 + 2), Core.Float16.ToHalf(min));
            for (int j = 0; j < QK / 2; ++j)
            {
                float x0 = (x[i * QK + j] - min) * id;
                float x1 = (x[i * QK + QK / 2 + j] - min) * id;
                int t0 = (int)(x0 + 0.5f);
                int t1 = (int)(x1 + 0.5f);
                byte xi0 = (byte)Math.Min(15, t0 < 0 ? 0 : t0);
                byte xi1 = (byte)Math.Min(15, t1 < 0 ? 0 : t1);
                y[i * 20 + 4 + j] = (byte)(xi0 | (xi1 << 4));
            }
        }
        return y;
    }

    /// <summary>Q5_0: d = max/-16, 5-bit quants: low nibble in qs[j], 5th bit of
    /// element j → qh bit j, of element j+16 → qh bit j+16. 22 B / 32 el.</summary>
    public static byte[] QuantQ5_0(float[] x)
    {
        int nb = x.Length / QK;
        var y = new byte[nb * 22];
        for (int i = 0; i < nb; i++)
        {
            float amax = 0, max = 0;
            for (int j = 0; j < QK; j++)
            {
                float v = x[i * QK + j];
                if (amax < MathF.Abs(v)) { amax = MathF.Abs(v); max = v; }
            }
            float d = max / -16f;
            float id = d != 0 ? 1f / d : 0f;
            BinaryPrimitives.WriteUInt16LittleEndian(y.AsSpan(i * 22), Core.Float16.ToHalf(d));
            uint qh = 0;
            for (int j = 0; j < QK / 2; ++j)
            {
                float x0 = x[i * QK + j] * id;
                float x1 = x[i * QK + QK / 2 + j] * id;
                int t0 = (int)(x0 + 16.5f);
                int t1 = (int)(x1 + 16.5f);
                uint xi0 = (uint)Math.Min(31, t0 < 0 ? 0 : t0);
                uint xi1 = (uint)Math.Min(31, t1 < 0 ? 0 : t1);
                y[i * 22 + 6 + j] = (byte)((xi0 & 0x0F) | ((xi1 & 0x0F) << 4));
                qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
                qh |= ((xi1 & 0x10u) >> 4) << (j + QK / 2);
            }
            BinaryPrimitives.WriteUInt32LittleEndian(y.AsSpan(i * 22 + 2), qh);
        }
        return y;
    }

    public static byte[] QuantQ5_1(float[] x)
    {
        int nb = x.Length / QK;
        var y = new byte[nb * 24];
        for (int i = 0; i < nb; i++)
        {
            float min = float.MaxValue, max = float.MinValue;
            for (int j = 0; j < QK; j++)
            {
                float v = x[i * QK + j];
                if (v < min) min = v;
                if (v > max) max = v;
            }
            float d = (max - min) / 31f;
            float id = d != 0 ? 1f / d : 0f;
            BinaryPrimitives.WriteUInt16LittleEndian(y.AsSpan(i * 24), Core.Float16.ToHalf(d));
            BinaryPrimitives.WriteUInt16LittleEndian(y.AsSpan(i * 24 + 2), Core.Float16.ToHalf(min));
            uint qh = 0;
            for (int j = 0; j < QK / 2; ++j)
            {
                float x0 = (x[i * QK + j] - min) * id;
                float x1 = (x[i * QK + QK / 2 + j] - min) * id;
                uint xi0 = (uint)(x0 + 0.5f);
                uint xi1 = (uint)(x1 + 0.5f);
                y[i * 24 + 8 + j] = (byte)((xi0 & 0x0F) | ((xi1 & 0x0F) << 4));   // qs lives AFTER d+m+qh
                qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
                qh |= ((xi1 & 0x10u) >> 4) << (j + QK / 2);
            }
            BinaryPrimitives.WriteUInt32LittleEndian(y.AsSpan(i * 24 + 4), qh);
        }
        return y;
    }

    /// <summary>Q8_0: d = amax/127 per 32-element block, q = round(x/d) int8.</summary>
    public static byte[] QuantQ8_0(float[] x)
    {
        int nb = x.Length / QK;
        var y = new byte[nb * 34];
        for (int i = 0; i < nb; i++)
        {
            float amax = 0;
            for (int j = 0; j < QK; j++) amax = MathF.Max(amax, MathF.Abs(x[i * QK + j]));
            float d = amax / 127f;
            float id = d != 0 ? 1f / d : 0f;
            BinaryPrimitives.WriteUInt16LittleEndian(y.AsSpan(i * 34), Core.Float16.ToHalf(d));
            for (int j = 0; j < QK; ++j)
                y[i * 34 + 2 + j] = unchecked((byte)Convert.ToSByte(MathF.Round(x[i * QK + j] * id)));
        }
        return y;
    }

    // ---- dequantize (verification + GgufReader) ------------------------------

    public static float[] DequantizeRow(byte[] data, uint type, long elements)
    {
        var y = new float[elements];
        int nb = (int)(elements / QK);
        switch (type)
        {
            case GgmlType.F32:
                for (long i = 0; i < elements; i++)
                    y[i] = BitConverter.UInt32BitsToSingle(BitConverter.ToUInt32(data, (int)(i * 4)));
                return y;
            case GgmlType.F16:
                for (long i = 0; i < elements; i++)
                    y[i] = Core.Float16.ToFloat(BitConverter.ToUInt16(data, (int)(i * 2)));
                return y;
            case GgmlType.Q4_0:
                for (int i = 0; i < nb; i++)
                {
                    float d = Core.Float16.ToFloat(BitConverter.ToUInt16(data, i * 18));
                    for (int j = 0; j < QK / 2; ++j)
                    {
                        byte q = data[i * 18 + 2 + j];
                        y[i * QK + j] = d * ((sbyte)(q & 0xF) - 8);
                        y[i * QK + j + QK / 2] = d * ((sbyte)(q >> 4) - 8);
                    }
                }
                return y;
            case GgmlType.Q4_1:
                for (int i = 0; i < nb; i++)
                {
                    float d = Core.Float16.ToFloat(BitConverter.ToUInt16(data, i * 20));
                    float m = Core.Float16.ToFloat(BitConverter.ToUInt16(data, i * 20 + 2));
                    for (int j = 0; j < QK / 2; ++j)
                    {
                        byte q = data[i * 20 + 4 + j];
                        y[i * QK + j] = (q & 0xF) * d + m;
                        y[i * QK + j + QK / 2] = (q >> 4) * d + m;
                    }
                }
                return y;
            case GgmlType.Q5_0:
                for (int i = 0; i < nb; i++)
                {
                    float d = Core.Float16.ToFloat(BitConverter.ToUInt16(data, i * 22));
                    uint qh = BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(i * 22 + 2, 4));
                    for (int j = 0; j < QK / 2; ++j)
                    {
                        uint vh0 = ((qh >> (j + 0)) & 1u) << 4;
                        uint vh1 = ((qh >> (j + QK / 2)) & 1u) << 4;
                        uint vi0 = (uint)(data[i * 22 + 6 + j] & 0x0F) | vh0;
                        uint vi1 = (uint)(data[i * 22 + 6 + j] >> 4) | vh1;
                        y[i * QK + j] = ((int)vi0 - 16) * d;
                        y[i * QK + j + QK / 2] = ((int)vi1 - 16) * d;
                    }
                }
                return y;
            case GgmlType.Q5_1:
                for (int i = 0; i < nb; i++)
                {
                    float d = Core.Float16.ToFloat(BitConverter.ToUInt16(data, i * 24));
                    float m = Core.Float16.ToFloat(BitConverter.ToUInt16(data, i * 24 + 2));
                    uint qh = BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan(i * 24 + 4, 4));
                    for (int j = 0; j < QK / 2; ++j)
                    {
                        uint vh0 = ((qh >> (j + 0)) & 1u) << 4;
                        uint vh1 = ((qh >> (j + QK / 2)) & 1u) << 4;
                        uint vi0 = (uint)(data[i * 24 + 8 + j] & 0x0F) | vh0;
                        uint vi1 = (uint)(data[i * 24 + 8 + j] >> 4) | vh1;
                        y[i * QK + j] = vi0 * d + m;
                        y[i * QK + j + QK / 2] = vi1 * d + m;
                    }
                }
                return y;
            case GgmlType.Q8_0:
                for (int i = 0; i < nb; i++)
                {
                    float d = Core.Float16.ToFloat(BitConverter.ToUInt16(data, i * 34));
                    for (int j = 0; j < QK; ++j)
                        y[i * QK + j] = (sbyte)data[i * 34 + 2 + j] * d;
                }
                return y;
            case GgmlType.Q2_K or GgmlType.Q4_K or GgmlType.Q6_K:
                return GgmlKQuants.DequantizeRow(data, type, elements);
            default:
                throw new NotSupportedException($"Cannot dequantize ggml type {type}.");
        }
    }
}
