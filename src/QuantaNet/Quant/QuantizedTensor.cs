using System.Buffers.Binary;
using System.Text;

namespace QuantaNet.Quant;

/// <summary>
/// A quantized tensor: original logical shape + method + packed payload, fully
/// self-describing. Serializes to the little-endian <c>QNP</c> format, which is
/// embedded in safetensors files as a <c>U8</c> tensor payload (see docs/QUANT-FORMAT.md).
///
/// Layout v1: magic "QNP1", u32 method id, u32 rank, i64 dims[rank], then the
/// method's parameters and packed data (scales are f32 in QNP — unlike GGML's f16
/// scales — so synthetic or rescaled weights can never overflow to ±Inf).
/// </summary>
public sealed class QuantizedTensor
{
    public int[] Shape { get; }
    public QuantMethod Method { get; }
    public int Bits { get; }                 // IntBits width (2..8); 0 otherwise
    public int GroupSize { get; }            // index/scale group size (0 = n/a)
    public float[] Scales { get; }           // per-group scale (Levels100: steps)
    public float[] Mins { get; }             // Levels100 per-group minima; else empty
    public float[] Codebook { get; }         // XQ: K centroid vectors of length G (f16-rounded); else empty
    public byte[] Packed { get; }            // packed indices / converted floats

    public QuantizedTensor(int[] shape, QuantMethod method, int bits, int groupSize,
        float[] scales, float[] mins, float[] codebook, byte[] packed)
    {
        Shape = shape; Method = method; Bits = bits; GroupSize = groupSize;
        Scales = scales; Mins = mins; Codebook = codebook; Packed = packed;
    }

    public long ElementCount => Core.Tensor.Total(Shape);

    /// <summary>Effective storage bits per weight (packed payload + params, no f32
    /// baseline) — the honest number printed by the demo and reports.</summary>
    public double BitsPerWeight
    {
        get
        {
            long n = ElementCount;
            if (n == 0) return 0;
            long paramBytes = 8 + 4 + 8 * Shape.Length;   // magic+method+rank+dims
            paramBytes += 4L * Scales.Length + 4L * Mins.Length + 2L * Codebook.Length;
            return (paramBytes + Packed.LongLength) * 8.0 / n;
        }
    }

    /// <summary>Compression ratio vs the F32 baseline (32 bits per weight).</summary>
    public double CompressionRatio => 32.0 / Math.Max(BitsPerWeight, 1e-9);

    /// <summary>Dequantizes back to a float array (row-major, original shape).</summary>
    public float[] Dequantize()
    {
        long n = ElementCount;
        var y = new float[n];
        switch (Method)
        {
            case QuantMethod.F32:
                for (int i = 0; i < Packed.Length; i += 4)
                    y[i >> 2] = BitConverter.UInt32BitsToSingle(BitConverter.ToUInt32(Packed, i));
                break;

            case QuantMethod.F16:
                for (int i = 0; i < Packed.Length / 2; i++)
                    y[i] = Core.Float16.ToFloat(BitConverter.ToUInt16(Packed, i * 2));
                break;

            case QuantMethod.BF16:
                for (int i = 0; i < Packed.Length / 2; i++)
                    y[i] = Core.BFloat16.ToFloat(BitConverter.ToUInt16(Packed, i * 2));
                break;

            case QuantMethod.IntBits:
            {
                var u = BitPacker.Unpack(Packed, Bits, (int)n);
                int G = Math.Max(1, GroupSize);
                int offset = 1 << (Bits - 1);
                for (int i = 0; i < n; i++)
                    y[i] = ((int)u[i] - offset) * Scales[i / G];   // signed diff — unsigned would wrap below offset
                break;
            }

            case QuantMethod.NF4:
            {
                var idx = BitPacker.Unpack(Packed, 4, (int)n);
                int G = Math.Max(1, GroupSize);
                for (int i = 0; i < n; i++)
                    y[i] = Scales[i / G] * Nf4.Codebook[idx[i]];
                break;
            }

            case QuantMethod.Binary:
            {
                var bitsRaw = BitPacker.Unpack(Packed, 1, (int)n);
                int G = Math.Max(1, GroupSize);
                for (int i = 0; i < n; i++)
                    y[i] = bitsRaw[i] == 1 ? Scales[i / G] : -Scales[i / G];
                break;
            }

            case QuantMethod.Ternary:
            {
                var idx = BitPacker.Unpack(Packed, 2, (int)n);
                int G = Math.Max(1, GroupSize);
                for (int i = 0; i < n; i++)
                    y[i] = ((int)idx[i] - 1) * Scales[i / G];   // signed diff — unsigned would wrap for idx=0
                break;
            }

            case QuantMethod.Levels100:
            {
                var idx = BitPacker.Unpack(Packed, 7, (int)n);
                int G = Math.Max(1, GroupSize);
                for (int i = 0; i < n; i++)
                    y[i] = Mins[i / G] + idx[i] * Scales[i / G];
                break;
            }

            case QuantMethod.XQ:
            {
                int G = Math.Max(1, GroupSize);
                int K = Codebook.Length / G;
                int bits = (int)Math.Round(Math.Log2(K));
                var idx = BitPacker.Unpack(Packed, bits, (int)((n + G - 1) / G));
                for (int g = 0; g < idx.Length; g++)
                {
                    int cBase = (int)idx[g] * G;
                    long start = (long)g * G;
                    int len = (int)Math.Min(G, n - start);
                    for (int j = 0; j < len; j++)
                        y[start + j] = Codebook[cBase + j];
                }
                break;
            }

            default:
                throw new InvalidOperationException($"Cannot dequantize method {Method}.");
        }
        return y;
    }

    // ---- QNP serialization --------------------------------------------------

    public byte[] ToBytes()
    {
        using var ms = new MemoryStream();
        using var w = new BinaryWriter(ms);
        w.Write((byte)'Q'); w.Write((byte)'N'); w.Write((byte)'P'); w.Write((byte)1);
        w.Write((uint)Method);
        w.Write((uint)Shape.Length);
        foreach (var d in Shape) w.Write((long)d);
        switch (Method)
        {
            case QuantMethod.F32:
            case QuantMethod.F16:
            case QuantMethod.BF16:
                w.Write(Packed);
                break;
            case QuantMethod.IntBits:
                w.Write((uint)Bits);
                w.Write((uint)GroupSize);
                WriteScalesAndPacked(w);
                break;
            case QuantMethod.NF4:
            case QuantMethod.Binary:
            case QuantMethod.Ternary:
            case QuantMethod.Levels100:
                w.Write((uint)GroupSize);
                WriteScalesAndPacked(w);
                break;
            case QuantMethod.XQ:
                w.Write((uint)GroupSize);
                w.Write((uint)(Codebook.Length / Math.Max(1, GroupSize)));
                foreach (var c in Codebook) w.Write(Core.Float16.ToHalf(c));
                w.Write(Packed);
                break;
            default:
                throw new InvalidOperationException($"Cannot serialize method {Method}.");
        }
        w.Flush();
        return ms.ToArray();

        void WriteScalesAndPacked(BinaryWriter writer)
        {
            foreach (var s in Scales) writer.Write(s);
            foreach (var m in Mins) writer.Write(m);
            writer.Write(Packed);
        }
    }

    public static QuantizedTensor FromBytes(byte[] bytes)
    {
        using var ms = new MemoryStream(bytes ?? throw new ArgumentNullException(nameof(bytes)));
        using var r = new BinaryReader(ms);
        if (r.ReadByte() != 'Q' || r.ReadByte() != 'N' || r.ReadByte() != 'P' || r.ReadByte() != 1)
            throw new InvalidDataException("Not a QNP payload (bad magic/version).");
        var method = (QuantMethod)r.ReadUInt32();
        int rank = (int)r.ReadUInt32();
        var shape = new int[rank];
        long n = 1;
        for (int i = 0; i < rank; i++) { long d = r.ReadInt64(); if (d > int.MaxValue) throw new InvalidDataException("dimension too large"); shape[i] = (int)d; n *= d; }
        int bits = 0, groupSize = 0;
        float[] scales = Array.Empty<float>(), mins = Array.Empty<float>(), codebook = Array.Empty<float>();
        byte[] packed;
        switch (method)
        {
            case QuantMethod.F32: packed = r.ReadBytes((int)(n * 4)); break;
            case QuantMethod.F16 or QuantMethod.BF16: packed = r.ReadBytes((int)(n * 2)); break;
            case QuantMethod.IntBits:
                bits = (int)r.ReadUInt32();
                groupSize = (int)r.ReadUInt32();
                scales = ReadFloats(r, (int)((n + groupSize - 1) / groupSize));
                packed = r.ReadBytes((int)((n * bits + 7) / 8));
                break;
            case QuantMethod.NF4:
                groupSize = (int)r.ReadUInt32();
                scales = ReadFloats(r, (int)((n + groupSize - 1) / groupSize));
                packed = r.ReadBytes((int)((n * 4 + 7) / 8));
                break;
            case QuantMethod.Binary:
                groupSize = (int)r.ReadUInt32();
                scales = ReadFloats(r, (int)((n + groupSize - 1) / groupSize));
                packed = r.ReadBytes((int)((n + 7) / 8));
                break;
            case QuantMethod.Ternary:
                groupSize = (int)r.ReadUInt32();
                scales = ReadFloats(r, (int)((n + groupSize - 1) / groupSize));
                packed = r.ReadBytes((int)((n * 2 + 7) / 8));
                break;
            case QuantMethod.Levels100:
                groupSize = (int)r.ReadUInt32();
                scales = ReadFloats(r, (int)((n + groupSize - 1) / groupSize));
                mins = ReadFloats(r, (int)((n + groupSize - 1) / groupSize));
                packed = r.ReadBytes((int)((n * 7 + 7) / 8));
                break;
            case QuantMethod.XQ:
                groupSize = (int)r.ReadUInt32();
                int k = (int)r.ReadUInt32();
                codebook = new float[k * groupSize];
                for (int i = 0; i < codebook.Length; i++)
                    codebook[i] = Core.Float16.ToFloat(r.ReadUInt16());
                packed = r.ReadBytes((int)(((n + groupSize - 1) / groupSize * Math.Round(Math.Log2(k)) + 7) / 8));
                break;
            default:
                throw new InvalidDataException($"Unknown QNP method id {(uint)method}.");
        }
        return new QuantizedTensor(shape, method, bits, groupSize, scales, mins, codebook, packed);
    }

    private static float[] ReadFloats(BinaryReader r, int count)
    {
        var f = new float[count];
        for (int i = 0; i < count; i++) f[i] = r.ReadSingle();
        return f;
    }
}

/// <summary>QLoRA's 4-bit NormalFloat codebook (bitsandbytes `nf4`, the canonical
/// 16 values; level 7 is exactly 0).</summary>
public static class Nf4
{
    public static readonly float[] Codebook =
    {
        -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
        -0.28444138169288635f, -0.18477343022823334f, -0.09105003476142883f, 0.0f,
        0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
        0.44080983686447144f, 0.5626170039176941f, 0.7229568362236023f, 1.0f,
    };
}
