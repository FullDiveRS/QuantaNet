using System.Runtime.InteropServices;

namespace QuantaNet.Compat.QuantRunner;

/// <summary>
/// Quantize/dequantize kernels for the .qw formats. Ported verbatim from
/// QuantRunner.Core's BlockQuantizer / BlockDequantizer / EntropyCoder (MIT,
/// https://github.com/FullDiveRS/QauntRunner) so quantized payloads are byte-identical
/// to the reference engine. The GGML-family formats keep llama.cpp block layouts
/// (verified against ggml-quants.c upstream); the QuantRunner-native formats are:
///   TRI    y = scale*code, 2-bit code 00=0 01=+1 10=-1, 64/block, 18 B, optimal-threshold ternarization
///   I8_BLK y = d*q, 8-bit, 256/block, 258 B
///   B1     y = ±alpha, alpha = mean(|w|), sign mask, 256/block, 34 B (1.0625 bpw)
///   B1X    B1 + up to 4 exact fp16 exceptions (greedy residual matching), 47 B (1.469 bpw)
///   T1E    sparsity-controlled ternary + rANS entropy coding, 40 B (1.25 bpw); T1E_LO 32 B (1.0 bpw)
/// </summary>
public static class QwKernels
{
    public static void Quantize(QwFormat fmt, ReadOnlySpan<float> src, Span<byte> dst)
    {
        switch (fmt)
        {
            case QwFormat.F32: src.CopyTo(MemoryMarshal.Cast<byte, float>(dst)); break;
            case QwFormat.F16: QuantizeF16(src, dst); break;
            case QwFormat.BF16: QuantizeBf16(src, dst); break;
            case QwFormat.Q4_0: QuantizeQ4_0(src, dst); break;
            case QwFormat.Q8_0: QuantizeQ8_0(src, dst); break;
            case QwFormat.Q2_K: QuantizeQ2_K(src, dst); break;
            case QwFormat.Q3_K: QuantizeQ3_K(src, dst); break;
            case QwFormat.Q4_K: QuantizeQ4_K(src, dst); break;
            case QwFormat.Q5_K: QuantizeQ5_K(src, dst); break;
            case QwFormat.Q6_K: QuantizeQ6_K(src, dst); break;
            case QwFormat.TRI: QuantizeTri(src, dst); break;
            case QwFormat.I8_BLK: QuantizeI8Blk(src, dst); break;
            case QwFormat.B1: QuantizeBinary(src, dst, maxExceptions: 0); break;
            case QwFormat.B1X: QuantizeBinary(src, dst, maxExceptions: 4); break;
            case QwFormat.T1E: QuantizeT1E(src, dst, 34); break;
            case QwFormat.T1E_LO: QuantizeT1E(src, dst, 26); break;
            default: throw new NotSupportedException(fmt.ToString());
        }
    }

    public static void Dequantize(QwFormat fmt, ReadOnlySpan<byte> src, Span<float> dst)
    {
        switch (fmt)
        {
            case QwFormat.F32: MemoryMarshal.Cast<byte, float>(src).CopyTo(dst); break;
            case QwFormat.F16: DequantF16(src, dst); break;
            case QwFormat.BF16: DequantBf16(src, dst); break;
            case QwFormat.Q4_0: DequantQ4_0(src, dst); break;
            case QwFormat.Q8_0: DequantQ8_0(src, dst); break;
            case QwFormat.Q2_K: DequantQ2_K(src, dst); break;
            case QwFormat.Q3_K: DequantQ3_K(src, dst); break;
            case QwFormat.Q4_K: DequantQ4_K(src, dst); break;
            case QwFormat.Q5_K: DequantQ5_K(src, dst); break;
            case QwFormat.Q6_K: DequantQ6_K(src, dst); break;
            case QwFormat.TRI: DequantTri(src, dst); break;
            case QwFormat.I8_BLK: DequantI8Blk(src, dst); break;
            case QwFormat.B1: DequantB1(src, dst); break;
            case QwFormat.B1X: DequantB1X(src, dst); break;
            case QwFormat.T1E: DequantT1E(src, dst, 34); break;
            case QwFormat.T1E_LO: DequantT1E(src, dst, 26); break;
            default: throw new NotSupportedException(fmt.ToString());
        }
    }

    // ------------------------------ fp formats ------------------------------

    private static void QuantizeF16(ReadOnlySpan<float> src, Span<byte> dst)
    {
        for (int i = 0; i < src.Length; i++)
        {
            ushort h = QwDtypes.FloatToF16(src[i]);
            dst[2 * i] = (byte)h;
            dst[2 * i + 1] = (byte)(h >> 8);
        }
    }

    private static void QuantizeBf16(ReadOnlySpan<float> src, Span<byte> dst)
    {
        for (int i = 0; i < src.Length; i++)
        {
            ushort h = QwDtypes.FloatToBf16(src[i]);
            dst[2 * i] = (byte)h;
            dst[2 * i + 1] = (byte)(h >> 8);
        }
    }

    private static void DequantF16(ReadOnlySpan<byte> src, Span<float> dst)
    {
        for (int i = 0; i < dst.Length; i++)
            dst[i] = QwDtypes.F16ToFloat((ushort)(src[2 * i] | (src[2 * i + 1] << 8)));
    }

    private static void DequantBf16(ReadOnlySpan<byte> src, Span<float> dst)
    {
        for (int i = 0; i < dst.Length; i++)
            dst[i] = QwDtypes.Bf16ToFloat((ushort)(src[2 * i] | (src[2 * i + 1] << 8)));
    }

    // ------------------------------ Q4_0 (32/block, 20B) ------------------------------
    // NOTE: QuantRunner stores d = amax/8 (positive); llama.cpp stores d = -amax/8 with
    // mirrored nibbles. Both are self-consistent under y = d*(q-8) and gguf-py reads either.

    private static void QuantizeQ4_0(ReadOnlySpan<float> src, Span<byte> dst)
    {
        int nb = src.Length / 32;
        for (int b = 0; b < nb; b++)
        {
            var x = src.Slice(b * 32, 32);
            var y = dst.Slice(b * 20, 20);
            float amax = 0f;
            for (int i = 0; i < 32; i++) { float a = MathF.Abs(x[i]); if (a > amax) amax = a; }
            float d = amax / 8f;
            ushort dh = QwDtypes.FloatToF16(d);
            y[0] = (byte)(dh & 0xFF); y[1] = (byte)(dh >> 8);
            if (d == 0f) { for (int i = 0; i < 16; i++) y[2 + i] = 8; continue; } // q=8 -> 0
            float id = 1f / d;
            for (int i = 0; i < 16; i++)
            {
                int q0 = ClampQ((int)MathF.Round(x[i] * id) + 8, 0, 15);
                int q1 = ClampQ((int)MathF.Round(x[i + 16] * id) + 8, 0, 15);
                y[2 + i] = (byte)(q0 | (q1 << 4));
            }
        }
    }

    private static void DequantQ4_0(ReadOnlySpan<byte> src, Span<float> dst)
    {
        int nb = dst.Length / 32;
        for (int b = 0; b < nb; b++)
        {
            var s = src.Slice(b * 20, 20);
            var y = dst.Slice(b * 32, 32);
            float d = QwDtypes.F16ToFloat((ushort)(s[0] | (s[1] << 8)));
            for (int i = 0; i < 16; i++)
            {
                y[i] = d * ((s[2 + i] & 0xF) - 8);
                y[i + 16] = d * ((s[2 + i] >> 4) - 8);
            }
        }
    }

    // ------------------------------ Q8_0 (32/block, 34B) ------------------------------

    private static void QuantizeQ8_0(ReadOnlySpan<float> src, Span<byte> dst)
    {
        int nb = src.Length / 32;
        for (int b = 0; b < nb; b++)
        {
            var x = src.Slice(b * 32, 32);
            var y = dst.Slice(b * 34, 34);
            float amax = 0f;
            for (int i = 0; i < 32; i++) { float a = MathF.Abs(x[i]); if (a > amax) amax = a; }
            float d = amax / 127f;
            ushort dh = QwDtypes.FloatToF16(d);
            y[0] = (byte)(dh & 0xFF); y[1] = (byte)(dh >> 8);
            if (d == 0f) { for (int i = 0; i < 32; i++) y[2 + i] = 0; continue; }
            float id = 1f / d;
            for (int i = 0; i < 32; i++) y[2 + i] = (byte)ClampQ((int)MathF.Round(x[i] * id), -128, 127);
        }
    }

    private static void DequantQ8_0(ReadOnlySpan<byte> src, Span<float> dst)
    {
        int nb = dst.Length / 32;
        for (int b = 0; b < nb; b++)
        {
            var s = src.Slice(b * 34, 34);
            var y = dst.Slice(b * 32, 32);
            float d = QwDtypes.F16ToFloat((ushort)(s[0] | (s[1] << 8)));
            for (int i = 0; i < 32; i++) y[i] = d * (sbyte)s[2 + i];
        }
    }

    // ------------------------------ Q2_K (256/block, 84B) ------------------------------
    // Layout: scales[16] @0, qs[64] @16, d @80, dmin @82.

    private static void QuantizeQ2_K(ReadOnlySpan<float> src, Span<byte> dst)
    {
        int nb = src.Length / 256;
        Span<float> mins = stackalloc float[16], maxs = stackalloc float[16];
        Span<int> L = stackalloc int[256];
        for (int b = 0; b < nb; b++)
        {
            var x = src.Slice(b * 256, 256);
            var y = dst.Slice(b * 84, 84);
            float amax = 0f, amink = 0f;
            for (int s = 0; s < 16; s++)
            {
                float mn = float.MaxValue, mx = float.MinValue;
                for (int i = 0; i < 16; i++)
                {
                    float v = x[s * 16 + i];
                    if (v < mn) mn = v; if (v > mx) mx = v;
                }
                if (mn > 0) mn = 0;
                mins[s] = mn; maxs[s] = mx;
                float range = mx - mn;
                if (range > amax) amax = range;
                if (-mn > amink) amink = -mn;
            }
            for (int i = 0; i < 84; i++) y[i] = 0;
            if (amax <= 0f) continue;
            float d = amax / 45f, dmin = amink > 0 ? amink / 15f : 0f;   // 3 levels x 15 max scale
            ushort dh = QwDtypes.FloatToF16(d), dmh = QwDtypes.FloatToF16(dmin);
            y[80] = (byte)dh; y[81] = (byte)(dh >> 8);
            y[82] = (byte)dmh; y[83] = (byte)(dmh >> 8);
            float iscale = 15f / amax, ismin = dmin > 0 ? 15f / amink : 0f;
            for (int s = 0; s < 16; s++)
            {
                int sc = ClampQ((int)MathF.Round(iscale * (maxs[s] - mins[s])), 0, 15);
                int m = dmin > 0 ? ClampQ((int)MathF.Round(ismin * (-mins[s])), 0, 15) : 0;
                y[s] = (byte)(sc | (m << 4));
                float a = d * sc, bias = dmin * m;
                if (a <= 0f) continue;
                for (int i = 0; i < 16; i++)
                    L[s * 16 + i] = ClampQ((int)MathF.Round((x[s * 16 + i] + bias) / a), 0, 3);
            }
            for (int j = 0; j < 256; j += 128)
                for (int l = 0; l < 32; l++)
                    y[16 + j / 4 + l] = (byte)(L[j + l] | (L[j + l + 32] << 2) | (L[j + l + 64] << 4) | (L[j + l + 96] << 6));
        }
    }

    private static void DequantQ2_K(ReadOnlySpan<byte> src, Span<float> dst)
    {
        int nb = dst.Length / 256;
        for (int b = 0; b < nb; b++)
        {
            var s = src.Slice(b * 84, 84);
            var y = dst.Slice(b * 256, 256);
            float d = QwDtypes.F16ToFloat((ushort)(s[80] | (s[81] << 8)));
            float dmin = QwDtypes.F16ToFloat((ushort)(s[82] | (s[83] << 8)));
            for (int sub = 0; sub < 16; sub++)
            {
                float a = d * (s[sub] & 0xF);
                float m = dmin * (s[sub] >> 4);
                int r = sub * 16;
                for (int i = 0; i < 16; i++)
                {
                    int w = r + i;
                    int shift = 2 * ((w % 128) / 32);
                    int qv = (s[16 + 32 * (w / 128) + (w % 128) % 32] >> shift) & 3;
                    y[w] = a * qv - m;
                }
            }
        }
    }

    // ------------------------------ Q3_K (256/block, 110B) ------------------------------
    // Layout: hmask[32] @0, qs[64] @32, scales[12] @96, d @108. Sign-flip trick incl.

    private static void QuantizeQ3_K(ReadOnlySpan<float> src, Span<byte> dst)
    {
        int nb = src.Length / 256;
        Span<float> subScale = stackalloc float[16];
        Span<int> L = stackalloc int[256];
        Span<int> sc6 = stackalloc int[16];
        for (int b = 0; b < nb; b++)
        {
            var x = src.Slice(b * 256, 256);
            var y = dst.Slice(b * 110, 110);
            float maxScale = 0f;
            for (int s = 0; s < 16; s++)
            {
                float mx = 0f;
                for (int i = 0; i < 16; i++) { float a = MathF.Abs(x[s * 16 + i]); if (a > mx) mx = a; }
                subScale[s] = mx / 4f;
                if (subScale[s] > maxScale) maxScale = subScale[s];
            }
            for (int i = 0; i < 110; i++) y[i] = 0;
            if (maxScale <= 0f) continue;
            float iscale = -32f / maxScale;
            float d = 1f / iscale;                       // negative d (sign-flip trick)
            ushort dh = QwDtypes.FloatToF16(d);
            y[108] = (byte)dh; y[109] = (byte)(dh >> 8);

            for (int s = 0; s < 16; s++)
            {
                int l = ClampQ((int)MathF.Round(iscale * subScale[s]), -32, 31) + 32;  // 0..63
                sc6[s] = l;
                if (s < 8) y[96 + s] = (byte)(l & 0xF);
                else y[96 + s - 8] |= (byte)((l & 0xF) << 4);
                int hi = l >> 4;                          // 2 bits
                y[96 + s % 4 + 8] |= (byte)(hi << (2 * (s / 4)));
            }
            // requantize with final effective scales
            for (int s = 0; s < 16; s++)
            {
                int sc = sc6[s] - 32;
                float a = d * sc;
                if (a == 0f) continue;
                for (int i = 0; i < 16; i++)
                    L[s * 16 + i] = ClampQ((int)MathF.Round(x[s * 16 + i] / a), -4, 3) + 4; // 0..7
            }
            // hmask: byte = w%32, bit = w/32 ; set when L > 3
            for (int w = 0; w < 256; w++)
            {
                if (L[w] > 3)
                {
                    y[w % 32] |= (byte)(1 << (w / 32));
                    L[w] -= 4;
                }
            }
            // qs bit-planes
            for (int j = 0; j < 256; j += 128)
                for (int l = 0; l < 32; l++)
                    y[32 + j / 4 + l] = (byte)(L[j + l] | (L[j + l + 32] << 2) | (L[j + l + 64] << 4) | (L[j + l + 96] << 6));
        }
    }

    private static void DequantQ3_K(ReadOnlySpan<byte> src, Span<float> dst)
    {
        int nb = dst.Length / 256;
        Span<int> sc = stackalloc int[16];
        Span<uint> aux = stackalloc uint[4];
        for (int b = 0; b < nb; b++)
        {
            var s = src.Slice(b * 110, 110);
            var y = dst.Slice(b * 256, 256);
            float d = QwDtypes.F16ToFloat((ushort)(s[108] | (s[109] << 8)));
            // kmask shuffle (uint32 little-endian over 12 bytes)
            uint a0 = (uint)(s[96] | (s[97] << 8) | (s[98] << 16) | (s[99] << 24));
            uint a1 = (uint)(s[100] | (s[101] << 8) | (s[102] << 16) | (s[103] << 24));
            uint a2 = (uint)(s[104] | (s[105] << 8) | (s[106] << 16) | (s[107] << 24));
            uint tmp = a2;
            aux[0] = (a0 & 0x0f0f0f0fu) | (((tmp >> 0) & 0x03030303u) << 4);
            aux[1] = (a1 & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
            aux[2] = ((a0 >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
            aux[3] = ((a1 >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
            for (int i = 0; i < 16; i++)
                sc[i] = (sbyte)((byte)(aux[i / 4] >> (8 * (i % 4)))) - 32;
            for (int w = 0; w < 256; w++)
            {
                int shift = 2 * ((w % 128) / 32);
                int qv = (s[32 + 32 * (w / 128) + (w % 128) % 32] >> shift) & 3;
                if ((s[w % 32] & (1 << (w / 32))) == 0) qv -= 4;
                y[w] = d * sc[w / 16] * qv;
            }
        }
    }

    // ------------------------------ Q4_K (256/block, 144B) ------------------------------
    // Layout: d @0, dmin @2, scales[12] @4 (k4 packing), qs[128] @16.

    private static void QuantizeQ4_K(ReadOnlySpan<float> src, Span<byte> dst)
    {
        int nb = src.Length / 256;
        Span<float> mins = stackalloc float[8], maxs = stackalloc float[8];
        Span<int> L = stackalloc int[256];
        Span<int> sc = stackalloc int[8], m = stackalloc int[8];
        Span<byte> q = stackalloc byte[12];
        for (int b = 0; b < nb; b++)
        {
            var x = src.Slice(b * 256, 256);
            var y = dst.Slice(b * 144, 144);
            float amax = 0f, amink = 0f;
            for (int s = 0; s < 8; s++)
            {
                float mn = float.MaxValue, mx = float.MinValue;
                for (int i = 0; i < 32; i++)
                {
                    float v = x[s * 32 + i];
                    if (v < mn) mn = v; if (v > mx) mx = v;
                }
                if (mn > 0) mn = 0;
                mins[s] = mn; maxs[s] = mx;
                float range = mx - mn;
                if (range > amax) amax = range;
                if (-mn > amink) amink = -mn;
            }
            for (int i = 0; i < 144; i++) y[i] = 0;
            if (amax <= 0f) continue;
            float d = amax / 945f, dmin = amink > 0 ? amink / 63f : 0f;  // 15 levels x 63 max scale
            ushort dh = QwDtypes.FloatToF16(d), dmh = QwDtypes.FloatToF16(dmin);
            y[0] = (byte)dh; y[1] = (byte)(dh >> 8);
            y[2] = (byte)dmh; y[3] = (byte)(dmh >> 8);
            float iscale = 63f / amax, ismin = dmin > 0 ? 63f / amink : 0f;
            for (int s = 0; s < 8; s++)
            {
                sc[s] = ClampQ((int)MathF.Round(iscale * (maxs[s] - mins[s])), 0, 63);
                m[s] = dmin > 0 ? ClampQ((int)MathF.Round(ismin * (-mins[s])), 0, 63) : 0;
            }
            // k4 packing (exact inverse of get_scale_min_k4)
            for (int j = 0; j < 4; j++)
            {
                q[j] = (byte)((sc[j] & 63) | ((sc[j + 4] >> 4) << 6));
                q[j + 4] = (byte)((m[j] & 63) | ((m[j + 4] >> 4) << 6));
                q[j + 8] = (byte)((sc[j + 4] & 0xF) | ((m[j + 4] & 0xF) << 4));
            }
            for (int i = 0; i < 12; i++) y[4 + i] = q[i];

            for (int s = 0; s < 8; s++)
            {
                float a = d * sc[s], bias = dmin * m[s];
                if (a <= 0f) continue;
                for (int i = 0; i < 32; i++)
                    L[s * 32 + i] = ClampQ((int)MathF.Round((x[s * 32 + i] + bias) / a), 0, 15);
            }
            // nibbles: weights 0..31 low nibbles of bytes 0..31, 32..63 high, per 64-group
            for (int s = 0; s < 8; s++)
            {
                int baseByte = 16 + (s / 2) * 32;
                int nibbleHi = s & 1;
                for (int i = 0; i < 32; i++)
                {
                    int val = L[s * 32 + i];
                    if (nibbleHi == 0) y[baseByte + i] |= (byte)val;
                    else y[baseByte + i] |= (byte)(val << 4);
                }
            }
        }
    }

    /// <summary>ggml get_scale_min_k4: decode 6-bit scale/min pair j from 12-byte packed array.</summary>
    private static void GetScaleMinK4(int j, ReadOnlySpan<byte> q, out int sc, out int m)
    {
        if (j < 4)
        {
            sc = q[j] & 63; m = q[j + 4] & 63;
        }
        else
        {
            sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
            m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        }
    }

    private static void DequantQ4_K(ReadOnlySpan<byte> src, Span<float> dst)
    {
        int nb = dst.Length / 256;
        for (int b = 0; b < nb; b++)
        {
            var s = src.Slice(b * 144, 144);
            var y = dst.Slice(b * 256, 256);
            float d = QwDtypes.F16ToFloat((ushort)(s[0] | (s[1] << 8)));
            float dmin = QwDtypes.F16ToFloat((ushort)(s[2] | (s[3] << 8)));
            var packed = s.Slice(4, 12);
            for (int sub = 0; sub < 8; sub++)
            {
                GetScaleMinK4(sub, packed, out int scI, out int mI);
                float a = d * scI, mm = dmin * mI;
                var qb = s.Slice(16 + (sub / 2) * 32, 32);
                int wBase = sub * 32;
                if ((sub & 1) == 0)
                    for (int i = 0; i < 32; i++) y[wBase + i] = a * (qb[i] & 0xF) - mm;
                else
                    for (int i = 0; i < 32; i++) y[wBase + i] = a * (qb[i] >> 4) - mm;
            }
        }
    }

    // ------------------------------ Q5_K (256/block, 176B) ------------------------------
    // Layout: d @0, dmin @2, scales[12] @4, qs[128] @16, qh[32] @144.

    private static void QuantizeQ5_K(ReadOnlySpan<float> src, Span<byte> dst)
    {
        int nb = src.Length / 256;
        Span<float> mins = stackalloc float[8], maxs = stackalloc float[8];
        Span<int> L = stackalloc int[256];
        Span<int> sc = stackalloc int[8], m = stackalloc int[8];
        Span<byte> q = stackalloc byte[12];
        for (int b = 0; b < nb; b++)
        {
            var x = src.Slice(b * 256, 256);
            var y = dst.Slice(b * 176, 176);
            float amax = 0f, amink = 0f;
            for (int s = 0; s < 8; s++)
            {
                float mn = float.MaxValue, mx = float.MinValue;
                for (int i = 0; i < 32; i++)
                {
                    float v = x[s * 32 + i];
                    if (v < mn) mn = v; if (v > mx) mx = v;
                }
                if (mn > 0) mn = 0;
                mins[s] = mn; maxs[s] = mx;
                float range = mx - mn;
                if (range > amax) amax = range;
                if (-mn > amink) amink = -mn;
            }
            for (int i = 0; i < 176; i++) y[i] = 0;
            if (amax <= 0f) continue;
            float d = amax / 1953f, dmin = amink > 0 ? amink / 63f : 0f;  // 31 levels x 63 max scale
            ushort dh = QwDtypes.FloatToF16(d), dmh = QwDtypes.FloatToF16(dmin);
            y[0] = (byte)dh; y[1] = (byte)(dh >> 8);
            y[2] = (byte)dmh; y[3] = (byte)(dmh >> 8);
            float iscale = 63f / amax, ismin = dmin > 0 ? 63f / amink : 0f;
            for (int s = 0; s < 8; s++)
            {
                sc[s] = ClampQ((int)MathF.Round(iscale * (maxs[s] - mins[s])), 0, 63);
                m[s] = dmin > 0 ? ClampQ((int)MathF.Round(ismin * (-mins[s])), 0, 63) : 0;
            }
            for (int j = 0; j < 4; j++)
            {
                q[j] = (byte)((sc[j] & 63) | ((sc[j + 4] >> 4) << 6));
                q[j + 4] = (byte)((m[j] & 63) | ((m[j + 4] >> 4) << 6));
                q[j + 8] = (byte)((sc[j + 4] & 0xF) | ((m[j + 4] & 0xF) << 4));
            }
            for (int i = 0; i < 12; i++) y[4 + i] = q[i];

            for (int s = 0; s < 8; s++)
            {
                float a = d * sc[s], bias = dmin * m[s];
                if (a <= 0f) continue;
                for (int i = 0; i < 32; i++)
                    L[s * 32 + i] = ClampQ((int)MathF.Round((x[s * 32 + i] + bias) / a), 0, 31);
            }
            for (int w = 0; w < 256; w++)
            {
                int s = w / 32;
                int r = w % 64;
                int half = r / 32, l = r % 32;
                int qlByte = 16 + 32 * (w / 64) + l;
                int lo = L[w] & 0xF, bit5 = (L[w] >> 4) & 1;
                if (half == 0) y[qlByte] |= (byte)lo;
                else y[qlByte] |= (byte)(lo << 4);
                if (bit5 != 0) y[144 + l] |= (byte)(1 << (2 * (w / 64) + half));
            }
        }
    }

    private static void DequantQ5_K(ReadOnlySpan<byte> src, Span<float> dst)
    {
        int nb = dst.Length / 256;
        for (int b = 0; b < nb; b++)
        {
            var s = src.Slice(b * 176, 176);
            var y = dst.Slice(b * 256, 256);
            float d = QwDtypes.F16ToFloat((ushort)(s[0] | (s[1] << 8)));
            float dmin = QwDtypes.F16ToFloat((ushort)(s[2] | (s[3] << 8)));
            var packed = s.Slice(4, 12);
            for (int sub = 0; sub < 8; sub++)
            {
                GetScaleMinK4(sub, packed, out int scI, out int mI);
                float a = d * scI, mm = dmin * mI;
                int j = sub / 2;
                var q = s.Slice(16 + j * 32, 32);
                int u1 = 1 << (2 * j), u2 = 2 << (2 * j);
                if ((sub & 1) == 0)
                    for (int i = 0; i < 32; i++)
                        y[sub * 32 + i] = a * ((q[i] & 0xF) + ((s[144 + i] & u1) != 0 ? 16 : 0)) - mm;
                else
                    for (int i = 0; i < 32; i++)
                        y[sub * 32 + i] = a * ((q[i] >> 4) + ((s[144 + i] & u2) != 0 ? 16 : 0)) - mm;
            }
        }
    }

    // ------------------------------ Q6_K (256/block, 210B) ------------------------------
    // Layout: ql[128] @0, qh[64] @128, scales[16] @192 (int8), d @208.

    private static void QuantizeQ6_K(ReadOnlySpan<float> src, Span<byte> dst)
    {
        int nb = src.Length / 256;
        Span<float> subAmax = stackalloc float[16];
        Span<int> sc = stackalloc int[16];
        for (int b = 0; b < nb; b++)
        {
            var x = src.Slice(b * 256, 256);
            var y = dst.Slice(b * 210, 210);
            float amax = 0f;
            for (int s = 0; s < 16; s++)
            {
                float mx = 0f;
                for (int i = 0; i < 16; i++) { float a = MathF.Abs(x[s * 16 + i]); if (a > mx) mx = a; }
                subAmax[s] = mx; if (mx > amax) amax = mx;
            }
            for (int i = 0; i < 210; i++) y[i] = 0;
            if (amax <= 0f) continue;
            float d = amax / (31f * 31f);   // 31 levels x 31 max scale
            ushort dh = QwDtypes.FloatToF16(d);
            y[208] = (byte)dh; y[209] = (byte)(dh >> 8);
            for (int s = 0; s < 16; s++)
                sc[s] = ClampQ((int)MathF.Round(subAmax[s] / (31f * d)), subAmax[s] > 0 ? 1 : 0, 127);

            for (int w = 0; w < 256; w++)
            {
                int s = w / 16;
                float a = d * sc[s];
                int q = a > 0 ? ClampQ((int)MathF.Round(x[w] / a) + 32, 0, 63) : 32;
                int lo = q & 0xF, hi = (q >> 4) & 3;
                int n = (w / 128) * 128;
                int r = w - n;
                int slot = r / 32, l = r % 32;
                switch (slot)
                {
                    case 0: y[n / 2 + l] |= (byte)lo; break;
                    case 1: y[n / 2 + l + 32] |= (byte)lo; break;
                    case 2: y[n / 2 + l] |= (byte)(lo << 4); break;
                    case 3: y[n / 2 + l + 32] |= (byte)(lo << 4); break;
                }
                y[128 + n / 4 + l] |= (byte)(hi << (2 * slot));
            }
            for (int s = 0; s < 16; s++) y[192 + s] = (byte)(sbyte)sc[s];
        }
    }

    private static void DequantQ6_K(ReadOnlySpan<byte> src, Span<float> dst)
    {
        int nb = dst.Length / 256;
        for (int b = 0; b < nb; b++)
        {
            var s = src.Slice(b * 210, 210);
            var y = dst.Slice(b * 256, 256);
            float d = QwDtypes.F16ToFloat((ushort)(s[208] | (s[209] << 8)));
            for (int n = 0; n < 256; n += 128)
            {
                for (int l = 0; l < 32; l++)
                {
                    int isx = l / 16;
                    int q1 = (s[n / 2 + l] & 0xF) | (((s[128 + n / 4 + l] >> 0) & 3) << 4);
                    int q2 = (s[n / 2 + l + 32] & 0xF) | (((s[128 + n / 4 + l] >> 2) & 3) << 4);
                    int q3 = (s[n / 2 + l] >> 4) | (((s[128 + n / 4 + l] >> 4) & 3) << 4);
                    int q4 = (s[n / 2 + l + 32] >> 4) | (((s[128 + n / 4 + l] >> 6) & 3) << 4);
                    y[n + l] = d * (sbyte)s[192 + 8 * (n / 128) + isx + 0] * (q1 - 32);
                    y[n + l + 32] = d * (sbyte)s[192 + 8 * (n / 128) + isx + 2] * (q2 - 32);
                    y[n + l + 64] = d * (sbyte)s[192 + 8 * (n / 128) + isx + 4] * (q3 - 32);
                    y[n + l + 96] = d * (sbyte)s[192 + 8 * (n / 128) + isx + 6] * (q4 - 32);
                }
            }
        }
    }

    // ------------------------------ TRI ternary (64/block, 18B) ------------------------------
    // Optimal-threshold ternarization: search a grid of magnitude thresholds (quantiles of
    // |w| plus the legacy boundary); for each assignment use the closed-form L2-optimal scale
    // alpha* = sum(|w| over kept) / count(kept).

    private static void QuantizeTri(ReadOnlySpan<float> src, Span<byte> dst)
    {
        int nb = src.Length / 64;
        Span<float> sorted = stackalloc float[64];
        for (int b = 0; b < nb; b++)
        {
            var x = src.Slice(b * 64, 64);
            var y = dst.Slice(b * 18, 18);
            for (int i = 0; i < 18; i++) y[i] = 0;
            double energy = 0;
            float amax = 0f;
            for (int i = 0; i < 64; i++)
            {
                float a = MathF.Abs(x[i]);
                sorted[i] = a;
                energy += a * (double)a;
                if (a > amax) amax = a;
            }
            if (amax == 0f) continue;
            sorted.Sort();

            double bestErr = double.MaxValue;
            float bestT = 0f, bestAlpha = amax;
            // quantile grid: t = sorted[j] -> keep weights with |w| > t (kept <= 64 - j)
            for (int j = 0; j <= 60; j += 4)
            {
                float t = sorted[j];
                double sum = 0; int kept = 0;
                for (int i = 0; i < 64; i++)
                    if (MathF.Abs(x[i]) > t) { sum += MathF.Abs(x[i]); kept++; }
                if (kept == 0) continue;
                float alpha = (float)(sum / kept);
                double err = energy - 2.0 * alpha * sum + (double)alpha * alpha * kept;
                if (err < bestErr) { bestErr = err; bestT = t; bestAlpha = alpha; }
            }
            // legacy boundary as an extra candidate: keep |w| >= mean|w|/2, scale refit
            {
                double sumAll = 0;
                for (int i = 0; i < 64; i++) sumAll += MathF.Abs(x[i]);
                float tLegacy = (float)(sumAll / 64) * 0.5f;
                double sum = 0; int kept = 0;
                for (int i = 0; i < 64; i++)
                    if (MathF.Abs(x[i]) >= tLegacy) { sum += MathF.Abs(x[i]); kept++; }
                if (kept > 0)
                {
                    float alpha = (float)(sum / kept);
                    double err = energy - 2.0 * alpha * sum + (double)alpha * alpha * kept;
                    if (err < bestErr) { bestErr = err; bestT = tLegacy - 1e-9f; bestAlpha = alpha; }
                }
            }

            ushort sh = QwDtypes.FloatToF16(bestAlpha);
            y[0] = (byte)sh; y[1] = (byte)(sh >> 8);
            for (int i = 0; i < 64; i++)
            {
                float a = MathF.Abs(x[i]);
                int code = a > bestT ? (x[i] > 0 ? 1 : 2) : 0;
                y[2 + i / 4] |= (byte)(code << (2 * (i & 3)));
            }
        }
    }

    private static void DequantTri(ReadOnlySpan<byte> src, Span<float> dst)
    {
        int nb = dst.Length / 64;
        for (int b = 0; b < nb; b++)
        {
            var s = src.Slice(b * 18, 18);
            var y = dst.Slice(b * 64, 64);
            float scale = QwDtypes.F16ToFloat((ushort)(s[0] | (s[1] << 8)));
            for (int i = 0; i < 64; i++)
            {
                int code = (s[2 + i / 4] >> (2 * (i & 3))) & 3;
                float v = code == 1 ? scale : code == 2 ? -scale : 0f;
                y[i] = v;
            }
        }
    }

    // ------------------------------ I8_BLK (256/block, 258B) ------------------------------

    private static void QuantizeI8Blk(ReadOnlySpan<float> src, Span<byte> dst)
    {
        int nb = src.Length / 256;
        for (int b = 0; b < nb; b++)
        {
            var x = src.Slice(b * 256, 256);
            var y = dst.Slice(b * 258, 258);
            float amax = 0f;
            for (int i = 0; i < 256; i++) { float a = MathF.Abs(x[i]); if (a > amax) amax = a; }
            float d = amax / 127f;
            ushort dh = QwDtypes.FloatToF16(d);
            y[0] = (byte)dh; y[1] = (byte)(dh >> 8);
            if (d == 0f) { for (int i = 2; i < 258; i++) y[i] = 0; continue; }
            float id = 1f / d;
            for (int i = 0; i < 256; i++) y[2 + i] = (byte)(sbyte)ClampQ((int)MathF.Round(x[i] * id), -128, 127);
        }
    }

    private static void DequantI8Blk(ReadOnlySpan<byte> src, Span<float> dst)
    {
        int nb = dst.Length / 256;
        for (int b = 0; b < nb; b++)
        {
            var s = src.Slice(b * 258, 258);
            var y = dst.Slice(b * 256, 256);
            float d = QwDtypes.F16ToFloat((ushort)(s[0] | (s[1] << 8)));
            for (int i = 0; i < 256; i++) y[i] = d * (sbyte)s[2 + i];
        }
    }

    // ------------------------------ extreme low-bit formats ------------------------------

    // layout (both): [0..1] f16 alpha, [2..33] 256-bit sign mask (bit set -> +alpha),
    // B1X only: [34] exception count k, [35..35+3k) k x (u8 index, f16 exact value).
    private static void QuantizeBinary(ReadOnlySpan<float> src, Span<byte> dst, int maxExceptions)
    {
        const int bb = 34, bbx = 47;
        int blockBytes = maxExceptions > 0 ? bbx : bb;
        int nb = src.Length / 256;
        Span<bool> exempt = stackalloc bool[256];
        for (int b = 0; b < nb; b++)
        {
            var x = src.Slice(b * 256, 256);
            var y = dst.Slice(b * blockBytes, blockBytes);
            for (int i = 0; i < blockBytes; i++) y[i] = 0;
            double sum = 0;
            for (int i = 0; i < 256; i++) sum += MathF.Abs(x[i]);
            float alpha = (float)(sum / 256);
            if (alpha > 0f || maxExceptions > 0)
            {
                for (int i = 0; i < 256; i++)
                    if (x[i] >= 0f)
                        y[2 + (i >> 3)] |= (byte)(1 << (i & 7));
            }
            if (alpha == 0f && maxExceptions == 0) continue;

            // greedy residual matching: pull the worst |w| - alpha deviation out of the
            // binary fit and store it exactly; refit alpha over the remaining weights.
            for (int i = 0; i < 256; i++) exempt[i] = false;
            int k = 0, live = 256;
            double liveSum = sum;
            for (int e = 0; e < maxExceptions; e++)
            {
                if (live <= 0) break;
                alpha = (float)(liveSum / live);
                int worst = -1; float worstR = 0f;
                for (int i = 0; i < 256; i++)
                {
                    if (exempt[i]) continue;
                    float r = MathF.Abs(MathF.Abs(x[i]) - alpha);
                    if (r > worstR) { worstR = r; worst = i; }
                }
                if (worst < 0) break;
                exempt[worst] = true;
                live--; liveSum -= MathF.Abs(x[worst]);
                int off = 35 + 3 * e;
                y[off] = (byte)worst;
                ushort vh = QwDtypes.FloatToF16(x[worst]);
                y[off + 1] = (byte)vh; y[off + 2] = (byte)(vh >> 8);
                k = e + 1;
            }
            if (maxExceptions > 0) y[34] = (byte)k;
            // final alpha over the weights that stay binary
            alpha = live > 0 ? (float)(liveSum / live) : 0f;
            ushort ah = QwDtypes.FloatToF16(alpha);
            y[0] = (byte)ah; y[1] = (byte)(ah >> 8);
        }
    }

    private static void DequantB1(ReadOnlySpan<byte> src, Span<float> dst)
    {
        int nb = dst.Length / 256;
        for (int b = 0; b < nb; b++)
        {
            var s = src.Slice(b * 34, 34);
            var y = dst.Slice(b * 256, 256);
            float a = QwDtypes.F16ToFloat((ushort)(s[0] | (s[1] << 8)));
            for (int i = 0; i < 256; i++)
                y[i] = (s[2 + (i >> 3)] & (1 << (i & 7))) != 0 ? a : -a;
        }
    }

    private static void DequantB1X(ReadOnlySpan<byte> src, Span<float> dst)
    {
        int nb = dst.Length / 256;
        for (int b = 0; b < nb; b++)
        {
            var s = src.Slice(b * 47, 47);
            var y = dst.Slice(b * 256, 256);
            float a = QwDtypes.F16ToFloat((ushort)(s[0] | (s[1] << 8)));
            for (int i = 0; i < 256; i++)
                y[i] = (s[2 + (i >> 3)] & (1 << (i & 7))) != 0 ? a : -a;
            int k = s[34];
            for (int e = 0; e < k; e++)
            {
                int idx = s[35 + 3 * e];
                float v = QwDtypes.F16ToFloat((ushort)(s[35 + 3 * e + 1] | (s[35 + 3 * e + 2] << 8)));
                y[idx] = v;
            }
        }
    }

    // layout: [0..1] u16 zero count n0, [2..3] u16 plus count nP, [4..5] f16 alpha,
    //         [6 .. 6+streamBytes) rANS stream (zero padded). minus count = 256-n0-nP.
    private static void QuantizeT1E(ReadOnlySpan<float> src, Span<byte> dst, int streamBytes)
    {
        int blockBytes = 6 + streamBytes;
        int nb = src.Length / 256;
        Span<float> sorted = stackalloc float[256];
        Span<byte> sym = stackalloc byte[256];
        Span<byte> stream = stackalloc byte[64];
        // quantile grid: thresholds at these rank positions of sorted |w| (asc).
        Span<int> ranks = stackalloc int[] { 0, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 248, 252, 255 };
        for (int b = 0; b < nb; b++)
        {
            var x = src.Slice(b * 256, 256);
            var y = dst.Slice(b * blockBytes, blockBytes);
            for (int i = 0; i < blockBytes; i++) y[i] = 0;
            double energy = 0;
            float amax = 0f;
            for (int i = 0; i < 256; i++)
            {
                float a = MathF.Abs(x[i]);
                sorted[i] = a;
                energy += a * (double)a;
                if (a > amax) amax = a;
            }
            if (amax == 0f) continue;
            sorted.Sort();

            // error-optimal starting threshold (same objective as TRI, on 256 weights)
            double bestErr = double.MaxValue;
            int bestRank = 0;
            foreach (int r in ranks)
            {
                if (r >= 255) continue;
                float t = sorted[r];
                double sum = 0; int kept = 0;
                for (int i = 0; i < 256; i++)
                    if (MathF.Abs(x[i]) > t) { sum += MathF.Abs(x[i]); kept++; }
                if (kept == 0) continue;
                float alpha = (float)(sum / kept);
                double err = energy - 2.0 * alpha * sum + (double)alpha * alpha * kept;
                if (err < bestErr) { bestErr = err; bestRank = r; }
            }

            // rate control: walk the grid upward from the error optimum (increasing
            // zero fraction) until the entropy-coded stream fits the block budget.
            bool start = true;
            int bestIdx = 0;
            for (int i = 0; i < ranks.Length; i++) if (ranks[i] == bestRank) { bestIdx = i; break; }
            for (int gi = bestIdx; gi < ranks.Length; gi++)
            {
                int r = ranks[gi];
                if (!start && r < bestRank) continue;
                start = false;
                float t = r == 0 ? -1f : sorted[r];
                int n0 = 0, nP = 0;
                double sum = 0;
                for (int i = 0; i < 256; i++)
                {
                    if (MathF.Abs(x[i]) > t)
                    {
                        sum += MathF.Abs(x[i]);
                        if (x[i] > 0) { sym[i] = 1; nP++; } else { sym[i] = 2; }
                    }
                    else { sym[i] = 0; n0++; }
                }
                int kept = 256 - n0;
                float alpha = kept > 0 ? (float)(sum / kept) : 0f;
                int used = QwEntropyCoder.Encode3(sym, (uint)n0, (uint)nP, stream);
                if (used >= 0 && used <= streamBytes)
                {
                    y[0] = (byte)n0; y[1] = (byte)(n0 >> 8);
                    y[2] = (byte)nP; y[3] = (byte)(nP >> 8);
                    ushort ah = QwDtypes.FloatToF16(alpha);
                    y[4] = (byte)ah; y[5] = (byte)(ah >> 8);
                    for (int i = 0; i < used; i++) y[6 + i] = stream[i];
                    break;
                }
                if (r == 255) throw new InvalidDataException("T1E: even the all-zero encoding overflowed (bug)");
            }
        }
    }

    private static void DequantT1E(ReadOnlySpan<byte> src, Span<float> dst, int streamBytes)
    {
        int nb = dst.Length / 256;
        Span<byte> syms = stackalloc byte[256];
        for (int b = 0; b < nb; b++)
        {
            var s = src.Slice(b * (6 + streamBytes), 6 + streamBytes);
            var y = dst.Slice(b * 256, 256);
            uint n0 = (uint)(s[0] | (s[1] << 8));
            uint nP = (uint)(s[2] | (s[3] << 8));
            float a = QwDtypes.F16ToFloat((ushort)(s[4] | (s[5] << 8)));
            QwEntropyCoder.Decode3(s.Slice(6, streamBytes), 256, n0, nP, syms);
            for (int i = 0; i < 256; i++)
            {
                byte t = syms[i];
                y[i] = t == 1 ? a : t == 2 ? -a : 0f;
            }
        }
    }

    private static int ClampQ(int v, int lo, int hi) => v < lo ? lo : v > hi ? hi : v;
}

/// <summary>
/// Tiny static-ratio rANS entropy coder for a 3-symbol alphabet whose probabilities are
/// integer counts summing to 256 (8-bit probability scale). Ported verbatim from
/// QuantRunner.Core's EntropyCoder (canonical ryg-style rANS, 32-bit state):
/// encode walks symbols BACKWARDS and emits renormalization bytes backwards too; the
/// final 4-byte state flush lands at the FRONT of the payload, which is exactly where
/// the forward-reading decoder starts. Bit-exact by construction.
/// </summary>
public static class QwEntropyCoder
{
    public const uint ProbScale = 256;
    public const uint LowerBound = 1u << 23;

    /// <summary>Encode symbols (0/1/2; zero-frequency symbols must not occur) with
    /// frequencies (f0, f1, 256 - f0 - f1). Returns bytes written, or -1 when the
    /// stream does not fit into dst (T1E rate control re-encodes sparser).</summary>
    public static int Encode3(ReadOnlySpan<byte> symbols, uint f0, uint f1, Span<byte> dst)
    {
        uint f2 = ProbScale - f0 - f1;
        int ptr = dst.Length;                       // write backwards from the end
        uint x = LowerBound;
        for (int i = symbols.Length - 1; i >= 0; i--)
        {
            uint s = symbols[i];
            uint f, c;
            if (s == 0) { f = f0; c = 0u; }
            else if (s == 1) { f = f1; c = f0; }
            else { f = f2; c = f0 + f1; }
            if (f == 0) throw new ArgumentException($"symbol {s} has zero frequency");
            while (x >= LowerBound * f)
            {
                if (ptr == 0) return -1;
                dst[--ptr] = (byte)(x & 0xFF);
                x >>= 8;
            }
            x = ((x / f) << 8) + (x % f) + c;
        }
        // flush the full state (4 bytes, big-endian at the payload front)
        for (int b = 0; b < 4; b++)
        {
            if (ptr == 0) return -1;
            dst[--ptr] = (byte)(x & 0xFF);
            x >>= 8;
        }
        int used = dst.Length - ptr;
        if (ptr > 0)
        {
            // slide the used tail to the front; regions overlap, but the write index always
            // stays behind the read index, so a forward in-place copy is safe for any size
            for (int i = 0; i < used; i++) dst[i] = dst[ptr + i];
        }
        return used;
    }

    /// <summary>Decode nSymbols from src (the payload returned by Encode3; padded tail ignored).</summary>
    public static void Decode3(ReadOnlySpan<byte> src, int nSymbols, uint f0, uint f1, Span<byte> outSym)
    {
        uint f2 = ProbScale - f0 - f1;
        int p = 0;
        uint x = 0;
        for (int b = 0; b < 4; b++)
        {
            if (p >= src.Length) throw new InvalidDataException("rANS payload truncated (state)");
            x = (x << 8) | src[p++];
        }
        for (int i = 0; i < nSymbols; i++)
        {
            while (x < LowerBound)
            {
                if (p >= src.Length) throw new InvalidDataException("rANS payload truncated (renorm)");
                x = (x << 8) | src[p++];
            }
            uint slot = x & (ProbScale - 1);
            uint s, f, c;
            if (slot < f0) { s = 0; f = f0; c = 0; }
            else if (slot < f0 + f1) { s = 1; f = f1; c = f0; }
            else { s = 2; f = f2; c = f0 + f1; }
            if (f == 0) throw new InvalidDataException("rANS decoded a zero-frequency symbol (corrupt stream)");
            x = f * (x >> 8) + slot - c;
            outSym[i] = (byte)s;
        }
    }
}
