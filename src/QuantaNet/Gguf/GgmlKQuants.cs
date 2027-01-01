using System.Buffers.Binary;

namespace QuantaNet.Gguf;

/// <summary>
/// Bit-exact ports of llama.cpp's reference super-block (K) quantizers for Q2_K, Q4_K
/// and Q6_K (ggml/src/ggml-quants.c, quantize_row_*_ref / dequantize_row_*_ref, including
/// the make_qx_quants / make_qkx2_quants search helpers and the nearest_int magic-number
/// rounding trick). Written so the same input produces the same bytes llama-quantize
/// would produce — verified against gguf-py's reference dequantize (see verification/).
///
/// Super-block layouts (ggml-common.h), QK_K = 256:
///   block_q2_K: scales[16], qs[64], d (f16), dmin (f16)                  = 84 B (2.5625 bpw)
///   block_q4_K: d (f16), dmin (f16), scales[12], qs[128]                 = 144 B (4.5 bpw)
///   block_q6_K: ql[128], qh[64], scales[16] (i8), d (f16)                = 210 B (6.5625 bpw)
/// </summary>
public static class GgmlKQuants
{
    public const int QKK = 256;              // QK_K
    public const int KScaleSize = 12;        // K_SCALE_SIZE
    public const float GroupMaxEps = 1e-15f; // GROUP_MAX_EPS

    public static int BlockByteSize(uint type) => type switch
    {
        GgmlType.Q2_K => 84,
        GgmlType.Q4_K => 144,
        GgmlType.Q6_K => 210,
        _ => throw new NotSupportedException($"ggml type {type} is not a QuantaNet K-quant."),
    };

    /// <summary>llama.cpp's nearest_int: round-to-nearest(-even on ties) via the
    /// 2^23 magic-number trick; |fval| must be &lt; 4 194 304.</summary>
    public static int NearestInt(float fval)
    {
        float val = fval + 12582912f;
        int i = BitConverter.SingleToInt32Bits(val);
        return (i & 0x7FFFFF) - 0x400000;
    }

    // ---- helper: make_qx_quants (Q6_K path, rmse_type = 1, qw = null) --------

    private static float MakeQxQuants(int n, int nmax, ReadOnlySpan<float> x, Span<sbyte> L, int rmseType)
    {
        float max = 0, amax = 0;
        for (int i = 0; i < n; ++i)
        {
            float ax = MathF.Abs(x[i]);
            if (ax > amax) { amax = ax; max = x[i]; }
        }
        if (amax < GroupMaxEps)
        {
            for (int i = 0; i < n; ++i) L[i] = 0;
            return 0f;
        }
        float iscale = -nmax / max;
        float sumlx = 0, suml2 = 0;
        for (int i = 0; i < n; ++i)
        {
            int l = NearestInt(iscale * x[i]);
            l = Math.Max(-nmax, Math.Min(nmax - 1, l));
            L[i] = (sbyte)(l + nmax);
            float w = rmseType == 1 ? x[i] * x[i] : 1f;   // qw == null, rmse_type == 1 in Q6_K
            sumlx += w * x[i] * l;
            suml2 += w * l * l;
        }
        float scale = suml2 != 0 ? sumlx / suml2 : 0f;
        float best = scale * sumlx;
        for (int isIdx = -9; isIdx <= 9; ++isIdx)
        {
            if (isIdx == 0) continue;
            iscale = -(nmax + 0.1f * isIdx) / max;
            sumlx = suml2 = 0;
            for (int i = 0; i < n; ++i)
            {
                int l = NearestInt(iscale * x[i]);
                l = Math.Max(-nmax, Math.Min(nmax - 1, l));
                float w = rmseType == 1 ? x[i] * x[i] : 1f;
                sumlx += w * x[i] * l;
                suml2 += w * l * l;
            }
            if (suml2 > 0 && sumlx * sumlx > best * suml2)
            {
                for (int i = 0; i < n; ++i)
                {
                    int l = NearestInt(iscale * x[i]);
                    L[i] = (sbyte)(nmax + Math.Max(-nmax, Math.Min(nmax - 1, l)));
                }
                scale = sumlx / suml2;
                best = scale * sumlx;
            }
        }
        return scale;
    }

    // ---- helper: make_qkx2_quants (Q2_K and Q4_K paths) ----------------------

    private static float MakeQkx2Quants(int n, int nmax, ReadOnlySpan<float> x, ReadOnlySpan<float> weights,
        Span<byte> L, out float theMin, Span<byte> Laux, float rmin, float rdelta, int nstep, bool useMad)
    {
        float min = x[0], max = x[0];
        float sumW = weights[0];
        float sumX = sumW * x[0];
        for (int i = 1; i < n; ++i)
        {
            if (x[i] < min) min = x[i];
            if (x[i] > max) max = x[i];
            float w = weights[i];
            sumW += w;
            sumX += w * x[i];
        }
        if (min > 0) min = 0;
        if (max == min)
        {
            for (int i = 0; i < n; ++i) L[i] = 0;
            theMin = -min;
            return 0f;
        }
        float iscale = nmax / (max - min);
        float scale = 1 / iscale;
        float bestError = 0;
        for (int i = 0; i < n; ++i)
        {
            int l = NearestInt(iscale * (x[i] - min));
            L[i] = (byte)Math.Clamp(l, 0, nmax);
            float diff = scale * L[i] + min - x[i];
            diff = useMad ? MathF.Abs(diff) : diff * diff;
            bestError += weights[i] * diff;
        }
        if (nstep < 1)
        {
            theMin = -min;
            return scale;
        }
        for (int isIdx = 0; isIdx <= nstep; ++isIdx)
        {
            iscale = (rmin + rdelta * isIdx + nmax) / (max - min);
            float sumL = 0, sumL2 = 0, sumXl = 0;
            for (int i = 0; i < n; ++i)
            {
                int l = NearestInt(iscale * (x[i] - min));
                l = Math.Clamp(l, 0, nmax);
                Laux[i] = (byte)l;
                float w = weights[i];
                sumL += w * l;
                sumL2 += w * l * l;
                sumXl += w * l * x[i];
            }
            float D = sumW * sumL2 - sumL * sumL;
            if (D > 0)
            {
                float thisScale = (sumW * sumXl - sumX * sumL) / D;
                float thisMin = (sumL2 * sumX - sumL * sumXl) / D;
                if (thisMin > 0)
                {
                    thisMin = 0;
                    thisScale = sumXl / sumL2;
                }
                float curError = 0;
                for (int i = 0; i < n; ++i)
                {
                    float diff = thisScale * Laux[i] + thisMin - x[i];
                    diff = useMad ? MathF.Abs(diff) : diff * diff;
                    curError += weights[i] * diff;
                }
                if (curError < bestError)
                {
                    for (int i = 0; i < n; ++i) L[i] = Laux[i];
                    bestError = curError;
                    scale = thisScale;
                    min = thisMin;
                }
            }
        }
        theMin = -min;
        return scale;
    }

    // ---- helper: get_scale_min_k4 (Q4_K 6-bit scale packing) ------------------

    private static void GetScaleMinK4(int j, ReadOnlySpan<byte> q, out byte d, out byte m)
    {
        if (j < 4)
        {
            d = (byte)(q[j] & 63);
            m = (byte)(q[j + 4] & 63);
        }
        else
        {
            d = (byte)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
            m = (byte)((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
        }
    }

    /// <summary>Test hook: exposes the Q4_K scale-byte decoder.</summary>
    public static void GetScaleMinK4Test(int j, byte[] q, out byte d, out byte m) => GetScaleMinK4(j, q, out d, out m);

    /// <summary>Test hook: prints the per-sub-block scales/mins chosen by make_qkx2.</summary>
    public static void DebugQ4KScales(float[] xAll)
    {
        Span<byte> L = stackalloc byte[QKK];
        Span<byte> Laux = stackalloc byte[32];
        Span<float> weights = stackalloc float[32];
        Span<float> mins = stackalloc float[8];
        Span<float> scales = stackalloc float[8];
        var x = xAll.AsSpan(0, QKK);
        for (int j = 0; j < 8; ++j)
        {
            float sumX2 = 0;
            for (int l = 0; l < 32; ++l) sumX2 += x[32 * j + l] * x[32 * j + l];
            float avX = MathF.Sqrt(sumX2 / 32);
            for (int l = 0; l < 32; ++l) weights[l] = avX + MathF.Abs(x[32 * j + l]);
            scales[j] = MakeQkx2Quants(32, 15, x.Slice(32 * j, 32), weights, L.Slice(32 * j, 32),
                out mins[j], Laux, -1f, 0.1f, 20, false);
            Console.WriteLine($"CS  sub {j}: scale={scales[j]:F6} min={mins[j]:F6}");
        }
    }

    // ---- quantize -------------------------------------------------------------

    public static byte[] QuantizeRow(float[] x, uint type)
    {
        if (x.Length % QKK != 0)
            throw new ArgumentException($"K-quant rows need a multiple of {QKK} elements, got {x.Length}.");
        return type switch
        {
            GgmlType.Q2_K => QuantQ2K(x),
            GgmlType.Q4_K => QuantQ4K(x),
            GgmlType.Q6_K => QuantQ6K(x),
            _ => throw new NotSupportedException($"ggml type {type} is not a QuantaNet K-quant."),
        };
    }

    private static byte[] QuantQ2K(float[] xAll)
    {
        int nb = xAll.Length / QKK;
        var y = new byte[nb * 84];
        Span<byte> L = stackalloc byte[QKK];
        Span<byte> Laux = stackalloc byte[16];
        Span<float> weights = stackalloc float[16];
        Span<float> mins = stackalloc float[QKK / 16];
        Span<float> scales = stackalloc float[QKK / 16];
        const float q4scale = 15f;

        for (int i = 0; i < nb; i++)
        {
            var x = xAll.AsSpan(i * QKK, QKK);
            int baseI = i * 84;
            float maxScale = 0, maxMin = 0;   // scales are always positive (min is deducted)
            for (int j = 0; j < QKK / 16; ++j)
            {
                for (int l = 0; l < 16; ++l) weights[l] = MathF.Abs(x[16 * j + l]);
                scales[j] = MakeQkx2Quants(16, 3, x.Slice(16 * j, 16), weights, L.Slice(16 * j, 16),
                    out mins[j], Laux, -0.5f, 0.1f, 15, true);
                if (scales[j] > maxScale) maxScale = scales[j];
                if (mins[j] > maxMin) maxMin = mins[j];
            }

            if (maxScale > 0)
            {
                float iscale = q4scale / maxScale;
                for (int j = 0; j < QKK / 16; ++j)
                    y[baseI + j] = (byte)NearestInt(iscale * scales[j]);
                BinaryPrimitives.WriteUInt16LittleEndian(y.AsSpan(baseI + 80), Core.Float16.ToHalf(maxScale / q4scale));
            }
            else
            {
                for (int j = 0; j < QKK / 16; ++j) y[baseI + j] = 0;
                BinaryPrimitives.WriteUInt16LittleEndian(y.AsSpan(baseI + 80), 0);
            }
            if (maxMin > 0)
            {
                float iscale = q4scale / maxMin;
                for (int j = 0; j < QKK / 16; ++j)
                    y[baseI + j] |= (byte)(NearestInt(iscale * mins[j]) << 4);
                BinaryPrimitives.WriteUInt16LittleEndian(y.AsSpan(baseI + 82), Core.Float16.ToHalf(maxMin / q4scale));
            }
            else
            {
                BinaryPrimitives.WriteUInt16LittleEndian(y.AsSpan(baseI + 82), 0);
            }
            // re-quantize with the FINAL (quantized) scales, exactly like ggml
            for (int j = 0; j < QKK / 16; ++j)
            {
                float d = Core.Float16.ToFloat(BitConverter.ToUInt16(y, baseI + 80)) * (y[baseI + j] & 0xF);
                if (d == 0) continue;
                float dm = Core.Float16.ToFloat(BitConverter.ToUInt16(y, baseI + 82)) * (y[baseI + j] >> 4);
                for (int ii = 0; ii < 16; ++ii)
                {
                    int l = NearestInt((x[16 * j + ii] + dm) / d);
                    L[16 * j + ii] = (byte)Math.Clamp(l, 0, 3);
                }
            }
            for (int j = 0; j < QKK; j += 128)
                for (int l = 0; l < 32; ++l)
                    y[baseI + 16 + j / 4 + l] = (byte)(L[j + l] | (L[j + l + 32] << 2) | (L[j + l + 64] << 4) | (L[j + l + 96] << 6));
        }
        return y;
    }

    private static byte[] QuantQ4K(float[] xAll)
    {
        int nb = xAll.Length / QKK;
        var y = new byte[nb * 144];
        Span<byte> L = stackalloc byte[QKK];
        Span<byte> Laux = stackalloc byte[32];
        Span<float> weights = stackalloc float[32];
        Span<float> mins = stackalloc float[QKK / 32];
        Span<float> scales = stackalloc float[QKK / 32];

        for (int i = 0; i < nb; i++)
        {
            var x = xAll.AsSpan(i * QKK, QKK);
            int baseI = i * 144;
            float maxScale = 0, maxMin = 0;
            for (int j = 0; j < QKK / 32; ++j)
            {
                float sumX2 = 0;
                for (int l = 0; l < 32; ++l) sumX2 += x[32 * j + l] * x[32 * j + l];
                float avX = MathF.Sqrt(sumX2 / 32);
                for (int l = 0; l < 32; ++l) weights[l] = avX + MathF.Abs(x[32 * j + l]);
                scales[j] = MakeQkx2Quants(32, 15, x.Slice(32 * j, 32), weights, L.Slice(32 * j, 32),
                    out mins[j], Laux, -1f, 0.1f, 20, false);
                if (scales[j] > maxScale) maxScale = scales[j];
                if (mins[j] > maxMin) maxMin = mins[j];
            }

            float invScale = maxScale > 0 ? 63f / maxScale : 0f;
            float invMin = maxMin > 0 ? 63f / maxMin : 0f;
            for (int j = 0; j < QKK / 32; ++j)
            {
                byte ls = (byte)Math.Min(63, NearestInt(invScale * scales[j]));
                byte lm = (byte)Math.Min(63, NearestInt(invMin * mins[j]));
                if (j < 4)
                {
                    y[baseI + 4 + j] = ls;            // scales[j] — the scale array starts AFTER d+dmin
                    y[baseI + 4 + j + 4] = lm;        // scales[j+4]
                }
                else
                {
                    y[baseI + 8 + j] = (byte)((ls & 0xF) | ((lm & 0xF) << 4));   // scales[j+4] = byte 4+(j+4)
                    y[baseI + 4 + (j - 4)] |= (byte)((ls >> 4) << 6);            // scales[j-4]
                    y[baseI + 4 + j] |= (byte)((lm >> 4) << 6);                  // scales[j]
                }
            }
            BinaryPrimitives.WriteUInt16LittleEndian(y.AsSpan(baseI), Core.Float16.ToHalf(maxScale / 63f));
            BinaryPrimitives.WriteUInt16LittleEndian(y.AsSpan(baseI + 2), Core.Float16.ToHalf(maxMin / 63f));

            // re-quantize with the final quantized scales
            for (int j = 0; j < QKK / 32; ++j)
            {
                GetScaleMinK4(j, y.AsSpan(baseI + 4, 12), out byte sc, out byte m);
                float d = Core.Float16.ToFloat(BitConverter.ToUInt16(y, baseI)) * sc;
                if (d == 0) continue;
                float dm = Core.Float16.ToFloat(BitConverter.ToUInt16(y, baseI + 2)) * m;
                for (int ii = 0; ii < 32; ++ii)
                {
                    int l = NearestInt((x[32 * j + ii] + dm) / d);
                    L[32 * j + ii] = (byte)Math.Clamp(l, 0, 15);
                }
            }
            int q = baseI + 16;
            for (int j = 0; j < QKK; j += 64)
            {
                for (int l = 0; l < 32; ++l) y[q + l] = (byte)(L[j + l] | (L[j + l + 32] << 4));
                q += 32;
            }
        }
        return y;
    }

    private static byte[] QuantQ6K(float[] xAll)
    {
        int nb = xAll.Length / QKK;
        var y = new byte[nb * 210];
        Span<sbyte> L = stackalloc sbyte[QKK];
        Span<float> scales = stackalloc float[QKK / 16];

        for (int i = 0; i < nb; i++)
        {
            var x = xAll.AsSpan(i * QKK, QKK);
            int baseI = i * 210;
            float maxScale = 0, maxAbsScale = 0;
            for (int ib = 0; ib < QKK / 16; ++ib)
            {
                float scale = MakeQxQuants(16, 32, x.Slice(16 * ib, 16), L.Slice(16 * ib, 16), 1);
                scales[ib] = scale;
                float absScale = MathF.Abs(scale);
                if (absScale > maxAbsScale) { maxAbsScale = absScale; maxScale = scale; }
            }
            if (maxAbsScale < GroupMaxEps)
            {
                Array.Clear(y, baseI, 210);
                continue;   // d = 0 already
            }
            float iscale = -128f / maxScale;
            BinaryPrimitives.WriteUInt16LittleEndian(y.AsSpan(baseI + 208), Core.Float16.ToHalf(1 / iscale));
            for (int ib = 0; ib < QKK / 16; ++ib)
                y[baseI + 192 + ib] = unchecked((byte)Math.Min(127, NearestInt(iscale * scales[ib])));

            for (int j = 0; j < QKK / 16; ++j)
            {
                float d = Core.Float16.ToFloat(BitConverter.ToUInt16(y, baseI + 208)) * (sbyte)y[baseI + 192 + j];
                if (d == 0) continue;
                for (int ii = 0; ii < 16; ++ii)
                {
                    int l = NearestInt(x[16 * j + ii] / d);
                    l = Math.Clamp(l, -32, 31);
                    L[16 * j + ii] = (sbyte)(l + 32);
                }
            }
            int ql = baseI, qh = baseI + 128;
            for (int j = 0; j < QKK; j += 128)
            {
                for (int l = 0; l < 32; ++l)
                {
                    byte q1 = (byte)(L[j + l + 0] & 0xF);
                    byte q2 = (byte)(L[j + l + 32] & 0xF);
                    byte q3 = (byte)(L[j + l + 64] & 0xF);
                    byte q4 = (byte)(L[j + l + 96] & 0xF);
                    y[ql + l] = (byte)(q1 | (q3 << 4));
                    y[ql + l + 32] = (byte)(q2 | (q4 << 4));
                    y[qh + l] = (byte)((L[j + l] >> 4) | ((L[j + l + 32] >> 4) << 2) | ((L[j + l + 64] >> 4) << 4) | ((L[j + l + 96] >> 4) << 6));
                }
                ql += 64;
                qh += 32;
            }
        }
        return y;
    }

    // ---- dequantize -------------------------------------------------------------

    public static float[] DequantizeRow(byte[] data, uint type, long elements)
    {
        if (elements % QKK != 0)
            throw new ArgumentException($"K-quant rows need a multiple of {QKK} elements, got {elements}.");
        var y = new float[elements];
        int nb = (int)(elements / QKK);
        switch (type)
        {
            case GgmlType.Q2_K:
            {
                int outPos = 0;
                for (int i = 0; i < nb; i++)
                {
                    int baseI = i * 84;
                    float d = Core.Float16.ToFloat(BitConverter.ToUInt16(data, baseI + 80));
                    float min = Core.Float16.ToFloat(BitConverter.ToUInt16(data, baseI + 82));
                    int q = baseI + 16;
                    int isIdx = 0;
                    for (int n = 0; n < QKK; n += 128)
                    {
                        int shift = 0;
                        for (int j = 0; j < 4; ++j)
                        {
                            byte sc = data[baseI + isIdx++];
                            float dl = d * (sc & 0xF);
                            float ml = min * (sc >> 4);
                            for (int l = 0; l < 16; ++l)
                                y[outPos++] = dl * ((data[q + l] >> shift) & 3) - ml;
                            sc = data[baseI + isIdx++];
                            dl = d * (sc & 0xF);
                            ml = min * (sc >> 4);
                            for (int l = 0; l < 16; ++l)
                                y[outPos++] = dl * ((data[q + l + 16] >> shift) & 3) - ml;
                            shift += 2;
                        }
                        q += 32;
                    }
                }
                return y;
            }
            case GgmlType.Q4_K:
            {
                int outPos = 0;
                for (int i = 0; i < nb; i++)
                {
                    int baseI = i * 144;
                    int q = baseI + 16;
                    float d = Core.Float16.ToFloat(BitConverter.ToUInt16(data, baseI));
                    float min = Core.Float16.ToFloat(BitConverter.ToUInt16(data, baseI + 2));
                    int isIdx = 0;
                    for (int j = 0; j < QKK; j += 64)
                    {
                        GetScaleMinK4(isIdx + 0, data.AsSpan(baseI + 4, 12), out byte sc, out byte m);
                        float d1 = d * sc;
                        float m1 = min * m;
                        GetScaleMinK4(isIdx + 1, data.AsSpan(baseI + 4, 12), out sc, out m);
                        float d2 = d * sc;
                        float m2 = min * m;
                        for (int l = 0; l < 32; ++l) y[outPos++] = d1 * (data[q + l] & 0xF) - m1;
                        for (int l = 0; l < 32; ++l) y[outPos++] = d2 * (data[q + l] >> 4) - m2;
                        q += 32;
                        isIdx += 2;
                    }
                }
                return y;
            }
            case GgmlType.Q6_K:
            {
                int outPos = 0;
                for (int i = 0; i < nb; i++)
                {
                    int baseI = i * 210;
                    float d = Core.Float16.ToFloat(BitConverter.ToUInt16(data, baseI + 208));
                    int ql = baseI, qh = baseI + 128, sc = baseI + 192;
                    for (int n = 0; n < QKK; n += 128)
                    {
                        for (int l = 0; l < 32; ++l)
                        {
                            int isIdx = l / 16;
                            int q1 = ((data[ql + l] & 0xF) | (((data[qh + l] >> 0) & 3) << 4)) - 32;
                            int q2 = ((data[ql + l + 32] & 0xF) | (((data[qh + l] >> 2) & 3) << 4)) - 32;
                            int q3 = (((data[ql + l] >> 4)) | (((data[qh + l] >> 4) & 3) << 4)) - 32;
                            int q4 = (((data[ql + l + 32] >> 4)) | (((data[qh + l] >> 6) & 3) << 4)) - 32;
                            y[outPos + l] = d * (sbyte)data[sc + isIdx + 0] * q1;
                            y[outPos + l + 32] = d * (sbyte)data[sc + isIdx + 2] * q2;
                            y[outPos + l + 64] = d * (sbyte)data[sc + isIdx + 4] * q3;
                            y[outPos + l + 96] = d * (sbyte)data[sc + isIdx + 6] * q4;
                        }
                        outPos += 128;
                        ql += 64;
                        qh += 32;
                        sc += 8;
                    }
                }
                return y;
            }
            default:
                throw new NotSupportedException($"ggml type {type} is not a QuantaNet K-quant.");
        }
    }
}
