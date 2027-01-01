using System.Runtime.CompilerServices;

namespace QuantaNet.Core;

/// <summary>
/// IEEE 754 half-precision (binary16) conversion — round-to-nearest-even, saturating
/// to ±Inf on overflow, exact subnormals (the same semantics as hardware F32→F16
/// conversion, which llama.cpp relies on for its f16 scale factors).
/// Half is stored as a <see cref="ushort"/> bit pattern.
/// </summary>
public static class Float16
{
    /// <summary>Largest finite half value (65504).</summary>
    public const float MaxValue = 65504f;

    /// <summary>Converts a float to the half bit pattern, round-to-nearest-even.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ushort ToHalf(float value)
    {
        uint bits = BitConverter.SingleToUInt32Bits(value);
        uint sign = (bits >> 16) & 0x8000u;
        uint expField = (bits >> 23) & 0xFFu;
        uint mantissa = bits & 0x7FFFFFu;

        if (expField == 0xFF)
        {
            if (mantissa == 0) return (ushort)(sign | 0x7C00u);          // ±Inf
            return (ushort)(sign | 0x7E00u | ((mantissa >> 13) & 0x3FFu)); // NaN (quiet)
        }

        int e = (int)expField - 127;                                     // unbiased exponent
        uint man = mantissa | 0x800000u;                                 // 24-bit mantissa (implicit 1)

        if (e > 15) return (ushort)(sign | 0x7C00u);                     // overflow → ±Inf

        if (e >= -14)
        {
            // Normal half: round the 24-bit mantissa to 11 significant bits (drop 13).
            // RoundRight already shifts, so m10 IS the 11-bit mantissa M in [1024, 2048).
            uint m10 = RoundRight(man, 13);
            if (m10 >= 0x800u)                                           // 1.111… rounded up to 2.0
            {
                e += 1;
                m10 = 0x400u;                                            // mantissa restarts at 1.0
                if (e > 15) return (ushort)(sign | 0x7C00u);
            }
            return (ushort)(sign | (uint)((e + 15) << 10) | (m10 & 0x3FFu));
        }

        // Subnormal half: value = mantissa × 2^e ; half subnormal = f × 2^-24 with
        // f an integer in [0, 1023] → f = round(man × 2^(e+1)) = man >> (-e-1) (RTNE).
        int shift = -e - 1;
        if (shift >= 32) return (ushort)sign;                            // far below half range → 0
        uint f = RoundRight(man, shift);
        return (ushort)(sign | (f & 0x3FFu));
    }

    /// <summary>Shifts a 24-bit mantissa right by <paramref name="bits"/> with
    /// round-to-nearest-even on the dropped tail.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint RoundRight(uint man, int bits)
    {
        if (bits == 0) return man;
        uint rem = man & ((1u << bits) - 1);
        uint r = man >> bits;
        uint half = 1u << (bits - 1);
        if (rem > half || (rem == half && (r & 1u) != 0)) r += 1;
        return r;
    }

    /// <summary>Converts a half bit pattern back to float (exact — every half is
    /// representable in float).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float ToFloat(ushort half)
    {
        uint sign = (uint)(half & 0x8000) << 16;
        uint exp = (uint)(half >> 10) & 0x1Fu;
        uint man = half & 0x3FFu;
        uint bits;
        if (exp == 0)
        {
            if (man == 0) bits = sign;                                   // ±0
            else                                                          // subnormal: value = m × 2^-24
            {
                // m = integer in [1, 1023]; value = m × 2^-24 = (m / 2^blen) × 2^(blen-24)
                int blen = 0;
                for (uint t = man; t > 0; t >>= 1) blen++;
                uint frac = man - (1u << (blen - 1));                    // mantissa below the implicit 1
                bits = sign | (uint)((127 - 24 + blen - 1) << 23) | (frac << (24 - blen));
            }
        }
        else if (exp == 0x1F)
        {
            bits = sign | 0x7F800000u | (man << 13);                     // Inf / NaN
        }
        else
        {
            bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
        }
        return BitConverter.UInt32BitsToSingle(bits);
    }
}

/// <summary>bfloat16 conversion: the top 16 bits of the float, with
/// round-to-nearest-even on the truncated tail (the TensorFlow/PyTorch rule).</summary>
public static class BFloat16
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ushort ToBFloat16(float value)
    {
        uint bits = BitConverter.SingleToUInt32Bits(value);
        if (((bits >> 23) & 0xFF) == 0xFF && (bits & 0x7FFFFF) != 0)
            return (ushort)((bits >> 16) | 0x40);                        // NaN stays NaN (quiet bit)
        uint lsb = (bits >> 16) & 1u;                                    // keep LSB for RTNE
        bits += 0x7FFFu + lsb;                                           // round to nearest even
        return (ushort)(bits >> 16);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float ToFloat(ushort bf) =>
        BitConverter.UInt32BitsToSingle((uint)bf << 16);
}
