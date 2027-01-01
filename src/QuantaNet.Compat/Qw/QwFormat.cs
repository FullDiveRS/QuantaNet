namespace QuantaNet.Compat.QuantRunner;

/// <summary>
/// Storage data types of the QuantRunner .qw format (QWR1). Ported verbatim from
/// QuantRunner.Core (MIT, https://github.com/FullDiveRS/QauntRunner) so the integer
/// ids match the wire format exactly. Note these ids are NOT the GGML type ids —
/// e.g. Q4_K is 6 here and 12 in GGUF; the container header stores these values.
/// </summary>
public enum QwFormat : int
{
    F32 = 0,     // 4 B/weight
    F16 = 1,     // 2 B/weight
    BF16 = 2,    // 2 B/weight (brain float)
    Q4_0 = 3,    // GGML: 32w/block, 20 B  (4-bit + f16 scale)
    Q8_0 = 4,    // GGML: 32w/block, 34 B  (8-bit + f16 scale)
    Q2_K = 5,    // GGML: 256w/block, 84 B (super-block 2-bit)
    Q3_K = 10,   // GGML: 256w/block, 110 B (super-block 3-bit)
    Q4_K = 6,    // GGML: 256w/block, 144 B (super-block 4-bit)
    Q5_K = 11,   // GGML: 256w/block, 176 B (super-block 5-bit)
    Q6_K = 7,    // GGML: 256w/block, 210 B (super-block 6-bit)
    TRI = 8,     // QuantRunner ternary: 64w/block, 18 B (2-bit codes + f16 scale) = 2.25 bpw
    I8_BLK = 9,  // QuantRunner: 256w/block, 258 B (int8 + f16 scale per super-block)

    // ---- extreme low-bit formats (below TRI) ----
    B1 = 12,     // binary ±1: 256w/block, 34 B (f16 scale + 256-bit sign mask) = 1.0625 bpw
    B1X = 13,    // binary + up to 4 exact exceptions: 256w/block, 47 B = 1.469 bpw
    T1E = 14,    // entropy-coded sparse ternary: 256w/block, 40 B (rANS) = 1.25 bpw
    T1E_LO = 15, // entropy-coded sparse ternary, tighter: 256w/block, 32 B (rANS) = 1.0 bpw
}

public static class QwFormatEx
{
    public static bool IsFp(this QwFormat f) => f is QwFormat.F32 or QwFormat.F16 or QwFormat.BF16;
    public static bool IsQuantized(this QwFormat f) => !f.IsFp();

    /// <summary>QuantRunner's CLI format-name parser (ParseQuant), ported verbatim.</summary>
    public static QwFormat Parse(string s) => s.ToLowerInvariant() switch
    {
        "f32" or "fp32" => QwFormat.F32,
        "f16" or "fp16" or "half" => QwFormat.F16,
        "bf16" => QwFormat.BF16,
        "q4_0" => QwFormat.Q4_0,
        "q4k" or "q4_k" or "q4_k_m" => QwFormat.Q4_K,
        "q2k" or "q2_k" => QwFormat.Q2_K,
        "q3k" or "q3_k" => QwFormat.Q3_K,
        "q5k" or "q5_k" => QwFormat.Q5_K,
        "q6k" or "q6_k" => QwFormat.Q6_K,
        "q8" or "q8_0" or "int8" => QwFormat.Q8_0,
        "i8" or "i8blk" or "i8_blk" => QwFormat.I8_BLK,
        "tri" or "ternary" or "1.58" or "bitnet" => QwFormat.TRI,
        "b1" or "binary" or "1bit" => QwFormat.B1,
        "b1x" or "binaryx" => QwFormat.B1X,
        "t1e" => QwFormat.T1E,
        "t1e_lo" or "t1elo" => QwFormat.T1E_LO,
        _ => throw new ArgumentException($"unknown quant '{s}'"),
    };

    public static string Name(this QwFormat f) => f switch
    {
        QwFormat.F32 => "F32", QwFormat.F16 => "F16", QwFormat.BF16 => "BF16",
        QwFormat.Q4_0 => "Q4_0", QwFormat.Q8_0 => "Q8_0", QwFormat.Q2_K => "Q2_K",
        QwFormat.Q3_K => "Q3_K", QwFormat.Q4_K => "Q4_K", QwFormat.Q5_K => "Q5_K",
        QwFormat.Q6_K => "Q6_K", QwFormat.TRI => "TRI", QwFormat.I8_BLK => "I8_BLK",
        QwFormat.B1 => "B1", QwFormat.B1X => "B1X", QwFormat.T1E => "T1E",
        QwFormat.T1E_LO => "T1E_LO",
        _ => $"qw-format-{(int)f}",
    };
}

/// <summary>Block geometry and f16/bf16 conversions — ported verbatim from QuantRunner's
/// Dtypes so the stored bytes match the reference engine bit-for-bit.</summary>
public static class QwDtypes
{
    /// <summary>Bytes per block of the given format. FP formats report 1 element/block.</summary>
    public static (int blockSize, int blockBytes) BlockSpec(QwFormat f) => f switch
    {
        QwFormat.F32 => (1, 4),
        QwFormat.F16 => (1, 2),
        QwFormat.BF16 => (1, 2),
        QwFormat.Q4_0 => (32, 20),
        QwFormat.Q8_0 => (32, 34),
        QwFormat.Q2_K => (256, 84),
        QwFormat.Q3_K => (256, 110),
        QwFormat.Q4_K => (256, 144),
        QwFormat.Q5_K => (256, 176),
        QwFormat.Q6_K => (256, 210),
        QwFormat.TRI => (64, 18),
        QwFormat.I8_BLK => (256, 258),
        QwFormat.B1 => (256, 34),
        QwFormat.B1X => (256, 47),
        QwFormat.T1E => (256, 40),
        QwFormat.T1E_LO => (256, 32),
        _ => throw new NotSupportedException($"format {f}"),
    };

    /// <summary>Total byte size of a tensor with n elements in the given format
    /// (n must be divisible by the block size).</summary>
    public static long TensorBytes(long n, QwFormat f)
    {
        var (bs, bb) = BlockSpec(f);
        if (n % bs != 0) throw new ArgumentException($"element count {n} not a multiple of block size {bs} for {f}");
        return n / bs * bb;
    }

    public static long BlockCount(long n, QwFormat f)
    {
        var (bs, _) = BlockSpec(f);
        return n / bs;
    }

    // ---------------- float16 <-> float32 (manual, matching the reference engine) ----------------

    public static float F16ToFloat(ushort h)
    {
        uint sign = (uint)(h & 0x8000) << 16;
        uint exp = (uint)(h >> 10) & 0x1F;
        uint man = (uint)(h & 0x3FF);
        uint bits;
        if (exp == 0)
        {
            if (man == 0) { bits = sign; }
            else
            {
                int e = -1;
                uint m = man;
                do { m <<= 1; e++; } while ((m & 0x400) == 0);
                bits = sign | ((uint)(127 - 15 - e) << 23) | ((m & 0x3FF) << 13);
            }
        }
        else if (exp == 31) { bits = sign | 0x7F800000u | (man << 13); }
        else { bits = sign | ((exp + 112) << 23) | (man << 13); }
        return BitConverter.UInt32BitsToSingle(bits);
    }

    public static ushort FloatToF16(float f)
    {
        uint x = BitConverter.SingleToUInt32Bits(f);
        uint sign = (x >> 16) & 0x8000u;
        int exp = (int)((x >> 23) & 0xFF) - 127;
        uint man = x & 0x7FFFFF;
        if (((x >> 23) & 0xFF) == 0xFF) // inf/nan
            return (ushort)(sign | 0x7C00u | (man != 0 ? 0x200u : 0u));
        if (exp > 15) return (ushort)(sign | 0x7C00u);          // overflow -> inf
        if (exp >= -14)
        {
            uint rounded = man + 0x1000u;
            if ((rounded & 0x800000u) != 0) { rounded = 0; exp++; } // carry
            return (ushort)(sign | ((uint)(exp + 15) << 10) | (rounded >> 13));
        }
        // subnormal
        if (exp < -25) return (ushort)sign;
        uint bits23 = 0x800000u | man;
        int shift = (-exp - 14) + 13;
        uint half = bits23 >> shift;
        uint rem = bits23 & ((1u << shift) - 1);
        uint mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (half & 1) != 0)) half++;
        return (ushort)(sign | half);
    }

    public static float Bf16ToFloat(ushort b) => BitConverter.UInt32BitsToSingle((uint)b << 16);

    public static ushort FloatToBf16(float f)
    {
        uint x = BitConverter.SingleToUInt32Bits(f);
        // round to nearest even
        uint lsb = (x >> 16) & 1;
        x += 0x7FFFu + lsb;
        return (ushort)(x >> 16);
    }
}
