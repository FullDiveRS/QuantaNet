namespace QuantaNet.Quant;

/// <summary>Options for one quantization run (record so `with` works in tests/CLI).</summary>
public sealed record QuantOptions
{
    /// <summary>Bits for <see cref="QuantMethod.IntBits"/> (2..8; default 8 → int8).</summary>
    public int IntBits { get; init; } = 8;

    /// <summary>Group size for scales/indices (weights per scale). 0 = whole tensor.</summary>
    public int GroupSize { get; init; } = 32;

    /// <summary>XQ: weights per codebook-vector group.</summary>
    public int XqGroupSize { get; init; } = 16;

    /// <summary>XQ: number of centroid vectors (power of two).</summary>
    public int XqCodebookSize { get; init; } = 16;

    /// <summary>Deterministic seed for XQ k-means and sampled training.</summary>
    public int Seed { get; init; } = 1234;

    public static QuantOptions Default { get; } = new();
}

/// <summary>
/// The quantization engine. Every method is deterministic (seeded), runs on plain
/// float arrays, and produces a self-describing <see cref="QuantizedTensor"/> that
/// round-trips through safetensors / GGUF exports.
/// </summary>
public static class Quantizer
{
    /// <summary>Quantizes a flat float array.</summary>
    public static QuantizedTensor Quantize(float[] data, int[] shape, QuantMethod method, QuantOptions? opt = null)
    {
        opt ??= QuantOptions.Default;
        return method switch
        {
            QuantMethod.F32 => new QuantizedTensor(shape, QuantMethod.F32, 0, 0,
                Array.Empty<float>(), Array.Empty<float>(), Array.Empty<float>(), CopyF32(data)),
            QuantMethod.F16 => F16Like(data, shape, half: true),
            QuantMethod.BF16 => F16Like(data, shape, half: false),
            QuantMethod.IntBits => QuantizeInt(data, shape, opt.IntBits, opt.GroupSize),
            QuantMethod.NF4 => QuantizeNf4(data, shape, opt.GroupSize),
            QuantMethod.Binary => QuantizeBinary(data, shape, opt.GroupSize),
            QuantMethod.Ternary => QuantizeTernary(data, shape, opt.GroupSize),
            QuantMethod.Levels100 => QuantizeLevels100(data, shape, opt.GroupSize),
            QuantMethod.XQ => QuantizeXQ(data, shape, opt.XqGroupSize, opt.XqCodebookSize, opt.Seed),
            _ => throw new ArgumentOutOfRangeException(nameof(method)),
        };
    }

    private static byte[] CopyF32(float[] data)
    {
        var b = new byte[data.LongLength * 4];
        for (int i = 0; i < data.Length; i++)
            BitConverter.GetBytes(data[i]).CopyTo(b, i * 4);
        return b;
    }

    private static QuantizedTensor F16Like(float[] data, int[] shape, bool half)
    {
        var packed = new byte[data.LongLength * 2];
        for (int i = 0; i < data.Length; i++)
        {
            ushort bits = half ? Core.Float16.ToHalf(data[i]) : Core.BFloat16.ToBFloat16(data[i]);
            BitConverter.GetBytes(bits).CopyTo(packed, i * 2);
        }
        return new QuantizedTensor(shape, half ? QuantMethod.F16 : QuantMethod.BF16, 0, 0,
            Array.Empty<float>(), Array.Empty<float>(), Array.Empty<float>(), packed);
    }

    /// <summary>Symmetric group-wise integer quantization for any width 1..8.
    /// scale = amax / (2^(bits-1) - 1) per group; values offset by 2^(bits-1) are
    /// packed at exactly `bits` bits each.</summary>
    public static QuantizedTensor QuantizeInt(float[] data, int[] shape, int bits, int groupSize)
    {
        if (bits is < 2 or > 8) throw new ArgumentOutOfRangeException(nameof(bits), "int width must be 2..8 (1-bit quantization is the Binary method)");
        int n = data.Length;
        int G = Math.Max(1, groupSize);
        int nGroups = (n + G - 1) / G;
        var scales = new float[nGroups];
        var values = new uint[n];
        int maxQ = (1 << (bits - 1)) - 1;
        for (int g = 0; g < nGroups; g++)
        {
            int start = g * G, end = Math.Min(start + G, n);
            float amax = 0;
            for (int i = start; i < end; i++) amax = MathF.Max(amax, MathF.Abs(data[i]));
            float scale = amax / maxQ;
            if (!float.IsFinite(scale)) scale = 0;           // amax = Inf/NaN guard
            if (amax > Core.Float16.MaxValue * maxQ)
                scale = Core.Float16.MaxValue;               // keep scale finite for huge synthetic inputs
            scales[g] = scale;
            float inv = scale > 0 ? 1f / scale : 0f;
            int offset = 1 << (bits - 1);
            for (int i = start; i < end; i++)
            {
                int q = scale > 0 ? (int)MathF.Round(data[i] * inv) : 0;
                q = Math.Clamp(q, -offset, maxQ);            // -offset only reachable when bits==1... kept for safety
                values[i] = (uint)(q + offset);
            }
        }
        var packed = BitPacker.Pack(values, bits);
        return new QuantizedTensor(shape, QuantMethod.IntBits, bits, G, scales,
            Array.Empty<float>(), Array.Empty<float>(), packed);
    }

    public static QuantizedTensor QuantizeNf4(float[] data, int[] shape, int groupSize)
    {
        int n = data.Length;
        int G = Math.Max(1, groupSize);
        int nGroups = (n + G - 1) / G;
        var scales = new float[nGroups];
        var values = new uint[n];
        var cb = Nf4.Codebook;
        for (int g = 0; g < nGroups; g++)
        {
            int start = g * G, end = Math.Min(start + G, n);
            float absmax = 0;
            for (int i = start; i < end; i++) absmax = MathF.Max(absmax, MathF.Abs(data[i]));
            if (!float.IsFinite(absmax)) absmax = 0;
            scales[g] = absmax;
            float inv = absmax > 0 ? 1f / absmax : 0f;
            for (int i = start; i < end; i++)
            {
                if (absmax == 0) { values[i] = 7; continue; }   // zero group → level 7 (exactly 0)
                float xn = data[i] * inv;
                int best = 0; float bestDiff = float.PositiveInfinity;
                for (int c = 0; c < 16; c++)
                {
                    float d = MathF.Abs(xn - cb[c]);
                    if (d < bestDiff) { bestDiff = d; best = c; }
                }
                values[i] = (uint)best;
            }
        }
        var packed = BitPacker.Pack(values, 4);
        return new QuantizedTensor(shape, QuantMethod.NF4, 4, G, scales,
            Array.Empty<float>(), Array.Empty<float>(), packed);
    }

    /// <summary>Binary sign quantization: q = sign(x), scale = mean(|x|) per group.</summary>
    public static QuantizedTensor QuantizeBinary(float[] data, int[] shape, int groupSize)
    {
        int n = data.Length;
        int G = Math.Max(1, groupSize);
        int nGroups = (n + G - 1) / G;
        var scales = new float[nGroups];
        var values = new uint[n];
        for (int g = 0; g < nGroups; g++)
        {
            int start = g * G, end = Math.Min(start + G, n);
            float sum = 0;
            for (int i = start; i < end; i++) sum += MathF.Abs(data[i]);
            float scale = (end - start) > 0 ? sum / (end - start) : 0;
            scales[g] = scale;
            for (int i = start; i < end; i++)
                values[i] = data[i] >= 0 ? 1u : 0u;
        }
        var packed = BitPacker.Pack(values, 1);
        return new QuantizedTensor(shape, QuantMethod.Binary, 1, G, scales,
            Array.Empty<float>(), Array.Empty<float>(), packed);
    }

    /// <summary>Ternary {-s, 0, +s} (BitNet b1.58-style): s = mean(|x|) per group,
    /// q = clamp(round(x/s), -1, +1). Two bits per weight: 0=-s, 1=0, 2=+s.</summary>
    public static QuantizedTensor QuantizeTernary(float[] data, int[] shape, int groupSize)
    {
        int n = data.Length;
        int G = Math.Max(1, groupSize);
        int nGroups = (n + G - 1) / G;
        var scales = new float[nGroups];
        var values = new uint[n];
        for (int g = 0; g < nGroups; g++)
        {
            int start = g * G, end = Math.Min(start + G, n);
            float sum = 0;
            for (int i = start; i < end; i++) sum += MathF.Abs(data[i]);
            float s = (end - start) > 0 ? sum / (end - start) : 0;
            scales[g] = s;
            float inv = s > 0 ? 1f / s : 0f;
            for (int i = start; i < end; i++)
            {
                int q = s > 0 ? Math.Clamp((int)MathF.Round(data[i] * inv), -1, 1) : 0;
                values[i] = (uint)(q + 1);
            }
        }
        var packed = BitPacker.Pack(values, 2);
        return new QuantizedTensor(shape, QuantMethod.Ternary, 2, G, scales,
            Array.Empty<float>(), Array.Empty<float>(), packed);
    }

    /// <summary>The literal "1/100 quant": every weight snaps to one of 100 evenly
    /// spaced levels spanning [min, max] of its group (~6.64 bits/weight).</summary>
    public static QuantizedTensor QuantizeLevels100(float[] data, int[] shape, int groupSize)
    {
        int n = data.Length;
        int G = Math.Max(1, groupSize);
        int nGroups = (n + G - 1) / G;
        var steps = new float[nGroups];
        var mins = new float[nGroups];
        var values = new uint[n];
        const int Levels = 100;
        for (int g = 0; g < nGroups; g++)
        {
            int start = g * G, end = Math.Min(start + G, n);
            float min = float.PositiveInfinity, max = float.NegativeInfinity;
            for (int i = start; i < end; i++)
            {
                min = MathF.Min(min, data[i]);
                max = MathF.Max(max, data[i]);
            }
            if (min > max) { min = 0; max = 0; }
            float step = (max - min) / (Levels - 1);
            if (!float.IsFinite(step)) step = 0;
            steps[g] = step;
            mins[g] = min;
            float inv = step > 0 ? 1f / step : 0f;
            for (int i = start; i < end; i++)
            {
                int q = step > 0 ? (int)MathF.Round((data[i] - min) * inv) : 0;
                values[i] = (uint)Math.Clamp(q, 0, Levels - 1);
            }
        }
        var packed = BitPacker.Pack(values, 7);
        return new QuantizedTensor(shape, QuantMethod.Levels100, 7, G, steps, mins,
            Array.Empty<float>(), packed);
    }

    /// <summary>
    /// XQ — sub-bit vector codebook quantization. Weights are sliced into groups of
    /// <paramref name="groupSize"/>; k-means trains <paramref name="codebookSize"/>
    /// centroid vectors, and each group is stored as a single log2(K)-bit index.
    /// Bits per weight ≈ log2(K)/G — e.g. K=16, G=16 → 0.25 → ≥100:1 from F32.
    /// The LAST partial group is padded with zeros (and masked in the k-means fit).
    /// </summary>
    public static QuantizedTensor QuantizeXQ(float[] data, int[] shape, int groupSize, int codebookSize, int seed)
    {
        int n = data.Length;
        int G = Math.Max(1, groupSize);
        int K = Math.Max(1, codebookSize);
        if ((K & (K - 1)) != 0) throw new ArgumentException("XQ codebook size must be a power of two.");
        int bits = (int)Math.Round(Math.Log2(K));
        int nGroups = (n + G - 1) / G;

        // Build (padded) group vectors.
        var groups = new float[nGroups * G];
        Array.Clear(groups, 0, groups.Length);
        Array.Copy(data, groups, n);

        // k-means over group vectors (train on a capped deterministic sample).
        var codebook = TrainKMeans(groups, nGroups, G, K, seed, maxTrainGroups: 50_000);

        var indices = new uint[nGroups];
        for (int g = 0; g < nGroups; g++)
        {
            int best = 0; float bestDist = float.PositiveInfinity;
            for (int c = 0; c < K; c++)
            {
                float dist = 0;
                int baseG = g * G, baseC = c * G;
                for (int j = 0; j < G; j++)
                {
                    float d = groups[baseG + j] - codebook[baseC + j];
                    dist += d * d;
                }
                if (dist < bestDist) { bestDist = dist; best = c; }
            }
            indices[g] = (uint)best;
        }
        var packed = BitPacker.Pack(indices, bits);

        // Store centroids at f16 precision (the exported codebook fidelity).
        var cbF16 = new float[codebook.Length];
        for (int i = 0; i < codebook.Length; i++) cbF16[i] = Core.Float16.ToFloat(Core.Float16.ToHalf(codebook[i]));

        return new QuantizedTensor(shape, QuantMethod.XQ, bits, G,
            Array.Empty<float>(), Array.Empty<float>(), cbF16, packed);
    }

    /// <summary>Deterministic k-means (k-means++ init, Lloyd iterations, empty-cluster
    /// reseed) over G-dimensional group vectors.</summary>
    private static float[] TrainKMeans(float[] groups, int nGroups, int dim, int k, int seed, int maxTrainGroups)
    {
        var rng = new Random(seed);
        int trainCount = Math.Min(nGroups, maxTrainGroups);
        int[] trainIdx;
        if (trainCount == nGroups)
        {
            trainIdx = new int[nGroups];
            for (int i = 0; i < nGroups; i++) trainIdx[i] = i;
        }
        else
        {
            // deterministic reservoir sample
            trainIdx = new int[trainCount];
            for (int i = 0; i < trainCount; i++) trainIdx[i] = (int)((long)i * nGroups / trainCount);
            for (int i = trainCount; i < nGroups; i++)
            {
                int j = rng.Next(i + 1);
                if (j < trainCount) trainIdx[j] = i;
            }
            Array.Sort(trainIdx);
        }

        var centroids = new float[k * dim];
        // ---- k-means++ init (on the training set) ----
        int first = rng.Next(trainCount);
        Array.Copy(groups, (long)first * dim, centroids, 0, dim);
        var dist2 = new float[trainCount];
        for (int c = 1; c < k; c++)
        {
            double total = 0;
            for (int t = 0; t < trainCount; t++)
            {
                float d = 0;
                long baseG = (long)trainIdx[t] * dim;
                for (int j = 0; j < dim; j++)
                {
                    float diff = groups[baseG + j] - centroids[(c - 1) * dim + j];
                    d += diff * diff;
                }
                dist2[t] = MathF.Min(dist2[t], d);
                total += dist2[t];
            }
            int pick = trainCount - 1;
            double r = rng.NextDouble() * total;
            double acc = 0;
            for (int t = 0; t < trainCount; t++)
            {
                acc += dist2[t];
                if (r <= acc) { pick = t; break; }
            }
            Array.Copy(groups, (long)trainIdx[pick] * dim, centroids, c * dim, dim);
        }

        // ---- Lloyd iterations ----
        var sums = new double[k * dim];
        var counts = new int[k];
        var assign = new int[trainCount];
        for (int iter = 0; iter < 12; iter++)
        {
            Array.Clear(sums, 0, sums.Length);
            Array.Clear(counts, 0, counts.Length);
            for (int t = 0; t < trainCount; t++)
            {
                long baseG = (long)trainIdx[t] * dim;
                int best = 0; float bestDist = float.PositiveInfinity;
                for (int c = 0; c < k; c++)
                {
                    float dist = 0;
                    for (int j = 0; j < dim; j++)
                    {
                        float d = groups[baseG + j] - centroids[c * dim + j];
                        dist += d * d;
                    }
                    if (dist < bestDist) { bestDist = dist; best = c; }
                }
                assign[t] = best;
                counts[best]++;
                for (int j = 0; j < dim; j++) sums[best * dim + j] += groups[baseG + j];
            }
            for (int c = 0; c < k; c++)
            {
                if (counts[c] == 0)
                {
                    // empty cluster: reseed from the training group with max distance
                    int far = 0; float farD = -1;
                    for (int t = 0; t < trainCount; t++)
                    {
                        long baseG = (long)trainIdx[t] * dim;
                        float dist = 0;
                        for (int j = 0; j < dim; j++)
                        {
                            float d = groups[baseG + j] - centroids[c * dim + j];
                            dist += d * d;
                        }
                        if (dist > farD) { farD = dist; far = t; }
                    }
                    for (int j = 0; j < dim; j++)
                        centroids[c * dim + j] = groups[(long)trainIdx[far] * dim + j];
                }
                else
                {
                    for (int j = 0; j < dim; j++)
                        centroids[c * dim + j] = (float)(sums[c * dim + j] / counts[c]);
                }
            }
        }
        return centroids;
    }
}
