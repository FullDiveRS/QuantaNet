namespace QuantaNet.Core;

/// <summary>
/// A dense float32 tensor: flat row-major payload + logical shape (outer dimension
/// first — shape[0] is the slowest-varying dimension). This is the "logical" order
/// used everywhere in QuantaNet; the GGUF writer converts to GGML ne-order
/// (reversed) at write time, exactly like cognify's TensorSpec.
/// </summary>
public sealed class Tensor
{
    public float[] Data { get; }
    public int[] Shape { get; }

    public Tensor(float[] data, params int[] shape)
    {
        Data = data ?? throw new ArgumentNullException(nameof(data));
        Shape = shape;
        long total = ElementCount;
        if (data.LongLength != total)
            throw new ArgumentException($"Data length {data.LongLength} does not match shape [{string.Join(',', shape)}] = {total}.");
    }

    public static Tensor Zeros(params int[] shape) => new(new float[Total(shape)], shape);
    public static long Total(int[] shape) { long t = 1; foreach (var d in shape) t *= d; return t; }
    public long ElementCount => Total(Shape);
    public int Rows => Shape.Length >= 1 ? Shape[0] : 1;
    public int Cols => Shape.Length >= 2 ? Shape[1] : 1;

    public static Tensor FromRows(float[][] rows)
    {
        int r = rows.Length, c = rows[0].Length;
        var data = new float[r * c];
        for (int i = 0; i < r; i++) rows[i].CopyTo(data, i * c);
        return new Tensor(data, r, c);
    }

    public static Tensor Vector(float[] v) => new((float[])v.Clone(), v.Length);

    /// <summary>Gaussian(0, sigma) initialization, seeded for determinism.</summary>
    public static Tensor RandomNormal(Random rng, float sigma, params int[] shape)
    {
        var t = Tensor.Zeros(shape);
        for (int i = 0; i < t.Data.Length; i++)
        {
            // Box-Muller
            double u1 = 1.0 - rng.NextDouble();
            double u2 = rng.NextDouble();
            double g = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
            t.Data[i] = (float)(g * sigma);
        }
        return t;
    }

    public Tensor Clone() => new((float[])Data.Clone(), Shape);

    // ---- elementwise / matrix ops (the few the toy models need) ------------

    public static Tensor MatMul(Tensor a, Tensor b)
    {
        // a: [m,k], b: [k,n] → [m,n]
        int m = a.Shape[^2], k = a.Shape[^1], n = b.Shape[^1];
        var c = new float[m * n];
        for (int i = 0; i < m; i++)
            for (int p = 0; p < k; p++)
            {
                float av = a.Data[i * k + p];
                if (av == 0f) continue;
                for (int j = 0; j < n; j++)
                    c[i * n + j] += av * b.Data[p * n + j];
            }
        var shape = a.Shape[..^1].Concat(b.Shape[1..]).ToArray();
        return new Tensor(c, shape);
    }

    public static Tensor Add(Tensor a, Tensor b)
    {
        if (a.Data.Length != b.Data.Length)
            throw new ArgumentException("Add: shapes differ.");
        var c = new float[a.Data.Length];
        for (int i = 0; i < c.Length; i++) c[i] = a.Data[i] + b.Data[i];
        return new Tensor(c, a.Shape);
    }

    public Tensor AddInPlace(Tensor other)
    {
        for (int i = 0; i < Data.Length; i++) Data[i] += other.Data[i];
        return this;
    }

    public Tensor ScaleInPlace(float s)
    {
        for (int i = 0; i < Data.Length; i++) Data[i] *= s;
        return this;
    }

    public static Tensor ReLU(Tensor x)
    {
        var c = new float[x.Data.Length];
        for (int i = 0; i < c.Length; i++) c[i] = x.Data[i] > 0 ? x.Data[i] : 0;
        return new Tensor(c, x.Shape);
    }

    public static Tensor Tanh(Tensor x)
    {
        var c = new float[x.Data.Length];
        for (int i = 0; i < c.Length; i++) c[i] = MathF.Tanh(x.Data[i]);
        return new Tensor(c, x.Shape);
    }

    /// <summary>Row-wise softmax over the last dimension.</summary>
    public static Tensor Softmax(Tensor x)
    {
        int cols = x.Shape[^1];
        int rows = x.Data.Length / cols;
        var c = new float[x.Data.Length];
        for (int r = 0; r < rows; r++)
        {
            float max = float.NegativeInfinity;
            for (int j = 0; j < cols; j++) max = MathF.Max(max, x.Data[r * cols + j]);
            float sum = 0;
            for (int j = 0; j < cols; j++) { float e = MathF.Exp(x.Data[r * cols + j] - max); c[r * cols + j] = e; sum += e; }
            for (int j = 0; j < cols; j++) c[r * cols + j] /= sum;
        }
        return new Tensor(c, x.Shape);
    }

    /// <summary>Causal multi-head attention for [T, D] input with fused QKV [D, 3D].</summary>
    public static Tensor CausalAttention(Tensor x, Tensor qkv, int heads)
    {
        int T = x.Shape[0], D = x.Shape[1], hd = D / heads;
        var qkvT = Transpose(qkv);                     // [3D, D] → [D, 3D]; hidden = x · qkvT
        var h = MatMul(x, qkvT);                       // [T, 3D]
        var q = new float[T * D]; var k = new float[T * D]; var v = new float[T * D];
        int D3 = 3 * D;
        for (int t = 0; t < T; t++)
            for (int d = 0; d < D; d++)
            {
                q[t * D + d] = h.Data[t * D3 + d];
                k[t * D + d] = h.Data[t * D3 + D + d];
                v[t * D + d] = h.Data[t * D3 + 2 * D + d];
            }
        var outBuf = new float[T * D];
        float scale = 1f / MathF.Sqrt(hd);
        for (int hI = 0; hI < heads; hI++)
        {
            for (int t = 0; t < T; t++)
            {
                var s = new float[t + 1];
                float max = float.NegativeInfinity;
                for (int u = 0; u <= t; u++)
                {
                    float dot = 0;
                    for (int d = 0; d < hd; d++)
                        dot += q[t * D + hI * hd + d] * k[u * D + hI * hd + d];
                    dot *= scale;
                    s[u] = dot;
                    max = MathF.Max(max, dot);
                }
                float sum = 0;
                for (int u = 0; u <= t; u++) { s[u] = MathF.Exp(s[u] - max); sum += s[u]; }
                for (int u = 0; u <= t; u++)
                    for (int d = 0; d < hd; d++)
                        outBuf[t * D + hI * hd + d] += s[u] / sum * v[u * D + hI * hd + d];
            }
        }
        return new Tensor(outBuf, T, D);
    }

    public static Tensor Transpose(Tensor x)
    {
        int r = x.Shape[0], c = x.Shape[1];
        var t = new float[r * c];
        for (int i = 0; i < r; i++)
            for (int j = 0; j < c; j++)
                t[j * r + i] = x.Data[i * c + j];
        return new Tensor(t, c, r);
    }

    /// <summary>LayerNorm over the last dimension (eps inside sqrt).</summary>
    public static Tensor LayerNorm(Tensor x, Tensor g, Tensor b, float eps = 1e-5f)
    {
        int cols = x.Shape[^1];
        int rows = x.Data.Length / cols;
        var c = new float[x.Data.Length];
        for (int r = 0; r < rows; r++)
        {
            float mean = 0;
            for (int j = 0; j < cols; j++) mean += x.Data[r * cols + j];
            mean /= cols;
            float var = 0;
            for (int j = 0; j < cols; j++) { float d = x.Data[r * cols + j] - mean; var += d * d; }
            var /= cols;
            float inv = 1f / MathF.Sqrt(var + eps);
            for (int j = 0; j < cols; j++)
                c[r * cols + j] = (x.Data[r * cols + j] - mean) * inv * g.Data[j] + b.Data[j];
        }
        return new Tensor(c, x.Shape);
    }
}
