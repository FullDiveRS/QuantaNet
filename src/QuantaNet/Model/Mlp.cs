using QuantaNet.Core;

namespace QuantaNet.Model;

/// <summary>
/// A small fully-connected network (the "experimental AI model" core): ReLU hidden
/// layers, linear or softmax output, deterministic init, manual backprop with SGD
/// momentum. Exists so the quantization ladder has a real trained model to work on —
/// every weight can be quantized, dequantized and re-evaluated end to end.
/// </summary>
public sealed class Mlp
{
    public int[] Sizes { get; }
    public Tensor[] W { get; private set; }
    public Tensor[] B { get; private set; }
    public bool SoftmaxOutput { get; }
    public string Name { get; set; } = "quantanet-mlp";

    private float[][] _velW = Array.Empty<float[]>();
    private float[][] _velB = Array.Empty<float[]>();

    public Mlp(int[] sizes, bool softmaxOutput, int seed = 1234)
    {
        Sizes = sizes;
        SoftmaxOutput = softmaxOutput;
        var rng = new Random(seed);
        int nl = sizes.Length - 1;
        W = new Tensor[nl];
        B = new Tensor[nl];
        for (int l = 0; l < nl; l++)
        {
            // Xavier/Glorot
            float sigma = MathF.Sqrt(2f / (sizes[l] + sizes[l + 1]));
            W[l] = Tensor.RandomNormal(rng, sigma, sizes[l + 1], sizes[l]);
            B[l] = Tensor.Zeros(sizes[l + 1]);
        }
        EnsureVelocity();
    }

    public int LayerCount => W.Length;

    /// <summary>All trainable tensors with llama-style names (fc0.weight, ...).</summary>
    public List<(string Name, Tensor T)> Parameters()
    {
        var list = new List<(string, Tensor)>();
        for (int l = 0; l < W.Length; l++)
        {
            list.Add(($"fc{l}.weight", W[l]));
            list.Add(($"fc{l}.bias", B[l]));
        }
        return list;
    }

    /// <summary>Forward pass for one sample; returns logits (or probabilities).</summary>
    public float[] Forward(float[] x)
    {
        var a = (float[])x.Clone();
        for (int l = 0; l < W.Length; l++)
        {
            int @in = Sizes[l], @out = Sizes[l + 1];
            var z = new float[@out];
            for (int o = 0; o < @out; o++)
            {
                float s = B[l].Data[o];
                var wRow = W[l].Data;
                int baseI = o * @in;
                for (int i = 0; i < @in; i++) s += wRow[baseI + i] * a[i];
                z[o] = s;
            }
            if (l < W.Length - 1)
                for (int o = 0; o < @out; o++) z[o] = z[o] > 0 ? z[o] : 0;   // ReLU
            else if (SoftmaxOutput)
            {
                float max = float.NegativeInfinity;
                foreach (var v in z) max = MathF.Max(max, v);
                float sum = 0;
                for (int o = 0; o < @out; o++) { z[o] = MathF.Exp(z[o] - max); sum += z[o]; }
                for (int o = 0; o < @out; o++) z[o] /= sum;
            }
            a = z;
        }
        return a;
    }

    /// <summary>One SGD step over a mini-batch. Returns the batch loss.</summary>
    public float TrainStep(List<(float[] X, float[] Y)> batch, float lr, float momentum)
    {
        int nl = W.Length;
        var gW = new Tensor[nl];
        var gB = new Tensor[nl];
        for (int l = 0; l < nl; l++) { gW[l] = Tensor.Zeros(W[l].Shape); gB[l] = Tensor.Zeros(B[l].Shape); }
        double loss = 0;

        foreach (var (x, y) in batch)
        {
            // forward, keeping activations
            var acts = new List<float[]> { x };
            var zs = new List<float[]>();
            var a = x;
            for (int l = 0; l < nl; l++)
            {
                int @in = Sizes[l], @out = Sizes[l + 1];
                var z = new float[@out];
                for (int o = 0; o < @out; o++)
                {
                    float s = B[l].Data[o];
                    int baseI = o * @in;
                    var wRow = W[l].Data;
                    for (int i = 0; i < @in; i++) s += wRow[baseI + i] * a[i];
                    z[o] = s;
                }
                zs.Add(z);
                if (l < nl - 1)
                {
                    a = new float[@out];
                    for (int o = 0; o < @out; o++) a[o] = z[o] > 0 ? z[o] : 0;
                }
                else if (SoftmaxOutput)
                {
                    a = new float[@out];
                    float max = float.NegativeInfinity;
                    foreach (var v in z) max = MathF.Max(max, v);
                    float sum = 0;
                    for (int o = 0; o < @out; o++) { a[o] = MathF.Exp(z[o] - max); sum += a[o]; }
                    for (int o = 0; o < @out; o++) a[o] /= sum;
                }
                else a = z;
                acts.Add(a);
            }
            for (int c = 0; c < y.Length; c++)
            {
                float p = SoftmaxOutput ? a[c] : a[c];
                loss += SoftmaxOutput
                    ? -Math.Log(Math.Max(p, 1e-12)) * y[c]
                    : (a[c] - y[c]) * (a[c] - y[c]);
            }

            // backward
            var delta = new float[a.Length];
            for (int c = 0; c < a.Length; c++)
                delta[c] = SoftmaxOutput ? a[c] - y[c] : (a[c] - y[c]);
            for (int l = nl - 1; l >= 0; l--)
            {
                var aPrev = acts[l];
                int @in = Sizes[l], @out = Sizes[l + 1];
                for (int o = 0; o < @out; o++)
                {
                    gB[l].Data[o] += delta[o];
                    int baseI = o * @in;
                    for (int i = 0; i < @in; i++)
                        gW[l].Data[baseI + i] += delta[o] * aPrev[i];
                }
                if (l > 0)
                {
                    var dPrev = new float[@in];
                    for (int i = 0; i < @in; i++)
                    {
                        float s = 0;
                        for (int o = 0; o < @out; o++) s += W[l].Data[o * @in + i] * delta[o];
                        dPrev[i] = zs[l - 1][i] > 0 ? s : 0;   // through ReLU
                    }
                    delta = dPrev;
                }
            }
        }

        // SGD with momentum (velocity stored per parameter)
        float scale = lr / Math.Max(1, batch.Count);
        for (int l = 0; l < nl; l++)
        {
            var wV = _velW[l]; var bV = _velB[l];
            for (int i = 0; i < W[l].Data.Length; i++)
            {
                wV[i] = momentum * wV[i] - scale * (float)gW[l].Data[i];
                W[l].Data[i] += wV[i];
            }
            for (int i = 0; i < B[l].Data.Length; i++)
            {
                bV[i] = momentum * bV[i] - scale * (float)gB[l].Data[i];
                B[l].Data[i] += bV[i];
            }
        }
        return (float)(loss / Math.Max(1, batch.Count));
    }

    private void EnsureVelocity()
    {
        if (_velW.Length == W.Length) return;
        _velW = W.Select(w => new float[w.Data.Length]).ToArray();
        _velB = B.Select(b => new float[b.Data.Length]).ToArray();
    }

    /// <summary>Classification accuracy (argmax) — SoftmaxOutput models only.</summary>
    public double Accuracy(List<(float[] X, int Label)> data)
    {
        int correct = 0;
        foreach (var (x, label) in data)
        {
            var p = Forward(x);
            int best = 0;
            for (int i = 1; i < p.Length; i++) if (p[i] > p[best]) best = i;
            if (best == label) correct++;
        }
        return (double)correct / Math.Max(1, data.Count);
    }

    public double MeanSquaredError(List<(float[] X, float[] Y)> data)
    {
        double sum = 0;
        foreach (var (x, y) in data)
        {
            var p = Forward(x);
            for (int i = 0; i < y.Length; i++) sum += (p[i] - y[i]) * (p[i] - y[i]);
        }
        return sum / Math.Max(1, data.Count);
    }

    /// <summary>Replaces the weights with dequantized copies (for "train → quantize →
    /// evaluate" experiments).</summary>
    public void LoadParameters(IReadOnlyList<(string Name, Tensor T)> parameters)
    {
        foreach (var (name, t) in parameters)
        {
            var parts = name.Split('.');
            int l = int.Parse(parts[0][2..]);
            if (parts[1] == "weight") W[l] = t.Clone();
            else B[l] = t.Clone();
        }
    }
}

/// <summary>Deterministic toy datasets for the quantization experiments.</summary>
public static class ToyData
{
    /// <summary>2-D spiral classification, k classes.</summary>
    public static (List<(float[] X, int Label)> Train, List<(float[] X, int Label)> Test) Spiral(
        int classes = 3, int perClass = 120, float noise = 0.18f, int seed = 7)
    {
        var rng = new Random(seed);
        var train = new List<(float[], int)>();
        var test = new List<(float[], int)>();
        for (int c = 0; c < classes; c++)
        {
            for (int i = 0; i < perClass; i++)
            {
                float r = i / (float)perClass * 2.2f + 0.15f;
                float t = (float)(c * 2 * Math.PI / classes) + i / (float)perClass * 3.2f
                          + (float)(rng.NextDouble() - 0.5) * noise;
                var x = new[] { r * MathF.Sin(t), r * MathF.Cos(t) };
                (i % 5 == 0 ? test : train).Add((x, c));
            }
        }
        return (train, test);
    }

    /// <summary>Noisy sine regression y = sin(2πx) on [0,1].</summary>
    public static (List<(float[] X, float[] Y)> Train, List<(float[] X, float[] Y)> Test) Sine(
        int n = 160, float noise = 0.05f, int seed = 11)
    {
        var rng = new Random(seed);
        var train = new List<(float[], float[])>();
        var test = new List<(float[], float[])>();
        for (int i = 0; i < n; i++)
        {
            float x = i / (float)n + 0.5f / n;
            float y = MathF.Sin(2 * MathF.PI * x) + (float)(rng.NextDouble() - 0.5) * 2 * noise;
            (i % 5 == 0 ? test : train).Add((new[] { x }, new[] { y }));
        }
        return (train, test);
    }
}
