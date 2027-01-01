using QuantaNet.Core;

namespace QuantaNet.Model;

/// <summary>Configuration of the tiny GPT-2-style transformer.</summary>
public sealed record TransformerConfig(
    int VocabSize, int Dim = 48, int Heads = 3, int Layers = 1, int Context = 16, int Ffn = 96)
{
    public float LnEps = 1e-5f;
}

/// <summary>
/// A trainable GPT-2-architecture transformer: token + learned absolute position
/// embeddings, pre-LayerNorm blocks with the tanh-GELU FFN (the exact GELU variant
/// llama.cpp evaluates for gpt2 models), causal multi-head attention with the
/// fused Q/K/V projection GPT-2 uses, weight-tied output head. Its exported tensor
/// names and shapes follow llama.cpp's gpt2 loader (token_embd, position_embd,
/// blk.N.attn_norm, blk.N.attn_qkv, blk.N.attn_output, blk.N.ffn_up, blk.N.ffn_down,
/// output_norm) so a trained instance exports to a GGUF llama.cpp can actually run.
/// Manual backprop (embeddings → LN → attention → GELU FFN → tying), SGD momentum
/// with global-norm gradient clipping, fully deterministic.
/// </summary>
public sealed class TinyTransformer
{
    public TransformerConfig Cfg { get; }
    public string Name { get; set; } = "quantanet-tiny";

    public Tensor Wte;      // [V, D]
    public Tensor Wpe;      // [C, D]
    public Tensor[] Ln1G, Ln1B, Wqkv, Bqkv, Wo, Bo, Ln2G, Ln2B, W1, B1, W2, B2;
    public Tensor LnFG, LnFB;

    private readonly float[] _velWte, _velWpe, _velLnFG, _velLnFB;
    private readonly float[][] _vLn1G, _vLn1B, _vWqkv, _vBqkv, _vWo, _vBo, _vLn2G, _vLn2B, _vW1, _vB1, _vW2, _vB2;

    public TinyTransformer(TransformerConfig cfg, int seed = 42)
    {
        Cfg = cfg;
        var rng = new Random(seed);
        Wte = Tensor.RandomNormal(rng, 0.02f, cfg.VocabSize, cfg.Dim);
        Wpe = Tensor.RandomNormal(rng, 0.01f, cfg.Context, cfg.Dim);
        int L = cfg.Layers, D = cfg.Dim, F = cfg.Ffn, D3 = 3 * cfg.Dim;
        Ln1G = InitOnes(L, D); Ln1B = InitZeros(L, D);
        Wqkv = InitRand(rng, L, D3, D, 0.02f); Bqkv = InitZeros(L, D3);
        Wo = InitRand(rng, L, D, D, 0.02f); Bo = InitZeros(L, D);
        Ln2G = InitOnes(L, D); Ln2B = InitZeros(L, D);
        W1 = InitRand(rng, L, F, D, 0.02f); B1 = InitZeros(L, F);
        W2 = InitRand(rng, L, D, F, 0.02f); B2 = InitZeros(L, D);
        LnFG = new Tensor(Ones(D), D); LnFB = new Tensor(Zeros(D), D);
        _velWte = new float[Wte.Data.Length]; _velWpe = new float[Wpe.Data.Length];
        _velLnFG = new float[D]; _velLnFB = new float[D];
        _vLn1G = Vel(Ln1G); _vLn1B = Vel(Ln1B); _vWqkv = Vel(Wqkv); _vBqkv = Vel(Bqkv);
        _vWo = Vel(Wo); _vBo = Vel(Bo); _vLn2G = Vel(Ln2G); _vLn2B = Vel(Ln2B);
        _vW1 = Vel(W1); _vB1 = Vel(B1); _vW2 = Vel(W2); _vB2 = Vel(B2);
    }

    private static float[] Zeros(int n) => new float[n];
    private static float[] Ones(int n) { var a = new float[n]; Array.Fill(a, 1f); return a; }
    private static Tensor[] InitZeros(int L, int n) { var t = new Tensor[L]; for (int i = 0; i < L; i++) t[i] = new Tensor(Zeros(n), n); return t; }
    private static Tensor[] InitOnes(int L, int n) { var t = new Tensor[L]; for (int i = 0; i < L; i++) t[i] = new Tensor(Ones(n), n); return t; }
    private static Tensor[] InitRand(Random rng, int L, int rows, int cols, float sigma)
    {
        var t = new Tensor[L];
        for (int i = 0; i < L; i++) t[i] = Tensor.RandomNormal(rng, sigma, rows, cols);
        return t;
    }
    private static float[][] Vel(Tensor[] ts) => ts.Select(t => new float[t.Data.Length]).ToArray();

    // ---- forward ------------------------------------------------------------

    public sealed class ForwardCache
    {
        public int T;
        public float[] X0 = Array.Empty<float>();     // [T,D]
        public float[][] XPre = Array.Empty<float[]>();  // per layer: block input x (pre-LN1)
        public float[][] HPre = Array.Empty<float[]>();  // per layer: h = x + att (pre-LN2)
        public float[][] N1 = Array.Empty<float[]>(); // per layer [T,D]
        public float[][] Qkv = Array.Empty<float[]>();// per layer [T,3D]
        public float[][] Att = Array.Empty<float[]>();// per layer [T,D] (attention output, pre-residual)
        public float[][] H = Array.Empty<float[]>();  // per layer [T,D] (x + att)
        public float[][] N2 = Array.Empty<float[]>(); // per layer [T,D]
        public float[][] Z1 = Array.Empty<float[]>(); // per layer [T,F] gelu input
        public float[][] G1 = Array.Empty<float[]>(); // per layer [T,F] gelu output
        public float[][] Ff = Array.Empty<float[]>(); // per layer [T,D] (ffn output, pre-residual)
        public float[] Nf = Array.Empty<float>();      // [T,D] final LN input = block output (for LN backward)
        public float[] NfPost = Array.Empty<float>();  // [T,D] final LN OUTPUT (feeds the tied head)
        public float[] Probs = Array.Empty<float>();  // [T,V]
    }

    /// <summary>Runs the model over a token window and caches activations for backprop.</summary>
    public ForwardCache Forward(int[] tokens)
    {
        int D = Cfg.Dim, T = tokens.Length, V = Cfg.VocabSize, F = Cfg.Ffn, D3 = 3 * D;
        var c = new ForwardCache { T = T };
        var x0 = new float[T * D];
        for (int t = 0; t < T; t++)
            for (int d = 0; d < D; d++)
                x0[t * D + d] = Wte.Data[tokens[t] * D + d] + Wpe.Data[t * D + d];
        c.X0 = x0;

        int L = Cfg.Layers;
        c.N1 = new float[L][]; c.Qkv = new float[L][]; c.Att = new float[L][];
        c.H = new float[L][]; c.N2 = new float[L][]; c.Z1 = new float[L][]; c.G1 = new float[L][]; c.Ff = new float[L][];
        c.XPre = new float[L][]; c.HPre = new float[L][];

        float[] x = (float[])x0.Clone();
        for (int l = 0; l < L; l++)
        {
            c.XPre[l] = (float[])x.Clone();              // pre-LN1 input — needed by the LN1 backward
            var n1 = LayerNorm(x, Ln1G[l].Data, Ln1B[l].Data, T, D);
            c.N1[l] = n1;                                // post-LN value — what the QKV matmul consumes
            var qkv = MatMulNT(n1, Wqkv[l].Data, T, D, D3);
            AddBias(qkv, Bqkv[l].Data);
            c.Qkv[l] = qkv;
            var att = AttentionCore(qkv, T, D);
            c.Att[l] = att;
            var h = new float[T * D];
            for (int i = 0; i < h.Length; i++) h[i] = x[i] + att[i];
            c.H[l] = h;
            c.HPre[l] = (float[])h.Clone();              // pre-LN2 input — needed by the LN2 backward
            var n2 = LayerNorm(h, Ln2G[l].Data, Ln2B[l].Data, T, D);
            c.N2[l] = n2;                                // post-LN value — what the FFN matmul consumes
            var z1 = MatMulNT(n2, W1[l].Data, T, D, F);
            AddBias(z1, B1[l].Data);
            c.Z1[l] = z1;
            var g1 = new float[T * F];
            for (int i = 0; i < g1.Length; i++) g1[i] = Gelu(z1[i]);
            c.G1[l] = g1;
            var ff = MatMulNT(g1, W2[l].Data, T, F, D);
            AddBias(ff, B2[l].Data);
            c.Ff[l] = ff;
            var o = new float[T * D];
            for (int i = 0; i < o.Length; i++) o[i] = h[i] + ff[i];
            x = o;
        }
        c.Nf = x;                                            // final-LN input (kept for backward)
        var nf = LayerNorm(x, LnFG.Data, LnFB.Data, T, D, Cfg.LnEps);
        c.NfPost = nf;
        var logits = MatMulNT(nf, Wte.Data, T, D, V);        // weight-tied output head
        var probs = new float[T * V];
        for (int t = 0; t < T; t++)
        {
            float max = float.NegativeInfinity;
            for (int v = 0; v < V; v++) max = MathF.Max(max, logits[t * V + v]);
            float sum = 0;
            for (int v = 0; v < V; v++) { probs[t * V + v] = MathF.Exp(logits[t * V + v] - max); sum += probs[t * V + v]; }
            for (int v = 0; v < V; v++) probs[t * V + v] /= sum;
        }
        c.Probs = probs;
        return c;
    }

    /// <summary>Mean gradients for one batch (already averaged per token) — exposed
    /// for gradient checks and custom optimizers.</summary>
    public sealed record TransformerGradients(
        float[] GWte, float[] GWpe, float[] GLnFG, float[] GLnFB,
        Tensor[] GLn1G, Tensor[] GLn1B, Tensor[] GWqkv, Tensor[] GBqkv,
        Tensor[] GWo, Tensor[] GBo, Tensor[] GLn2G, Tensor[] GLn2B,
        Tensor[] GW1, Tensor[] GB1, Tensor[] GW2, Tensor[] GB2);

    /// <summary>Computes the mean cross-entropy gradients over a batch of
    /// (input window, target window) pairs.</summary>
    public TransformerGradients ComputeGradients(IReadOnlyList<(int[] Input, int[] Target)> batch, out float meanLoss)
    {
        int D = Cfg.Dim, V = Cfg.VocabSize, F = Cfg.Ffn, D3 = 3 * D, L = Cfg.Layers;

        var gWte = new float[Wte.Data.Length]; var gWpe = new float[Wpe.Data.Length];
        var gLnFG = new float[D]; var gLnFB = new float[D];
        var gLn1G = ZeroLayers(L, D); var gLn1B = ZeroLayers(L, D);
        var gWqkv = ZeroLayers(L, D3, D); var gBqkv = ZeroLayers(L, D3);
        var gWo = ZeroLayers(L, D, D); var gBo = ZeroLayers(L, D);
        var gLn2G = ZeroLayers(L, D); var gLn2B = ZeroLayers(L, D);
        var gW1 = ZeroLayers(L, F, D); var gB1 = ZeroLayers(L, F);
        var gW2 = ZeroLayers(L, D, F); var gB2 = ZeroLayers(L, D);

        double loss = 0;
        long tokenCount = 0;
        foreach (var (input, target) in batch)
        {
            var c = Forward(input);
            int T = input.Length;
            tokenCount += T;
            var dLogits = new float[T * V];
            for (int t = 0; t < T; t++)
            {
                int y = target[t];
                loss += -Math.Log(Math.Max(c.Probs[t * V + y], 1e-12));
                // no per-token division here — ComputeGradients averages by tokenCount at the end
                for (int v = 0; v < V; v++)
                    dLogits[t * V + v] = (c.Probs[t * V + v] - (v == y ? 1f : 0f));
            }

            // logits = nf · Wte^T  →  dNf = dLogits · Wte ;  gWte += dLogits^T · nf
            var dNf = new float[T * D];
            for (int t = 0; t < T; t++)
                for (int v = 0; v < V; v++)
                {
                    float dl = dLogits[t * V + v];
                    if (dl == 0) continue;
                    for (int d = 0; d < D; d++)
                    {
                        dNf[t * D + d] += dl * Wte.Data[v * D + d];
                        gWte[v * D + d] += dl * c.NfPost[t * D + d];   // the head sees the POST-LN state
                    }
                }

            // final LN: dO is the gradient w.r.t. the last block output
            var dO = LnBackward(c.Nf, LnFG.Data, LnFB.Data, dNf, gLnFG, gLnFB, T, D, Cfg.LnEps);
            var dX = (float[])dO.Clone();

            for (int l = L - 1; l >= 0; l--)
            {
                // o = h + ff → the same gradient feeds the identity branch (dH) and the FFN branch
                var dH = (float[])dX.Clone();

                // ff = g1 · W2^T + B2, g1 = gelu(z1), z1 = n2 · W1^T + B1, n2 = LN(h)
                var dG1 = MatMulTT(dX, W2[l].Data, T, D, F);          // dG1 = dX · W2  ([T,D]·[D,F])
                for (int t = 0; t < T; t++)
                    for (int dI = 0; dI < D; dI++)
                    {
                        float dxv = dX[t * D + dI];
                        if (dxv == 0) continue;
                        for (int f = 0; f < F; f++)
                            gW2[l].Data[dI * F + f] += dxv * c.G1[l][t * F + f];
                    }
                AddBiasGrad(gB2[l].Data, dX);
                var dZ1 = new float[T * F];
                for (int i = 0; i < dZ1.Length; i++)
                    dZ1[i] = dG1[i] * GeluPrime(c.Z1[l][i]);
                for (int t = 0; t < T; t++)
                    for (int f = 0; f < F; f++)
                    {
                        float dz = dZ1[t * F + f];
                        if (dz == 0) continue;
                        for (int d = 0; d < D; d++)
                            gW1[l].Data[f * D + d] += dz * c.N2[l][t * D + d];
                    }
                AddBiasGrad(gB1[l].Data, dZ1);
                var dN2 = MatMulTT(dZ1, W1[l].Data, T, F, D);          // dN2 = dZ1 · W1 ([T,F]·[F,D])
                var dHLn = LnBackward(c.HPre[l], Ln2G[l].Data, Ln2B[l].Data, dN2, gLn2G[l].Data, gLn2B[l].Data, T, D, Cfg.LnEps);
                for (int i = 0; i < dH.Length; i++) dH[i] += dHLn[i];  // h = x + att AND h feeds LN2

                // attention branch: att = Attn(qkv(n1))
                var dQkv = AttentionBackward(c.Qkv[l], dH, T, D);
                var dN1 = new float[T * D];
                for (int t = 0; t < T; t++)
                    for (int o3 = 0; o3 < D3; o3++)
                    {
                        float dq = dQkv[t * D3 + o3];
                        if (dq == 0) continue;
                        gBqkv[l].Data[o3] += dq;
                        for (int d = 0; d < D; d++)
                        {
                            dN1[t * D + d] += dq * Wqkv[l].Data[o3 * D + d];
                            gWqkv[l].Data[o3 * D + d] += dq * c.N1[l][t * D + d];
                        }
                    }
                var dXLn = LnBackward(c.XPre[l], Ln1G[l].Data, Ln1B[l].Data, dN1, gLn1G[l].Data, gLn1B[l].Data, T, D, Cfg.LnEps);
                // x = block input: through h = x + att identity (dH) and through LN1+attention (dXLn)
                for (int i = 0; i < dX.Length; i++) dX[i] = dH[i] + dXLn[i];
            }

            // embeddings: x0[t] = Wte[tok] + Wpe[t]
            for (int t = 0; t < T; t++)
            {
                int tok = input[t];
                int baseI = t * D;
                for (int d = 0; d < D; d++)
                {
                    gWte[tok * D + d] += dX[baseI + d];
                    gWpe[baseI + d] += dX[baseI + d];
                }
            }
        }

        // average over tokens
        float invB = 1f / Math.Max(1, tokenCount);
        foreach (var arr in new[] { gWte, gWpe, gLnFG, gLnFB })
            for (int i = 0; i < arr.Length; i++) arr[i] *= invB;
        foreach (var layer in new[] { gLn1G, gLn1B, gWqkv, gBqkv, gWo, gBo, gLn2G, gLn2B, gW1, gB1, gW2, gB2 })
            foreach (var t in layer)
                for (int i = 0; i < t.Data.Length; i++) t.Data[i] *= invB;

        meanLoss = (float)(loss / Math.Max(1, tokenCount));
        return new TransformerGradients(gWte, gWpe, gLnFG, gLnFB, gLn1G, gLn1B, gWqkv, gBqkv,
            gWo, gBo, gLn2G, gLn2B, gW1, gB1, gW2, gB2);
    }

    /// <summary>One SGD step with momentum and global-norm gradient clipping.
    /// Returns the mean cross-entropy per token.</summary>
    public float TrainStep(List<(int[] Input, int[] Target)> batch, float lr, float momentum)
    {
        var g = ComputeGradients(batch, out var meanLoss);
        ApplyUpdate(g, lr, momentum);
        return meanLoss;
    }

    private void ApplyUpdate(TransformerGradients grads, float lr, float momentum)
    {
        var gWte = grads.GWte; var gWpe = grads.GWpe; var gLnFG = grads.GLnFG; var gLnFB = grads.GLnFB;
        var gLn1G = grads.GLn1G; var gLn1B = grads.GLn1B; var gWqkv = grads.GWqkv; var gBqkv = grads.GBqkv;
        var gWo = grads.GWo; var gBo = grads.GBo; var gLn2G = grads.GLn2G; var gLn2B = grads.GLn2B;
        var gW1 = grads.GW1; var gB1 = grads.GB1; var gW2 = grads.GW2; var gB2 = grads.GB2;
        var all = new List<float[]> { gWte, gWpe, gLnFG, gLnFB };
        foreach (var t in gLn1G) all.Add(t.Data);
        foreach (var t in gLn1B) all.Add(t.Data);
        foreach (var t in gWqkv) all.Add(t.Data);
        foreach (var t in gBqkv) all.Add(t.Data);
        foreach (var t in gWo) all.Add(t.Data);
        foreach (var t in gBo) all.Add(t.Data);
        foreach (var t in gLn2G) all.Add(t.Data);
        foreach (var t in gLn2B) all.Add(t.Data);
        foreach (var t in gW1) all.Add(t.Data);
        foreach (var t in gB1) all.Add(t.Data);
        foreach (var t in gW2) all.Add(t.Data);
        foreach (var t in gB2) all.Add(t.Data);

        // clip the (already per-token-averaged) gradient norm
        double norm2 = 0;
        foreach (var g in all)
            for (int i = 0; i < g.Length; i++) norm2 += (double)g[i] * g[i];
        double norm = Math.Sqrt(norm2);
        float clip = norm > 1.0 ? (float)(1.0 / norm) : 1f;
        float scale = lr * clip;

        void Update(float[] p, float[] vel, float[] g)
        {
            for (int i = 0; i < p.Length; i++)
            {
                vel[i] = momentum * vel[i] - scale * g[i];
                p[i] += vel[i];
            }
        }
        Update(Wte.Data, _velWte, gWte);
        Update(Wpe.Data, _velWpe, gWpe);
        Update(LnFG.Data, _velLnFG, gLnFG);
        Update(LnFB.Data, _velLnFB, gLnFB);
        UpdateLayers(Ln1G, _vLn1G, gLn1G, Update);
        UpdateLayers(Ln1B, _vLn1B, gLn1B, Update);
        UpdateLayers(Wqkv, _vWqkv, gWqkv, Update);
        UpdateLayers(Bqkv, _vBqkv, gBqkv, Update);
        UpdateLayers(Wo, _vWo, gWo, Update);
        UpdateLayers(Bo, _vBo, gBo, Update);
        UpdateLayers(Ln2G, _vLn2G, gLn2G, Update);
        UpdateLayers(Ln2B, _vLn2B, gLn2B, Update);
        UpdateLayers(W1, _vW1, gW1, Update);
        UpdateLayers(B1, _vB1, gB1, Update);
        UpdateLayers(W2, _vW2, gW2, Update);
        UpdateLayers(B2, _vB2, gB2, Update);
    }

    private static void UpdateLayers(Tensor[] ps, float[][] vels, Tensor[] grads, Action<float[], float[], float[]> update)
    {
        for (int l = 0; l < ps.Length; l++) update(ps[l].Data, vels[l], grads[l].Data);
    }

    private static Tensor[] ZeroLayers(int L, params int[] shape)
    {
        long total = 1; foreach (var s in shape) total *= s;
        var t = new Tensor[L];
        for (int i = 0; i < L; i++) t[i] = new Tensor(new float[total], shape.ToArray());
        return t;
    }

    // ---- primitive ops --------------------------------------------------------

    private static float[] MatMulNT(float[] a, float[] w, int t, int k, int n)
    {
        // returns a·W^T : a [t,k], w [n,k] → [t,n]
        var y = new float[t * n];
        for (int i = 0; i < t; i++)
            for (int o = 0; o < n; o++)
            {
                float s = 0;
                int baseA = i * k, baseW = o * k;
                for (int p = 0; p < k; p++) s += a[baseA + p] * w[baseW + p];
                y[i * n + o] = s;
            }
        return y;
    }

    /// <summary>y = a · W where a is [t,k] and W is stored [k,n] row-major → [t,n].</summary>
    private static float[] MatMulTT(float[] a, float[] w, int t, int k, int n)
    {
        var y = new float[t * n];
        for (int i = 0; i < t; i++)
            for (int p = 0; p < k; p++)
            {
                float av = a[i * k + p];
                if (av == 0) continue;
                int baseW = p * n;
                for (int o = 0; o < n; o++) y[i * n + o] += av * w[baseW + o];
            }
        return y;
    }

    private static void AddBias(float[] x, float[] b)
    {
        int cols = b.Length;
        for (int i = 0; i < x.Length; i++) x[i] += b[i % cols];
    }

    private static void AddBiasGrad(float[] gb, float[] dx)
    {
        int cols = gb.Length, t = dx.Length / cols;
        for (int i = 0; i < t; i++)
            for (int c = 0; c < cols; c++) gb[c] += dx[i * cols + c];
    }

    internal static float Gelu(float z)
    {
        const float c = 0.7978845608f; // sqrt(2/π)
        float u = c * (z + 0.044715f * z * z * z);
        return 0.5f * z * (1 + MathF.Tanh(u));
    }

    internal static float GeluPrime(float z)
    {
        const float c = 0.7978845608f;
        float u = c * (z + 0.044715f * z * z * z);
        float th = MathF.Tanh(u);
        float sech2 = 1 - th * th;
        return 0.5f * (1 + th) + 0.5f * z * sech2 * c * (1 + 3 * 0.044715f * z * z);
    }

    private static float[] LayerNorm(float[] x, float[] g, float[] b, int t, int d, float eps = 1e-5f)
    {
        var y = new float[t * d];
        for (int i = 0; i < t; i++)
        {
            float mean = 0;
            for (int j = 0; j < d; j++) mean += x[i * d + j];
            mean /= d;
            float var = 0;
            for (int j = 0; j < d; j++) { float dv = x[i * d + j] - mean; var += dv * dv; }
            var /= d;
            float inv = 1f / MathF.Sqrt(var + eps);
            for (int j = 0; j < d; j++)
                y[i * d + j] = (x[i * d + j] - mean) * inv * g[j] + b[j];
        }
        return y;
    }

    /// <summary>LayerNorm backward: returns dx, accumulates dg/db.</summary>
    private static float[] LnBackward(float[] x, float[] g, float[] b, float[] dy,
        float[] dg, float[] db, int t, int d, float eps)
    {
        _ = b;
        var dx = new float[t * d];
        for (int i = 0; i < t; i++)
        {
            float mean = 0;
            for (int j = 0; j < d; j++) mean += x[i * d + j];
            mean /= d;
            float var = 0;
            for (int j = 0; j < d; j++) { float dv = x[i * d + j] - mean; var += dv * dv; }
            var /= d;
            float inv = 1f / MathF.Sqrt(var + eps);
            float meanDxhat = 0, meanDxhatXhat = 0;
            for (int j = 0; j < d; j++)
            {
                float xh = (x[i * d + j] - mean) * inv;
                float dxhat = dy[i * d + j] * g[j];
                meanDxhat += dxhat;
                meanDxhatXhat += dxhat * xh;
                dg[j] += dy[i * d + j] * xh;
                db[j] += dy[i * d + j];
            }
            meanDxhat /= d;
            meanDxhatXhat /= d;
            for (int j = 0; j < d; j++)
            {
                float xh = (x[i * d + j] - mean) * inv;
                dx[i * d + j] = (dy[i * d + j] * g[j] - meanDxhat - xh * meanDxhatXhat) * inv;
            }
        }
        return dx;
    }

    /// <summary>Causal multi-head attention from the fused QKV [T, 3D].</summary>
    private float[] AttentionCore(float[] qkv, int t, int d)
    {
        int heads = Cfg.Heads;
        int hd = d / heads;
        var q = new float[t * d]; var k = new float[t * d]; var v = new float[t * d];
        int d3 = 3 * d;
        for (int i = 0; i < t; i++)
            for (int j = 0; j < d; j++)
            {
                q[i * d + j] = qkv[i * d3 + j];
                k[i * d + j] = qkv[i * d3 + d + j];
                v[i * d + j] = qkv[i * d3 + 2 * d + j];
            }
        var outBuf = new float[t * d];
        float scale = 1f / MathF.Sqrt(hd);
        var sBuf = new float[t];
        for (int h = 0; h < heads; h++)
        {
            for (int i = 0; i < t; i++)
            {
                var s = sBuf.AsSpan(0, i + 1);
                float max = float.NegativeInfinity;
                for (int u = 0; u <= i; u++)
                {
                    float dot = 0;
                    int qb = i * d + h * hd, kb = u * d + h * hd;
                    for (int e = 0; e < hd; e++) dot += q[qb + e] * k[kb + e];
                    dot *= scale;
                    s[u] = dot;
                    max = MathF.Max(max, dot);
                }
                float sum = 0;
                for (int u = 0; u <= i; u++) { s[u] = MathF.Exp(s[u] - max); sum += s[u]; }
                int ob = i * d + h * hd;
                for (int u = 0; u <= i; u++)
                {
                    float p = s[u] / sum;
                    int vb = u * d + h * hd;
                    for (int e = 0; e < hd; e++) outBuf[ob + e] += p * v[vb + e];
                }
            }
        }
        return outBuf;
    }

    /// <summary>Attention backward: given dAtt [T,D], returns dQkv [T,3D].</summary>
    private float[] AttentionBackward(float[] qkv, float[] dAtt, int t, int d)
    {
        int heads = Cfg.Heads;
        int hd = d / heads;
        var q = new float[t * d]; var k = new float[t * d]; var v = new float[t * d];
        int d3 = 3 * d;
        for (int i = 0; i < t; i++)
            for (int j = 0; j < d; j++)
            {
                q[i * d + j] = qkv[i * d3 + j];
                k[i * d + j] = qkv[i * d3 + d + j];
                v[i * d + j] = qkv[i * d3 + 2 * d + j];
            }
        var dq = new float[t * d]; var dk = new float[t * d]; var dv = new float[t * d];
        float scale = 1f / MathF.Sqrt(hd);
        var sBuf = new float[t];
        var dpBuf = new float[t];
        for (int h = 0; h < heads; h++)
        {
            for (int i = 0; i < t; i++)
            {
                var s = sBuf.AsSpan(0, i + 1);
                float max = float.NegativeInfinity;
                for (int u = 0; u <= i; u++)
                {
                    float dot = 0;
                    for (int e = 0; e < hd; e++) dot += q[i * d + h * hd + e] * k[u * d + h * hd + e];
                    dot *= scale;
                    s[u] = dot;
                    max = MathF.Max(max, dot);
                }
                float sum = 0;
                for (int u = 0; u <= i; u++) { s[u] = MathF.Exp(s[u] - max); sum += s[u]; }
                for (int u = 0; u <= i; u++) s[u] /= sum;

                // dp[t,u] = dAtt[t]·v[u] ; dp[u] for dv
                float sumDpP = 0;
                var dp = dpBuf.AsSpan(0, i + 1);
                for (int u = 0; u <= i; u++)
                {
                    float dot = 0;
                    for (int e = 0; e < hd; e++) dot += dAtt[i * d + h * hd + e] * v[u * d + h * hd + e];
                    dp[u] = dot;
                    sumDpP += dp[u] * s[u];
                }
                for (int u = 0; u <= i; u++)
                {
                    float ds = s[u] * (dp[u] - sumDpP) * scale;
                    for (int e = 0; e < hd; e++)
                    {
                        dq[i * d + h * hd + e] += ds * k[u * d + h * hd + e];
                        dk[u * d + h * hd + e] += ds * q[i * d + h * hd + e];
                        dv[u * d + h * hd + e] += s[u] * dAtt[i * d + h * hd + e];
                    }
                }
            }
        }
        var dQkv = new float[t * d3];
        for (int i = 0; i < t; i++)
            for (int j = 0; j < d; j++)
            {
                dQkv[i * d3 + j] = dq[i * d + j];
                dQkv[i * d3 + d + j] = dk[i * d + j];
                dQkv[i * d3 + 2 * d + j] = dv[i * d + j];
            }
        return dQkv;
    }

    /// <summary>Test hook: exposes the attention backward for external gradient checks.</summary>
    public float[] AttentionBackwardTest(float[] qkv, float[] dAtt, int t, int d)
        => AttentionBackward(qkv, dAtt, t, d);

    /// <summary>Greedy/temperature sampling continuation (for the demo).</summary>
    public int[] Sample(int[] prompt, int maxNewTokens, float temperature = 0.8f, int seed = 1234)
    {
        var rng = new Random(seed);
        var tokens = new List<int>(prompt);
        for (int step = 0; step < maxNewTokens; step++)
        {
            int start = Math.Max(0, tokens.Count - Cfg.Context);
            var window = tokens.Skip(start).Take(Cfg.Context).ToArray();
            var c = Forward(window);
            int last = window.Length - 1;
            int V = Cfg.VocabSize;
            var probs = new float[V];
            for (int v = 0; v < V; v++) probs[v] = MathF.Pow(c.Probs[last * V + v], 1f / MathF.Max(0.05f, temperature));
            float sum = probs.Sum();
            for (int v = 0; v < V; v++) probs[v] /= sum;
            float r = (float)rng.NextDouble();
            int pick = V - 1;
            float acc = 0;
            for (int v = 0; v < V; v++) { acc += probs[v]; if (r <= acc) { pick = v; break; } }
            tokens.Add(pick);
        }
        return tokens.ToArray();
    }

    /// <summary>All tensors under llama.cpp gpt2 names (shapes are logical, outer first).</summary>
    public List<(string Name, Tensor T)> ExportTensors()
    {
        var list = new List<(string, Tensor)>
        {
            ("token_embd.weight", Wte),
            ("position_embd.weight", Wpe),
        };
        for (int l = 0; l < Cfg.Layers; l++)
        {
            list.Add(($"blk.{l}.attn_norm.weight", Ln1G[l]));
            list.Add(($"blk.{l}.attn_norm.bias", Ln1B[l]));
            list.Add(($"blk.{l}.attn_qkv.weight", Wqkv[l]));
            list.Add(($"blk.{l}.attn_qkv.bias", Bqkv[l]));
            list.Add(($"blk.{l}.attn_output.weight", Wo[l]));
            list.Add(($"blk.{l}.attn_output.bias", Bo[l]));
            list.Add(($"blk.{l}.ffn_norm.weight", Ln2G[l]));
            list.Add(($"blk.{l}.ffn_norm.bias", Ln2B[l]));
            list.Add(($"blk.{l}.ffn_up.weight", W1[l]));
            list.Add(($"blk.{l}.ffn_up.bias", B1[l]));
            list.Add(($"blk.{l}.ffn_down.weight", W2[l]));
            list.Add(($"blk.{l}.ffn_down.bias", B2[l]));
        }
        list.Add(("output_norm.weight", LnFG));
        list.Add(("output_norm.bias", LnFB));
        return list;
    }
}
