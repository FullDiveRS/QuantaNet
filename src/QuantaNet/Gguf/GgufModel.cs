using QuantaNet.Model;

namespace QuantaNet.Gguf;

/// <summary>
/// Loads GGUF files produced by QuantaNet (the llama.cpp <c>gpt2</c> export or the
/// cognify <c>cognify.transformer.*</c> archive) back into a runnable
/// <see cref="TinyTransformer"/> + <see cref="WordTokenizer"/> — dequantizing every
/// tensor through <see cref="GgufReader"/>. This is what makes <c>quantanet run</c>
/// / <c>logits</c> possible and what the Easy facade exposes as
/// <c>Easy.LoadGguf(path)</c>: a model file becomes a live model again, no training
/// required.
/// </summary>
public sealed class GgufModel
{
    public TinyTransformer Model { get; }
    public WordTokenizer Tok { get; }
    public string Architecture { get; }
    public string SourcePath { get; }
    public GgufDiagnosticsReport Diagnostics { get; }

    internal GgufModel(TinyTransformer model, WordTokenizer tok, string arch, string path, GgufDiagnosticsReport diag)
    {
        Model = model; Tok = tok; Architecture = arch; SourcePath = path; Diagnostics = diag;
    }

    public static GgufModel Load(string path)
    {
        var reader = new GgufReader(path);
        string arch = reader.Metadata.TryGetValue("general.architecture", out var a) ? a?.ToString() ?? "" : "";
        bool cognify = arch == "cognify";
        string cfgPrefix = cognify ? "cognify.transformer." : "gpt2.";
        string tensorPrefix = cognify ? "cognify.transformer." : "";

        uint U(string key) => reader.Metadata.TryGetValue(cfgPrefix + key, out var v) && v is uint u
            ? u : throw new InvalidDataException($"GGUF is missing metadata '{cfgPrefix}{key}' (arch '{arch}').");
        var cfg = new TransformerConfig(
            VocabSize: 1,   // replaced below once the tokenizer is known
            Dim: (int)U("embedding_length"),
            Heads: (int)U("attention.head_count"),
            Layers: (int)U("block_count"),
            Context: (int)U("context_length"),
            Ffn: (int)U("feed_forward_length"));
        if (reader.Metadata.TryGetValue(cfgPrefix + "attention.layer_norm_epsilon", out var eps) && eps is float f)
            cfg.LnEps = f;

        // ---- tokenizer (ggml pieces are byte-unicode encoded; decode back to words) ----
        if (!reader.Metadata.TryGetValue("tokenizer.ggml.tokens", out var raw) || raw is not List<object> pieces)
            throw new InvalidDataException("GGUF has no tokenizer.ggml.tokens array — QuantaNet exports always embed one.");
        var words = pieces.Select(p => GgufExporters.ByteDecode(p?.ToString() ?? "")).ToList();
        var tok = WordTokenizer.FromTokenList(words);
        var modelCfg = new TransformerConfig(tok.VocabSize, cfg.Dim, cfg.Heads, cfg.Layers, cfg.Context, cfg.Ffn);
        modelCfg.LnEps = cfg.LnEps;
        var model = new TinyTransformer(modelCfg);

        // ---- tensors ----
        float[] Get(string name, params int[] shape)
        {
            string full = tensorPrefix + name;
            if (!reader.Tensors.ContainsKey(full))
                throw new InvalidDataException($"GGUF (arch '{arch}') is missing tensor '{full}'.");
            var floats = reader.ReadTensor(full);
            long expect = QuantaNet.Core.Tensor.Total(shape);
            if (floats.LongLength != expect)
                throw new InvalidDataException($"Tensor '{full}': {floats.LongLength} values but shape [{string.Join(',', shape)}] implies {expect}.");
            return floats;
        }

        int L = cfg.Layers, D = cfg.Dim, F = cfg.Ffn, D3 = 3 * D, V = tok.VocabSize;
        model.Wte = new QuantaNet.Core.Tensor(Get("token_embd.weight", V, D), V, D);
        model.Wpe = new QuantaNet.Core.Tensor(Get("position_embd.weight", cfg.Context, D), cfg.Context, D);
        model.LnFG = new QuantaNet.Core.Tensor(Get("output_norm.weight", D), D);
        model.LnFB = new QuantaNet.Core.Tensor(Get("output_norm.bias", D), D);
        for (int l = 0; l < L; l++)
        {
            model.Ln1G[l] = new QuantaNet.Core.Tensor(Get($"blk.{l}.attn_norm.weight", D), D);
            model.Ln1B[l] = new QuantaNet.Core.Tensor(Get($"blk.{l}.attn_norm.bias", D), D);
            model.Wqkv[l] = new QuantaNet.Core.Tensor(Get($"blk.{l}.attn_qkv.weight", D3, D), D3, D);
            model.Bqkv[l] = new QuantaNet.Core.Tensor(Get($"blk.{l}.attn_qkv.bias", D3), D3);
            model.Wo[l] = new QuantaNet.Core.Tensor(Get($"blk.{l}.attn_output.weight", D, D), D, D);
            model.Bo[l] = new QuantaNet.Core.Tensor(Get($"blk.{l}.attn_output.bias", D), D);
            model.Ln2G[l] = new QuantaNet.Core.Tensor(Get($"blk.{l}.ffn_norm.weight", D), D);
            model.Ln2B[l] = new QuantaNet.Core.Tensor(Get($"blk.{l}.ffn_norm.bias", D), D);
            model.W1[l] = new QuantaNet.Core.Tensor(Get($"blk.{l}.ffn_up.weight", F, D), F, D);
            model.B1[l] = new QuantaNet.Core.Tensor(Get($"blk.{l}.ffn_up.bias", F), F);
            model.W2[l] = new QuantaNet.Core.Tensor(Get($"blk.{l}.ffn_down.weight", D, F), D, F);
            model.B2[l] = new QuantaNet.Core.Tensor(Get($"blk.{l}.ffn_down.bias", D), D);
        }

        if (model.Wte.Rows != V)
            throw new InvalidDataException($"token_embd has {model.Wte.Rows} rows but the tokenizer has {V} tokens.");

        var diag = GgufDiagnostics.Inspect(path);
        string name = reader.Metadata.TryGetValue("general.name", out var n) ? n?.ToString() ?? "gguf-model" : "gguf-model";
        model.Name = name;
        return new GgufModel(model, tok, arch, path, diag);
    }

    /// <summary>Wraps an in-memory model so the Run/TopK sampling API is available to
    /// loaders beyond GGUF (the compat library's .qw container builds on this).</summary>
    public static GgufModel Wrap(TinyTransformer model, WordTokenizer tok)
        => new(model, tok, "in-memory", "(wrapped)", new GgufDiagnosticsReport { SpecValid = true });

    /// <summary>Next-token probability distribution for the current context window.</summary>
    public float[] NextProbs(IReadOnlyList<int> tokens)
    {
        int ctx = Model.Cfg.Context;
        int start = Math.Max(0, tokens.Count - ctx);
        var window = tokens.Skip(start).Take(ctx).ToArray();
        var cache = Model.Forward(window);
        int last = window.Length - 1;
        int V = Model.Cfg.VocabSize;
        var probs = new float[V];
        Array.Copy(cache.Probs, last * V, probs, 0, V);
        return probs;
    }

    public float[] NextProbs(string prompt) => NextProbs(Tok.Encode(prompt, addBos: true).ToList());

    /// <summary>Top-k next-token candidates (token, probability) for a prompt.</summary>
    public List<(string Token, int Id, float Prob)> TopK(string prompt, int k = 5)
    {
        var probs = NextProbs(prompt);
        return Enumerable.Range(0, probs.Length)
            .OrderByDescending(i => probs[i])
            .Take(Math.Max(1, k))
            .Select(i => (Tok.Tokens[i], i, probs[i]))
            .ToList();
    }

    /// <summary>Greedy/temperature/top-k sampling continuation (QuantRunner's `run`).</summary>
    public string Run(string prompt, int maxNewTokens = 16, float temperature = 0.8f, int topK = 0, int seed = 1234)
    {
        var rng = new Random(seed);
        var ids = new List<int>(Tok.Encode(prompt, addBos: true));
        for (int step = 0; step < maxNewTokens; step++)
        {
            var probs = NextProbs(ids);
            // temperature + optional top-k filter
            var candidates = Enumerable.Range(0, probs.Length).ToList();
            if (topK > 0 && topK < probs.Length)
                candidates = candidates.OrderByDescending(i => probs[i]).Take(topK).ToList();
            double t = Math.Max(0.05f, temperature);
            var weights = candidates.Select(i => Math.Pow(probs[i], 1.0 / t)).ToArray();
            double sum = weights.Sum();
            float r = (float)rng.NextDouble();
            double acc = 0;
            int pick = candidates[^1];
            for (int c = 0; c < candidates.Count; c++)
            {
                acc += weights[c] / sum;
                if (r <= acc) { pick = candidates[c]; break; }
            }
            ids.Add(pick);
            if (pick == Tok.Ids.GetValueOrDefault(WordTokenizer.Eos, -1)) break;
        }
        return Tok.Decode(ids);
    }
}
