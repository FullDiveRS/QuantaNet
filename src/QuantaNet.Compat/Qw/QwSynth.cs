using System.Buffers.Binary;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace QuantaNet.Compat.QuantRunner;

/// <summary>
/// Architecture config embedded in the .qw header — ported verbatim from QuantRunner's
/// ModelConfig (MIT, https://github.com/FullDiveRS/QauntRunner) including the
/// JsonPropertyName order, so serialized config JSON is byte-identical. QuantaNet's
/// GPT-2 family uses Arch "gpt2"; QuantRunner's engine natively runs "llama"/"moe".
/// </summary>
public sealed class QwModelConfig
{
    [JsonPropertyName("arch")] public string Arch { get; set; } = "llama";
    [JsonPropertyName("dim")] public int HiddenSize { get; set; }
    [JsonPropertyName("layers")] public int NumLayers { get; set; }
    [JsonPropertyName("heads")] public int NumHeads { get; set; }
    [JsonPropertyName("kv_heads")] public int NumKvHeads { get; set; } = -1;
    [JsonPropertyName("head_dim")] public int HeadDim { get; set; } = -1;
    [JsonPropertyName("ffn")] public long FfnDim { get; set; }
    [JsonPropertyName("vocab")] public int VocabSize { get; set; }
    [JsonPropertyName("rope_theta")] public float RopeTheta { get; set; } = 10000f;
    [JsonPropertyName("rms_eps")] public float RmsEps { get; set; } = 1e-5f;
    [JsonPropertyName("n_experts")] public int NumExperts { get; set; } = 0;
    [JsonPropertyName("n_active")] public int NumActiveExperts { get; set; } = 0;
    [JsonPropertyName("expert_ffn")] public long ExpertFfnDim { get; set; } = -1;
    [JsonPropertyName("tie_emb")] public bool TieEmbeddings { get; set; }
    [JsonPropertyName("max_ctx")] public int MaxCtx { get; set; } = 4096;
    [JsonPropertyName("source")] public string SourceDescription { get; set; } = "";
    [JsonPropertyName("extra")] public Dictionary<string, JsonElement>? Extra { get; set; }

    // ---- GLM-5.x family: per-layer attention kinds + hyper-connections + MLA/KDA dims ----

    [JsonPropertyName("attn_kinds")] public string[] AttnKinds { get; set; } = Array.Empty<string>();
    [JsonPropertyName("hc_mult")] public int HcMult { get; set; }
    [JsonPropertyName("hc_eps")] public float HcEps { get; set; } = 1e-6f;
    [JsonPropertyName("hc_sinkhorn")] public int HcSinkhornIters { get; set; } = 1;
    [JsonPropertyName("q_lora")] public int QLoraRank { get; set; }
    [JsonPropertyName("kv_lora")] public int KvLoraRank { get; set; }
    [JsonPropertyName("qk_nope")] public int QkNopeHeadDim { get; set; }
    [JsonPropertyName("qk_rope")] public int QkRopeHeadDim { get; set; }
    [JsonPropertyName("v_head_dim")] public int VHeadDim { get; set; }
    [JsonPropertyName("lin_heads")] public int LinearHeads { get; set; }
    [JsonPropertyName("lin_head_dim")] public int LinearHeadDim { get; set; }
    [JsonPropertyName("lin_conv")] public int LinearConvKernel { get; set; } = 4;
    [JsonPropertyName("lin_lower_bound")] public float LinearLowerBound { get; set; }
    [JsonPropertyName("moe_sigmoid")] public bool MoeSigmoid { get; set; }
    [JsonPropertyName("routed_scale")] public float RoutedScale { get; set; } = 1f;
    [JsonPropertyName("n_shared")] public int NumSharedExperts { get; set; }
    [JsonPropertyName("swiglu_limit")] public float SwigluLimit { get; set; }

    [JsonIgnore] public int EffectiveHeadDim => HeadDim > 0 ? HeadDim : HiddenSize / NumHeads;
    [JsonIgnore] public int EffectiveKvHeads => NumKvHeads < 0 ? NumHeads : NumKvHeads;
    [JsonIgnore] public long EffectiveExpertFfn => ExpertFfnDim > 0 ? ExpertFfnDim : FfnDim;
    [JsonIgnore] public bool IsMoe => Arch == "moe" || (NumExperts > 0 && NumActiveExperts > 0);

    public string ToJson() => JsonSerializer.Serialize(this,
        new JsonSerializerOptions { WriteIndented = true, DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull });

    public static QwModelConfig FromJson(JsonElement el) =>
        JsonSerializer.Deserialize<QwModelConfig>(el.GetRawText()) ?? new QwModelConfig();
}

/// <summary>
/// Synthetic .qw model builder — a port of QuantRunner's CLI `synthesize` path
/// (MIT, https://github.com/FullDiveRS/QauntRunner), including the seeded RNG
/// sequence, plan order, fill rules and the embedded mini-GGUF tokenizer metadata.
/// With the same arguments it produces byte-identical files to the reference engine
/// (verified in the compat selftests / external cross-check).
/// </summary>
public static class QwSynth
{
    /// <summary>QuantRunner `synthesize` defaults: dim 512, 4 layers, 8 heads, ffn 1408,
    /// vocab 1024, seed 42, q4_k; all matrix dims rounded up to 256 multiples.</summary>
    public static void Write(string output, int dim = 512, int layers = 4, int heads = 8,
        int ffn = 1408, int vocab = 1024, int experts = 0, int active = 0,
        string quant = "q4_k", int seed = 42, int? reserveMb = null)
    {
        if (experts > 0)
            throw new NotSupportedException("MoE synthesis is a QuantRunner-native shape; " +
                                            "QuantaNet synthesizes dense llama-shaped models.");
        var fmt = QwFormatEx.Parse(quant);
        if (active > experts) active = experts;
        dim = Round256(dim); ffn = Round256(ffn); vocab = Round256(vocab);
        if (dim % heads != 0)
            throw new ArgumentException("dim must be divisible by heads");

        int kv = heads;   // dense K/V in synthetic models (GQA covered by real converts)
        int headDim = dim / heads;
        var cfg = new QwModelConfig
        {
            Arch = "llama",
            HiddenSize = dim, NumLayers = layers, NumHeads = heads, NumKvHeads = kv,
            HeadDim = headDim, FfnDim = ffn, VocabSize = vocab,
            NumExperts = experts, NumActiveExperts = active, ExpertFfnDim = experts > 0 ? ffn : -1,
            MaxCtx = 2048, SourceDescription = $"synthetic(seed={seed})",
        };

        using var builder = new QwBuilder(output, ConfigWithKvs(cfg),
            reserveMb is > 0 ? (long)reserveMb * 1024 * 1024 : 0);
        var rng = new Random(seed);
        var plans = new List<(QwTensorPlan plan, float scale)>();
        void Plan(string name, long[] dims, QwFormat f, float scale)
        {
            var p = builder.Plan(name, dims, f);
            plans.Add((p, scale));
        }

        Plan("tok_emb", new long[] { vocab, dim }, QwFormat.F16, 0.02f);
        Plan("final_norm", new long[] { dim }, QwFormat.F32, 1f);
        for (int l = 0; l < layers; l++)
        {
            Plan($"l{l}.attn_norm", new long[] { dim }, QwFormat.F32, 1f);
            Plan($"l{l}.wq", new long[] { dim, dim }, fmt, 0.02f);
            Plan($"l{l}.wk", new long[] { kv * headDim, dim }, fmt, 0.02f);
            Plan($"l{l}.wv", new long[] { kv * headDim, dim }, fmt, 0.02f);
            Plan($"l{l}.wo", new long[] { dim, dim }, fmt, 0.02f);
            Plan($"l{l}.ffn_norm", new long[] { dim }, QwFormat.F32, 1f);
            Plan($"l{l}.w_gate", new long[] { ffn, dim }, fmt, 0.02f);
            Plan($"l{l}.w_up", new long[] { ffn, dim }, fmt, 0.02f);
            Plan($"l{l}.w_down", new long[] { dim, ffn }, fmt, 0.02f);
        }
        Plan("lm_head", new long[] { vocab, dim }, QwFormat.F16, 0.02f);

        builder.Commit((plan, stream) =>
        {
            var (_, scale) = plans.First(p => p.plan.Name == plan.Name);
            long n = plan.NumElements;
            var buf = new float[n];
            // the reference engine draws for EVERY element, then overwrites norms with 1f —
            // norms consume RNG draws, so the sequence matches only if we do the same
            for (int i = 0; i < n; i++) buf[i] = NextGaussian(rng) * scale;
            if (plan.Name.Contains("norm") || plan.Name.EndsWith("router"))
                for (int i = 0; i < n; i++) buf[i] = 1f;

            var bytes = new byte[plan.SizeBytes];
            if (plan.Format.IsQuantized())
            {
                QwKernels.Quantize(plan.Format, buf, bytes.AsSpan(0, bytes.Length));
            }
            else
            {
                // fp formats: emit raw little-endian
                for (int i = 0; i < n; i++)
                {
                    switch (plan.Format)
                    {
                        case QwFormat.F32:
                            BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(i * 4), buf[i]);
                            break;
                        case QwFormat.F16:
                            BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(i * 2), QwDtypes.FloatToF16(buf[i]));
                            break;
                        default:
                            BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(i * 2), QwDtypes.FloatToBf16(buf[i]));
                            break;
                    }
                }
            }
            stream.Write(bytes, 0, bytes.Length);
        });
    }

    internal static int Round256(int v) => (v + 255) / 256 * 256;

    /// <summary>QuantRunner's gaussian: u1 = 1 - NextDouble, u2 = NextDouble,
    /// sqrt(-2 ln u1) * sin(2π u2) — deterministic under System.Random(seed).</summary>
    internal static float NextGaussian(Random r)
    {
        double u1 = 1.0 - r.NextDouble(), u2 = r.NextDouble();
        return (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Sin(2.0 * Math.PI * u2));
    }

    /// <summary>ModelConfig JSON with the mini GGUF metadata (arch + tokenizer) embedded
    /// under gguf_kvs — synthesized models are self-contained: `run` reads the tokenizer
    /// from the file itself and `convert qw → gguf` carries it over verbatim.</summary>
    public static JsonElement ConfigWithKvs(QwModelConfig cfg)
    {
        var node = System.Text.Json.Nodes.JsonNode.Parse(cfg.ToJson())!.AsObject();
        node["gguf_kvs"] = System.Text.Json.Nodes.JsonNode.Parse(MiniGgufKvsJson(cfg))!;
        return JsonDocument.Parse(node.ToJsonString()).RootElement;
    }

    /// <summary>GGUF KV section (wire bytes) describing the synthetic model's architecture
    /// and the mini byte-level BPE tokenizer (256 byte chars + "he" + "ll"), embedded into
    /// the .qw header as base64. Ported verbatim (value order, token table, types).</summary>
    public static string MiniGgufKvsJson(QwModelConfig cfg)
    {
        int dim = cfg.HiddenSize, layers = cfg.NumLayers, ffn = (int)cfg.FfnDim,
            heads = cfg.NumHeads, kvHeads = cfg.EffectiveKvHeads, vocab = cfg.VocabSize;
        var bs = new List<int>();
        for (int b = '!'; b <= '~'; b++) bs.Add(b);
        for (int b = 0xA1; b <= 0xAC; b++) bs.Add(b);
        for (int b = 0xAE; b <= 0xFF; b++) bs.Add(b);
        for (int b = 0; b < 256; b++) if (!bs.Contains(b)) bs.Add(b);
        var b2c = new Dictionary<int, char>();
        int n = 0;
        foreach (int b in bs)
        {
            char c = (char)b;
            if (c < '!' || c > '~') c = (char)(256 + n++);
            b2c[b] = c;
        }

        var tokens = new string[258];
        for (int i = 0; i < 256; i++) tokens[i] = b2c[i].ToString();
        tokens[256] = "he";
        tokens[257] = "ll";
        string h = b2c['h'].ToString(), e = b2c['e'].ToString(), l = b2c['l'].ToString();
        var types = new long[258];
        types[0] = 2; types[1] = 2;                    // byte 0/1 chars marked CONTROL (specials)

        var kvs = new List<(string, int, object)>
        {
            ("general.architecture", 8, "llama"),      // 8 = String
            ("general.name", 8, "synthetic"),
            ("llama.context_length", 4, 2048u),        // 4 = U32
            ("llama.embedding_length", 4, (uint)dim),
            ("llama.block_count", 4, (uint)layers),
            ("llama.feed_forward_length", 4, (uint)ffn),
            ("llama.attention.head_count", 4, (uint)heads),
            ("llama.attention.head_count_kv", 4, (uint)kvHeads),
            ("llama.attention.layer_norm_rms_epsilon", 6, 1e-5f),   // 6 = F32
            ("llama.rope.freq_base", 6, 10000f),
            ("llama.vocab_size", 4, (uint)vocab),
            ("tokenizer.ggml.model", 8, "gpt2"),
            ("tokenizer.ggml.tokens", 9, tokens),      // 9 = Array
            ("tokenizer.ggml.merges", 9, new[] { $"{h} {e}", $"{l} {l}" }),
            ("tokenizer.ggml.token_type", 9, types),
            ("tokenizer.ggml.bos_token_id", 4, 1u),
            ("tokenizer.ggml.eos_token_id", 4, 0u),
        };

        using var ms = new MemoryStream();
        using (var bw = new BinaryWriter(ms, Encoding.UTF8, leaveOpen: true))
        {
            foreach (var (key, type, value) in kvs)
            {
                WriteGgufString(bw, key);
                bw.Write((uint)type);
                switch (type)
                {
                    case 8: WriteGgufString(bw, (string)value); break;
                    case 4: bw.Write(Convert.ToUInt32(value)); break;
                    case 6: bw.Write(Convert.ToSingle(value)); break;   // F32
                    case 9 when value is string[] a:
                        bw.Write(8u);                                   // String
                        bw.Write((ulong)a.Length);
                        foreach (var s in a) WriteGgufString(bw, s);
                        break;
                    case 9 when value is long[] a:
                        bw.Write(5u);                                   // I32
                        bw.Write((ulong)a.Length);
                        foreach (var v in a) bw.Write((int)v);
                        break;
                    default: throw new ArgumentException($"mini gguf kv {key}");
                }
            }
        }
        return JsonSerializer.Serialize(new Dictionary<string, object>
        {
            ["v"] = 3,
            ["n_kv"] = kvs.Count,
            ["b64"] = Convert.ToBase64String(ms.ToArray()),
        });
    }

    private static void WriteGgufString(BinaryWriter bw, string s)
    {
        var bytes = Encoding.UTF8.GetBytes(s);
        bw.Write((ulong)bytes.Length);
        bw.Write(bytes);
    }
}
