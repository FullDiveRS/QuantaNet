using QuantaNet.Core;
using QuantaNet.Gguf;
using QuantaNet.Model;
using QuantaNet.Quant;

namespace QuantaNet.Easy;

/// <summary>
/// The one-call facade over QuantaNet — everything the CLI does, available as plain
/// C# so a consumer needs only <c>using QuantaNet.Easy;</c>:
/// <code>
///   var llm = QuantNet.TrainLlm(steps: 300, dim: 256);          // trains in seconds
///   llm.ExportGguf("tiny.gguf", "q6_k");                    // llama.cpp-runnable GGUF
///   llm.ExportCognifyBundle("mind/", new MindProfile { Name = "yume" });
///   var reloaded = Easy.LoadGguf("tiny.gguf");              // GGUF → live model
///   Console.WriteLine(reloaded.Run("the cat", 12));         // sample straight from the file
///   Easy.Requant("tiny.gguf", "tiny-q4k.gguf", "q4_k");     // shrink an existing GGUF
///   Easy.Analyze("tiny.gguf", jsonPath: "report.json");     // per-tensor format report
/// </code>
/// No training is required to read models: <see cref="LoadGguf"/> turns any
/// QuantaNet-exported GGUF (gpt2 or cognify architecture) back into a runnable
/// transformer, dequantizing through the verified <see cref="GgufReader"/>.
/// </summary>
public static class QuantNet
{
    // ---- training ------------------------------------------------------------

    /// <summary>Trains the toy MLP [2, 32, 32, 3] on the 3-class spiral.</summary>
    public static Mlp TrainMlp(int steps = 300)
    {
        var (train, _) = ToyData.Spiral();
        var mlp = new Mlp(new[] { 2, 32, 32, 3 }, softmaxOutput: true, seed: 5);
        var rng = new Random(0);
        for (int e = 0; e < steps; e++)
        {
            var batch = new List<(float[], float[])>();
            for (int i = 0; i < 16; i++)
            {
                var (x, label) = train[rng.Next(train.Count)];
                var y = new float[3];
                y[label] = 1;
                batch.Add((x, y));
            }
            mlp.TrainStep(batch, lr: 0.08f, momentum: 0.9f);
        }
        return mlp;
    }

    /// <summary>Trains the tiny GPT-2-style transformer on the built-in toy corpus
    /// (word-level vocab, weight-tied head, SGD momentum with grad clipping).</summary>
    public static EasyLlm TrainLlm(int steps = 600, int dim = 64, int heads = 3,
        int layers = 1, int ffn = 96, int ctx = 16, Action<int, float>? onStep = null)
    {
        var tok = WordTokenizer.Build(ToyCorpus.Lines);
        var cfg = new TransformerConfig(tok.VocabSize, Dim: dim, Heads: heads, Layers: layers, Context: ctx, Ffn: ffn);
        var model = new TinyTransformer(cfg);
        var stream = new List<int>();
        foreach (var line in ToyCorpus.Lines) stream.AddRange(tok.Encode(line, addEos: true));
        var rng = new Random(0);
        float loss = 0;
        for (int e = 0; e < steps; e++)
        {
            var batch = new List<(int[], int[])>();
            for (int i = 0; i < 8; i++)
            {
                int s = rng.Next(stream.Count - cfg.Context - 1);
                batch.Add((
                    stream.Skip(s).Take(cfg.Context).ToArray(),
                    stream.Skip(s + 1).Take(cfg.Context).ToArray()));
            }
            loss = model.TrainStep(batch, lr: 0.05f, momentum: 0.9f);
            onStep?.Invoke(e + 1, loss);
        }
        return new EasyLlm(model, tok, steps);
    }

    // ---- model files ---------------------------------------------------------

    /// <summary>Loads any QuantaNet-exported GGUF (gpt2 or cognify architecture) back
    /// into a runnable transformer + tokenizer.</summary>
    public static GgufModel LoadGguf(string path) => GgufModel.Load(path);

    // ---- quantization / analysis ----------------------------------------------

    /// <summary>Shrinks an existing GGUF in one dequant→requant pass. The output path
    /// may contain a <c>{quantization_type}</c> placeholder ("tiny-{quantization_type}.gguf")
    /// which is substituted with the canonical type name ("tiny-Q4_K.gguf"); pass null to
    /// get that sibling default automatically.</summary>
    public static GgufRequantizer.RequantReport Requant(
        string inPath, string? outPath, QuantizationType type,
        string? only = null, string? exclude = null,
        double maxRelL2 = 1.0, bool dryRun = false)
        => GgufRequantizer.Requant(inPath, ResolveOutput(inPath, outPath, type), type.ToGgml(),
            only, exclude, maxRelL2, dryRun);

    /// <summary>String overload of <see cref="Requant(string,string?,QuantizationType,...)"/> — same semantics.</summary>
    public static GgufRequantizer.RequantReport Requant(
        string inPath, string? outPath, string ggmlType,
        string? only = null, string? exclude = null,
        double maxRelL2 = 1.0, bool dryRun = false)
        => Requant(inPath, outPath, ParseType(ggmlType), only, exclude, maxRelL2, dryRun);

    /// <summary>Resolves the requant output path: null → sibling default
    /// ("tiny-Q4_K.gguf"); a {quantization_type} placeholder is substituted.</summary>
    public static string ResolveOutput(string inPath, string? outPath, QuantizationType type)
    {
        outPath ??= Path.Combine(
            Path.GetDirectoryName(Path.GetFullPath(inPath)) ?? ".",
            Path.GetFileNameWithoutExtension(inPath) + $"-{type.Name()}.gguf");
        return type.ResolvePath(outPath);
    }

    public static GgufRequantizer.RequantReport RequantFromReport(
        string inPath, string outPath, string reportJson, bool dryRun = false)
        => GgufRequantizer.RequantFromReport(inPath, outPath, reportJson, null, dryRun);

    public static GgufRequantizer.AnalyzeReport Analyze(
        string inPath, IReadOnlyList<QuantizationType>? formats = null,
        double targetRelL2 = 0.05, string? jsonPath = null)
    {
        formats ??= new[] { QuantizationType.Q4_0, QuantizationType.Q4_K, QuantizationType.Q6_K, QuantizationType.Q8_0 };
        var report = GgufRequantizer.Analyze(inPath, formats.Select(f => f.ToGgml()).ToList(), targetRelL2);
        if (jsonPath is not null)
            File.WriteAllText(jsonPath, GgufRequantizer.ToJson(report));
        return report;
    }

    /// <summary>String overload of <see cref="Analyze(string,IReadOnlyList{QuantizationType}?,double,string?)"/>.</summary>
    public static GgufRequantizer.AnalyzeReport Analyze(
        string inPath, string formats, double targetRelL2 = 0.05, string? jsonPath = null)
        => Analyze(inPath,
            formats.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries)
                .Select(f => ParseType(f)).ToList(),
            targetRelL2, jsonPath);

    public static int GgufToSafetensors(string ggufPath, string stPath)
        => GgufRequantizer.ToSafetensors(ggufPath, stPath);

    public static GgufExporters.ExportResult SafetensorsToGguf(string stPath, string ggufPath,
        QuantizationType type = QuantizationType.Q8_0)
        => GgufRequantizer.ToGguf(stPath, ggufPath, type.ToGgml());

    /// <summary>String overload of <see cref="SafetensorsToGguf(string,string,QuantizationType)"/>.</summary>
    public static GgufExporters.ExportResult SafetensorsToGguf(string stPath, string ggufPath, string ggmlType)
        => SafetensorsToGguf(stPath, ggufPath, ParseType(ggmlType));

    /// <summary>Builds a synthetic (seeded random-init) but fully runnable GGUF —
    /// no training, useful for pipeline and format testing.</summary>
    public static GgufExporters.ExportResult Synthesize(
        string outPath, int dim = 64, int heads = 3, int layers = 1, int ffn = 96,
        int ctx = 16, QuantizationType type = QuantizationType.Q6_K, int seed = 42, int vocab = 128)
    {
        var tok = WordTokenizer.Build(ToyCorpus.Lines, maxVocab: vocab);
        var cfg = new TransformerConfig(tok.VocabSize, Dim: dim, Heads: heads, Layers: layers, Context: ctx, Ffn: ffn);
        var model = new TinyTransformer(cfg, seed: seed) { Name = "quantanet-synthetic" };
        return GgufExporters.ExportTransformerForLlamaCpp(model, tok, outPath, type.ToGgml());
    }

    /// <summary>String overload of <see cref="Synthesize(string,int,int,int,int,int,QuantizationType,int,int)"/>.</summary>
    public static GgufExporters.ExportResult Synthesize(
        string outPath, int dim, int heads, int layers, int ffn, int ctx,
        string ggmlType, int seed, int vocab = 128)
        => Synthesize(outPath, dim, heads, layers, ffn, ctx, ParseType(ggmlType), seed, vocab);

    // ---- throughput -------------------------------------------------------------

    public sealed record BenchRow(string Format, long Bytes, double QuantizeMBs, double DequantizeMBs, double Cosine);

    /// <summary>Measures quantize/dequantize throughput (MB/s) per GGML format on a
    /// 512×512 tensor.</summary>
    public static List<BenchRow> Bench(int iterations = 4)
    {
        var rng = new Random(42);
        var x = new float[512 * 512];
        for (int i = 0; i < x.Length; i++)
        {
            double u1 = 1.0 - rng.NextDouble(), u2 = rng.NextDouble();
            x[i] = (float)(Math.Sqrt(-2 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2));
        }
        var rows = new List<BenchRow>();
        foreach (var type in new uint[]
                 { GgmlType.F16, GgmlType.Q8_0, GgmlType.Q4_0, GgmlType.Q4_K, GgmlType.Q6_K })
        {
            var packed = GgmlQuant.QuantizeRow(x, type);
            var deq = GgmlQuant.DequantizeRow(packed, type, x.Length);
            double dot = 0, na = 0, nb = 0;
            for (int i = 0; i < x.Length; i++)
            {
                dot += (double)x[i] * deq[i];
                na += (double)x[i] * x[i];
                nb += (double)deq[i] * deq[i];
            }

            var sw = System.Diagnostics.Stopwatch.StartNew();
            byte[] last = packed;
            for (int i = 0; i < iterations; i++) last = GgmlQuant.QuantizeRow(x, type);
            sw.Stop();
            double qMbs = packed.LongLength * iterations / sw.Elapsed.TotalSeconds / (1024 * 1024);

            sw.Restart();
            float[] acc = deq;
            for (int i = 0; i < iterations; i++) acc = GgmlQuant.DequantizeRow(last, type, x.Length);
            sw.Stop();
            double dMbs = x.Length * 4L * iterations / sw.Elapsed.TotalSeconds / (1024 * 1024);

            rows.Add(new BenchRow(GgmlType.Name(type), packed.LongLength, qMbs, dMbs, dot / Math.Sqrt(na * nb)));
        }
        return rows;
    }

    /// <summary>Parses a quantization type name ("q4_k") into the enum — the one
    /// entry point the CLI and compat layers share.</summary>
    public static QuantizationType ParseType(string name) => QuantizationTypeExtensions.Parse(name);

    internal static uint ParseGgml(string name) => ParseType(name).ToGgml();
}

/// <summary>A trained tiny transformer + its tokenizer, with one-call exports and
/// inference — the object returned by <see cref="QuantNet.TrainLlm"/>.</summary>
public sealed record EasyLlm(TinyTransformer Model, WordTokenizer Tok, int Steps)
{
    /// <summary>Exports a llama.cpp-runnable gpt2-architecture GGUF (self-verified).</summary>
    public GgufExporters.ExportResult ExportGguf(string path, QuantizationType type = QuantizationType.Q8_0)
        => GgufExporters.ExportTransformerForLlamaCpp(Model, Tok, path, type.ToGgml());

    /// <summary>String overload of <see cref="ExportGguf(string,QuantizationType)"/>.</summary>
    public GgufExporters.ExportResult ExportGguf(string path, string ggmlType)
        => ExportGguf(path, QuantizationTypeExtensions.Parse(ggmlType));

    /// <summary>Exports the cognify-style bundle: cognify archive GGUF + llama.cpp GGUF
    /// + safetensors + tokenizer.json + configs + finetune.sh/quantize.sh + data split + README.</summary>
    public CognifyExporter.BundleResult ExportCognifyBundle(
        string outDir, MindProfile? profile = null, QuantizationType type = QuantizationType.Q8_0)
        => CognifyExporter.ExportBundle(Model, Tok, outDir, profile, type.ToGgml(),
            training: (Steps, Model.Cfg.Dim, Model.Cfg.Heads, Model.Cfg.Layers, Model.Cfg.Ffn, Model.Cfg.Context, 0.05f, 0.9f));

    /// <summary>String overload of <see cref="ExportCognifyBundle(string,MindProfile?,QuantizationType)"/>.</summary>
    public CognifyExporter.BundleResult ExportCognifyBundle(string outDir, MindProfile? profile, string ggmlType)
        => ExportCognifyBundle(outDir, profile, QuantizationTypeExtensions.Parse(ggmlType));

    /// <summary>Exports a Hugging Face bundle (config.json + NF4-quantized safetensors).</summary>
    public Hf.HuggingFaceExporter.BundleResult ExportHfBundle(
        string outDir, string method = "nf4", int groupSize = 64, int shards = 1)
    {
        var (m, bits) = QuantMethodNames.Parse(method);
        var opt = new QuantOptions { GroupSize = groupSize, Seed = 1234 };
        return Hf.HuggingFaceExporter.Export(outDir, new Hf.HfModelSpec
        {
            Name = Model.Name,
            Architecture = "QuantaNetTinyGPT",
            Tokenizer = Tok,
            Config = new Dictionary<string, object?>
            {
                ["vocab_size"] = Tok.VocabSize,
                ["n_positions"] = Model.Cfg.Context,
                ["n_embd"] = Model.Cfg.Dim,
                ["n_head"] = Model.Cfg.Heads,
                ["n_layer"] = Model.Cfg.Layers,
                ["n_inner"] = Model.Cfg.Ffn,
            },
        }, Model.ExportTensors(), m, opt, shards);
    }

    /// <summary>Samples a continuation from the prompt (temperature/top-k/seed).</summary>
    public string Sample(string prompt, int maxNewTokens = 14, float temperature = 0.8f, int topK = 0, int seed = 1234)
        => GgufModel.Wrap(Model, Tok).Run(prompt, maxNewTokens, temperature, topK, seed);

    /// <summary>Top-k next-token candidates for a prompt.</summary>
    public List<(string Token, int Id, float Prob)> TopK(string prompt, int k = 5)
        => GgufModel.Wrap(Model, Tok).TopK(prompt, k);
}
