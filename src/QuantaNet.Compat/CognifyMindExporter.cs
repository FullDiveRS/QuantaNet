using QuantaNet.Core;
using QuantaNet.Gguf;
using QuantaNet.Model;
using QuantaNet.Quant;

namespace QuantaNet.Compat.Cognify;

/// <summary>
/// A Cognify-shaped mind: the model object Cognify's <c>MindExporter</c> consumes.
/// A mind is a trained transformer (+ optional reflex MLP) with a persona —
/// personality traits, capabilities, tools, thinking settings and a sampling
/// profile — and it can generate its own chat template via
/// <see cref="GenerateChatTemplate"/> (the Cognify API surface).
/// </summary>
public sealed class Mind
{
    public string Name { get; set; } = "quantanet-mind";
    public string Persona { get; set; } = "a small, deterministic mind trained by QuantaNet";
    public string Description { get; set; } = "";

    public Dictionary<string, float> Personality { get; set; } = new()
    {
        ["curiosity"] = 0.7f,
        ["patience"] = 0.8f,
        ["precision"] = 0.6f,
        ["warmth"] = 0.5f,
    };

    public List<string> Capabilities { get; set; } = new() { "chat", "completion", "selfcheck" };
    public List<string> Tools { get; set; } = new();
    public string ThinkingLevel { get; set; } = "medium";   // off|minimal|low|medium|high
    public uint ThinkingCeiling { get; set; } = 1024;
    public int ThinkingBudget { get; set; } = 0;            // 0 = dynamic
    public float SamplingTemperature { get; set; } = 0.8f;
    public uint SamplingTopK { get; set; } = 40;
    public float SamplingTopP { get; set; } = 0.95f;

    public TinyTransformer? Transformer { get; set; }
    public WordTokenizer? Tokenizer { get; set; }
    public Mlp? ReflexNet { get; set; }
    public IReadOnlyList<string> CorpusLines { get; set; } = ToyCorpus.Lines;

    /// <summary>The Jinja chat template embedded as <c>tokenizer.chat_template</c> —
    /// honors the Qwen3-style <c>enable_thinking</c> kwarg (Cognify parity).</summary>
    public string GenerateChatTemplate() => Gguf.CognifyExporter.ChatTemplate();

    internal Gguf.MindProfile ToProfile() => new()
    {
        Name = Name,
        Persona = Persona,
        Description = Description,
        Personality = Personality,
        Capabilities = Capabilities,
        Tools = Tools,
        ThinkingLevel = ThinkingLevel,
        ThinkingCeiling = ThinkingCeiling,
        ThinkingBudget = ThinkingBudget,
        SamplingTemperature = SamplingTemperature,
        SamplingTopK = SamplingTopK,
        SamplingTopP = SamplingTopP,
    };

    internal void EnsureUsable(string what)
    {
        if (Transformer is null || Tokenizer is null)
            throw new InvalidOperationException(
                $"mind '{Name}' needs a trained Transformer and Tokenizer before {what} " +
                "(train with QuantaNet.Easy.QuantNet.TrainLlm, or load one with QuantNet.LoadGguf)");
    }
}

/// <summary>Export knobs (Cognify's ExportOptions): the GGML format for GGUF tensors,
/// how many safetensors shards to write, and whether bundle recipe scripts are emitted.</summary>
public sealed record ExportOptions
{
    public QuantizationType GgmlType { get; init; } = QuantizationType.Q8_0;
    /// <summary>Number of safetensors shards in <see cref="MindExporter.ExportSafetensors"/>
    /// (null = single file; Cognify's ExportOptions.SafetensorsSplit).</summary>
    public int? SafetensorsSplit { get; init; }
    /// <summary>Write finetune.sh / quantize.sh in <see cref="MindExporter.ExportBundle"/>.</summary>
    public bool WriteScripts { get; init; } = true;
}

/// <summary>
/// Cognify-compatible mind exporter — the <c>Cognify.Export.MindExporter</c> surface
/// implemented over QuantaNet's verified GGUF stack:
/// <list type="bullet">
/// <item><see cref="ExportGguf"/> — spec-compliant GGUF v3 archive under the custom
/// <c>cognify</c> architecture (transformer weights, RL value tables, personality /
/// thinking / sampling metadata, chat template). Readable by gguf-py and
/// llama-quantize; llama.cpp has no compute graph for it — and QuantaNet itself can
/// load and run it via <c>QuantNet.LoadGguf</c>.</item>
/// <item><see cref="ExportGgufForLlamaCpp"/> — the runnable stock-<c>gpt2</c> GGUF
/// that llama.cpp / llama-cpp-python / Unsloth can load.</item>
/// <item><see cref="ExportBundle"/> — both GGUFs, safetensors, tokenizer.json,
/// train_config.json + config.json, finetune.sh / quantize.sh, the data split and a
/// README (Cognify's ExportBundle).</item>
/// <item><see cref="ExportSafetensors"/> / <see cref="ExportTokenizer"/> — the
/// individual exports with shard support (<see cref="ExportOptions.SafetensorsSplit"/>).</item>
/// <item><see cref="Inspect"/> — diagnose any GGUF v2/v3 (Cognify's GgufDiagnostics).</item>
/// </list>
/// Every GGUF is self-verified after writing (spec lint + full tensor roundtrip).
/// </summary>
public static class MindExporter
{
    public sealed record ExportResult(string Path, int Tensors, long FileBytes, string TypeReport);
    public sealed record BundleResult(string Directory, List<string> Files, long TotalBytes);
    public sealed record SafetensorsResult(string Path, List<string> Files, int Tensors, long TotalBytes);

    public static ExportResult ExportGguf(Mind mind, string path, ExportOptions? options = null)
    {
        mind.EnsureUsable("ExportGguf");
        var opt = options ?? new ExportOptions();
        var r = Gguf.CognifyExporter.ExportGguf(mind.Transformer!, mind.Tokenizer!, path,
            mind.ToProfile(), opt.GgmlType.ToGgml(), mind.CorpusLines, mind.ReflexNet);
        return new ExportResult(r.Path, r.Tensors, r.FileBytes, r.TypeReport);
    }

    public static ExportResult ExportGgufForLlamaCpp(Mind mind, string path, ExportOptions? options = null)
    {
        mind.EnsureUsable("ExportGgufForLlamaCpp");
        var opt = options ?? new ExportOptions();
        var r = Gguf.GgufExporters.ExportTransformerForLlamaCpp(mind.Transformer!, mind.Tokenizer!,
            path, opt.GgmlType.ToGgml());
        return new ExportResult(r.Path, r.Tensors, r.FileBytes, r.TypeReport);
    }

    public static BundleResult ExportBundle(Mind mind, string outDir, ExportOptions? options = null)
    {
        mind.EnsureUsable("ExportBundle");
        var opt = options ?? new ExportOptions();
        var r = Gguf.CognifyExporter.ExportBundle(mind.Transformer!, mind.Tokenizer!, outDir,
            mind.ToProfile(), opt.GgmlType.ToGgml(), mind.CorpusLines, mind.ReflexNet,
            writeScripts: opt.WriteScripts);
        return new BundleResult(r.Directory, r.Files, r.TotalBytes);
    }

    public static SafetensorsResult ExportSafetensors(Mind mind, string path, ExportOptions? options = null)
    {
        mind.EnsureUsable("ExportSafetensors");
        var opt = options ?? new ExportOptions();
        var st = new Safetensors.SafetensorsModel();
        st.Metadata["quantanet.source"] = "quantanet+cognify";
        st.Metadata["quantanet.model"] = mind.Name;
        foreach (var (name, t) in mind.Transformer!.ExportTensors())
            st.AddFloat32(name, t.Data, t.Shape.Select(d => (long)d).ToArray());
        if (mind.ReflexNet is not null)
            foreach (var (name, t) in mind.ReflexNet.Parameters())
                st.AddFloat32($"net.{name}", t.Data, t.Shape.Select(d => (long)d).ToArray());

        var files = new List<string>();
        int shards = opt.SafetensorsSplit ?? 1;
        st.Write(path);
        files.Add(path);
        if (shards > 1)
        {
            // HF-style shards + index.json
            string dir = Path.GetDirectoryName(Path.GetFullPath(path)) ?? ".";
            string stem = Path.GetFileNameWithoutExtension(path);
            var index = new Dictionary<string, string>();
            int per = (int)Math.Ceiling(st.Tensors.Count / (double)shards);
            for (int s = 0; s * per < st.Tensors.Count; s++)
            {
                string part = Path.Combine(dir, $"{stem}-{s + 1:D5}-of-{shards:D5}.safetensors");
                var shard = new Safetensors.SafetensorsModel();
                foreach (var kv in st.Metadata) shard.Metadata[kv.Key] = kv.Value;
                foreach (var t in st.Tensors.Skip(s * per).Take(per))
                    shard.AddRaw(t);
                shard.Write(part);
                files.Add(part);
                foreach (var t in st.Tensors.Skip(s * per).Take(per))
                    index[t.Name] = Path.GetFileName(part);
            }
            File.WriteAllText(Path.Combine(dir, stem + ".index.json"),
                System.Text.Json.JsonSerializer.Serialize(new { weight_map = index },
                    new System.Text.Json.JsonSerializerOptions { WriteIndented = true }));
            files.Add(Path.Combine(dir, stem + ".index.json"));
        }
        long total = files.Sum(f => new FileInfo(f).Length);
        return new SafetensorsResult(path, files, st.Tensors.Count, total);
    }

    /// <summary>Writes the HF-style <c>tokenizer.json</c> (WordLevel) under
    /// <paramref name="outDir"/>/tokenizer/ and returns its path.</summary>
    public static string ExportTokenizer(Mind mind, string outDir)
    {
        mind.EnsureUsable("ExportTokenizer");
        string tokDir = Path.Combine(outDir, "tokenizer");
        Directory.CreateDirectory(tokDir);
        string path = Path.Combine(tokDir, "tokenizer.json");
        File.WriteAllText(path, Gguf.CognifyExporter.TokenizerJson(mind.Tokenizer!));
        return path;
    }

    /// <summary>Diagnoses any GGUF v2/v3 — foreign files included (Cognify's
    /// GgufDiagnostics.Inspect entry point).</summary>
    public static GgufDiagnosticsReport Inspect(string path) => GgufDiagnostics.Inspect(path);
}
