using System.Text;
using System.Text.Json;

namespace QuantaNet.Hf;

/// <summary>Everything the Hugging Face bundle needs to know about the model.</summary>
public sealed class HfModelSpec
{
    public string Name { get; init; } = "quantanet-model";
    /// <summary>HF architecture tag written into config.json, e.g. "QuantaNetMLP".</summary>
    public string Architecture { get; init; } = "QuantaNetMLP";
    public Dictionary<string, object?> Config { get; init; } = new();
    public string Description { get; init; } = "";
    public string License { get; init; } = "mit";
    public Model.WordTokenizer? Tokenizer { get; init; }
}

/// <summary>
/// Writes a complete Hugging Face-style bundle: <c>config.json</c>,
/// <c>model.safetensors</c> (optionally sharded as
/// <c>model-00001-of-N.safetensors</c> + <c>model.safetensors.index.json</c> —
/// the same convention cognify's SafetensorsSharding uses),
/// <c>tokenizer.json</c>/<c>special_tokens_map.json</c> when a tokenizer is set,
/// a model card <c>README.md</c>, and a <c>quantization_report.json</c> with the
/// honest per-tensor error numbers.
///
/// Quantized tensors are stored as dtype <c>U8</c> QuantaNet QNP payloads that
/// <see cref="Safetensors.StTensor.ToFloats"/> dequantizes transparently; float
/// tensors are stored as F32.
/// </summary>
public static class HuggingFaceExporter
{
    public sealed record BundleResult(string Directory, List<string> Files, long TotalBytes,
        int Shards, List<(string Tensor, string Result, long Bytes, Quant.QuantMetrics Metrics)> TensorReports);

    public static BundleResult Export(
        string directory,
        HfModelSpec spec,
        IReadOnlyList<(string Name, Core.Tensor T)> tensors,
        Quant.QuantMethod quantMethod = Quant.QuantMethod.F32,
        Quant.QuantOptions? quantOptions = null,
        int shards = 1,
        bool quantizeAll = false)
    {
        quantOptions ??= Quant.QuantOptions.Default;
        Directory.CreateDirectory(directory);
        var files = new List<string>();
        var reports = new List<(string, string, long, Quant.QuantMetrics)>();

        // ---- weights (single file or shards) ----
        // Same convention as the GGUF export and llama.cpp's own quantizer:
        // 1-D tensors (norms, biases) stay F32 — quantizing them costs model
        // quality far beyond the bytes saved. Set quantizeAll to override.
        var entries = new List<(string Name, Safetensors.StTensor T, Quant.QuantizedTensor? Qt)>();
        foreach (var (name, t) in tensors)
        {
            bool quantize = quantMethod != Quant.QuantMethod.F32 && (quantizeAll || t.Shape.Length >= 2);
            if (!quantize)
            {
                entries.Add((name, Safetensors.SafetensorsModel.RawFromFloats(name, t.Data, t.Shape.Select(d => (long)d).ToArray()), null));
            }
            else
            {
                var qt = Quant.Quantizer.Quantize(t.Data, t.Shape, quantMethod, quantOptions);
                var bytes = qt.ToBytes();
                entries.Add((name, new Safetensors.StTensor(name, "U8", new[] { (long)bytes.Length }, bytes), qt));
                var deq = qt.Dequantize();
                reports.Add((name, Quant.QuantMethodNames.Name(qt.Method, qt.Bits) + $" (g={qt.GroupSize})",
                    bytes.LongLength, Quant.QuantMetrics.Compute(t.Data, deq)));
            }
        }

        long totalWeights = entries.Sum(e => e.T.Data.LongLength);
        shards = Math.Clamp(shards, 1, Math.Max(1, entries.Count));

        if (shards == 1)
        {
            var model = new Safetensors.SafetensorsModel();
            foreach (var e in entries) model.AddRaw(e.T);
            WriteModelMetadata(model.Metadata, spec, quantMethod, quantOptions, tensors.Count);
            string p = Path.Combine(directory, "model.safetensors");
            model.Write(p);
            files.Add("model.safetensors");
        }
        else
        {
            // balance shards by payload size (largest first, greedy)
            var order = entries.OrderByDescending(e => e.T.Data.LongLength).ToList();
            var shardSizes = new long[shards];
            var assignment = new List<Safetensors.StTensor>[shards];
            for (int s = 0; s < shards; s++) assignment[s] = new();
            foreach (var e in order)
            {
                int s = 0;
                for (int i = 1; i < shards; i++) if (shardSizes[i] < shardSizes[s]) s = i;
                assignment[s].Add(e.T);
                shardSizes[s] += e.T.Data.LongLength;
            }
            string baseName = "model";
            var weightMap = new Dictionary<string, string>(StringComparer.Ordinal);
            for (int s = 0; s < shards; s++)
            {
                var shardModel = new Safetensors.SafetensorsModel();
                foreach (var t in assignment[s]) { shardModel.AddRaw(t); weightMap[t.Name] = $"{baseName}-{s + 1:D5}-of-{shards:D5}.safetensors"; }
                WriteModelMetadata(shardModel.Metadata, spec, quantMethod, quantOptions, tensors.Count);
                string fileName = $"{baseName}-{s + 1:D5}-of-{shards:D5}.safetensors";
                shardModel.Write(Path.Combine(directory, fileName));
                files.Add(fileName);
            }
            var index = new Dictionary<string, object?>
            {
                ["metadata"] = new Dictionary<string, object?> { ["total_size"] = totalWeights },
                ["weight_map"] = weightMap,
            };
            string indexPath = Path.Combine(directory, "model.safetensors.index.json");
            File.WriteAllText(indexPath, JsonSerializer.Serialize(index, JsonOpts));
            files.Add("model.safetensors.index.json");
        }

        // ---- config.json ----
        var config = new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["model_type"] = "quantanet",
            ["architectures"] = new[] { spec.Architecture },
            ["quantanet_version"] = "1.0",
            ["quantization"] = new Dictionary<string, object?>
            {
                ["method"] = Quant.QuantMethodNames.Name(quantMethod, quantOptions.IntBits),
                ["group_size"] = quantOptions.GroupSize,
                ["xq_group_size"] = quantOptions.XqGroupSize,
                ["xq_codebook_size"] = quantOptions.XqCodebookSize,
                ["format"] = quantMethod == Quant.QuantMethod.F32 ? "f32" : "quantanet-qnp-v1",
            },
        };
        foreach (var kv in spec.Config) config[kv.Key] = kv.Value;
        string configPath = Path.Combine(directory, "config.json");
        File.WriteAllText(configPath, JsonSerializer.Serialize(config, JsonOpts));
        files.Add("config.json");

        // ---- tokenizer (when the model has one) ----
        if (spec.Tokenizer is not null)
        {
            WriteTokenizerFiles(directory, spec.Tokenizer);
            files.Add("tokenizer.json");
            files.Add("special_tokens_map.json");
        }

        // ---- quantization report ----
        if (reports.Count > 0)
        {
            var reportObj = new Dictionary<string, object?>
            {
                ["method"] = Quant.QuantMethodNames.Name(quantMethod, quantOptions.IntBits),
                ["tensors"] = reports.Select(r => new Dictionary<string, object?>
                {
                    ["tensor"] = r.Item1,
                    ["result"] = r.Item2,
                    ["bytes"] = r.Item3,
                    ["mse"] = r.Item4.Mse,
                    ["max_abs_error"] = r.Item4.MaxAbsError,
                    ["snr_db"] = double.IsInfinity(r.Item4.SnrDb) ? "inf" : r.Item4.SnrDb,
                    ["cosine_similarity"] = r.Item4.CosineSimilarity,
                }).ToList(),
            };
            string reportPath = Path.Combine(directory, "quantization_report.json");
            File.WriteAllText(reportPath, JsonSerializer.Serialize(reportObj, JsonOpts));
            files.Add("quantization_report.json");
        }

        // ---- model card ----
        var card = new StringBuilder();
        card.AppendLine("---");
        card.AppendLine($"license: {spec.License}");
        card.AppendLine("library_name: quantanet");
        card.AppendLine($"model_name: {spec.Name}");
        card.AppendLine("tags:");
        card.AppendLine("- quantization");
        card.AppendLine("- safetensors");
        card.AppendLine("- experimental");
        card.AppendLine("---");
        card.AppendLine();
        card.AppendLine($"# {spec.Name}");
        card.AppendLine();
        card.AppendLine(spec.Description.Length > 0 ? spec.Description :
            "Experimental model trained with QuantaNet, quantized and exported as a Hugging Face bundle.");
        card.AppendLine();
        card.AppendLine("## Quantization");
        card.AppendLine();
        card.AppendLine(quantMethod == Quant.QuantMethod.F32
            ? "Weights are plain F32 (no quantization applied)."
            : $"Weights are quantized with QuantaNet `{Quant.QuantMethodNames.Name(quantMethod, quantOptions.IntBits)}` " +
              $"(group size {quantOptions.GroupSize}). Quantized tensors are stored as U8 QuantaNet QNP payloads; " +
              "load them with QuantaNet (`StTensor.ToFloats` dequantizes transparently) or run " +
              "`quantanet dequant --in <bundle>/model.safetensors` to restore plain F32 weights.");
        card.AppendLine();
        card.AppendLine("## Config");
        card.AppendLine();
        foreach (var kv in spec.Config)
            card.AppendLine($"- **{kv.Key}**: {kv.Value}");
        card.AppendLine();
        string cardPath = Path.Combine(directory, "README.md");
        File.WriteAllText(cardPath, card.ToString());
        files.Add("README.md");

        long totalBytes = files.Sum(f => new FileInfo(Path.Combine(directory, f)).Length);
        return new BundleResult(directory, files, totalBytes, shards, reports);
    }

    private static void WriteModelMetadata(Dictionary<string, string> meta, HfModelSpec spec,
        Quant.QuantMethod method, Quant.QuantOptions opt, int tensorCount)
    {
        meta["format"] = method == Quant.QuantMethod.F32 ? "pt" : "quantanet-qnp-v1";
        meta["quantanet.model"] = spec.Name;
        meta["quantanet.architecture"] = spec.Architecture;
        meta["quantanet.method"] = Quant.QuantMethodNames.Name(method, opt.IntBits);
        meta["quantanet.tensor_count"] = tensorCount.ToString();
    }

    /// <summary>Writes a WordLevel tokenizer.json + special_tokens_map.json that
    /// round-trips the word-level vocabulary.</summary>
    private static void WriteTokenizerFiles(string directory, Model.WordTokenizer tok)
    {
        var vocab = new Dictionary<string, int>(StringComparer.Ordinal);
        for (int i = 0; i < tok.VocabSize; i++) vocab[tok.Tokens[i]] = i;
        var added = tok.Tokens.Take(4).Select((t, i) => (object)new Dictionary<string, object?>
        {
            ["id"] = i,
            ["content"] = t,
            ["single_word"] = false,
            ["lstrip"] = false,
            ["rstrip"] = false,
            ["normalized"] = false,
            ["special"] = true,
        }).ToList();

        var tokenizerJson = new Dictionary<string, object?>
        {
            ["version"] = "1.0",
            ["truncation"] = null,
            ["padding"] = null,
            ["added_tokens"] = added,
            ["normalizer"] = null,
            ["pre_tokenizer"] = new Dictionary<string, object?>
            {
                ["type"] = "BertPreTokenizer",   // words + standalone punctuation, matching WordTokenizer.Split
            },
            ["post_processor"] = null,
            ["decoder"] = null,
            ["model"] = new Dictionary<string, object?>
            {
                ["type"] = "WordLevel",
                ["vocab"] = vocab,
                ["unk_token"] = Model.WordTokenizer.Unk,
            },
        };
        File.WriteAllText(Path.Combine(directory, "tokenizer.json"),
            JsonSerializer.Serialize(tokenizerJson, JsonOpts));

        var specials = new Dictionary<string, object?>
        {
            ["pad_token"] = Model.WordTokenizer.Pad,
            ["unk_token"] = Model.WordTokenizer.Unk,
            ["bos_token"] = Model.WordTokenizer.Bos,
            ["eos_token"] = Model.WordTokenizer.Eos,
        };
        File.WriteAllText(Path.Combine(directory, "special_tokens_map.json"),
            JsonSerializer.Serialize(specials, JsonOpts));
    }

    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        WriteIndented = true,
        Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };
}
