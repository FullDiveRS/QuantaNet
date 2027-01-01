using System.Text;
using QuantaNet.Core;

namespace QuantaNet.Gguf;

/// <summary>
/// Personality / capability profile for a cognify export (the MindExporter pattern):
/// traits become <c>cognify.personality.*</c> keys, capabilities become
/// <c>cognify.&lt;capability&gt;.enabled</c> flags, and the thinking settings follow
/// llama.cpp's <c>--reasoning-effort</c> vocabulary (off | minimal | low | medium | high).
/// </summary>
public sealed record MindProfile
{
    public string Name { get; init; } = "quantanet-mind";
    public string Persona { get; init; } = "a small, deterministic mind trained by QuantaNet";
    public Dictionary<string, float> Personality { get; init; } = new()
    {
        ["curiosity"] = 0.7f,
        ["patience"] = 0.8f,
        ["precision"] = 0.6f,
        ["warmth"] = 0.5f,
    };
    public List<string> Capabilities { get; init; } = new() { "chat", "completion", "selfcheck" };
    public List<string> Tools { get; init; } = new();
    public string ThinkingLevel { get; init; } = "medium";     // off|minimal|low|medium|high
    public uint ThinkingCeiling { get; init; } = 1024;         // max thinking tokens
    public int ThinkingBudget { get; init; } = 0;              // 0 = dynamic
    public float SamplingTemperature { get; init; } = 0.8f;
    public uint SamplingTopK { get; init; } = 40;
    public float SamplingTopP { get; init; } = 0.95f;
    public string Description { get; init; } = "";
}

/// <summary>
/// The cognify-style GGUF exporter, implemented on QuantaNet's writer:
/// <list type="bullet">
/// <item><see cref="ExportGguf"/> — a spec-compliant GGUF v3 archive under the custom
/// <c>cognify</c> architecture: <c>cognify.transformer.*</c> weight tensors,
/// <c>cognify.rl.*</c> value tables, personality/capability/thinking/sampling metadata
/// and a <c>tokenizer.chat_template</c> that honors the Qwen3-style
/// <c>enable_thinking</c> kwarg. Readable by gguf-py / llama-quantize; llama.cpp has no
/// compute graph for the architecture (exactly like cognify's archive exports).</item>
/// <item><see cref="ExportGgufForLlamaCpp"/> — the runnable stock-<c>gpt2</c> GGUF
/// (delegates to <see cref="GgufExporters.ExportTransformerForLlamaCpp"/>).</item>
/// <item><see cref="ExportBundle"/> — everything at once: both GGUFs, safetensors,
/// tokenizer.json, train_config.json, finetune.sh, quantize.sh, the training data
/// split, config.json and a README.</item>
/// </list>
/// Every GGUF is self-verified after writing (spec lint + full tensor roundtrip), and
/// the <c>cognify</c> archive can be loaded straight back into a runnable model via
/// <see cref="GgufModel.Load"/>.
/// </summary>
public static class CognifyExporter
{
    public sealed record BundleResult(
        string Directory, List<string> Files, long TotalBytes,
        GgufExporters.ExportResult CognifyGguf, GgufExporters.ExportResult LlamaGguf);

    // ---- archive GGUF -------------------------------------------------------

    public static GgufExporters.ExportResult ExportGguf(
        Model.TinyTransformer model, Model.WordTokenizer tok, string path,
        MindProfile? profile = null, uint ggmlType = GgmlType.Q8_0,
        IReadOnlyList<string>? corpusLines = null, Model.Mlp? reflexNet = null)
    {
        var mind = profile ?? new MindProfile();
        corpusLines ??= Model.ToyCorpus.Lines;
        var w = new GgufWriter();

        w.AddString("general.architecture", "cognify");
        w.AddString("general.name", mind.Name);
        w.AddString("general.description", string.IsNullOrEmpty(mind.Description)
            ? "cognify-style mind archive exported by QuantaNet: transformer weights, RL value tables, personality and thinking metadata"
            : mind.Description);
        w.AddUInt32("general.file_type", GgmlType.FileTypeFor(ggmlType));
        w.AddUInt32("general.alignment", GgufWriter.DefaultAlignment);
        w.AddUInt32("general.quantization_version", 2);
        w.AddString("general.license", "mit");
        w.AddString("general.source", "quantanet+cognify");

        // personality + capabilities
        w.AddString("cognify.name", mind.Name);
        w.AddString("cognify.persona", mind.Persona);
        foreach (var (trait, value) in mind.Personality)
            w.AddFloat32($"cognify.personality.{trait}", value);
        w.AddString("cognify.modules", reflexNet is null ? "transformer,rl,tokenizer" : "transformer,rl,net,tokenizer");
        foreach (var cap in mind.Capabilities)
            w.AddBool($"cognify.{cap}.enabled", true);
        w.AddUInt32("cognify.tools.count", (uint)mind.Tools.Count);
        if (mind.Tools.Count > 0)
            w.AddStringArray("cognify.tools.names", mind.Tools);

        // thinking / reasoning (llama.cpp --reasoning-effort vocabulary)
        w.AddBool("cognify.thinking.enabled", !string.Equals(mind.ThinkingLevel, "off", StringComparison.OrdinalIgnoreCase));
        w.AddString("cognify.thinking.level", mind.ThinkingLevel.ToLowerInvariant());
        w.AddUInt32("cognify.thinking.ceiling", mind.ThinkingCeiling);
        w.AddInt32("cognify.thinking.budget", mind.ThinkingBudget);
        w.AddString("cognify.reasoning.style", "balanced");
        w.AddString("cognify.reasoning.effort", mind.ThinkingLevel.ToLowerInvariant());

        // recommended sampling profile
        w.AddFloat32("cognify.sampling.temperature", mind.SamplingTemperature);
        w.AddUInt32("cognify.sampling.top_k", mind.SamplingTopK);
        w.AddFloat32("cognify.sampling.top_p", mind.SamplingTopP);

        // transformer descriptor (cognify namespace mirrors of the gpt2 keys)
        w.AddUInt32("cognify.transformer.block_count", (uint)model.Cfg.Layers);
        w.AddUInt32("cognify.transformer.embedding_length", (uint)model.Cfg.Dim);
        w.AddUInt32("cognify.transformer.feed_forward_length", (uint)model.Cfg.Ffn);
        w.AddUInt32("cognify.transformer.attention.head_count", (uint)model.Cfg.Heads);
        w.AddUInt32("cognify.transformer.context_length", (uint)model.Cfg.Context);
        w.AddFloat32("cognify.transformer.attention.layer_norm_epsilon", model.Cfg.LnEps);
        w.AddBool("cognify.transformer.tie_word_embeddings", true);
        w.AddString("cognify.transformer.loop",
            "x0 = wte + wpe → L×(LN → fused-QKV causal-MHA → +res → LN → tanh-GELU FFN → +res) → LN → tied head");

        // RL value tables — derived from training-corpus token statistics (a
        // frequency prior, NOT RL-trained; the metadata says so explicitly).
        var (qValues, qCounts) = RlTables(tok, corpusLines);
        w.AddUInt32("cognify.rl.entries", (uint)tok.VocabSize);
        w.AddString("cognify.rl.source", "training-corpus token statistics (frequency prior, not RL-trained)");

        // tokenizer
        GgufExporters.WriteGgmlTokenizer(w, tok);
        w.AddString("tokenizer.chat_template", ChatTemplate());
        w.AddUInt32("cognify.training.corpus_lines", (uint)corpusLines.Count);
        w.AddUInt32("cognify.training.vocab_size", (uint)tok.VocabSize);

        var counts = new Dictionary<uint, int>();
        foreach (var (name, t) in model.ExportTensors())
        {
            uint type = GgufExporters.ChooseType(t, ggmlType, counts);
            w.AddTensor($"cognify.transformer.{name}", type, t.Data, t.Shape.Select(d => (long)d).ToArray());
        }
        w.AddTensor("cognify.rl.q_values", GgmlType.F32, qValues, new long[] { tok.VocabSize });
        w.AddTensor("cognify.rl.q_counts", GgmlType.F32, qCounts, new long[] { tok.VocabSize });
        if (reflexNet is not null)
            foreach (var (name, t) in reflexNet.Parameters())
            {
                uint type = GgufExporters.ChooseType(t, ggmlType, counts);
                w.AddTensor($"cognify.net.{name}", type, t.Data, t.Shape.Select(d => (long)d).ToArray());
            }
        return GgufExporters.Finish(w, path, counts);
    }

    /// <summary>The runnable stock-gpt2 export (cognify's ForLlamaCpp twin).</summary>
    public static GgufExporters.ExportResult ExportGgufForLlamaCpp(
        Model.TinyTransformer model, Model.WordTokenizer tok, string path,
        uint ggmlType = GgmlType.Q8_0, string? name = null)
        => GgufExporters.ExportTransformerForLlamaCpp(model, tok, path, ggmlType);

    // ---- full bundle --------------------------------------------------------

    public static BundleResult ExportBundle(
        Model.TinyTransformer model, Model.WordTokenizer tok, string outDir,
        MindProfile? profile = null, uint ggmlType = GgmlType.Q8_0,
        IReadOnlyList<string>? corpusLines = null, Model.Mlp? reflexNet = null,
        (int Steps, int Dim, int Heads, int Layers, int Ffn, int Ctx, float Lr, float Momentum)? training = null,
        bool writeScripts = true)
    {
        var mind = profile ?? new MindProfile();
        corpusLines ??= Model.ToyCorpus.Lines;
        Directory.CreateDirectory(outDir);
        var files = new List<string>();
        string baseName = Sanitize(mind.Name);

        var cog = ExportGguf(model, tok, Path.Combine(outDir, $"{baseName}.cognify.gguf"),
            mind, ggmlType, corpusLines, reflexNet);
        files.Add(Path.GetFileName(cog.Path));
        var llama = ExportGgufForLlamaCpp(model, tok, Path.Combine(outDir, $"{baseName}-llamacpp.gguf"), ggmlType, mind.Name);
        files.Add(Path.GetFileName(llama.Path));

        // safetensors (F32, gpt2 names) — the training-format copy
        var st = new Safetensors.SafetensorsModel();
        st.Metadata["quantanet.source"] = "quantanet+cognify";
        st.Metadata["quantanet.model"] = mind.Name;
        foreach (var (name, t) in model.ExportTensors())
            st.AddFloat32(name, t.Data, t.Shape.Select(d => (long)d).ToArray());
        if (reflexNet is not null)
            foreach (var (name, t) in reflexNet.Parameters())
                st.AddFloat32($"net.{name}", t.Data, t.Shape.Select(d => (long)d).ToArray());
        string stPath = Path.Combine(outDir, "model.safetensors");
        st.Write(stPath);
        files.Add("model.safetensors");

        // tokenizer.json (HF WordLevel)
        string tokDir = Path.Combine(outDir, "tokenizer");
        Directory.CreateDirectory(tokDir);
        File.WriteAllText(Path.Combine(tokDir, "tokenizer.json"), TokenizerJson(tok));
        files.Add("tokenizer/tokenizer.json");

        // data split (deterministic 80/20)
        int split = (int)(corpusLines.Count * 0.8);
        File.WriteAllLines(Path.Combine(outDir, "training_data.txt"), corpusLines.Take(split));
        File.WriteAllLines(Path.Combine(outDir, "val_data.txt"), corpusLines.Skip(split));
        files.Add("training_data.txt");
        files.Add("val_data.txt");

        var cfg = training ?? (300, model.Cfg.Dim, model.Cfg.Heads, model.Cfg.Layers, model.Cfg.Ffn, model.Cfg.Context, 0.05f, 0.9f);
        File.WriteAllText(Path.Combine(outDir, "train_config.json"),
            $$"""
            {
              "model": "{{mind.Name}}",
              "architecture": "QuantaNetTinyGPT (GPT-2 graph, weight-tied head)",
              "vocab_size": {{tok.VocabSize}},
              "dim": {{cfg.Dim}},
              "heads": {{cfg.Heads}},
              "layers": {{cfg.Layers}},
              "ffn": {{cfg.Ffn}},
              "context": {{cfg.Ctx}},
              "steps": {{cfg.Steps}},
              "lr": {{cfg.Lr.ToString("0.0###", System.Globalization.CultureInfo.InvariantCulture)}},
              "momentum": {{cfg.Momentum.ToString("0.0###", System.Globalization.CultureInfo.InvariantCulture)}},
              "optimizer": "sgd-momentum, global-norm grad clipping at 1.0",
              "training_lines": {{split}},
              "val_lines": {{corpusLines.Count - split}},
              "thinking_level": "{{mind.ThinkingLevel}}",
              "sampling": { "temperature": {{Fmt(mind.SamplingTemperature)}}, "top_k": {{mind.SamplingTopK}}, "top_p": {{Fmt(mind.SamplingTopP)}} }
            }
            """);
        files.Add("train_config.json");

        File.WriteAllText(Path.Combine(outDir, "config.json"),
            $$"""
            {
              "architectures": ["QuantaNetTinyGPT"],
              "model_type": "quantanet_tiny_gpt",
              "vocab_size": {{tok.VocabSize}},
              "n_positions": {{model.Cfg.Context}},
              "n_embd": {{model.Cfg.Dim}},
              "n_head": {{model.Cfg.Heads}},
              "n_layer": {{model.Cfg.Layers}},
              "n_inner": {{model.Cfg.Ffn}},
              "layer_norm_epsilon": {{Fmt(model.Cfg.LnEps)}},
              "tie_word_embeddings": true,
              "activation": "gelu_tanh"
            }
            """);
        files.Add("config.json");

        string exe = OperatingSystem.IsWindows() ? "quantanet.exe" : "./quantanet.sh";
        if (writeScripts)
        {
        File.WriteAllText(Path.Combine(outDir, "finetune.sh"),
            $$"""
            #!/usr/bin/env sh
            # Fine-tune (retrain) this mind with QuantaNet. The tiny transformer trains in
            # seconds; every flag below maps to a field in train_config.json.
            set -e
            {{exe}} export-gguf --source llm --type {{GgmlType.Name(ggmlType).ToLowerInvariant()}} \
              --steps {{cfg.Steps}} --dim {{cfg.Dim}} --heads {{cfg.Heads}} \
              --layers {{cfg.Layers}} --ffn {{cfg.Ffn}} --ctx {{cfg.Ctx}} \
              --out {{baseName}}-finetuned.gguf
            {{exe}} run --gguf {{baseName}}-finetuned.gguf -p "the cat" -n 12
            """);
        File.WriteAllText(Path.Combine(outDir, "quantize.sh"),
            $$"""
            #!/usr/bin/env sh
            # Requantize the llama.cpp GGUF toward the cognify-prescribed targets.
            # Either use llama-quantize (if llama.cpp is installed)…
            set -e
            if command -v llama-quantize >/dev/null 2>&1; then
              for t in q4_k_m q5_k_m q8_0; do
                llama-quantize {{baseName}}-llamacpp.gguf {{baseName}}-$t.gguf $t
              done
            fi
            # …or QuantaNet's own requantizer (no external tools needed):
            {{exe}} requant --in {{baseName}}-llamacpp.gguf --out {{baseName}}-q4k.gguf --type q4_k
            {{exe}} analyze --in {{baseName}}-llamacpp.gguf --formats q4_0,q4_k,q6_k,q8_0 -o quantization_report.json
            """);
        files.Add("finetune.sh");
        files.Add("quantize.sh");
        }

        File.WriteAllText(Path.Combine(outDir, "README.md"),
            $$"""
            # {{mind.Name}}

            cognify-style mind bundle exported by **QuantaNet** (experimental C# quantization library).

            | file | what it is |
            | --- | --- |
            | `{{baseName}}.cognify.gguf` | spec-valid GGUF v3 archive, custom `cognify` architecture: transformer weights, RL value tables, personality/thinking/sampling metadata, chat template. gguf-py and llama-quantize read it; llama.cpp has no graph for it. |
            | `{{baseName}}-llamacpp.gguf` | the same mind as a stock-`gpt2` GGUF — llama.cpp / llama-cpp-python / Unsloth can load and requantize it. |
            | `model.safetensors` | plain F32 safetensors (gpt2 tensor names). |
            | `tokenizer/tokenizer.json` | Hugging Face WordLevel tokenizer for the vocabulary. |
            | `train_config.json`, `config.json` | hyperparameters and HF-style config. |
            {{(writeScripts ? "| `finetune.sh`, `quantize.sh` | retrain / requantize recipes (QuantaNet CLI + optional llama-quantize). |\n            " : "")}}| `training_data.txt`, `val_data.txt` | the deterministic 80/20 corpus split. |

            Persona: {{mind.Persona}}. Thinking level: {{mind.ThinkingLevel}}.
            The `cognify.rl.*` tables are training-corpus token statistics (a frequency
            prior), not RL-trained values.
            """);
        files.Add("README.md");

        long total = files.Sum(f => new FileInfo(Path.Combine(outDir, f)).Length);
        return new BundleResult(outDir, files, total, cog, llama);
    }

    // ---- helpers ------------------------------------------------------------

    /// <summary>Per-token value/count tables derived from corpus frequencies:
    /// q = normalized log-frequency in [-1, 1]; zero-frequency tokens score -1.</summary>
    internal static (float[] Values, float[] Counts) RlTables(Model.WordTokenizer tok, IReadOnlyList<string> corpusLines)
    {
        var counts = new long[tok.VocabSize];
        foreach (var line in corpusLines)
            foreach (var word in Model.WordTokenizer.Split(line))
                if (tok.Ids.TryGetValue(word, out int id)) counts[id]++;
        float maxLog = 1;
        for (int v = 0; v < counts.Length; v++)
            if (counts[v] > 0) maxLog = MathF.Max(maxLog, MathF.Log(counts[v] + 1));
        var values = new float[tok.VocabSize];
        for (int v = 0; v < counts.Length; v++)
            values[v] = counts[v] > 0 ? (MathF.Log(counts[v] + 1) / maxLog) * 2f - 1f : -1f;
        return (values, counts.Select(c => (float)c).ToArray());
    }

    /// <summary>Jinja chat template honoring the Qwen3-style enable_thinking kwarg.</summary>
    public static string ChatTemplate() =>
        "{%- if messages[0].role == 'system' %}<|system|>\\n{{ messages[0].content }}\\n{%- endif %}" +
        "{%- for m in messages %}{%- if m.role == 'user' %}<|user|>\\n{{ m.content }}\\n" +
        "{%- if enable_thinking is defined and not enable_thinking %}<|no_think|>{%- endif %}" +
        "{%- elif m.role == 'assistant' %}<|assistant|>\\n{{ m.content }}\\n{%- endif %}{%- endfor %}" +
        "{%- if add_generation_prompt %}<|assistant|>\\n{%- if thinking is defined and thinking %}<think>\\n{%- endif %}{%- endif %}";

    public static string TokenizerJson(Model.WordTokenizer tok)
    {
        var vocab = new StringBuilder("{");
        for (int i = 0; i < tok.VocabSize; i++)
        {
            if (i > 0) vocab.Append(',');
            vocab.Append('\n').Append("    ")
                 .Append(System.Text.Json.JsonSerializer.Serialize(tok.Tokens[i]))
                 .Append(": ").Append(i);
        }
        vocab.Append("\n  }");
        return $$"""
            {
              "version": "1.0",
              "truncation": null,
              "padding": null,
              "added_tokens": [
                {"id": 0, "content": "<pad>", "special": true},
                {"id": 1, "content": "<unk>", "special": true},
                {"id": 2, "content": "<bos>", "special": true},
                {"id": 3, "content": "<eos>", "special": true}
              ],
              "model": {
                "type": "WordLevel",
                "unk_token": "<unk>",
                "vocab": {{vocab.ToString().Replace("\n", "\n    ")}}
              },
              "decoder": {"type": "WordPiece", "prefix": "", "cleanup": true},
              "pre_tokenizer": {"type": "WhitespaceSplit"},
              "post_processor": null,
              "normalizer": null
            }
            """;
    }

    private static string Fmt(float v) => v.ToString("0.0###", System.Globalization.CultureInfo.InvariantCulture);

    private static string Sanitize(string name) =>
        new string(name.ToLowerInvariant().Select(c => char.IsLetterOrDigit(c) ? c : '-').ToArray()).Trim('-');
}
