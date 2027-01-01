using System.Text.Json;
using QuantaNet.Core;
using QuantaNet.Gguf;
using QuantaNet.Model;
using QuantaNet.Safetensors;

namespace QuantaNet.Compat.QuantRunner;

/// <summary>
/// QuantRunner-style verbs over QuantaNet, operating on the REAL QuantRunner .qw
/// format (QWR1). The container, format ids, kernels and canonical tensor names are
/// ported from QuantRunner.Core (MIT, https://github.com/FullDiveRS/QauntRunner) with
/// the Founder's (FullDiveRS / ModxVoldHunter) explicit permission, so files are
/// byte-compatible in both directions: QuantaNet can quantize, requant, analyze,
/// convert and inspect files produced by the reference engine, and the reference
/// engine consumes QuantaNet's synthesized .qw files.
///
/// The public surface mirrors QuantRunner's CLI contract — quantize | requant |
/// convert | synthesize | analyze | info | run | logits | bench — with the same
/// option names (--fmt/--qattn/--qffn/--qemb/--qhead/--min-elems/--layers/--only/
/// --exclude/--max-rell2/--dry-run/--from-report/--reserve-mb/--shards/--dtype).
/// QuantaNet-specific: gpt2-family GGUFs convert losslessly (fused qkv splits into
/// canonical wq/wk/wv; biases/position embeddings ride along as qnet.* extension
/// tensors) and run through QuantaNet's own engine.
/// </summary>
public static class QuantRunnerCompat
{
    // ---- quantize (gguf | safetensors → .qw) -----------------------------------

    public sealed record QuantizeOptions
    {
        public string Fmt { get; init; } = "q8_0";
        public string? Qattn { get; init; }
        public string? Qffn { get; init; }
        public string? Qemb { get; init; }
        public string? Qhead { get; init; }
        public int MinElems { get; init; } = 1024;
        public string? Layers { get; init; }
        public string? Only { get; init; }
        public string? Exclude { get; init; }
        public long ReserveMb { get; init; }
    }

    public sealed record QwQuantizeResult(string Path, int Tensors, long FileBytes, string TypeReport, double MaxRelL2);

    public static QwQuantizeResult Quantize(string sourcePath, string outPath, QuantizeOptions? options = null)
    {
        var opt = options ?? new QuantizeOptions();
        List<(string QwName, string Kind, long[] Dims, float[] Data)> tensors = new();
        var meta = new Dictionary<string, string>(StringComparer.Ordinal);
        JsonElement config;

        if (sourcePath.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
        {
            var reader = new GgufReader(sourcePath);
            foreach (var kv in reader.Metadata) meta[kv.Key] = Stringify(kv.Value);
            CollectGgufTensors(reader, tensors);
            config = ReParse(BuildGpt2Config(
                GetU32(meta, "gpt2.embedding_length"),
                GetU32(meta, "gpt2.attention.head_count"),
                GetU32(meta, "gpt2.block_count"),
                GetU32(meta, "gpt2.feed_forward_length"),
                GetU32(meta, "gpt2.context_length"),
                ReadTokenizerPieces(reader)));
            return CommitQuantize(tensors, outPath, config, opt);
        }
        if (sourcePath.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
        {
            var st = SafetensorsModel.Load(sourcePath);
            foreach (var kv in st.Metadata) meta[kv.Key] = kv.Value;
            foreach (var t in st.Tensors)
            {
                string? qwName = QwNames.ToQw(t.Name, out string kind);
                if (qwName is null) continue;
                var shape = t.Shape.Select(d => (long)d).ToArray();
                AddMappedTensor(tensors, qwName, kind, shape, t.ToFloats());
            }
            config = ReParse(BuildGpt2Config(
                GetU32(meta, "gguf.gpt2.embedding_length", "gpt2.embedding_length"),
                GetU32(meta, "gguf.gpt2.attention.head_count", "gpt2.attention.head_count"),
                GetU32(meta, "gguf.gpt2.block_count", "gpt2.block_count"),
                GetU32(meta, "gguf.gpt2.feed_forward_length", "gguf.gpt2.feed_forward_length", "gpt2.feed_forward_length"),
                GetU32(meta, "gguf.gpt2.context_length", "gpt2.context_length"),
                new List<string>()));
            return CommitQuantize(tensors, outPath, config, opt);
        }
        throw new ArgumentException("source must be .gguf or .safetensors — .qw is an output-only format");
    }

    private static void CollectGgufTensors(GgufReader reader,
        List<(string QwName, string Kind, long[] Dims, float[] Data)> tensors)
    {
        foreach (var t in reader.Tensors)
        {
            string? qwName = QwNames.ToQw(t.Key, out string kind);
            if (qwName is null) continue;   // non-model tensor
            var shape = t.Value.Ne.Reverse().ToArray();
            AddMappedTensor(tensors, qwName, kind, shape, reader.ReadTensor(t.Key));
        }
    }

    /// <summary>Adds a mapped tensor; fused qkv pseudo-names split into contiguous
    /// row blocks (q rows | k rows | v rows, the reference engine's QKV convention).</summary>
    private static void AddMappedTensor(
        List<(string QwName, string Kind, long[] Dims, float[] Data)> tensors,
        string qwName, string kind, long[] shape, float[] data)
    {
        if (kind == "qkv")
        {
            int D = (int)(shape[0] / 3);
            for (int part = 0; part < 3; part++)
            {
                var slice = new float[D * shape[1]];
                Array.Copy(data, part * D * shape[1], slice, 0, slice.Length);
                tensors.Add((QwNames.PartName(qwName, part), "weight", new long[] { D, shape[1] }, slice));
            }
        }
        else
        {
            tensors.Add((qwName, kind, shape, data));
        }
    }

    private static QwQuantizeResult CommitQuantize(
        List<(string QwName, string Kind, long[] Dims, float[] Data)> tensors,
        string outPath, JsonElement config, QuantizeOptions opt)
    {
        var include = opt.Only is null ? null : new System.Text.RegularExpressions.Regex(opt.Only);
        var exclude = opt.Exclude is null ? null : new System.Text.RegularExpressions.Regex(opt.Exclude);

        var picked = new Dictionary<string, QwFormat>(StringComparer.Ordinal);
        double maxRel = 0;
        var counts = new SortedDictionary<string, int>();
        foreach (var (name, kind, dims, data) in tensors)
        {
            long n = dims.Aggregate(1L, (a, d) => a * d);
            bool layerFiltered = opt.Layers is { } layers
                && name.StartsWith("l", StringComparison.Ordinal)
                && !System.Text.RegularExpressions.Regex.IsMatch(name, layers.Replace("blk.", "l"));
            QwFormat fmt = QwFormat.F32;
            if (kind != "ext" && n >= opt.MinElems && dims.Length > 1 && !layerFiltered
                && !(exclude?.IsMatch(name) ?? false) && (include is null || include.IsMatch(name)))
            {
                fmt = PickFormat(name, dims, opt);
                maxRel = Math.Max(maxRel, RelL2(data, fmt));
            }
            picked[name] = fmt;
            counts[fmt.Name()] = counts.TryGetValue(fmt.Name(), out int c) ? c + 1 : 1;
        }

        using (var b = new QwBuilder(outPath, config, opt.ReserveMb * 1024 * 1024))
        {
            foreach (var (name, _, dims, _) in tensors)
                b.Plan(name, dims, picked[name]);
            b.Commit((plan, stream) =>
            {
                var data = tensors.First(t => t.QwName == plan.Name).Data;
                var bytes = new byte[plan.SizeBytes];
                QwKernels.Quantize(plan.Format, data, bytes);
                stream.Write(bytes, 0, bytes.Length);
            });
        }

        // self-verify: reopen and check every tensor reproduces its element count
        var check = QwStore.Open(outPath);
        foreach (var (name, _, dims, _) in tensors)
            if (check.Get(name).NumElements != dims.Aggregate(1L, (a, d) => a * d))
                throw new InvalidOperationException($"qw self-check failed for '{name}'");
        string report = string.Join(", ", counts.Select(kv => $"{kv.Value}× {kv.Key}"));
        return new QwQuantizeResult(outPath, tensors.Count, new FileInfo(outPath).Length, report, maxRel);
    }

    private static QwFormat PickFormat(string qwName, long[] dims, QuantizeOptions opt)
    {
        string? wanted =
            (qwName == "tok_emb" ? opt.Qhead ?? opt.Qemb : null) ??
            (qwName == "qnet.pos_emb" ? opt.Qemb : null) ??
            (qwName.Contains(".wq") || qwName.Contains(".wk") || qwName.Contains(".wv") ||
             qwName.Contains(".wo") ? opt.Qattn : null) ??
            (qwName.Contains(".w_up") || qwName.Contains(".w_down") || qwName.Contains(".w_gate")
             ? opt.Qffn : null) ??
            opt.Fmt;
        var fmt = QwFormatEx.Parse(wanted);
        long n = dims.Aggregate(1L, (a, d) => a * d);
        var (block, _) = QwDtypes.BlockSpec(fmt);
        if (fmt.IsQuantized() && n % block != 0)
            return QwFormat.F16;   // reference-engine fallback for unaligned dims
        return fmt;
    }

    private static double RelL2(float[] data, QwFormat fmt)
    {
        var bytes = new byte[QwDtypes.TensorBytes(data.LongLength, fmt)];
        QwKernels.Quantize(fmt, data, bytes);
        var deq = new float[data.LongLength];
        QwKernels.Dequantize(fmt, bytes, deq);
        double se = 0, s0 = 0;
        for (int i = 0; i < data.Length; i++)
        {
            double d = data[i] - deq[i];
            se += d * d;
            s0 += (double)data[i] * data[i];
        }
        return s0 > 0 ? Math.Sqrt(se / s0) : 0;
    }

    private static QwModelConfig BuildGpt2Config(uint dim, uint heads, uint layers, uint ffn,
        uint ctx, List<string> tokens)
    {
        var cfg = new QwModelConfig
        {
            Arch = "gpt2",
            HiddenSize = (int)dim, NumLayers = (int)layers, NumHeads = (int)heads,
            HeadDim = (int)(dim / heads), FfnDim = ffn, VocabSize = tokens.Count,
            MaxCtx = (int)ctx, TieEmbeddings = true, SourceDescription = "quantanet-convert",
        };
        if (tokens.Count > 0)
            cfg.Extra = new Dictionary<string, JsonElement>
            {
                ["qnet_tokens"] = JsonSerializer.Deserialize<JsonElement>(JsonSerializer.Serialize(tokens)),
            };
        return cfg;
    }

    /// <summary>Round-trips the config through raw text so the builder stores the same
    /// JSON the reference engine would (GetRawText → reparse → serialize).</summary>
    private static JsonElement ReParse(QwModelConfig cfg) =>
        JsonSerializer.Deserialize<JsonElement>(cfg.ToJson());

    // ---- requant (.qw → .qw) -----------------------------------------------------

    public sealed record RequantOptions
    {
        public string Fmt { get; init; } = "q4_k";
        public string? Qattn { get; init; }
        public string? Qffn { get; init; }
        public string? Qemb { get; init; }
        public string? Qhead { get; init; }
        public string? Only { get; init; }
        public string? Exclude { get; init; }
        public double MaxRelL2 { get; init; } = 1.0;
        public bool DryRun { get; init; }
        public string? FromReport { get; init; }
    }

    public sealed record QwRequantRow(string Name, string FromType, string ToType, double RelL2,
        long BytesBefore, long BytesAfter, string Decision);

    public sealed record QwRequantReport(string Source, string? Output, bool DryRun,
        List<QwRequantRow> Rows, long BytesBefore, long BytesAfter)
    {
        public double OverallRatio => (double)BytesBefore / Math.Max(1, BytesAfter);
    }

    public static QwRequantReport Requant(string inQw, string outQw, RequantOptions? options = null)
    {
        var opt = options ?? new RequantOptions();
        var src = QwStore.Open(inQw);
        var chosen = new Dictionary<string, string>(StringComparer.Ordinal);
        if (opt.FromReport is not null)
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(opt.FromReport));
            foreach (var row in doc.RootElement.GetProperty("tensors").EnumerateArray())
                chosen[row.GetProperty("name").GetString()!] = row.GetProperty("recommended").GetString()!;
        }

        var include = opt.Only is null ? null : new System.Text.RegularExpressions.Regex(opt.Only);
        var exclude = opt.Exclude is null ? null : new System.Text.RegularExpressions.Regex(opt.Exclude);
        var qopt = new QuantizeOptions
        {
            Fmt = opt.Fmt, Qattn = opt.Qattn, Qffn = opt.Qffn, Qemb = opt.Qemb, Qhead = opt.Qhead,
            Only = opt.Only, Exclude = opt.Exclude, MinElems = 0,
        };

        var rows = new List<QwRequantRow>();
        long before = 0, after = 0;
        var picks = new List<(QwTensorPlan Plan, float[] Data)>();
        foreach (var view in src.Tensors.Values)
        {
            long beforeBytes = view.SizeBytes;
            before += beforeBytes;
            var floats = src.ReadFloats(view);
            string target;
            string decision;
            double relL2 = 0;

            string? reportPick = chosen.TryGetValue(view.Name, out string? pick) ? pick : null;
            if (reportPick is not null)
            {
                var f = QwFormatEx.Parse(reportPick);
                target = f.Name();
                decision = view.Format == f ? "already optimal" : $"from analyze report → {f.Name()}";
            }
            else if (view.Dims.Length <= 1)
            {
                target = QwFormat.F32.Name();
                decision = "1-D → stays F32";
            }
            else if ((exclude?.IsMatch(view.Name) ?? false) || (include is { } r && !r.IsMatch(view.Name)))
            {
                target = view.Format.Name();
                decision = exclude?.IsMatch(view.Name) ?? false ? "excluded by --exclude" : "not matched by --only";
            }
            else
            {
                var cand = PickFormat(view.Name, view.Dims, qopt);
                relL2 = RelL2(floats, cand);
                long candBytes = QwDtypes.TensorBytes(view.NumElements, cand);
                if (relL2 > opt.MaxRelL2)
                {
                    target = view.Format.Name();
                    decision = $"relL2 {relL2:F4} > {opt.MaxRelL2} — kept {view.Format.Name()}";
                }
                else if (candBytes >= beforeBytes)
                {
                    target = view.Format.Name();
                    decision = $"target not smaller ({candBytes:N0} ≥ {beforeBytes:N0}) — kept {view.Format.Name()}";
                }
                else
                {
                    target = cand.Name();
                    decision = "requantized";
                }
            }

            var fmt = QwFormatEx.Parse(target);
            long afterBytes = QwDtypes.TensorBytes(view.NumElements, fmt);
            after += afterBytes;
            rows.Add(new QwRequantRow(view.Name, view.Format.Name(), fmt.Name(), relL2, beforeBytes, afterBytes, decision));
            picks.Add((new QwTensorPlan(view.Name, view.Dims, fmt), floats));
        }

        if (!opt.DryRun)
        {
            using var b = new QwBuilder(outQw,
                JsonSerializer.Deserialize<JsonElement>(src.ConfigJson.GetRawText()));
            foreach (var (plan, _) in picks) b.Plan(plan.Name, plan.Dims, plan.Format);
            b.Commit((plan, stream) =>
            {
                var data = picks.First(p => p.Plan.Name == plan.Name).Data;
                var bytes = new byte[plan.SizeBytes];
                QwKernels.Quantize(plan.Format, data, bytes);
                stream.Write(bytes, 0, bytes.Length);
            });
        }
        return new QwRequantReport(inQw, opt.DryRun ? null : outQw, opt.DryRun, rows, before, after);
    }

    // ---- convert ---------------------------------------------------------------

    public sealed record ConvertOptions
    {
        public string Dtype { get; init; } = "f16";      // safetensors output element type
        public string GgmlType { get; init; } = "auto";  // gguf output tensor type ("auto" → q8_0)
        public int Shards { get; init; } = 1;
        public int LayersPerShard { get; init; } = 0;
    }

    public sealed record ConvertResult(string Output, string Kind, int Tensors, long FileBytes, string Detail);

    public static ConvertResult Convert(string inPath, string outPath, ConvertOptions? options = null)
    {
        var opt = options ?? new ConvertOptions();
        if (inPath.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) ||
            inPath.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
        {
            var r = Quantize(inPath, outPath, new QuantizeOptions { Fmt = "q8_0", MinElems = 0 });
            return new ConvertResult(outPath, "gguf→qw", r.Tensors, r.FileBytes, r.TypeReport);
        }

        var qw = QwStore.Open(inPath);
        if (outPath.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
            return QwToGguf(qw, outPath, opt.GgmlType);
        if (outPath.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
            return QwToSafetensors(qw, outPath, opt.Dtype, opt.Shards, opt.LayersPerShard);
        throw new ArgumentException("output must be .gguf or .safetensors");
    }

    private static ConvertResult QwToGguf(QwStore qw, string outPath, string ggmlTypeName)
    {
        uint ggmlType = ggmlTypeName == "auto" ? GgmlType.Q8_0 : QuantizationTypeExtensions.Parse(ggmlTypeName).ToGgml();
        var cfg = QwModelConfig.FromJson(qw.ConfigJson);
        if (cfg.Arch != "gpt2")
            throw new NotSupportedException(
                $"arch '{cfg.Arch}' is a QuantRunner-runtime model (llama/MoE/GLM-5 shapes) — " +
                "QuantaNet converts its own gpt2-family .qw files to GGUF.");

        var w = new GgufWriter();
        w.AddString("general.architecture", "gpt2");
        w.AddString("general.name", "qw-convert");
        w.AddString("general.description", "converted from a QuantRunner .qw (QWR1) container");
        w.AddUInt32("general.file_type", GgmlType.FileTypeFor(ggmlType));
        w.AddUInt32("general.alignment", GgufWriter.DefaultAlignment);
        w.AddUInt32("general.quantization_version", 2);
        w.AddUInt32("gpt2.context_length", (uint)cfg.MaxCtx);
        w.AddUInt32("gpt2.embedding_length", (uint)cfg.HiddenSize);
        w.AddUInt32("gpt2.block_count", (uint)cfg.NumLayers);
        w.AddUInt32("gpt2.feed_forward_length", (uint)cfg.FfnDim);
        w.AddUInt32("gpt2.attention.head_count", (uint)cfg.NumHeads);
        w.AddFloat32("gpt2.attention.layer_norm_epsilon", 1e-5f);

        var pieces = QwNames.ReadTokens(qw.ConfigJson);
        if (pieces.Count == 0)
            throw new InvalidDataException(".qw has no tokenizer metadata — convert to GGUF needs it");
        // gguf metadata stores byte-unicode pieces (GgufModel.Load decodes them)
        w.AddStringArray("tokenizer.ggml.tokens", pieces.Select(p =>
            p is WordTokenizer.Pad or WordTokenizer.Unk or WordTokenizer.Bos or WordTokenizer.Eos
                ? p : GgufExporters.ByteEncode(p, leadingSpace: true)).ToList());
        w.AddStringArray("tokenizer.ggml.merges", new List<string>());
        w.AddString("tokenizer.ggml.model", "gpt2");
        w.AddUInt32Array("tokenizer.ggml.token_type",
            pieces.Select(s => s is WordTokenizer.Pad or WordTokenizer.Unk
                or WordTokenizer.Bos or WordTokenizer.Eos ? 3u : 1u).ToList());

        var counts = new Dictionary<uint, int>();
        // fused qkv reconstruction: collect wq/wk/wv row blocks per layer
        var qkvRows = new Dictionary<int, List<float[]>>();
        var qkvDims = new Dictionary<int, long[]>();
        foreach (var view in qw.Tensors.Values)
        {
            string? ggufName = QwNames.ToGguf(view.Name, out string kind);
            if (ggufName is null)
                continue;   // foreign tensor (llama/router/MoE names) — skip with intent
            if (kind == "qkv-part")
            {
                int i = int.Parse(view.Name[1..view.Name.IndexOf('.')]);
                if (!qkvRows.TryGetValue(i, out var rows)) qkvRows[i] = rows = new List<float[]>();
                qkvDims[i] = view.Dims;
                rows.Add(qw.ReadFloats(view));
                if (rows.Count < 3) continue;
                var merged = new float[rows.Sum(r => r.LongLength)];
                int off = 0;
                foreach (var r in rows) { Array.Copy(r, 0, merged, off, r.LongLength); off += (int)r.LongLength; }
                var dims = new long[] { qkvDims[i][0] * 3, qkvDims[i][1] };
                AddGgufTensor(w, ggufName, merged, dims, ggmlType, counts);
            }
            else
            {
                AddGgufTensor(w, ggufName, qw.ReadFloats(view), view.Dims, ggmlType, counts);
            }
        }
        var result = GgufExporters.Finish(w, outPath, counts);
        return new ConvertResult(outPath, "qw→gguf", result.Tensors, result.FileBytes, result.TypeReport);
    }

    private static void AddGgufTensor(GgufWriter w, string name, float[] data, long[] dims,
        uint ggmlType, Dictionary<uint, int> counts)
    {
        var tensor = new Tensor(data, dims.Select(d => (int)d).ToArray());
        uint type = GgufExporters.ChooseType(tensor, ggmlType, counts);
        w.AddTensor(name, type, data, dims);
    }

    private static ConvertResult QwToSafetensors(QwStore qw, string outPath, string dtype, int shards, int layersPerShard)
    {
        var st = new SafetensorsModel();
        st.Metadata["qw.source"] = "quantanet+quantrunner";
        foreach (var view in qw.Tensors.Values)
        {
            var floats = qw.ReadFloats(view);
            var shape = view.Dims.Select(d => (long)d).ToArray();
            switch (dtype.ToLowerInvariant())
            {
                case "f32": st.AddFloat32(view.Name, floats, shape); break;
                case "f16" or "bf16":
                {
                    var words = new ushort[floats.Length];
                    for (int i = 0; i < floats.Length; i++)
                        words[i] = dtype == "f16" ? Core.Float16.ToHalf(floats[i])
                            : Core.BFloat16.ToBFloat16(floats[i]);
                    var bytes = new byte[words.Length * 2];
                    for (int i = 0; i < words.Length; i++)
                    {
                        bytes[2 * i] = (byte)words[i];
                        bytes[2 * i + 1] = (byte)(words[i] >> 8);
                    }
                    st.AddRaw(new StTensor(view.Name, dtype == "f16" ? "F16" : "BF16", shape, bytes));
                    break;
                }
                default: throw new ArgumentException($"unknown dtype '{dtype}' — use f16 f32 bf16");
            }
        }
        st.Write(outPath);
        var files = new List<string> { outPath };
        if (shards > 1 || layersPerShard > 0)
        {
            var index = new Dictionary<string, string>();
            int per = layersPerShard > 0 ? layersPerShard : (int)Math.Ceiling(st.Tensors.Count / (double)shards);
            for (int s = 0; s * per < st.Tensors.Count; s++)
            {
                string part = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(outPath)) ?? ".",
                    $"{Path.GetFileNameWithoutExtension(outPath)}-{s + 1:D5}-of-????.safetensors");
                var shard = new SafetensorsModel();
                foreach (var kv in st.Metadata) shard.Metadata[kv.Key] = kv.Value;
                foreach (var t in st.Tensors.Skip(s * per).Take(per))
                    shard.AddRaw(t);
                shard.Write(part);
                files.Add(part);
                foreach (var t in st.Tensors.Skip(s * per).Take(per))
                    index[t.Name] = Path.GetFileName(part);
            }
            File.WriteAllText(Path.Combine(Path.GetDirectoryName(Path.GetFullPath(outPath)) ?? ".",
                Path.GetFileNameWithoutExtension(outPath) + ".index.json"),
                JsonSerializer.Serialize(new { weight_map = index }, new JsonSerializerOptions { WriteIndented = true }));
        }
        return new ConvertResult(outPath, "qw→safetensors", st.Tensors.Count,
            files.Sum(f => new FileInfo(f).Length), $"dtype {dtype}, {files.Count} file(s)");
    }

    // ---- analyze -----------------------------------------------------------------

    public sealed record AnalyzeOptions
    {
        public string Formats { get; init; } = "q4_0,q4_k,q6_k,q8_0,tri,b1,b1x,t1e,t1e_lo";
        public double TargetRelL2 { get; init; } = 0.05;
    }

    public sealed record QrAnalyzeRow(string Name, string SourceType, long SourceBytes,
        List<(string Format, double RelL2, long Bytes)> Candidates, string Recommended, long RecommendedBytes);

    public sealed record QrAnalyzeReport(string Source, double TargetRelL2, List<QrAnalyzeRow> Rows,
        long TotalSourceBytes, long TotalRecommendedBytes)
    {
        public double PotentialRatio => (double)TotalSourceBytes / Math.Max(1, TotalRecommendedBytes);
    }

    public static QrAnalyzeReport Analyze(string inQw, string? outputJson = null, AnalyzeOptions? options = null)
    {
        var opt = options ?? new AnalyzeOptions();
        var qw = QwStore.Open(inQw);
        var formats = opt.Formats.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries)
            .Select(QwFormatEx.Parse).ToList();
        var rows = new List<QrAnalyzeRow>();
        long totalSource = 0, totalRecommended = 0;
        foreach (var view in qw.Tensors.Values)
        {
            var floats = qw.ReadFloats(view);
            totalSource += view.SizeBytes;
            var candidates = new List<(string, double, long)>();
            string recommended = view.Format.Name();
            long recommendedBytes = view.SizeBytes;
            if (view.Dims.Length > 1)
            {
                foreach (var f in formats)
                {
                    long bytes;
                    try { bytes = QwDtypes.TensorBytes(view.NumElements, f); }
                    catch (ArgumentException) { continue; }   // block alignment — skip format
                    double rel = RelL2(floats, f);
                    candidates.Add((f.Name(), rel, bytes));
                    if (rel <= opt.TargetRelL2 && bytes < recommendedBytes)
                    {
                        recommended = f.Name();
                        recommendedBytes = bytes;
                    }
                }
            }
            totalRecommended += recommendedBytes;
            rows.Add(new QrAnalyzeRow(view.Name, view.Format.Name(), view.SizeBytes, candidates, recommended, recommendedBytes));
        }
        var report = new QrAnalyzeReport(inQw, opt.TargetRelL2, rows, totalSource, totalRecommended);
        if (outputJson is not null)
        {
            var payload = new Dictionary<string, object?>
            {
                ["source"] = report.Source,
                ["target_rell2"] = report.TargetRelL2,
                ["total_source_bytes"] = totalSource,
                ["total_recommended_bytes"] = totalRecommended,
                ["potential_ratio"] = report.PotentialRatio,
                ["tensors"] = rows.Select(r => new Dictionary<string, object?>
                {
                    ["name"] = r.Name, ["source_type"] = r.SourceType, ["source_bytes"] = r.SourceBytes,
                    ["candidates"] = r.Candidates.Select(c => new Dictionary<string, object?>
                        { ["format"] = c.Format, ["rell2"] = c.RelL2, ["bytes"] = c.Bytes }).ToList(),
                    ["recommended"] = r.Recommended, ["recommended_bytes"] = r.RecommendedBytes,
                }).ToList(),
            };
            File.WriteAllText(outputJson, JsonSerializer.Serialize(payload, new JsonSerializerOptions { WriteIndented = true }));
        }
        return report;
    }

    // ---- info / run / logits / synthesize / bench ---------------------------------

    /// <summary>QuantRunner-style parameter budget for a .qw file.</summary>
    public static string Info(string inQw)
    {
        var qw = QwStore.Open(inQw);
        long params_ = qw.Tensors.Values.Sum(v => v.NumElements);
        long bytes = qw.Tensors.Values.Sum(v => v.SizeBytes);
        var mix = qw.Tensors.Values.GroupBy(v => v.Format.Name()).OrderByDescending(g => g.Count());
        var buckets = new Dictionary<string, long>();
        foreach (var v in qw.Tensors.Values)
        {
            string bucket = v.Name.Contains(".wq") || v.Name.Contains(".wk") || v.Name.Contains(".wv")
                || v.Name.Contains(".wo") ? "attention"
                : v.Name.Contains(".w_up") || v.Name.Contains(".w_down") || v.Name.Contains(".w_gate")
                || v.Name.Contains(".e") ? "ffn"
                : v.Name.Contains("emb") ? "embedding"
                : v.Dims.Length <= 1 ? "norm/bias" : "other";
            buckets[bucket] = buckets.GetValueOrDefault(bucket) + v.NumElements;
        }
        double bpw = params_ > 0 ? bytes * 8.0 / params_ : 0;
        var cfg = QwModelConfig.FromJson(qw.ConfigJson);
        string source = qw.ConfigJson.TryGetProperty("source", out var src) ? src.GetString() ?? "?" : "?";
        var sb = new System.Text.StringBuilder();
        sb.AppendLine($"file      : {inQw}");
        sb.AppendLine($"config    : arch {cfg.Arch}, dim {cfg.HiddenSize}, {cfg.NumLayers} layer(s), vocab {cfg.VocabSize} ({source})");
        sb.AppendLine($"tensors   : {qw.Tensors.Count}, {params_:N0} parameters, {bytes:N0} payload bytes, effective {bpw:F2} bpw");
        sb.AppendLine("components: " + string.Join(", ", buckets.OrderBy(kv => -kv.Value).Select(kv => $"{kv.Key} {kv.Value:N0}")));
        sb.AppendLine("formats   : " + string.Join(", ", mix.Select(g => $"{g.Count()}× {g.Key}")));
        return sb.ToString().TrimEnd();
    }

    /// <summary>Loads a QuantaNet gpt2-family .qw into a runnable model. QuantRunner
    /// llama/MoE/GLM-5 containers run in the reference engine, not here — the guard
    /// says so instead of guessing.</summary>
    public static GgufModel Load(string inQw)
    {
        var qw = QwStore.Open(inQw);
        var cfg = QwModelConfig.FromJson(qw.ConfigJson);
        if (cfg.Arch != "gpt2")
            throw new NotSupportedException(
                $"arch '{cfg.Arch}' is a QuantRunner-runtime model (llama/MoE/GLM-5 shapes with RoPE/RMS-norm forward) — " +
                "run it with the QuantRunner engine; QuantaNet runs its own gpt2-family .qw files.");
        var pieces = QwNames.ReadTokens(qw.ConfigJson);
        if (pieces.Count == 0)
            throw new InvalidDataException(".qw has no tokenizer metadata — run needs it");
        var tok = WordTokenizer.FromTokenList(pieces);

        int D = cfg.HiddenSize, F = (int)cfg.FfnDim, L = cfg.NumLayers, V = tok.VocabSize;
        int Ctx = cfg.MaxCtx;
        var model = new TinyTransformer(new TransformerConfig(V, Dim: D, Heads: cfg.NumHeads,
            Layers: L, Context: Ctx, Ffn: F)) { Name = "qw-model" };
        float[] Get(string name)
        {
            if (!qw.Has(name))
                throw new InvalidDataException($".qw is missing tensor '{name}' (was the source filtered?)");
            return qw.ReadFloats(name);
        }
        model.Wte = new Tensor(Get("tok_emb"), V, D);
        model.Wpe = new Tensor(Get("qnet.pos_emb"), Ctx, D);
        model.LnFG = new Tensor(Get("final_norm"), D);
        model.LnFB = new Tensor(Get("qnet.final_norm.bias"), D);
        for (int l = 0; l < L; l++)
        {
            model.Ln1G[l] = new Tensor(Get($"l{l}.attn_norm"), D);
            model.Ln1B[l] = new Tensor(Get($"qnet.l{l}.attn_norm.bias"), D);
            // fused qkv: canonical wq|wk|wv row blocks merge back into our fused Wqkv
            var wq = Get($"l{l}.wq");
            var wk = Get($"l{l}.wk");
            var wv = Get($"l{l}.wv");
            var qkv = new float[wq.LongLength + wk.LongLength + wv.LongLength];
            Array.Copy(wq, 0, qkv, 0, wq.LongLength);
            Array.Copy(wk, 0, qkv, wq.LongLength, wk.LongLength);
            Array.Copy(wv, 0, qkv, wq.LongLength + wk.LongLength, wv.LongLength);
            model.Wqkv[l] = new Tensor(qkv, 3 * D, D);
            model.Bqkv[l] = new Tensor(Get($"qnet.l{l}.bqkv"), 3 * D);
            model.Wo[l] = new Tensor(Get($"l{l}.wo"), D, D);
            model.Bo[l] = new Tensor(Get($"qnet.l{l}.bo"), D);
            model.Ln2G[l] = new Tensor(Get($"l{l}.ffn_norm"), D);
            model.Ln2B[l] = new Tensor(Get($"qnet.l{l}.ffn_norm.bias"), D);
            model.W1[l] = new Tensor(Get($"l{l}.w_up"), F, D);
            model.B1[l] = new Tensor(Get($"qnet.l{l}.b1"), F);
            model.W2[l] = new Tensor(Get($"l{l}.w_down"), D, F);
            model.B2[l] = new Tensor(Get($"qnet.l{l}.b2"), D);
        }
        return GgufModel.Wrap(model, tok);
    }

    public static string Run(string inQw, string prompt, int maxNewTokens = 16,
        float temperature = 0.8f, int topK = 0, int seed = 1234)
        => Load(inQw).Run(prompt, maxNewTokens, temperature, topK, seed);

    public static List<(string Token, int Id, float Prob)> Logits(string inQw, string prompt, int k = 5)
        => Load(inQw).TopK(prompt, k);

    public sealed record SynthesizeOptions
    {
        public int Dim { get; init; } = 512;
        public int Layers { get; init; } = 4;
        public int Heads { get; init; } = 8;
        public int Ffn { get; init; } = 1408;
        public int Vocab { get; init; } = 1024;
        public string Fmt { get; init; } = "q4_k";
        public int Seed { get; init; } = 42;
        public int ReserveMb { get; init; }
        public bool Glm5 { get; init; }
    }

    public sealed record SynthesizeResult(string Path, int Tensors, long FileBytes, string Detail);

    /// <summary>Byte-identical port of QuantRunner's `synthesize` (dense llama shape):
    /// same defaults, same 256-rounding, same seeded RNG stream, same plan order —
    /// the output file is identical to the reference engine's for identical arguments.</summary>
    public static SynthesizeResult Synthesize(string outPath, SynthesizeOptions? options = null)
    {
        var opt = options ?? new SynthesizeOptions();
        if (opt.Glm5)
            throw new NotSupportedException("QuantRunner's --glm5 hybrid shape (mHC + KDA + MLA + GLM-MoE) " +
                                            "runs in the reference engine — QuantaNet does not synthesize it.");
        QwSynth.Write(outPath, opt.Dim, opt.Layers, opt.Heads, opt.Ffn, opt.Vocab,
            experts: 0, active: 0, quant: opt.Fmt, seed: opt.Seed, reserveMb: opt.ReserveMb > 0 ? opt.ReserveMb : null);
        var qw = QwStore.Open(outPath);
        var mix = qw.Tensors.Values.GroupBy(v => v.Format.Name()).OrderByDescending(g => g.Count())
            .Select(g => $"{g.Count()}× {g.Key}");
        return new SynthesizeResult(outPath, qw.Tensors.Count, new FileInfo(outPath).Length,
            string.Join(", ", mix));
    }

    public sealed record QrBenchRow(string Format, long Bytes, double QuantizeMBs, double DequantizeMBs, double Cosine);

    /// <summary>Quantize/dequantize throughput across GGML formats and the native ladder.</summary>
    public static List<QrBenchRow> Bench(int iterations = 4)
    {
        var rng = new Random(42);
        var x = new float[512 * 512];
        for (int i = 0; i < x.Length; i++)
        {
            double u1 = 1.0 - rng.NextDouble(), u2 = rng.NextDouble();
            x[i] = (float)(Math.Sqrt(-2 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2));
        }
        var rows = new List<QrBenchRow>();
        foreach (var name in new[] { "f16", "q8_0", "q4_0", "q4_k", "q6_k", "tri", "b1", "b1x", "t1e", "t1e_lo", "i8" })
        {
            var f = QwFormatEx.Parse(name);
            var sw = System.Diagnostics.Stopwatch.StartNew();
            byte[] last = new byte[QwDtypes.TensorBytes(x.LongLength, f)];
            QwKernels.Quantize(f, x, last);
            sw.Stop();
            double qMbs = last.LongLength * iterations / sw.Elapsed.TotalSeconds / (1024 * 1024);

            sw.Restart();
            float[] acc = Array.Empty<float>();
            for (int i = 0; i < iterations; i++)
            {
                acc = new float[x.LongLength];
                QwKernels.Dequantize(f, last, acc);
            }
            sw.Stop();
            double dMbs = x.Length * 4L * iterations / sw.Elapsed.TotalSeconds / (1024 * 1024);

            double dot = 0, na = 0, nb = 0;
            for (int i = 0; i < x.Length; i++)
            {
                dot += (double)x[i] * acc[i];
                na += (double)x[i] * x[i];
                nb += (double)acc[i] * acc[i];
            }
            rows.Add(new QrBenchRow(f.Name(), last.LongLength, qMbs, dMbs, dot / Math.Sqrt(na * nb)));
        }
        return rows;
    }

    // ---- internals -----------------------------------------------------------------

    private static string Stringify(object v) => v switch
    {
        string s => s,
        bool b => b ? "true" : "false",
        byte or sbyte or ushort or short or uint or int or ulong or long =>
            System.Convert.ToString(v, System.Globalization.CultureInfo.InvariantCulture)!,
        float f => f.ToString("0.0########", System.Globalization.CultureInfo.InvariantCulture),
        double d => d.ToString("0.0########", System.Globalization.CultureInfo.InvariantCulture),
        List<object> list => JsonSerializer.Serialize(list),
        _ => v?.ToString() ?? "",
    };

    private static uint GetU32(Dictionary<string, string> meta, params string[] keys)
    {
        foreach (var k in keys)
            if (meta.TryGetValue(k, out var v) && uint.TryParse(v, out uint u))
                return u;
        throw new InvalidDataException($"metadata key '{keys[0]}' missing (needed for .qw config)");
    }

    private static List<string> ReadTokenizerPieces(GgufReader reader)
    {
        var pieces = new List<string>();
        if (reader.Metadata.TryGetValue("tokenizer.ggml.tokens", out var v) && v is List<object> list)
            foreach (var item in list) pieces.Add(GgufExporters.ByteDecode(item?.ToString() ?? ""));
        return pieces;
    }
}
