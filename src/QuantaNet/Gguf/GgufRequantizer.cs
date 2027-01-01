using System.Text.Json;
using QuantaNet.Core;

namespace QuantaNet.Gguf;

/// <summary>
/// GGUF→GGUF requantization and format analysis (the QuantRunner `requant` /
/// `analyze` pattern, applied to QuantaNet GGUFs):
/// <list type="bullet">
/// <item><see cref="Requant"/> — one streaming dequantize→requantize pass over an
/// existing GGUF, preserving every metadata key (tokenizer included). 1-D tensors
/// (norms/biases) stay F32 — the same "except 1d tensors" rule llama.cpp's quantizer
/// uses. A per-tensor relative-L2 gate (<c>--max-rell2</c>) keeps the source type
/// when the new format would lose too much accuracy, and <c>--dry-run</c> prints the
/// plan without writing.</item>
/// <item><see cref="Analyze"/> — measures relL2 and packed bytes for every tensor ×
/// candidate format, picks the smallest format that meets a relL2 target, and writes
/// a JSON report <see cref="Requant"/> can be driven from (the QuantRunner
/// analyze→requant loop).</item>
/// </list>
/// </summary>
public static class GgufRequantizer
{
    public sealed record RequantRow(
        string Name, long Elements, string FromType, string ToType,
        double RelL2, long BytesBefore, long BytesAfter, string Decision);

    public sealed record RequantReport(
        string SourcePath, string? OutputPath, bool DryRun, double MaxRelL2,
        List<RequantRow> Rows, long BytesBefore, long BytesAfter)
    {
        public double OverallRatio => (double)BytesBefore / Math.Max(1, BytesAfter);
    }

    /// <param name="only">Optional regex; only matching tensor names are requantized.</param>
    /// <param name="exclude">Optional regex; matching tensor names keep their source type.</param>
    /// <param name="maxRelL2">Relative-L2 gate; a tensor whose relL2 under the target
    /// format exceeds this keeps its source type.</param>
    public static RequantReport Requant(
        string inPath, string outPath, uint ggmlType,
        string? only = null, string? exclude = null,
        double maxRelL2 = 1.0, bool dryRun = false)
    {
        var reader = new GgufReader(inPath);
        var include = only is null ? null : new System.Text.RegularExpressions.Regex(only);
        var skip = exclude is null ? null : new System.Text.RegularExpressions.Regex(exclude);

        var rows = new List<RequantRow>();
        long bytesBefore = 0, bytesAfter = 0;
        var planned = new List<(string Name, uint Type, float[] Data, long[] Shape)>();

        foreach (var (name, info) in reader.Tensors)
        {
            var floats = reader.ReadTensor(name);
            long[] shape = info.Ne.Reverse().ToArray();      // ne → logical outer-first
            long elements = GgufReader.Nelements(info.Ne);
            long before = info.Bytes;
            bytesBefore += before;

            uint target;
            string decision;
            double relL2 = 0;
            if (info.Ne.Length <= 1)
            {
                target = GgmlType.F32;
                decision = "1-D → stays F32";
            }
            else if ((skip?.IsMatch(name) ?? false) || (include is { } r && !r.IsMatch(name)))
            {
                target = info.Type;
                decision = skip?.IsMatch(name) ?? false ? "excluded by --exclude" : "not matched by --only";
            }
            else if (info.Type == ggmlType)
            {
                target = info.Type;
                decision = "already this format (byte-stable requant)";
            }
            else
            {
                bool fits = shape[^1] % GgmlType.BlockSize(ggmlType) == 0;
                uint candidate = fits ? ggmlType : GgmlType.F16;
                relL2 = RelL2(floats, GgmlQuant.DequantizeRow(
                    GgmlQuant.QuantizeRow(floats, candidate), candidate, elements));
                if (relL2 > maxRelL2)
                {
                    target = info.Type;
                    decision = $"relL2 {relL2:F4} > {maxRelL2} — kept {GgmlType.Name(info.Type)}";
                }
                else
                {
                    long candidateBytes = GgufWriter.TensorByteSize(candidate, shape);
                    if (candidateBytes >= before)
                    {
                        target = info.Type;
                        decision = $"target not smaller ({candidateBytes:N0} ≥ {before:N0}) — kept {GgmlType.Name(info.Type)}";
                    }
                    else
                    {
                        target = candidate;
                        decision = fits ? "requantized" : "inner dim ragged → F16";
                    }
                }
            }

            long after = GgufWriter.TensorByteSize(target, shape);
            bytesAfter += after;
            rows.Add(new RequantRow(name, elements, GgmlType.Name(info.Type), GgmlType.Name(target),
                relL2, before, after, decision));
            planned.Add((name, target, floats, shape));
        }

        if (!dryRun)
        {
            var w = new GgufWriter();
            CopyMetadata(reader, w);
            var counts = new Dictionary<uint, int>();
            foreach (var (name, type, data, shape) in planned)
            {
                w.AddTensor(name, type, data, shape);
                counts[type] = counts.TryGetValue(type, out int c) ? c + 1 : 1;
            }
            w.Write(outPath);
            // self-verify like every other export
            var report = GgufDiagnostics.Inspect(outPath);
            if (!report.SpecValid)
                throw new InvalidOperationException("requant output failed spec validation:\n" + report.Render());
            var check = new GgufReader(outPath);
            foreach (var (name, info) in check.Tensors)
            {
                long expect = GgufReader.Nelements(info.Ne);
                if (check.ReadTensor(name).LongLength != expect)
                    throw new InvalidOperationException($"requant roundtrip failed for '{name}'.");
            }
        }
        return new RequantReport(inPath, dryRun ? null : outPath, dryRun, maxRelL2, rows, bytesBefore, bytesAfter);
    }

    /// <summary>Requantizes using the per-tensor recommendations of an analyze report.</summary>
    public static RequantReport RequantFromReport(
        string inPath, string outPath, string reportJson, double? overrideMaxRelL2 = null, bool dryRun = false)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(reportJson));
        var chosen = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var row in doc.RootElement.GetProperty("tensors").EnumerateArray())
            chosen[row.GetProperty("name").GetString()!] = row.GetProperty("recommended").GetString()!;
        var reader = new GgufReader(inPath);
        var rows = new List<RequantRow>();
        long bytesBefore = 0, bytesAfter = 0;
        var planned = new List<(string Name, uint Type, float[] Data, long[] Shape)>();
        foreach (var (name, info) in reader.Tensors)
        {
            var floats = reader.ReadTensor(name);
            long[] shape = info.Ne.Reverse().ToArray();
            bytesBefore += info.Bytes;
            uint target = info.Type;
            string decision = "not in report";
            if (chosen.TryGetValue(name, out string? rec) && TypeFromName(rec) is uint t)
            {
                target = t;
                decision = info.Type == t ? "already optimal" : $"from analyze report → {rec}";
                if (shape.Length > 1 && shape[^1] % GgmlType.BlockSize(t) != 0)
                {
                    target = GgmlType.F16;
                    decision = $"report suggested {rec} but inner dim is ragged → F16";
                }
            }
            long after = GgufWriter.TensorByteSize(target, shape);
            bytesAfter += after;
            rows.Add(new RequantRow(name, GgufReader.Nelements(info.Ne), GgmlType.Name(info.Type),
                GgmlType.Name(target), double.NaN, info.Bytes, after, decision));
            planned.Add((name, target, floats, shape));
        }
        if (!dryRun)
        {
            var w = new GgufWriter();
            CopyMetadata(reader, w);
            foreach (var (name, type, data, shape) in planned) w.AddTensor(name, type, data, shape);
            w.Write(outPath);
        }
        return new RequantReport(inPath, dryRun ? null : outPath, dryRun, overrideMaxRelL2 ?? double.NaN, rows, bytesBefore, bytesAfter);
    }

    // ---- analyze ------------------------------------------------------------

    public sealed record AnalyzeRow(
        string Name, long Elements, string SourceType, long SourceBytes,
        List<(string Format, double RelL2, long Bytes)> Candidates,
        string Recommended, long RecommendedBytes);

    public sealed record AnalyzeReport(
        string SourcePath, double TargetRelL2, List<AnalyzeRow> Rows,
        long TotalSourceBytes, long TotalRecommendedBytes)
    {
        public double PotentialRatio => (double)TotalSourceBytes / Math.Max(1, TotalRecommendedBytes);
    }

    public static AnalyzeReport Analyze(string inPath, IReadOnlyList<uint> formats, double targetRelL2 = 0.05)
    {
        var reader = new GgufReader(inPath);
        var rows = new List<AnalyzeRow>();
        long totalSource = 0, totalRecommended = 0;
        foreach (var (name, info) in reader.Tensors)
        {
            var floats = reader.ReadTensor(name);
            long elements = GgufReader.Nelements(info.Ne);
            totalSource += info.Bytes;
            var candidates = new List<(string, double, long)>();
            string recommended = GgmlType.Name(info.Type);
            long recommendedBytes = info.Bytes;
            if (info.Ne.Length > 1)
            {
                foreach (var f in formats.OrderBy(f => (double)GgmlType.TypeSize(f) / GgmlType.BlockSize(f)))
                {
                    if (elements % GgmlType.BlockSize(f) != 0) continue;    // shape can't use this format
                    var deq = GgmlQuant.DequantizeRow(GgmlQuant.QuantizeRow(floats, f), f, elements);
                    double rel = RelL2(floats, deq);
                    long bytes = GgufWriter.TensorByteSize(f, info.Ne.Reverse().ToArray());
                    candidates.Add((GgmlType.Name(f), rel, bytes));
                    if (rel <= targetRelL2 && bytes < recommendedBytes)
                    {
                        recommended = GgmlType.Name(f);
                        recommendedBytes = bytes;
                    }
                }
            }
            totalRecommended += recommendedBytes;
            rows.Add(new AnalyzeRow(name, elements, GgmlType.Name(info.Type), info.Bytes,
                candidates, recommended, recommendedBytes));
        }
        return new AnalyzeReport(inPath, targetRelL2, rows, totalSource, totalRecommended);
    }

    public static string ToJson(AnalyzeReport report)
    {
        var rows = new List<object>();
        foreach (var r in report.Rows)
        {
            rows.Add(new Dictionary<string, object?>
            {
                ["name"] = r.Name,
                ["elements"] = r.Elements,
                ["source_type"] = r.SourceType,
                ["source_bytes"] = r.SourceBytes,
                ["candidates"] = r.Candidates.Select(c => new Dictionary<string, object?>
                    { ["format"] = c.Format, ["rell2"] = c.RelL2, ["bytes"] = c.Bytes }).ToList(),
                ["recommended"] = r.Recommended,
                ["recommended_bytes"] = r.RecommendedBytes,
            });
        }
        var payload = new Dictionary<string, object?>
        {
            ["source"] = report.SourcePath,
            ["target_rell2"] = report.TargetRelL2,
            ["total_source_bytes"] = report.TotalSourceBytes,
            ["total_recommended_bytes"] = report.TotalRecommendedBytes,
            ["potential_ratio"] = report.PotentialRatio,
            ["tensors"] = rows,
        };
        return JsonSerializer.Serialize(payload, new JsonSerializerOptions { WriteIndented = true });
    }

    // ---- gguf ↔ safetensors conversion ---------------------------------------

    /// <summary>Converts any QuantaNet-readable GGUF into a plain F32 safetensors
    /// (logical shapes preserved; string/number/bool metadata copied as gguf.* keys).</summary>
    public static int ToSafetensors(string ggufPath, string stPath)
    {
        var reader = new GgufReader(ggufPath);
        var st = new Safetensors.SafetensorsModel();
        foreach (var kv in reader.Metadata)
        {
            switch (kv.Value)
            {
                case string s: st.Metadata[$"gguf.{kv.Key}"] = s; break;
                case bool b: st.Metadata[$"gguf.{kv.Key}"] = b ? "true" : "false"; break;
                case byte or sbyte or ushort or short or uint or int or ulong or long or float or double:
                    st.Metadata[$"gguf.{kv.Key}"] = Convert.ToString(kv.Value, System.Globalization.CultureInfo.InvariantCulture)!;
                    break;
                // arrays are carried in the tensors themselves; skip to keep the header small
            }
        }
        st.Metadata["quantanet.dequantized_from"] = Path.GetFileName(ggufPath);
        foreach (var (name, info) in reader.Tensors)
        {
            var floats = reader.ReadTensor(name);
            long[] shape = info.Ne.Reverse().ToArray();
            st.AddFloat32(name, floats, shape);
        }
        st.Write(stPath);
        return st.Tensors.Count;
    }

    /// <summary>Converts a safetensors file (plain or QuantaNet-quantized) into a GGUF.
    /// 1-D tensors stay F32; 2-D tensors use <paramref name="ggmlType"/> with the F16
    /// ragged-dim fallback — the same rules the native exporters follow.</summary>
    public static GgufExporters.ExportResult ToGguf(string stPath, string ggufPath, uint ggmlType = GgmlType.Q8_0)
    {
        var model = Safetensors.SafetensorsModel.Load(stPath);
        var w = new GgufWriter();
        w.AddString("general.architecture", "quantanet");
        w.AddString("general.name", Path.GetFileNameWithoutExtension(stPath));
        w.AddString("general.description", "converted from safetensors by QuantaNet (quantanet convert)");
        w.AddUInt32("general.file_type", GgmlType.FileTypeFor(ggmlType));
        w.AddUInt32("general.alignment", GgufWriter.DefaultAlignment);
        w.AddUInt32("general.quantization_version", 2);
        foreach (var kv in model.Metadata)
            if (kv.Key.StartsWith("quantanet.")) w.AddString(kv.Key, kv.Value);
        var counts = new Dictionary<uint, int>();
        foreach (var t in model.Tensors)
        {
            var floats = t.ToFloats();
            var shape = (t.IsQuantized ? t.Quantized.Shape.Select(d => (long)d).ToArray() : t.Shape)
                .Select(d => (long)d).ToArray();
            var tensor = new Tensor(floats, shape.Select(d => (int)d).ToArray());
            uint type = GgufExporters.ChooseType(tensor, ggmlType, counts);
            w.AddTensor(t.Name, type, floats, shape);
        }
        return GgufExporters.Finish(w, ggufPath, counts);
    }

    public static uint? TypeFromName(string name) => name.ToLowerInvariant() switch
    {
        "f32" => GgmlType.F32,
        "f16" => GgmlType.F16,
        "q8_0" => GgmlType.Q8_0,
        "q4_0" => GgmlType.Q4_0,
        "q4_1" => GgmlType.Q4_1,
        "q5_0" => GgmlType.Q5_0,
        "q5_1" => GgmlType.Q5_1,
        "q2_k" => GgmlType.Q2_K,
        "q4_k" => GgmlType.Q4_K,
        "q6_k" => GgmlType.Q6_K,
        _ => null,
    };

    // ---- helpers ------------------------------------------------------------

    /// <summary>Relative L2 error: ‖x − x̂‖ / ‖x‖ (0 for the all-zero tensor).</summary>
    public static double RelL2(float[] original, float[] dequantized)
    {
        double se = 0, s0 = 0;
        for (int i = 0; i < original.Length; i++)
        {
            double d = original[i] - dequantized[i];
            se += d * d;
            s0 += (double)original[i] * original[i];
        }
        return s0 > 0 ? Math.Sqrt(se / s0) : 0;
    }

    private static void CopyMetadata(GgufReader reader, GgufWriter w)
    {
        foreach (var kv in reader.Metadata)
        {
            var (type, value) = kv.Value switch
            {
                byte v => (GgufValueType.UInt8, (object)v),
                sbyte v => (GgufValueType.Int8, v),
                ushort v => (GgufValueType.UInt16, v),
                short v => (GgufValueType.Int16, v),
                uint v => (GgufValueType.UInt32, v),
                int v => (GgufValueType.Int32, v),
                float v => (GgufValueType.Float32, v),
                bool v => (GgufValueType.Bool, v),
                string v => (GgufValueType.String, v),
                ulong v => (GgufValueType.UInt64, v),
                long v => (GgufValueType.Int64, v),
                double v => (GgufValueType.Float64, v),
                List<object> v when v.Count > 0 => (GgufValueType.Array, v),
                List<object> => (GgufValueType.Array, new List<object>()),
                _ => (GgufValueType.String, kv.Value?.ToString() ?? ""),
            };
            w.AddValue(kv.Key, type, value);
        }
    }
}
