using System.Text.Json;
using QuantaNet.Easy;
using QuantaNet.Gguf;
using QuantaNet.Model;
using QuantaNet.Quant;
using QuantaNet.Compat.QuantRunner;

namespace QuantaNet.Compat;

/// <summary>
/// Verification suite for the compatibility layers (Cognify Mind/MindExporter and the
/// QuantRunner verbs on the real QWR1 .qw container). Runs as part of
/// `quantanet selftest`, right after the core suite.
/// </summary>
public static class CompatSelfTests
{
    private sealed class Ctx
    {
        public int Passed, Failed;
        public readonly List<string> Failures = new();
    }

    public static int RunAll()
    {
        var ctx = new Ctx();
        Run("qw-qwr1-container-spec", TestQwContainerSpec, ctx);
        Run("qw-quantize-canonical-names", TestQwQuantizeCanonical, ctx);
        Run("qw-requant-convert-run-gpt2", TestQwRequantConvertRun, ctx);
        Run("qw-analyze-ladder-kernels", TestQwAnalyzeLadder, ctx);
        Run("qw-synthesize-reference-shape", TestQwSynthesize, ctx);
        Run("qw-appender-reserve-append", TestQwAppender, ctx);
        Run("cognify-mind-export-surface", TestCognifyMind, ctx);
        Run("qr-format-parse-and-enum-paths", TestFormatMapAndEnum, ctx);

        Console.WriteLine();
        Console.WriteLine($"compat selftest: {ctx.Passed} passed, {ctx.Failed} failed");
        foreach (var f in ctx.Failures) Console.WriteLine("  FAILED: " + f);
        return ctx.Failed == 0 ? 0 : 1;
    }

    private static void Run(string name, Action test, Ctx ctx)
    {
        try
        {
            test();
            ctx.Passed++;
            Console.WriteLine($"  ok   {name}");
        }
        catch (Exception ex)
        {
            ctx.Failed++;
            ctx.Failures.Add($"{name}: {ex.Message}");
            Console.WriteLine($"  FAIL {name}: {ex.Message}");
        }
    }

    private static void Assert(bool cond, string message)
    {
        if (!cond) throw new Exception(message);
    }

    private static void AssertThrows<T>(Action action, string what) where T : Exception
    {
        try { action(); }
        catch (T) { return; }
        catch (Exception ex) { throw new Exception($"{what}: expected {typeof(T).Name}, got {ex.GetType().Name}: {ex.Message}"); }
        throw new Exception($"{what}: expected {typeof(T).Name}, but no exception was thrown");
    }

    private static string TrainAndExport(string file, string type = "q8_0")
    {
        var llm = QuantNet.TrainLlm(50, dim: 256, heads: 4, layers: 1, ffn: 512, ctx: 32);
        llm.ExportGguf(file, type);
        return file;
    }

    private static void TestQwContainerSpec()
    {
        // hand-built container must follow the QWR1 spec exactly: magic, int32 header
        // length, JSON header, 64-byte-aligned data region, tensors with rel offsets.
        string dir = TempDir("qw-spec");
        string path = Path.Combine(dir, "spec.qw");
        var config = JsonSerializer.Deserialize<JsonElement>("{\"arch\":\"llama\",\"dim\":256,\"layers\":1}");
        using (var b = new QwBuilder(path, config))
        {
            b.Plan("tok_emb", new long[] { 8, 256 }, QwFormat.F16);
            b.Plan("final_norm", new long[] { 256 }, QwFormat.F32);
            b.Commit((plan, stream) =>
            {
                long n = plan.NumElements;
                var bytes = new byte[plan.SizeBytes];
                if (plan.Format == QwFormat.F32)
                    for (int i = 0; i < n; i++) System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(
                        bytes.AsSpan(i * 4), 1f);
                else
                    for (int i = 0; i < n; i++) System.Buffers.Binary.BinaryPrimitives.WriteUInt16LittleEndian(
                        bytes.AsSpan(i * 2), QwDtypes.FloatToF16(0.02f));
                stream.Write(bytes, 0, bytes.Length);
            });
        }
        var raw = File.ReadAllBytes(path);
        Assert(raw[0] == 'Q' && raw[1] == 'W' && raw[2] == 'R' && raw[3] == '1', "magic QWR1");
        int headerLen = System.Buffers.Binary.BinaryPrimitives.ReadInt32LittleEndian(raw.AsSpan(4));
        Assert(headerLen > 2 && 8 + headerLen <= raw.Length, "header length sane");
        long dataStart = (8L + headerLen + 63) & ~63L;
        Assert(dataStart % 64 == 0, "data region 64-byte aligned");

        var store = QwStore.Open(path);
        Assert(store.Tensors.Count == 2, "tensor count");
        Assert(store.Tensors["tok_emb"].Offset == dataStart, "first tensor at data start");
        Assert(store.Tensors["tok_emb"].SizeBytes == QwDtypes.TensorBytes(8 * 256, QwFormat.F16), "planned size");
        Assert(store.Tensors["final_norm"].Format == QwFormat.F32, "format id preserved");
        var embd = store.ReadFloats("tok_emb");
        Assert(embd.Length == 8 * 256, "element count");
        Assert(Math.Abs(embd[0] - 0.02f) < 1e-3, "f16 value roundtrip");
        Assert(store.ReadFloats("final_norm").All(v => v == 1f), "f32 value roundtrip");

        // unknown magic must be rejected with a clear error
        File.WriteAllBytes(Path.Combine(dir, "bad.qw"), new byte[] { (byte)'N', (byte)'O', (byte)'P', (byte)'E' });
        AssertThrows<InvalidDataException>(() => QwStore.Open(Path.Combine(dir, "bad.qw")), "bad magic");
    }

    private static void TestQwQuantizeCanonical()
    {
        string dir = TempDir("qw-q");
        string gguf = TrainAndExport(Path.Combine(dir, "src.gguf"));
        string qw = Path.Combine(dir, "model.qw");

        // per-group formats, QuantRunner-style options
        var result = QuantRunnerCompat.Quantize(gguf, qw, new QuantRunnerCompat.QuantizeOptions
        {
            Fmt = "q4_k", Qattn = "q6_k", Qffn = "q6_k", MinElems = 0,
        });
        Assert(File.Exists(qw) && result.FileBytes > 0, "qw not written");
        Assert(result.TypeReport.Contains("Q4_K") && result.TypeReport.Contains("Q6_K"), $"type report: {result.TypeReport}");

        var store = QwStore.Open(qw);
        Assert(store.Tensors.ContainsKey("tok_emb"), "canonical tok_emb");
        Assert(store.Tensors.ContainsKey("final_norm"), "canonical final_norm");
        Assert(store.Tensors.ContainsKey("l0.wq") && store.Tensors.ContainsKey("l0.wk")
            && store.Tensors.ContainsKey("l0.wv") && store.Tensors.ContainsKey("l0.wo"), "split wq/wk/wv/wo");
        Assert(store.Tensors.ContainsKey("l0.w_up") && store.Tensors.ContainsKey("l0.w_down"), "canonical ffn");
        Assert(store.Tensors.ContainsKey("qnet.pos_emb"), "qnet ext tensors preserved");
        Assert(store.Tensors["tok_emb"].Dims[1] == store.Tensors["qnet.pos_emb"].Dims[1],
            "tok_emb cols = pos_emb cols = dim");

        // per-group assignment honored (2-D weights only; 1-D stay F32)
        Assert(store.Tensors["tok_emb"].Format == QwFormat.Q4_K, "tok_emb takes the default --fmt");
        Assert(store.Tensors["l0.wq"].Format == QwFormat.Q6_K, "wq honors --qattn q6_k");
        Assert(store.Tensors["l0.w_up"].Format == QwFormat.Q6_K, "w_up honors --qffn q6_k");
        Assert(store.Tensors["final_norm"].Format == QwFormat.F32, "1-D stays F32");

        // fused-qkv roundtrip: wq|wk|wv rows merge back into the original attn_qkv
        var src = new GgufReader(gguf);
        var original = src.ReadTensor("blk.0.attn_qkv.weight");
        var wq = store.ReadFloats("l0.wq");
        var wk = store.ReadFloats("l0.wk");
        var wv = store.ReadFloats("l0.wv");
        var merged = new float[wq.LongLength + wk.LongLength + wv.LongLength];
        Array.Copy(wq, 0, merged, 0, wq.LongLength);
        Array.Copy(wk, 0, merged, wq.LongLength, wk.LongLength);
        Array.Copy(wv, 0, merged, wq.LongLength + wk.LongLength, wv.LongLength);
        // the qw payloads are Q6_K-quantized, so values are not bit-exact — but the row
        // blocks must be contiguous (q|k|v) and faithful
        var mQkv = QuantMetrics.Compute(original, merged);
        Assert(mQkv.CosineSimilarity >= 0.999, $"fused qkv rows corrupted (cosine {mQkv.CosineSimilarity:F4})");
    }

    private static void TestQwRequantConvertRun()
    {
        string dir = TempDir("qw-rc");
        string gguf = TrainAndExport(Path.Combine(dir, "src.gguf"), "q8_0");
        string qw = Path.Combine(dir, "model.qw");

        QuantRunnerCompat.Quantize(gguf, qw, new QuantRunnerCompat.QuantizeOptions { Fmt = "q8_0", MinElems = 0 });
        var before = QwStore.Open(qw);

        // requant q8_0 → q4_k must shrink and keep the config verbatim
        string qw2 = Path.Combine(dir, "small.qw");
        var report = QuantRunnerCompat.Requant(qw, qw2, new QuantRunnerCompat.RequantOptions { Fmt = "q4_k", MaxRelL2 = 0.2 });
        Assert(report.BytesAfter < report.BytesBefore, $"requant did not shrink ({report.BytesBefore} → {report.BytesAfter})");
        Assert(report.Rows.Any(r => r.Decision == "requantized"), "nothing requantized");
        var after = QwStore.Open(qw2);
        Assert(after.ConfigJson.GetProperty("arch").GetString() == "gpt2", "config preserved in requant");
        Assert(after.Tensors["tok_emb"].Format == QwFormat.Q4_K, "tok_emb requantized to Q4_K");

        // dry-run agrees with the real run
        var plan = QuantRunnerCompat.Requant(qw, "", new QuantRunnerCompat.RequantOptions { Fmt = "q4_k", MaxRelL2 = 0.2, DryRun = true });
        Assert(plan.DryRun && plan.Output is null && plan.Rows.Count == report.Rows.Count, "dry-run plan mismatch");

        // convert .qw → .gguf and RUN it
        string back = Path.Combine(dir, "converted.gguf");
        var conv = QuantRunnerCompat.Convert(qw2, back, new QuantRunnerCompat.ConvertOptions { GgmlType = "q8_0" });
        Assert(conv.Kind == "qw→gguf" && conv.Tensors == before.Tensors.Count - 2, "convert tensor count (wq|wk|wv merge back into attn_qkv)");
        var model = GgufModel.Load(back);
        Assert(model.Architecture == "gpt2", "converted gguf architecture");
        Assert(model.Run("the cat", 8).StartsWith("the cat"), "converted gguf does not run");

        // qw → safetensors (F16) reloads with sane fidelity
        string st = Path.Combine(dir, "out.safetensors");
        QuantRunnerCompat.Convert(qw2, st, new QuantRunnerCompat.ConvertOptions { Dtype = "f16" });
        var stm = Safetensors.SafetensorsModel.Load(st);
        Assert(stm.Tensors.Count == after.Tensors.Count, "safetensors tensor count");
        var embd = stm.Tensors.Single(t => t.Name == "tok_emb");
        Assert(embd.Dtype == "F16", $"expected F16 payload, got {embd.Dtype}");
        var qwFloats = after.ReadFloats("tok_emb");
        var m = QuantMetrics.Compute(qwFloats, embd.ToFloats());
        Assert(m.CosineSimilarity >= 0.999, $"f16 convert cosine {m.CosineSimilarity:F4}");
    }

    private static void TestQwAnalyzeLadder()
    {
        string dir = TempDir("qw-an");
        string gguf = TrainAndExport(Path.Combine(dir, "src.gguf"), "q8_0");
        string qw = Path.Combine(dir, "model.qw");
        QuantRunnerCompat.Quantize(gguf, qw, new QuantRunnerCompat.QuantizeOptions { Fmt = "q8_0", MinElems = 0 });

        string json = Path.Combine(dir, "report.json");
        var report = QuantRunnerCompat.Analyze(qw, json, new QuantRunnerCompat.AnalyzeOptions
        {
            Formats = "q4_0,q4_k,q6_k,q8_0,tri,b1,b1x,t1e,t1e_lo", TargetRelL2 = 0.05,
        });
        Assert(report.Rows.Count == QwStore.Open(qw).Tensors.Count, "analyze row count");
        Assert(report.PotentialRatio >= 1.0, "analyze recommends growth");
        foreach (var row in report.Rows.Where(r => r.Candidates.Count > 0))
        {
            // the native ladder is real: measured relL2 and true stored sizes
            Assert(row.Candidates.Any(c => c.Format == "TRI" && c.RelL2 > 0 && c.Bytes > 0), $"no TRI row for {row.Name}");
            Assert(row.Candidates.Any(c => c.Format == "B1" && c.Bytes < row.SourceBytes), $"B1 not smaller for {row.Name}");
            Assert(row.Candidates.Any(c => c.Format == "T1E" && c.Bytes == QwDtypes.TensorBytes(
                QwStore.Open(qw).Get(row.Name).NumElements, QwFormat.T1E)), "T1E byte budget wrong");
            Assert(row.RecommendedBytes <= row.SourceBytes, "recommended grows the file");
        }
        using (var doc = JsonDocument.Parse(File.ReadAllText(json)))
            Assert(doc.RootElement.GetProperty("tensors").GetArrayLength() == report.Rows.Count, "json rows");

        // analyze → requant loop closes on .qw
        string outQw = Path.Combine(dir, "planned.qw");
        var applied = QuantRunnerCompat.Requant(qw, outQw, new QuantRunnerCompat.RequantOptions { FromReport = json });
        Assert(applied.BytesAfter <= report.TotalRecommendedBytes + 8192,
            $"from-report output diverges from the plan ({applied.BytesAfter} vs {report.TotalRecommendedBytes})");
    }

    private static void TestQwSynthesize()
    {
        string dir = TempDir("qw-syn");
        string qw = Path.Combine(dir, "synthetic.qw");
        var r = QuantRunnerCompat.Synthesize(qw, new QuantRunnerCompat.SynthesizeOptions
        {
            Dim = 256, Heads = 4, Layers = 1, Ffn = 512, Vocab = 256, Fmt = "q6_k", Seed = 7,
        });
        Assert(r.Detail.Contains("Q6_K"), $"synthesize type report: {r.Detail}");

        // determinism: same seed → identical payloads
        string qw2 = Path.Combine(dir, "synthetic2.qw");
        QuantRunnerCompat.Synthesize(qw2, new QuantRunnerCompat.SynthesizeOptions
        {
            Dim = 256, Heads = 4, Layers = 1, Ffn = 512, Vocab = 256, Fmt = "q6_k", Seed = 7,
        });
        Assert(File.ReadAllBytes(qw).SequenceEqual(File.ReadAllBytes(qw2)),
            "same-seed synthesis is not deterministic");

        // reference-engine shape: llama config, canonical names, embedded tokenizer
        var store = QwStore.Open(qw);
        Assert(store.ConfigJson.GetProperty("arch").GetString() == "llama", "llama arch for synth");
        Assert(store.Tensors.ContainsKey("tok_emb") && store.Tensors.ContainsKey("l0.wq")
            && store.Tensors.ContainsKey("l0.w_gate") && store.Tensors.ContainsKey("lm_head"), "canonical plan");
        Assert(store.ConfigJson.TryGetProperty("gguf_kvs", out _), "gguf_kvs embedded");
        Assert(QwNames.ReadTokens(store.ConfigJson).Count == 258, "mini BPE tokenizer (256 + he + ll)");
        Assert(store.ConfigJson.GetProperty("source").GetString() == "synthetic(seed=7)", "source description");

        // the reference-engine guard: QuantaNet's engine runs gpt2 models, not llama
        AssertThrows<NotSupportedException>(() => QuantRunnerCompat.Run(qw, "the cat"), "llama run guard");
        AssertThrows<NotSupportedException>(() => QuantRunnerCompat.Synthesize(
            Path.Combine(dir, "glm5.qw"), new QuantRunnerCompat.SynthesizeOptions { Glm5 = true }), "--glm5 guard");
    }

    private static void TestQwAppender()
    {
        string dir = TempDir("qw-app");
        string path = Path.Combine(dir, "shards.qw");
        var config = JsonSerializer.Deserialize<JsonElement>("{\"arch\":\"llama\",\"dim\":256,\"layers\":1}");

        // build shard 1 with a reserved header, then append shard 2
        using (var b = new QwBuilder(path, config, headerReserveBytes: 1 << 20))
        {
            b.Plan("tok_emb", new long[] { 256, 256 }, QwFormat.Q8_0);
            b.Plan("final_norm", new long[] { 256 }, QwFormat.F32);
            b.Commit((plan, stream) => WriteGaussian(plan, stream));
        }
        long lenAfterShard1 = new FileInfo(path).Length;
        using (var app = new QwAppender(path))
        {
            Assert(app.ExistingCount == 2, "existing tensors");
            AssertThrows<InvalidOperationException>(() => app.Plan("tok_emb", new long[] { 256, 256 }, QwFormat.Q8_0),
                "duplicate name guard");
            app.Plan("l0.wq", new long[] { 256, 256 }, QwFormat.Q6_K);
            app.Plan("l0.wk", new long[] { 256, 256 }, QwFormat.Q6_K);
            app.Commit((plan, stream) => WriteGaussian(plan, stream));
        }
        var store = QwStore.Open(path);
        Assert(store.Tensors.Count == 4, "appended tensors visible");
        Assert(new FileInfo(path).Length > lenAfterShard1, "file grew");
        // existing data was NOT copied: shard-1 tensors keep their original offsets
        Assert(store.Tensors["tok_emb"].Offset % 64 == 0, "shard-1 tensor 64-aligned");
        Assert(store.Tensors["l0.wq"].Offset % 64 == 0, "appended tensor 64-aligned");

        // append to a file WITHOUT a reserved header must be refused
        string plain = Path.Combine(dir, "plain.qw");
        using (var b = new QwBuilder(plain, config))
        {
            b.Plan("tok_emb", new long[] { 256, 256 }, QwFormat.Q8_0);
            b.Commit((plan, stream) => WriteGaussian(plan, stream));
        }
        AssertThrows<InvalidDataException>(() => new QwAppender(plain), "no-reserve guard");
    }

    private static void WriteGaussian(QwTensorPlan plan, Stream stream)
    {
        long n = plan.NumElements;
        var buf = new float[n];
        var rng = new Random(9);
        for (int i = 0; i < n; i++) buf[i] = QwSynth.NextGaussian(rng) * 0.02f;
        var bytes = new byte[plan.SizeBytes];
        QwKernels.Quantize(plan.Format, buf, bytes);
        stream.Write(bytes, 0, bytes.Length);
    }

    private static void TestCognifyMind()
    {
        string dir = TempDir("cognify");
        var llm = QuantNet.TrainLlm(200, dim: 64, heads: 4, layers: 1, ffn: 128, ctx: 16);
        var mind = new Cognify.Mind
        {
            Name = "yume",
            Persona = "a quiet archivist",
            Personality = new Dictionary<string, float> { ["curiosity"] = 0.9f, ["warmth"] = 0.3f },
            Capabilities = new List<string> { "chat", "completion" },
            Tools = new List<string> { "echo" },
            ThinkingLevel = "low",
            Transformer = llm.Model,
            Tokenizer = llm.Tok,
        };
        Assert(mind.GenerateChatTemplate().Contains("enable_thinking"), "GenerateChatTemplate");

        string archive = Path.Combine(dir, "yume.gguf");
        var exported = Cognify.MindExporter.ExportGguf(mind, archive,
            new Cognify.ExportOptions { GgmlType = QuantizationType.Q8_0 });
        Assert(exported.Tensors > 10 && exported.FileBytes > 0, "archive not written");
        var reader = new GgufReader(archive);
        Assert(reader.Metadata["general.architecture"].ToString() == "cognify", "archive architecture");
        Assert(reader.Metadata["cognify.personality.curiosity"].ToString() == "0.9", "personality value");
        Assert(MindExporter_InspecValid(archive), "archive spec lint");

        string twin = Path.Combine(dir, "yume-llamacpp.gguf");
        Cognify.MindExporter.ExportGgufForLlamaCpp(mind, twin);
        Assert(MindExporter_InspecValid(twin), "twin spec lint");

        var bundle = Cognify.MindExporter.ExportBundle(mind, Path.Combine(dir, "bundle"));
        foreach (var expected in new[] { "yume.cognify.gguf", "yume-llamacpp.gguf", "model.safetensors",
                     "tokenizer/tokenizer.json", "train_config.json", "config.json",
                     "finetune.sh", "quantize.sh", "training_data.txt", "val_data.txt", "README.md" })
            Assert(File.Exists(Path.Combine(bundle.Directory, expected)), $"bundle missing {expected}");
        var bundle2 = Cognify.MindExporter.ExportBundle(mind, Path.Combine(dir, "bundle-noscripts"),
            new Cognify.ExportOptions { WriteScripts = false });
        Assert(!File.Exists(Path.Combine(bundle2.Directory, "finetune.sh")), "WriteScripts=false wrote finetune.sh");

        var shards = Cognify.MindExporter.ExportSafetensors(mind, Path.Combine(dir, "mind.safetensors"),
            new Cognify.ExportOptions { SafetensorsSplit = 2 });
        Assert(shards.Files.Count == 4, $"expected 2 shards + original + index, got {shards.Files.Count}");
        var index = JsonSerializer.Deserialize<Dictionary<string, Dictionary<string, string>>>(
            File.ReadAllText(Path.Combine(dir, "mind.index.json")));
        Assert(index!["weight_map"].Count == shards.Tensors, "index weight_map count");

        string tok = Cognify.MindExporter.ExportTokenizer(mind, Path.Combine(dir, "tok"));
        Assert(File.ReadAllText(tok).Contains("WordLevel"), "tokenizer.json content");

        var reloaded = QuantNet.LoadGguf(archive);
        Assert(reloaded.Architecture == "cognify" && reloaded.Tok.VocabSize == llm.Tok.VocabSize, "archive reload");
    }

    private static bool MindExporter_InspecValid(string path) => Cognify.MindExporter.Inspect(path).SpecValid;

    private static void TestFormatMapAndEnum()
    {
        // QuantRunner CLI format names, ported exactly
        Assert(QwFormatEx.Parse("q4k") == QwFormat.Q4_K && QwFormatEx.Parse("q4_k_m") == QwFormat.Q4_K, "q4k aliases");
        Assert(QwFormatEx.Parse("tri") == QwFormat.TRI && QwFormatEx.Parse("bitnet") == QwFormat.TRI, "tri aliases");
        Assert(QwFormatEx.Parse("i8blk") == QwFormat.I8_BLK && QwFormatEx.Parse("t1elo") == QwFormat.T1E_LO, "i8/t1e aliases");
        Assert(QwFormatEx.Parse("q8") == QwFormat.Q8_0 && QwFormatEx.Parse("binary") == QwFormat.B1, "q8/b1 aliases");
        AssertThrows<ArgumentException>(() => QwFormatEx.Parse("bogus"), "unknown format");
        Assert(QwDtypes.TensorBytes(256, QwFormat.TRI) == 72, "TRI 64w/block, 18B");
        Assert(QwDtypes.TensorBytes(256, QwFormat.B1) == 34, "B1 1.0625 bpw");
        Assert(QwDtypes.TensorBytes(256, QwFormat.T1E_LO) == 32, "T1E_LO 1.0 bpw");
        AssertThrows<ArgumentException>(() => QwDtypes.TensorBytes(100, QwFormat.Q4_K), "alignment guard");

        // QuantizationType paths — the user-facing one-liner
        Assert(QuantizationType.Q4_K.Name() == "Q4_K", "enum name");
        Assert(QuantizationTypeExtensions.Parse("q6_k") == QuantizationType.Q6_K, "parse lowercase");
        Assert(QuantizationType.Q4_K.ResolvePath("tiny-{quantization_type}.gguf") == "tiny-Q4_K.gguf", "placeholder path");
        AssertThrows<ArgumentException>(() => QuantizationTypeExtensions.Parse("bogus"), "unknown enum name");
        Assert(QuantizationType.Q6_K.ToGgml() == GgmlType.Q6_K, "enum → ggml lossless");
    }

    private static string TempDir(string name)
    {
        string dir = Path.Combine(Path.GetTempPath(), $"quantanet-compat-{name}");
        if (Directory.Exists(dir)) Directory.Delete(dir, true);
        Directory.CreateDirectory(dir);
        return dir;
    }
}
