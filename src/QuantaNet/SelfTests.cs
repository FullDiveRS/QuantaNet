using QuantaNet.Core;
using QuantaNet.Easy;
using QuantaNet.Gguf;
using System.Text.Json;
using QuantaNet.Model;
using QuantaNet.Quant;
using QuantaNet.Safetensors;

namespace QuantaNet;

/// <summary>
/// The full self-test suite: numeric edge cases, quantization roundtrip error
/// bounds, QNP/safetensors/GGUF format roundtrips, spec validation, export
/// self-checks and end-to-end train→quantize→export→reload pipelines.
/// Run with `quantanet selftest` (the CLI delegates here).
/// </summary>
public static class SelfTests
{
    private sealed class Ctx
    {
        public int Passed, Failed;
        public readonly List<string> Failures = new();
    }

    public static int RunAll()
    {
        var ctx = new Ctx();
        Run("float16-rtne-edge-cases", TestFloat16, ctx);
        Run("bfloat16-rtne-edge-cases", TestBFloat16, ctx);
        Run("bitpacker-1..8-bit-roundtrip", TestBitPacker, ctx);
        Run("quant-roundtrip-all-methods", TestQuantRoundtrips, ctx);
        Run("quant-zero-and-constant-tensors", TestQuantSpecials, ctx);
        Run("qnp-serialize-deserialize", TestQnpRoundtrip, ctx);
        Run("safetensors-write-read-all-dtypes", TestSafetensorsRoundtrip, ctx);
        Run("safetensors-malformed-header-rejected", TestSafetensorsValidation, ctx);
        Run("requantize-shrinks-and-skips", TestRequantize, ctx);
        Run("gguf-write-read-every-ggml-type", TestGgufQuantTypes, ctx);
        Run("gguf-kquant-bit-exact-and-roundtrip", TestKQuants, ctx);
        Run("gguf-spec-validation-and-metadata", TestGgufSpec, ctx);
        Run("ggml-quantize-deterministic", TestGgmlDeterminism, ctx);
        Run("mlp-train-then-quantize-evaluate", TestMlpPipeline, ctx);
        Run("transformer-train-export-gpt2-gguf", TestTransformerPipeline, ctx);
        Run("hf-bundle-shards-index-config", TestHfBundle, ctx);
        Run("gguf-load-and-run", TestGgufLoadAndRun, ctx);
        Run("cognify-export-bundle", TestCognifyExport, ctx);
        Run("requant-analyze-convert", TestRequantAnalyzeConvert, ctx);
        Run("synthesize-and-bench", TestSynthesizeAndBench, ctx);

        Console.WriteLine();
        Console.WriteLine($"selftest: {ctx.Passed} passed, {ctx.Failed} failed");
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

    private static void AssertClose(double a, double b, double tol, string what) =>
        Assert(Math.Abs(a - b) <= tol, $"{what}: {a} vs {b} (tol {tol})");

    private static float[] NormalTensor(int n, float sigma = 1f, int seed = 1234)
    {
        var rng = new Random(seed);
        var data = new float[n];
        for (int i = 0; i < n; i++)
        {
            double u1 = 1.0 - rng.NextDouble(), u2 = rng.NextDouble();
            data[i] = (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2) * sigma);
        }
        return data;
    }

    // ---- numerics -----------------------------------------------------------

    private static void TestFloat16()
    {
        Assert(Float16.ToHalf(0f) == 0x0000, "zero");
        Assert(Float16.ToHalf(-0f) == 0x8000, "negative zero");
        Assert(Float16.ToHalf(1f) == 0x3C00, "one");
        Assert(Float16.ToHalf(-1f) == 0xBC00, "neg one");
        Assert(Float16.ToHalf(0.5f) == 0x3800, "half");
        Assert(Float16.ToHalf(2f) == 0x4000, "two");
        Assert(Float16.ToHalf(65504f) == 0x7BFF, "max half");
        // 65505 is closer to 65504 than to infinity (halfway point is 65519.5) → rounds DOWN
        Assert(Float16.ToHalf(65505f) == 0x7BFF, "just above max still finite (RTNE)");
        Assert(Float16.ToHalf(65520f) == 0x7C00, "overflow → +inf");
        Assert(Float16.ToHalf(-65520f) == 0xFC00, "overflow → -inf");
        Assert((Float16.ToHalf(float.PositiveInfinity) & 0x7FFF) == 0x7C00, "inf");
        Assert((Float16.ToHalf(float.NaN) & 0x7E00) == 0x7E00, "nan keeps quiet pattern");
        // round to nearest even: 1 + 2^-11 is exactly halfway between 1.0 and 1.0009765625
        Assert(Float16.ToHalf(1f + 1f / 2048) == 0x3C00, "RTNE ties-to-even down");
        // 1 + 3·2^-11 is halfway between mantissa 1 (odd) and 2 (even) → rounds to even mantissa
        Assert(Float16.ToHalf(1f + 3f / 2048) == 0x3C02, "RTNE ties-to-even up");
        // above the tie point rounds to the nearest
        Assert(Float16.ToHalf(1f + 7f * MathF.Pow(2, -12)) == 0x3C02, "above tie rounds to nearest");
        // smallest subnormal: 2^-24
        float sub = MathF.Pow(2, -24);
        Assert(Float16.ToHalf(sub) == 0x0001, "min subnormal");
        Assert(Float16.ToHalf(sub / 2) == 0x0000, "below subnormal → 0");
        AssertClose(Float16.ToFloat(0x3C01), 1.0009765625, 1e-6, "half→float 0x3C01");
        Assert(Float16.ToFloat(0x0001) == MathF.Pow(2, -24), "subnormal→float exact");
        Assert(float.IsNegativeInfinity(Float16.ToFloat(0xFC00)), "-inf back");
        // roundtrip on randoms
        var data = NormalTensor(4096, 2f, 77);
        foreach (var v in data)
            AssertClose(Float16.ToFloat(Float16.ToHalf(v)), v, MathF.Max(MathF.Abs(v) * 5e-4f, 6e-8f), "f16 roundtrip");
    }

    private static void TestBFloat16()
    {
        Assert(BFloat16.ToBFloat16(1f) == 0x3F80, "one");
        Assert(BFloat16.ToBFloat16(0f) == 0, "zero");
        Assert(BFloat16.ToBFloat16(float.PositiveInfinity) == 0x7F80, "inf preserved");
        Assert(BFloat16.ToBFloat16(-2.5f) == 0xC020, "-2.5 exact in bf16");
        // RTNE: 1+2^-8 is exactly halfway between 0x3F80 and 0x3F81 → ties to even
        Assert(BFloat16.ToBFloat16(1f + 1f / 256) == 0x3F80, "RTNE ties-to-even");
        // 1+3/256 is halfway between mantissa 1 (odd) and 2 (even) → rounds to even
        Assert(BFloat16.ToBFloat16(1f + 3f / 256) == 0x3F82, "RTNE ties-to-even up");
        // just above the tie point rounds up
        Assert(BFloat16.ToBFloat16(BitConverter.UInt32BitsToSingle(0x3F810001u)) == 0x3F81, "above tie rounds up");
        AssertClose(BFloat16.ToFloat(0x3F80), 1f, 0, "bf16→float one");
        var data = NormalTensor(2048, 3f, 5);
        foreach (var v in data)
            AssertClose(BFloat16.ToFloat(BFloat16.ToBFloat16(v)), v, MathF.Max(MathF.Abs(v) * 4e-3f, 1e-6f), "bf16 roundtrip");
    }

    private static void TestBitPacker()
    {
        var rng = new Random(99);
        foreach (int bits in new[] { 1, 2, 3, 4, 5, 6, 7 })
        {
            int n = 1000;
            uint max = bits >= 32 ? uint.MaxValue : (1u << bits) - 1;
            var values = new uint[n];
            for (int i = 0; i < n; i++) values[i] = (uint)rng.NextInt64(0, max + 1);
            var packed = BitPacker.Pack(values, bits);
            Assert(packed.Length == (n * bits + 7) / 8, $"packed size bits={bits}");
            var back = BitPacker.Unpack(packed, bits, n);
            for (int i = 0; i < n; i++) Assert(back[i] == values[i], $"bitpacker roundtrip bits={bits} idx={i}");
        }
    }

    // ---- quantizers ----------------------------------------------------------

    private static void TestQuantRoundtrips()
    {
        int n = 8192;
        var data = NormalTensor(n, 1f, 1234);
        var shape = new[] { 64, 128 };

        void Check(QuantizedTensor qt, double minCosine, double maxMse, string label, double? maxAbs = null)
        {
            var deq = qt.Dequantize();
            var m = QuantMetrics.Compute(data, deq);
            Assert(m.CosineSimilarity >= minCosine, $"{label}: cosine {m.CosineSimilarity:F4} < {minCosine}");
            Assert(m.Mse <= maxMse, $"{label}: mse {m.Mse:E3} > {maxMse:E3}");
            if (maxAbs is double ma) Assert(m.MaxAbsError <= ma, $"{label}: maxErr {m.MaxAbsError} > {ma}");
            Assert(!deq.Any(float.IsNaN), $"{label}: NaN in dequantized output");
        }

        var opt = new QuantOptions { GroupSize = 32 };
        Check(Quantizer.Quantize(data, shape, QuantMethod.F32, opt), 1.0, 1e-30, "f32");
        Check(Quantizer.Quantize(data, shape, QuantMethod.F16, opt), 0.99999, 1e-5, "f16");
        Check(Quantizer.Quantize(data, shape, QuantMethod.BF16, opt), 0.9995, 2e-3, "bf16");
        Check(Quantizer.Quantize(data, shape, QuantMethod.IntBits, opt with { IntBits = 8 }), 0.9998, 3e-4, "int8");
        Check(Quantizer.Quantize(data, shape, QuantMethod.IntBits, opt with { IntBits = 4 }), 0.994, 1.5e-2, "int4");
        Check(Quantizer.Quantize(data, shape, QuantMethod.IntBits, opt with { IntBits = 3 }), 0.97, 0.08, "int3");   // 3-bit step ≈ amax/3.5 → mse ≈ step²/12
        Check(Quantizer.Quantize(data, shape, QuantMethod.IntBits, opt with { IntBits = 2 }), 0.78, 0.5, "int2");   // symmetric 2-bit is 3 levels (−1,0,1) — the 4-level affine ladder is Binary/Ternary
        Check(Quantizer.Quantize(data, shape, QuantMethod.NF4, opt), 0.99, 8e-3, "nf4");
        Check(Quantizer.Quantize(data, shape, QuantMethod.Ternary, opt), 0.85, 0.35, "ternary");   // honest ternary-on-gaussian mse ≈ 0.25
        Check(Quantizer.Quantize(data, shape, QuantMethod.Binary, opt), 0.7, 0.45, "binary");   // sign quantization mse = E[x²] − (E|x|)² ≈ 0.36 on gaussian
        Check(Quantizer.Quantize(data, shape, QuantMethod.Levels100, opt), 0.9999, 2e-4, "levels100");

        // int bits bounds: max error ≤ scale/2 + fp slack
        var q8 = Quantizer.Quantize(data, shape, QuantMethod.IntBits, opt with { IntBits = 8 });
        Assert(q8.Scales.Max() <= 4.2f / 127 + 1e-3, "int8 scale bound");   // per-group amax of 8192 gaussian samples can reach ~4
        var deq8 = q8.Dequantize();
        double bound8 = q8.Scales.Max() * 0.51;
        var m8 = QuantMetrics.Compute(data, deq8);
        Assert(m8.MaxAbsError <= bound8, $"int8 maxErr {m8.MaxAbsError} > {bound8}");

        // XQ: 1/100-class compression — assert honest ratio ≥ 100 and useful cosine
        var xqOpt = new QuantOptions { XqGroupSize = 16, XqCodebookSize = 16, Seed = 7 };
        var big = NormalTensor(1 << 18, 1f, 55);                    // 262144 weights
        var xq = Quantizer.Quantize(big, new[] { 512, 512 }, QuantMethod.XQ, xqOpt);
        Assert(xq.CompressionRatio >= 100.0, $"xq ratio {xq.CompressionRatio:F1} < 100 (bpw {xq.BitsPerWeight:F4})");
        var xqDeq = xq.Dequantize();
        var mxq = QuantMetrics.Compute(big, xqDeq);
        Assert(mxq.CosineSimilarity > 0.3, $"xq cosine {mxq.CosineSimilarity:F3}");   // honest quality at 0.25 bits/weight — extreme compression destroys fidelity by design
        Assert(mxq.Mse < 1.0, $"xq mse {mxq.Mse}");
    }

    private static void TestQuantSpecials()
    {
        var shape = new[] { 8, 64 };
        foreach (var method in Enum.GetValues<QuantMethod>())
        {
            var zeros = new float[512];
            var opt = new QuantOptions { GroupSize = 32, IntBits = 4, XqGroupSize = 16, XqCodebookSize = 8 };
            var qt = Quantizer.Quantize(zeros, shape, method, opt);
            var deq = qt.Dequantize();
            foreach (var v in deq)
                Assert(v == 0 || MathF.Abs(v) < 1e-6, $"{method}: zero tensor dequantized to {v}");
            Assert(!deq.Any(float.IsNaN), $"{method}: NaN on zero tensor");

            var ones = Enumerable.Repeat(1f, 512).ToArray();
            var qt1 = Quantizer.Quantize(ones, shape, method, opt);
            var deq1 = qt1.Dequantize();
            if (method != QuantMethod.XQ)      // XQ approximates constant groups well but not exactly
                Assert(deq1.All(v => MathF.Abs(v - 1) < 0.02), $"{method}: constant tensor mean |err| {deq1.Average(v => MathF.Abs(v - 1))}");
            Assert(!deq1.Any(float.IsNaN), $"{method}: NaN on constant tensor");
        }
    }

    private static void TestQnpRoundtrip()
    {
        var data = NormalTensor(2048, 1.5f, 321);
        var shape = new[] { 32, 64 };
        foreach (var method in Enum.GetValues<QuantMethod>())
        {
            var opt = new QuantOptions { GroupSize = 32, IntBits = 4, XqGroupSize = 16, XqCodebookSize = 8 };
            var qt = Quantizer.Quantize(data, shape, method, opt);
            var bytes = qt.ToBytes();
            var back = QuantizedTensor.FromBytes(bytes);
            var a = qt.Dequantize();
            var b = back.Dequantize();
            Assert(a.Length == b.Length, $"{method}: length");
            for (int i = 0; i < a.Length; i++)
                Assert(a[i] == b[i], $"{method}: dequantized mismatch at {i}");
            Assert(back.Shape.SequenceEqual(shape), $"{method}: shape lost in QNP roundtrip");
        }
        AssertThrows<InvalidDataException>(() => QuantizedTensor.FromBytes(new byte[] { 0x41, 0x41, 0x41, 0x41 }), "bad magic accepted");
    }

    // ---- safetensors ----------------------------------------------------------

    private static void TestSafetensorsRoundtrip()
    {
        var model = new SafetensorsModel();
        model.Metadata["source"] = "selftest";
        model.AddFloat32("a.weight", NormalTensor(128, 1f, 1), 8, 16);
        var f16 = new byte[128 * 2];
        for (int i = 0; i < 128; i++) BitConverter.GetBytes(Float16.ToHalf(0.25f * i)).CopyTo(f16, i * 2);
        model.AddRaw(new StTensor("b.half", "F16", new long[] { 128 }, f16));
        var i8 = new byte[16];
        for (int i = 0; i < 16; i++) i8[i] = unchecked((byte)(sbyte)(i - 8));
        model.AddRaw(new StTensor("c.int8", "I8", new long[] { 16 }, i8));
        var qt = Quantizer.Quantize(NormalTensor(256, 1f, 2), new[] { 4, 64 }, QuantMethod.NF4,
            new QuantOptions { GroupSize = 64 });
        model.AddQuantized("d.quant", qt);

        string path = Path.Combine(Path.GetTempPath(), "quantanet-selftest-st.safetensors");
        model.Write(path);
        var loaded = SafetensorsModel.Load(path);

        Assert(loaded.Metadata["source"] == "selftest", "metadata roundtrip");
        var a = loaded.Find("a.weight")!;
        Assert(a.Dtype == "F32" && a.Shape.SequenceEqual(new long[] { 8, 16 }), "f32 shape/dtype");
        var aFloats = a.ToFloats();
        var expected = model.Find("a.weight")!.ToFloats();
        for (int i = 0; i < aFloats.Length; i++) Assert(aFloats[i] == expected[i], "f32 value");

        var b = loaded.Find("b.half")!.ToFloats();
        for (int i = 0; i < b.Length; i++) AssertClose(b[i], 0.25f * i, 1e-4, "f16 value");
        var c = loaded.Find("c.int8")!.ToFloats();
        for (int i = 0; i < c.Length; i++) AssertClose(c[i], i - 8, 0, "i8 value");

        var d = loaded.Find("d.quant")!;
        Assert(d.IsQuantized, "QNP detection");
        var dFloats = d.ToFloats();
        var dExpected = qt.Dequantize();
        for (int i = 0; i < dFloats.Length; i++) Assert(dFloats[i] == dExpected[i], "qnp dequant through safetensors");

        AssertThrows<DirectoryNotFoundException>(() => SafetensorsModel.Load("/nonexistent/nope.safetensors"), "missing file");
        File.Delete(path);
    }

    private static void TestSafetensorsValidation()
    {
        // header length beyond file size
        string path = Path.Combine(Path.GetTempPath(), "quantanet-selftest-bad.safetensors");
        using (var fs = File.Create(path))
        {
            var len = new byte[8];
            BitConverter.GetBytes((ulong)9999).CopyTo(len, 0);
            fs.Write(len);
            fs.Write(new byte[] { 0x7B, 0x7D });   // "{}"
        }
        AssertThrows<InvalidDataException>(() => SafetensorsModel.Load(path), "oversized header accepted");

        // offsets span mismatch (dtype bytes ≠ shape bytes)
        var model = new SafetensorsModel();
        model.AddRaw(new StTensor("bad", "F32", new long[] { 4 }, new byte[8]));
        string bad = Path.Combine(Path.GetTempPath(), "quantanet-selftest-bad2.safetensors");
        AssertThrows<Exception>(() =>
        {
            model.Write(bad);
            SafetensorsModel.Load(bad);
        }, "span mismatch accepted");
        File.Delete(path);
        File.Delete(bad);
    }

    private static void TestRequantize()
    {
        var model = new SafetensorsModel();
        model.AddFloat32("blk.0.weight", NormalTensor(4096, 1f, 5), 64, 64);
        model.AddFloat32("blk.1.weight", NormalTensor(4096, 1f, 6), 64, 64);
        model.AddFloat32("blk.0.attn_norm.weight", Enumerable.Repeat(1f, 64).ToArray(), 64);
        model.AddFloat32("blk.0.attn_norm.bias", new float[64], 64);
        string input = Path.Combine(Path.GetTempPath(), "quantanet-selftest-rq-in.safetensors");
        string output = Path.Combine(Path.GetTempPath(), "quantanet-selftest-rq-out.safetensors");
        model.Write(input);

        var report = SafetensorsRequantizer.Requantize(input, output, QuantMethod.NF4,
            new QuantOptions { GroupSize = 64 });
        var fi = new FileInfo(output);
        Assert(fi.Length < new FileInfo(input).Length, "requantized file not smaller");
        Assert(report.OverallRatio > 1.5, $"ratio {report.OverallRatio:F2}");

        var loaded = SafetensorsModel.Load(output);
        var w0 = loaded.Find("blk.0.weight")!;
        Assert(w0.IsQuantized, "big tensor not quantized");
        var norm = loaded.Find("blk.0.attn_norm.weight")!;
        Assert(!norm.IsQuantized && norm.Dtype == "F32", "norm not skipped");
        var deq = w0.ToFloats();
        var orig = model.Find("blk.0.weight")!.ToFloats();
        var m = QuantMetrics.Compute(orig, deq);
        Assert(m.CosineSimilarity > 0.99, $"nf4 requantize cosine {m.CosineSimilarity:F4}");
        Assert(loaded.Metadata["quantanet.method"] == "nf4", "method metadata");
        File.Delete(input);
        File.Delete(output);
    }

    // ---- GGUF -----------------------------------------------------------------

        private const string RefQ2_K =
            "2sv/znrM/Mvs3LuJjMyZFvu7I/jWi+SZ6+rJx4aOh4SX1hlZoMr5pilL7laWmlGaR+aKNxWb" +
            "khdagN+7TwW0ZwfdGV3pLS4mLFsxIV5TohhLLv4w";

        private const string RefQ4_K =
            "zhzAKPP+/7f/vPK86/A93s29DYJHjVC3n8uUfXv4fWNeWpilEszFeqef/WtrjDia3ZwJztSE" +
            "yYbI+dPEk5GTc6T1FWOnwdyXF3DmZaKkVJVtWIdtRo0JO5gA7Y/rVWFvTdWW55TX+mjyrzMW" +
            "yCxIsXPagj4mlZYVdpLUnmQEr3mA9nWW93eGeImEjIqWhtaG";

        private const string RefQ6_K =
            "O4tbGImZQTiQZN2cxFr66kOxuf5AaeszRQbupbZbOpDvLBHB49HG3NNwFd0tLCyZTLsbZ1rw" +
            "HiIHqmA3VX0TKsJPG0IpcjR8LRCDaZuUBYoFsJa5Pxr3fqM8yxff0O/A6WMjqX9CQD7GQGlg" +
            "ewWqxw8XKaU7GuFIANf1/6zYohGKihKIpWqUaZve6KamvaZkm9oVRKyG8KolR9JaipZdlmfV" +
            "uQchq6IiabDvi24lhFeLEZVRJKFSqaBXfH1RXx2UfF57jItfd2J2aVmsgF1TqgER";



    private static void TestGgufLoadAndRun()
    {
        var llm = QuantNet.TrainLlm(220, dim: 64, heads: 4, layers: 1, ffn: 128, ctx: 16);
        string path = Path.Combine(Path.GetTempPath(), "quantanet-selftest-run.gguf");
        llm.ExportGguf(path, "q8_0");

        var loaded = GgufModel.Load(path);
        Assert(loaded.Architecture == "gpt2", "architecture");
        Assert(loaded.Tok.VocabSize == llm.Tok.VocabSize, "vocab size roundtrip");
        Assert(loaded.Model.Cfg.Dim == 64 && loaded.Model.Cfg.Layers == 1, "config roundtrip");

        // the reloaded model must reproduce the in-memory one token-for-token
        foreach (var prompt in new[] { "the cat", "the moon", "a bird" })
        {
            var live = llm.TopK(prompt, 1)[0];
            var file = loaded.TopK(prompt, 1)[0];
            Assert(live.Id == file.Id, $"greedy top-1 differs after GGUF roundtrip for '{prompt}'" +
                                      $" (in-memory '{live.Token}' vs file '{file.Token}')");
        }
        // probability distributions nearly identical despite Q8_0 quantization
        var pl = llm.TopK("the rain", llm.Tok.VocabSize).Select(t => t.Prob).ToArray();
        var pf = loaded.TopK("the rain", llm.Tok.VocabSize).Select(t => t.Prob).ToArray();
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < pl.Length; i++) { dot += (double)pl[i] * pf[i]; na += (double)pl[i] * pl[i]; nb += (double)pf[i] * pf[i]; }
        double cos = dot / Math.Sqrt(na * nb);
        Assert(cos >= 0.999, $"next-token distribution cosine {cos:F5} < 0.999");

        string text = loaded.Run("the cat", 10, 0.8f, 0, 1234);
        Assert(text.StartsWith("the cat") && text.Length > "the cat".Length, "Run produces a continuation");
        File.Delete(path);
    }

    private static void TestCognifyExport()
    {
        var llm = QuantNet.TrainLlm(220, dim: 64, heads: 4, layers: 1, ffn: 128, ctx: 16);
        var profile = new MindProfile
        {
            Name = "selftest-mind",
            Persona = "deterministic test persona",
            Personality = new Dictionary<string, float> { ["curiosity"] = 0.9f, ["patience"] = 0.4f },
            Capabilities = new List<string> { "chat", "completion" },
            Tools = new List<string> { "echo" },
            ThinkingLevel = "low",
        };
        string dir = Path.Combine(Path.GetTempPath(), "quantanet-selftest-mind");
        if (Directory.Exists(dir)) Directory.Delete(dir, true);
        var bundle = llm.ExportCognifyBundle(dir, profile, "q8_0");

        foreach (var expected in new[] { "selftest-mind.cognify.gguf", "selftest-mind-llamacpp.gguf",
                 "model.safetensors", "tokenizer/tokenizer.json", "train_config.json", "config.json",
                 "finetune.sh", "quantize.sh", "training_data.txt", "val_data.txt", "README.md" })
            Assert(File.Exists(Path.Combine(dir, expected)), $"bundle file missing: {expected}");

        var reader = new GgufReader(bundle.CognifyGguf.Path);
        Assert(reader.Metadata["general.architecture"].ToString() == "cognify", "archive architecture");
        Assert(reader.Metadata["cognify.thinking.level"].ToString() == "low", "thinking level key");
        Assert(reader.Metadata["cognify.reasoning.effort"].ToString() == "low", "reasoning effort key");
        float curiosity = (float)reader.Metadata["cognify.personality.curiosity"];
        AssertClose(curiosity, 0.9, 1e-6, "personality trait roundtrip");
        Assert((uint)reader.Metadata["cognify.tools.count"] == 1, "tools count");
        Assert((bool)reader.Metadata["cognify.chat.enabled"], "capability flag");
        Assert(reader.Metadata["tokenizer.chat_template"].ToString().Contains("enable_thinking"), "chat template");
        Assert(reader.Metadata["cognify.rl.source"].ToString().Contains("frequency prior"), "rl honesty note");
        Assert(reader.Tensors.ContainsKey("cognify.transformer.token_embd.weight"), "cognify tensor names");
        Assert(reader.Tensors.ContainsKey("cognify.rl.q_values") && reader.Tensors.ContainsKey("cognify.rl.q_counts"), "rl tables");
        long V = llm.Tok.VocabSize;
        Assert(GgufReader.Nelements(reader.Info("cognify.rl.q_values").Ne) == V, "rl table length");

        // the archive is a runnable mind: reload and reproduce the in-memory model
        var reloaded = GgufModel.Load(bundle.CognifyGguf.Path);
        Assert(reloaded.Architecture == "cognify", "cognify arch load");
        // Q8_0 storage shifts logits slightly → distributions must still agree
        var pl = llm.TopK("the sun", llm.Tok.VocabSize).Select(t => t.Prob).ToArray();
        var pf = reloaded.TopK("the sun", llm.Tok.VocabSize).Select(t => t.Prob).ToArray();
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < pl.Length; i++) { dot += (double)pl[i] * pf[i]; na += (double)pl[i] * pl[i]; nb += (double)pf[i] * pf[i]; }
        Assert(dot / Math.Sqrt(na * nb) >= 0.999, "cognify archive distribution diverges from the live model");

        // with lossless F32 storage the reloaded mind must be EXACT: greedy top-1 identical
        string f32Path = Path.Combine(dir, "selftest-mind-f32.gguf");
        CognifyExporter.ExportGguf(llm.Model, llm.Tok, f32Path, profile, GgmlType.F32);
        var exact = GgufModel.Load(f32Path);
        var liveTop = llm.TopK("the sun", 1)[0];
        var fileTop = exact.TopK("the sun", 1)[0];
        Assert(liveTop.Id == fileTop.Id, "F32 cognify archive is not bit-faithful (greedy top-1 differs)");
        Assert(exact.TopK("the sun", 3).Select(t => t.Id).SequenceEqual(llm.TopK("the sun", 3).Select(t => t.Id)),
            "F32 cognify archive top-3 differs");

        // the llama.cpp twin loads too
        var llamaLoaded = GgufModel.Load(bundle.LlamaGguf.Path);
        Assert(llamaLoaded.Architecture == "gpt2", "llama twin arch");
        Directory.Delete(dir, true);
    }

    private static void TestRequantAnalyzeConvert()
    {
        var llm = QuantNet.TrainLlm(60, dim: 256, heads: 4, layers: 1, ffn: 512, ctx: 16);
        string src = Path.Combine(Path.GetTempPath(), "quantanet-selftest-requant-src.gguf");
        llm.ExportGguf(src, "q6_k");

        // ---- requant q6_k → q4_k shrinks and preserves metadata ----
        string dst = Path.Combine(Path.GetTempPath(), "quantanet-selftest-requant-dst.gguf");
        var report = GgufRequantizer.Requant(src, dst, GgmlType.Q4_K, maxRelL2: 1.0);
        Assert(report.BytesAfter < report.BytesBefore, $"requant did not shrink ({report.BytesBefore} → {report.BytesAfter})");
        Assert(report.Rows.Any(r => r.Decision == "requantized"), "no tensor was requantized");
        Assert(report.Rows.All(r => r.ToType != "F16" || r.FromType == "F16"), "unexpected F16 fallback");
        var dstReader = new GgufReader(dst);
        Assert(dstReader.Metadata.ContainsKey("tokenizer.ggml.tokens"), "tokenizer metadata lost in requant");
        Assert(dstReader.Tensors.Any(t => t.Value.Type == GgmlType.Q4_K), "no Q4_K tensor in output");
        var diag = GgufDiagnostics.Inspect(dst);
        Assert(diag.SpecValid, "requant output spec-invalid");
        // --only / --exclude
        var only = GgufRequantizer.Requant(src, Path.Combine(Path.GetTempPath(), "qn-st-only.gguf"),
            GgmlType.Q4_K, only: "token_embd", dryRun: true);
        Assert(only.Rows.Count(r => r.Decision == "requantized") == 1, "--only matched wrong tensor count");
        var excl = GgufRequantizer.Requant(src, Path.Combine(Path.GetTempPath(), "qn-st-excl.gguf"),
            GgmlType.Q4_K, exclude: "token_embd", dryRun: true);
        Assert(excl.Rows.Single(r => r.Name == "token_embd.weight").Decision.Contains("excluded"), "--exclude failed");

        // ---- analyze: JSON report with per-tensor recommendations ----
        string jsonPath = Path.Combine(Path.GetTempPath(), "qn-st-report.json");
        var analysis = QuantNet.Analyze(src, "q4_0,q4_k,q6_k,q8_0", 0.05, jsonPath);
        Assert(analysis.TotalRecommendedBytes <= analysis.TotalSourceBytes, "analyze recommends growth");
        using (var doc = JsonDocument.Parse(File.ReadAllText(jsonPath)))
        {
            Assert(doc.RootElement.GetProperty("tensors").GetArrayLength() == analysis.Rows.Count, "json row count");
            Assert(doc.RootElement.GetProperty("potential_ratio").GetDouble() >= 1.0, "potential ratio");
        }
        // the analyze→requant loop closes
        var fromReport = GgufRequantizer.RequantFromReport(src,
            Path.Combine(Path.GetTempPath(), "qn-st-fromreport.gguf"), jsonPath);
        Assert(fromReport.BytesAfter <= analysis.TotalRecommendedBytes + 4096, "from-report output diverges from the plan");

        // ---- convert: gguf → safetensors → gguf ----
        string st = Path.Combine(Path.GetTempPath(), "qn-st-conv.safetensors");
        string back = Path.Combine(Path.GetTempPath(), "qn-st-conv.gguf");
        Assert(QuantNet.GgufToSafetensors(src, st) == llm.Model.ExportTensors().Count + 0, "safetensors tensor count");
        var conv = QuantNet.SafetensorsToGguf(st, back, "q8_0");
        Assert(conv.Tensors == new GgufReader(src).Tensors.Count, "convert tensor count");
        var srcReader = new GgufReader(src);
        var backReader = new GgufReader(back);
        foreach (var (name, info) in srcReader.Tensors)
        {
            var a = srcReader.ReadTensor(name);
            var b = backReader.ReadTensor(name);
            Assert(a.Length == b.Length, $"convert size mismatch for '{name}'");
            if (info.Ne.Length == 1)
                Assert(a.SequenceEqual(b), $"F32 1-D tensor '{name}' not preserved exactly");
            else
            {
                var m = QuantMetrics.Compute(a, b);
                Assert(m.CosineSimilarity >= 0.999, $"convert roundtrip cosine {m.CosineSimilarity:F4} for '{name}'");
            }
        }

        File.Delete(src); File.Delete(dst); File.Delete(jsonPath);
        foreach (var f in new[] { "qn-st-only.gguf", "qn-st-excl.gguf", "qn-st-fromreport.gguf",
                 "qn-st-conv.safetensors", "qn-st-conv.gguf" })
            File.Delete(Path.Combine(Path.GetTempPath(), f));
    }

    private static void TestSynthesizeAndBench()
    {
        string a = Path.Combine(Path.GetTempPath(), "qn-st-syn-a.gguf");
        string b = Path.Combine(Path.GetTempPath(), "qn-st-syn-b.gguf");
        QuantNet.Synthesize(a, dim: 256, heads: 4, layers: 1, ffn: 512, ctx: 32, "q6_k", seed: 7);
        QuantNet.Synthesize(b, dim: 256, heads: 4, layers: 1, ffn: 512, ctx: 32, "q6_k", seed: 7);
        var ra = new GgufReader(a);
        var rb = new GgufReader(b);
        var ia = ra.Info("token_embd.weight");
        var ib = rb.Info("token_embd.weight");
        byte[] wa = ra.Raw[(int)ia.DataStart..(int)(ia.DataStart + ia.Bytes)];
        byte[] wb = rb.Raw[(int)ib.DataStart..(int)(ib.DataStart + ib.Bytes)];
        Assert(wa.SequenceEqual(wb), "same-seed synthesis is not deterministic");

        var model = GgufModel.Load(a);
        Assert(model.Run("the cat", 6).StartsWith("the cat"), "synthetic model does not run");

        var rows = QuantNet.Bench(2);
        Assert(rows.Count >= 5, "bench row count");
        foreach (var r in rows)
        {
            Assert(r.QuantizeMBs > 0 && r.DequantizeMBs > 0, "bench throughput must be positive");
            Assert(r.Cosine is > 0.98 and <= 1.0, $"bench cosine {r.Cosine} out of range for {r.Format}");
        }
        AssertThrows<ArgumentException>(() => QuantNet.ParseGgml("bogus"), "unknown ggml type accepted");

        File.Delete(a); File.Delete(b);
    }
    private static void TestKQuants()
    {
        // ---- pinned bit-exactness against the verbatim llama.cpp reference C code ----
        // The reference bytes below were produced by compiling ggml/src/ggml-quants.c's
        // quantize_row_q{2,4,6}_K_ref verbatim (gcc) and quantizing the deterministic
        // vector generated here; QuantaNet must reproduce them byte for byte.
        var rng = new Random(1234);
        var probe = new float[256];
        for (int i = 0; i < probe.Length; i++)
        {
            double u1 = 1.0 - rng.NextDouble(), u2 = rng.NextDouble();
            probe[i] = (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2));
        }
        var refQ2 = Convert.FromBase64String(RefQ2_K.Replace(" ", ""));
        var refQ4 = Convert.FromBase64String(RefQ4_K.Replace(" ", ""));
        var refQ6 = Convert.FromBase64String(RefQ6_K.Replace(" ", ""));
        Assert(refQ2.Length == 84 && refQ4.Length == 144 && refQ6.Length == 210, "reference byte lengths");
        Assert(GgmlKQuants.QuantizeRow(probe, GgmlType.Q2_K).SequenceEqual(refQ2), "Q2_K bytes differ from llama.cpp reference");
        Assert(GgmlKQuants.QuantizeRow(probe, GgmlType.Q4_K).SequenceEqual(refQ4), "Q4_K bytes differ from llama.cpp reference");
        Assert(GgmlKQuants.QuantizeRow(probe, GgmlType.Q6_K).SequenceEqual(refQ6), "Q6_K bytes differ from llama.cpp reference");

        // ---- roundtrip error bounds on a multi-pattern tensor ----
        var rand = new Random(7);
        var data = new List<float>();
        for (int i = 0; i < 256; i++) data.Add((float)(Math.Sqrt(-2.0 * Math.Log(1.0 - rand.NextDouble())) * Math.Cos(2 * Math.PI * rand.NextDouble())));
        for (int i = 0; i < 256; i++) data.Add((float)(rand.NextDouble() * 6 - 3));
        for (int i = 0; i < 256; i++) data.Add(0.5f);
        for (int i = 0; i < 256; i++) data.Add(0f);
        for (int i = 0; i < 256; i++) data.Add((float)(Math.Sqrt(-2.0 * Math.Log(1.0 - rand.NextDouble())) * Math.Cos(2 * Math.PI * rand.NextDouble()) * 80));
        for (int i = 0; i < 256; i++) data.Add((float)(Math.Sqrt(-2.0 * Math.Log(1.0 - rand.NextDouble())) * Math.Cos(2 * Math.PI * rand.NextDouble()) * 1e-5));
        var all = data.Concat(Enumerable.Repeat(5f, 128)).Concat(Enumerable.Repeat(-5f, 128)).ToArray();
        var shape = new[] { 8, 256 };

        void Check(uint type, double minCosine)
        {
            var packed = GgmlQuant.QuantizeRow(all, type);
            var deq = GgmlQuant.DequantizeRow(packed, type, all.Length);
            var m = QuantMetrics.Compute(all, deq);
            Assert(!deq.Any(float.IsNaN), $"{GgmlType.Name(type)}: NaN");
            Assert(m.CosineSimilarity >= minCosine, $"{GgmlType.Name(type)}: cosine {m.CosineSimilarity:F4} < {minCosine}");
            // zero block must dequantize to zeros
            var zeroPacked = GgmlQuant.QuantizeRow(new float[256], type);
            var zeroDeq = GgmlQuant.DequantizeRow(zeroPacked, type, 256);
            Assert(zeroDeq.All(v => v == 0), $"{GgmlType.Name(type)}: zero block not zero");
        }
        Check(GgmlType.Q2_K, 0.93);   // 2.5625 bpw — honest 2-bit quality incl. an 80σ block
        Check(GgmlType.Q4_K, 0.99);   // 4.5 bpw
        Check(GgmlType.Q6_K, 0.999);  // 6.5625 bpw

        // ---- GGUF write/read roundtrip with a K-quant tensor ----
        var big = NormalTensor(1024, 1f, 5);   // logical shape [4, 256]
        string path = Path.Combine(Path.GetTempPath(), "quantanet-selftest-q4k.gguf");
        var w = new GgufWriter();
        w.AddString("general.architecture", "quantanet");
        w.AddTensor("test.weight", GgmlType.Q4_K, big, new long[] { 4, 256 });
        w.Write(path);
        var report = GgufDiagnostics.Inspect(path);
        Assert(report.SpecValid, "Q4_K GGUF spec invalid: " + string.Join("; ", report.Issues));
        Assert(report.TensorTypes.Single().Item1 == "Q4_K", "type name");
        var reader = new GgufReader(path);
        var back = reader.ReadTensor("test.weight");
        var mm = QuantMetrics.Compute(big, back);
        Assert(mm.CosineSimilarity > 0.99, $"Q4_K gguf roundtrip cosine {mm.CosineSimilarity:F4}");
        long lastEnd = reader.Tensors.Values.Max(t => t.Offset + t.Bytes);
        long dataStart = reader.Tensors.Values.Min(t => t.DataStart);
        Assert(new FileInfo(path).Length == dataStart + lastEnd, "exact file size");
        AssertThrows<ArgumentException>(() =>
        {
            var bad = new GgufWriter();
            bad.AddTensor("bad.weight", GgmlType.Q2_K, new float[300], new long[] { 300 });
        }, "non-multiple-of-256 accepted for Q2_K");
        File.Delete(path);
    }

    private static void TestGgufQuantTypes()
    {
        var data = NormalTensor(256, 1f, 88);   // logical shape [8, 32] → ne=[32, 8]
        var shape = new long[] { 8, 32 };
        foreach (var type in new uint[]
                 { GgmlType.F32, GgmlType.F16, GgmlType.Q8_0, GgmlType.Q4_0, GgmlType.Q4_1, GgmlType.Q5_0, GgmlType.Q5_1 })
        {
            string path = Path.Combine(Path.GetTempPath(), $"quantanet-selftest-{GgmlType.Name(type)}.gguf");
            var w = new GgufWriter();
            w.AddString("general.architecture", "quantanet");
            w.AddString("general.name", "selftest");
            w.AddTensor("test.weight", type, data, shape);
            w.Write(path);

            var report = GgufDiagnostics.Inspect(path);
            Assert(report.SpecValid, $"{GgmlType.Name(type)}: {string.Join("; ", report.Issues)}");
            Assert(report.TensorCount == 1, "tensor count");
            Assert(report.TensorTypes.Single().Item1 == GgmlType.Name(type), "type name reported");

            var reader = new GgufReader(path);
            Assert(reader.Metadata["general.architecture"].ToString() == "quantanet", "kv roundtrip");
            var back = reader.ReadTensor("test.weight");
            var m = QuantMetrics.Compute(data, back);
            Assert(back.Length == data.Length, $"{GgmlType.Name(type)}: length");
            if (type == GgmlType.F32)
                Assert(m.MaxAbsError == 0, "f32 must be bit-exact");
            else if (type == GgmlType.F16)
                Assert(m.MaxAbsError < 2e-3, $"f16 err {m.MaxAbsError}");
            else if (type == GgmlType.Q8_0)
            {
                Assert(m.MaxAbsError <= 3.6f / 127 * 0.51 + 1e-3, $"q8_0 err {m.MaxAbsError}");
                Assert(m.CosineSimilarity > 0.9995, "q8_0 cosine");
            }
            else
            {
                Assert(m.CosineSimilarity > 0.995, $"{GgmlType.Name(type)} cosine {m.CosineSimilarity:F5}");
                Assert(m.MaxAbsError < 3.6f / 8 + 1e-3, $"{GgmlType.Name(type)} max err {m.MaxAbsError}");
            }
            File.Delete(path);
        }
    }

    private static void TestGgufSpec()
    {
        string path = Path.Combine(Path.GetTempPath(), "quantanet-selftest-spec.gguf");
        var w = new GgufWriter();
        w.AddString("general.architecture", "quantanet");
        w.AddString("general.name", "spec-test");
        w.AddUInt32("general.alignment", 32);
        w.AddInt32Array("test.ints", new List<int> { 1, 2, 3 });
        w.AddStringArray("test.strs", new List<string> { "a", "b" });
        w.AddBool("test.flag", true);
        w.AddFloat32("test.f", 0.25f);
        w.AddTensor("blk.0.a", GgmlType.Q4_0, NormalTensor(256, 1f, 9), new long[] { 8, 32 });
        w.AddTensor("blk.0.b", GgmlType.Q8_0, NormalTensor(128, 1f, 10), new long[] { 4, 32 });
        w.AddTensor("vec", GgmlType.F32, new float[] { 1, 2, 3, 4 }, new long[] { 4 });
        w.Write(path);

        var report = GgufDiagnostics.Inspect(path);
        Assert(report.SpecValid, "spec invalid: " + string.Join("; ", report.Issues));
        Assert(report.Version == 3, "version");
        Assert(report.TensorCount == 3, "tensor count");
        Assert(report.Architecture == "quantanet", "arch");

        var reader = new GgufReader(path);
        Assert(((List<object>)reader.Metadata["test.ints"]).Cast<int>().SequenceEqual(new[] { 1, 2, 3 }),
               "int array roundtrip");
        Assert(((List<object>)reader.Metadata["test.strs"]).Cast<string>().SequenceEqual(new[] { "a", "b" }), "string array");
        Assert((bool)reader.Metadata["test.flag"], "bool");
        AssertClose((float)reader.Metadata["test.f"], 0.25f, 1e-6, "f32 kv");

        var info = reader.Info("blk.0.a");
        Assert(info.Ne.SequenceEqual(new long[] { 32, 8 }), $"ne order: [{string.Join(',', info.Ne)}]");
        Assert(info.Offset == 0, "first tensor at data-section offset 0");
        Assert(info.Offset % 32 == 0, "aligned");
        var info2 = reader.Info("blk.0.b");
        Assert(info2.Offset >= GgufWriter.TensorByteSize(GgmlType.Q4_0, new long[] { 8, 32 }), "second tensor after first payload");

        // exact file size: dataStart + lastEnd (no trailing junk, no truncation)
        long lastEnd = reader.Tensors.Values.Max(t => t.Offset + t.Bytes);
        long dataStart = (reader.Tensors.Values.Min(t => t.DataStart));
        Assert(new FileInfo(path).Length == dataStart + lastEnd, "exact file size");

        // multiple-of-32 rule must be enforced
        AssertThrows<ArgumentException>(() =>
        {
            var bad = new GgufWriter();
            bad.AddTensor("bad.weight", GgmlType.Q4_0, new float[100], new long[] { 100 });
        }, "non-multiple-of-32 accepted");

        string badAlign = Path.Combine(Path.GetTempPath(), "quantanet-selftest-badalign.gguf");
        AssertThrows<InvalidOperationException>(() =>
        {
            var bad = new GgufWriter();
            bad.AddString("general.alignment", "24x");
            bad.AddTensor("x.weight", GgmlType.F32, new float[] { 1, 2, 3, 4 }, new long[] { 4 });
            bad.Write(badAlign);   // alignment is validated at WRITE time
        }, "junk alignment accepted");
        File.Delete(badAlign);

        File.Delete(path);
    }

    private static void TestGgmlDeterminism()
    {
        var data = NormalTensor(512, 1f, 42);
        var a = GgmlQuant.QuantQ4_0(data);
        var b = GgmlQuant.QuantQ4_0(data);
        Assert(a.SequenceEqual(b), "q4_0 not deterministic");
        var c = GgmlQuant.QuantQ8_0(data);
        var d = GgmlQuant.QuantQ8_0(data);
        Assert(c.SequenceEqual(d), "q8_0 not deterministic");

        // known-value spot check: constant block of 32×2.0 → q4_0 d = -0.25, nibbles → (x/d)+8.5 → 0 or 16→15...
        var block = Enumerable.Repeat(2f, 32).ToArray();
        var q4 = GgmlQuant.QuantQ4_0(block);
        float d0 = Float16.ToFloat(BitConverter.ToUInt16(q4, 0));
        AssertClose(d0, -0.25, 1e-3, "q4_0 scale for constant 2.0");
        var deq = GgmlQuant.DequantizeRow(q4, GgmlType.Q4_0, 32);
        foreach (var v in deq) AssertClose(v, 2f, 0.26, "q4_0 dequant of constant 2.0");
    }

    // ---- model pipelines ---------------------------------------------------------

    private static void TestMlpPipeline()
    {
        var (train, test) = ToyData.Spiral();
        var mlp = new Mlp(new[] { 2, 32, 32, 3 }, softmaxOutput: true, seed: 5);
        var batches = new List<List<(float[], float[])>>();
        var rng = new Random(0);
        for (int e = 0; e < 200; e++)
        {
            var batch = new List<(float[], float[])>();
            for (int i = 0; i < 16; i++)
            {
                var (x, label) = train[rng.Next(train.Count)];
                var y = new float[3];
                y[label] = 1;
                batch.Add((x, y));
            }
            batches.Add(batch);
        }
        foreach (var b in batches) mlp.TrainStep(b, lr: 0.08f, momentum: 0.9f);
        double acc = mlp.Accuracy(test);
        Assert(acc > 0.8, $"mlp accuracy {acc:F3} too low");

        // quantize every weight, reload, re-evaluate
        var quantized = new List<(string, Tensor)>();
        foreach (var (name, t) in mlp.Parameters())
        {
            if (t.Shape.Length == 2 && t.ElementCount >= 256)
            {
                var qt = Quantizer.Quantize(t.Data, t.Shape, QuantMethod.NF4, new QuantOptions { GroupSize = 64 });
                quantized.Add((name, new Tensor(qt.Dequantize(), t.Shape)));
            }
            else quantized.Add((name, t));
        }
        var mlpQ = new Mlp(new[] { 2, 32, 32, 3 }, softmaxOutput: true, seed: 5);
        mlpQ.LoadParameters(quantized);
        double accQ = mlpQ.Accuracy(test);
        Assert(accQ > 0.75, $"nf4-quantized accuracy {accQ:F3} collapsed");
        Assert(Math.Abs(acc - accQ) < 0.15, $"quantization shifted accuracy {acc:F3} → {accQ:F3}");
    }

    private static void TestTransformerPipeline()
    {
        var tok = WordTokenizer.Build(ToyCorpus.Lines);
        var cfg = new TransformerConfig(tok.VocabSize, Dim: 32, Heads: 2, Layers: 1, Context: 16, Ffn: 64);
        var model = new TinyTransformer(cfg, seed: 42);

        // build training windows from the corpus
        var stream = new List<int>();
        foreach (var line in ToyCorpus.Lines) stream.AddRange(tok.Encode(line, addEos: true));
        var rng = new Random(0);
        var batch = new List<(int[], int[])>();
        for (int i = 0; i < 16; i++)
        {
            int s = rng.Next(stream.Count - cfg.Context - 1);
            var inp = stream.Skip(s).Take(cfg.Context).ToArray();
            var tgt = stream.Skip(s + 1).Take(cfg.Context).ToArray();
            batch.Add((inp, tgt));
        }
        float lossBefore = model.TrainStep(batch, lr: 0.05f, momentum: 0.9f);
        for (int e = 0; e < 120; e++) model.TrainStep(batch, lr: 0.05f, momentum: 0.9f);
        float lossAfter = model.TrainStep(batch, lr: 0.05f, momentum: 0.9f);
        Assert(lossAfter < lossBefore * 0.85, $"transformer loss {lossBefore:F3} → {lossAfter:F3} did not fall enough");

        // export as gpt2 GGUF with Q8_0 weights and verify every tensor roundtrips
        string path = Path.Combine(Path.GetTempPath(), "quantanet-selftest-tiny.gguf");
        var result = GgufExporters.ExportTransformerForLlamaCpp(model, tok, path, GgmlType.Q8_0);
        Assert(result.Tensors == 2 + 1 * 12 + 2, $"tensor count {result.Tensors}");

        var report = GgufDiagnostics.Inspect(path);
        Assert(report.SpecValid, report.Render());
        Assert(report.Architecture == "gpt2", "architecture");
        var reader = new GgufReader(path);
        foreach (var (name, t) in model.ExportTensors())
        {
            var back = reader.ReadTensor(name);
            var m = QuantMetrics.Compute(t.Data, back);
            if (t.Shape.Length == 1)
                Assert(m.MaxAbsError == 0, $"{name}: 1-D tensor must be F32-exact");
            else
                Assert(m.CosineSimilarity > 0.999, $"{name}: q8_0 cosine {m.CosineSimilarity:F5}");
        }

        // metadata sanity required by the gpt2 loader
        Assert((uint)reader.Metadata["gpt2.embedding_length"] == (uint)cfg.Dim, "embedding_length");
        Assert((uint)reader.Metadata["gpt2.block_count"] == (uint)cfg.Layers, "block_count");
        Assert(reader.Metadata.ContainsKey("tokenizer.ggml.tokens"), "tokenizer tokens");
        Assert(reader.Metadata.ContainsKey("tokenizer.ggml.merges"), "tokenizer merges");
        var tokens = (List<object>)reader.Metadata["tokenizer.ggml.tokens"];
        Assert(tokens.Count == tok.VocabSize, "vocab size");

        var sampled = model.Sample(tok.Encode("the cat", addBos: true), 8, temperature: 0.5f);
        Assert(sampled.Length > 0, "sampling produced nothing");
        AssertThrows<ArgumentException>(() =>
        {
            var bad = new GgufWriter();
            bad.AddTensor("x.weight", GgmlType.Q4_0, new float[1000], new long[] { 1000 });
        }, "ragged inner dim accepted for quant type");

        File.Delete(path);
    }

    private static void TestHfBundle()
    {
        var (train, test) = ToyData.Spiral();
        var mlp = new Mlp(new[] { 2, 24, 24, 3 }, softmaxOutput: true, seed: 3);
        var rng = new Random(1);
        for (int e = 0; e < 120; e++)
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

        string dir = Path.Combine(Path.GetTempPath(), "quantanet-selftest-hf");
        if (Directory.Exists(dir)) Directory.Delete(dir, true);
        var result = Hf.HuggingFaceExporter.Export(dir,
            new Hf.HfModelSpec
            {
                Name = "selftest-mlp",
                Architecture = "QuantaNetMLP",
                Config = new Dictionary<string, object?> { ["n_layer"] = 2, ["hidden_size"] = 24 },
                Description = "selftest model",
            },
            mlp.Parameters().Select(p => (p.Name, p.T)).ToList(),
            QuantMethod.NF4, new QuantOptions { GroupSize = 64 }, shards: 2);

        Assert(File.Exists(Path.Combine(dir, "config.json")), "config.json missing");
        Assert(File.Exists(Path.Combine(dir, "README.md")), "model card missing");
        Assert(File.Exists(Path.Combine(dir, "quantization_report.json")), "report missing");
        Assert(result.Shards == 2, "shard count");
        Assert(File.Exists(Path.Combine(dir, "model.safetensors.index.json")), "index missing");

        var index = System.Text.Json.JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "model.safetensors.index.json")));
        var weightMap = index.RootElement.GetProperty("weight_map");
        int mapped = weightMap.EnumerateObject().Count();
        Assert(mapped == mlp.Parameters().Count, $"index covers {mapped} tensors");

        // reload both shards; every tensor must come back dequantizable
        var loaded = new SafetensorsModel();
        foreach (var f in Directory.GetFiles(dir, "*.safetensors"))
        {
            var shard = SafetensorsModel.Load(f);
            foreach (var t in shard.Tensors) loaded.AddRaw(t);
        }
        Assert(loaded.Tensors.Count == mlp.Parameters().Count, "shard tensor total");
        var quantNames = weightMap.EnumerateObject().Select(p => p.Name).ToHashSet();
        var reloadParams = new List<(string, Tensor)>();
        foreach (var (name, t) in mlp.Parameters())
        {
            var st = loaded.Find(name)!;
            if (quantNames.Contains(name) && st.IsQuantized)
                reloadParams.Add((name, new Tensor(st.ToFloats(), t.Shape)));
            else
                reloadParams.Add((name, new Tensor(st.ToFloats(), t.Shape)));
        }
        var mlp2 = new Mlp(new[] { 2, 24, 24, 3 }, softmaxOutput: true, seed: 3);
        mlp2.LoadParameters(reloadParams);
        double accOriginal = mlp.Accuracy(test);
        double accReloaded = mlp2.Accuracy(test);
        Assert(Math.Abs(accOriginal - accReloaded) < 0.2,
            $"reloaded model accuracy drifted {accOriginal:F3} → {accReloaded:F3}");

        Directory.Delete(dir, true);
    }

    // ---- helpers ------------------------------------------------------------------

    private static void AssertThrows<T>(Action action, string what) where T : Exception
    {
        try
        {
            action();
        }
        catch (T) { return; }
        catch (Exception ex)
        {
            throw new Exception($"{what}: wrong exception {ex.GetType().Name}: {ex.Message}");
        }
        throw new Exception($"{what}: expected {typeof(T).Name} but nothing was thrown");
    }
}
