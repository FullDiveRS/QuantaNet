using System.Diagnostics;
using System.Globalization;
using QuantaNet.Compat;
using QuantaNet.Compat.Cognify;
using QuantaNet.Compat.QuantRunner;
using QuantaNet.Core;
using QuantaNet.Easy;
using QuantaNet.Gguf;
using QuantaNet.Hf;
using QuantaNet.Model;
using QuantaNet.Quant;
using QuantaNet.Safetensors;

namespace QuantaNet.Cli;

/// <summary>
/// quantanet — CLI for the experimental quantization library.
///
///   selftest                                  run the full verification suite
///   demo                                      train the toy MLP and walk the whole quant ladder
///   demo-llm [--out DIR]                      train the tiny transformer, export GGUF + HF bundle
///   export-hf   --out DIR [options]           Hugging Face bundle (config.json + safetensors ± shards)
///   export-gguf --out F.gguf [options]        GGUF v3 (F32/F16/Q8_0/Q4_0/Q4_1/Q5_0/Q5_1)
///   quantize-st --in A --out B [options]      quantize ANY existing safetensors file to a smaller one
///   info        --file X                      inspect a safetensors / GGUF file
///   dequant     --in A --out B                restore a plain F32 safetensors from a quantized one
///   requant     --in A.gguf --out B.gguf      shrink an existing GGUF (any type → any type, relL2 gate)
///   analyze     --in A.gguf [-o report.json]  per-tensor format matrix + recommendations
///   convert     --in X [--out Y]              GGUF ↔ safetensors (direction from the extension)
///   synthesize  --out S.gguf [shape flags]    seeded random-init runnable GGUF, no training
///   run         --gguf M.gguf -p "prompt"     load a GGUF and sample from it
///   logits      --gguf M.gguf -p "prompt"     top-k next-token probabilities from a GGUF
///   bench                                     quantize/dequantize throughput per GGML format
///   export-mind --out DIR [options]           cognify-style mind bundle (archive + llama GGUF + scripts)
/// </summary>
public static class Program
{
    public static int Main(string[] args)
    {
        if (args.Length == 0) { PrintHelp(); return 2; }
        try
        {
            return args[0].ToLowerInvariant() switch
            {
                                "selftest" => RunAllSuites(),
                "qw-quantize" => CmdQwQuantize(args[1..]),
                "qw-requant" => CmdQwRequant(args[1..]),
                "qw-convert" => CmdQwConvert(args[1..]),
                "qw-analyze" => CmdQwAnalyze(args[1..]),
                "qw-info" => CmdQwInfo(args[1..]),
                "qw-run" => CmdQwRun(args[1..]),
                "qw-synthesize" => CmdQwSynthesize(args[1..]),
                "qw-bench" => CmdQwBench(args[1..]),
                "cognify-export" => CmdCognifyExport(args[1..]),
                "demo" => CmdDemo(args[1..]),
                "demo-llm" => CmdDemoLlm(args[1..]),
                "export-hf" => CmdExportHf(args[1..]),
                "export-gguf" => CmdExportGguf(args[1..]),
                "quantize-st" => CmdQuantizeSt(args[1..]),
                "info" => CmdInfo(args[1..]),
                "dequant" => CmdDequant(args[1..]),
                "requant" => CmdRequant(args[1..]),
                "analyze" => CmdAnalyze(args[1..]),
                "convert" => CmdConvert(args[1..]),
                "synthesize" => CmdSynthesize(args[1..]),
                "run" => CmdRun(args[1..]),
                "logits" => CmdLogits(args[1..]),
                "bench" => CmdBench(args[1..]),
                "export-mind" => CmdExportMind(args[1..]),
                "help" or "--help" or "-h" => PrintHelp(),
                _ => Unknown(args[0]),
            };
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"error: {ex.Message}");
            if (Environment.GetEnvironmentVariable("QUANTANET_TRACE") == "1")
                Console.Error.WriteLine(ex.ToString());
            return 1;
        }
    }

    private static int RunAllSuites()
    {
        int core = SelfTests.RunAll();
        int compat = CompatSelfTests.RunAll();
        return core == 0 && compat == 0 ? 0 : 1;
    }

    // ---- .qw / cognify compat commands -----------------------------------------

    private static int CmdQwQuantize(string[] args)
    {
        var p = Parse(args);
        string input = Opt(p, "in", "") ?? throw new ArgumentException("--in is required (.gguf or .safetensors)");
        string output = Opt(p, "out", Path.ChangeExtension(input, ".qw"));
        var opt = new QuantRunnerCompat.QuantizeOptions
        {
            Fmt = Opt(p, "fmt", "q8_0"),
            Qattn = Opt(p, "qattn", null),
            Qffn = Opt(p, "qffn", null),
            Qemb = Opt(p, "qemb", null),
            Qhead = Opt(p, "qhead", null),
            MinElems = int.Parse(Opt(p, "min-elems", "1024")),
            Layers = Opt(p, "layers", null),
            Only = Opt(p, "only", null),
            Exclude = Opt(p, "exclude", null),
            ReserveMb = long.Parse(Opt(p, "reserve-mb", "0"), CultureInfo.InvariantCulture),
        };
        var r = QuantRunnerCompat.Quantize(input, output, opt);
        Console.WriteLine($"{r.Tensors} tensors → {Path.GetFullPath(r.Path)} ({r.FileBytes:N0} B, max relL2 {r.MaxRelL2:F4})");
        Console.WriteLine($"  formats: {r.TypeReport}");
        return 0;
    }

    private static int CmdQwRequant(string[] args)
    {
        var p = Parse(args);
        string input = Opt(p, "in", "") ?? throw new ArgumentException("--in is required (.qw)");
        bool dryRun = p.ContainsKey("dry-run");
        string output = dryRun ? "" : Opt(p, "out", Path.ChangeExtension(input, $".{Opt(p, "fmt", "q4_k").ToLowerInvariant()}.qw"));
        var opt = new QuantRunnerCompat.RequantOptions
        {
            Fmt = Opt(p, "fmt", "q4_k"),
            Qattn = Opt(p, "qattn", null),
            Qffn = Opt(p, "qffn", null),
            Qemb = Opt(p, "qemb", null),
            Qhead = Opt(p, "qhead", null),
            Only = Opt(p, "only", null),
            Exclude = Opt(p, "exclude", null),
            MaxRelL2 = double.Parse(Opt(p, "max-rell2", "1.0"), CultureInfo.InvariantCulture),
            DryRun = dryRun,
            FromReport = Opt(p, "from-report", null),
        };
        var r = QuantRunnerCompat.Requant(input, output, opt);
        Console.WriteLine($"{(dryRun ? "plan (dry run)" : "requant")}: {input} → {r.Output ?? "(not written)"}");
        foreach (var row in r.Rows.Take(40))
        {
            string rel = double.IsNaN(row.RelL2) ? "—" : row.RelL2.ToString("F4");
            Console.WriteLine($"  {Trunc(row.Name, 38),-38} {row.FromType}→{row.ToType,-8} relL2 {rel,-8} {row.BytesBefore,-9:N0} → {row.BytesAfter,-9:N0}  {row.Decision}");
        }
        if (r.Rows.Count > 40) Console.WriteLine($"  … {r.Rows.Count - 40} more tensors");
        Console.WriteLine($"total: {r.BytesBefore:N0} → {r.BytesAfter:N0} bytes  ({r.OverallRatio:F2}× smaller)");
        return 0;
    }

    private static int CmdQwConvert(string[] args)
    {
        var p = Parse(args);
        string input = Opt(p, "in", "") ?? throw new ArgumentException("--in is required");
        string output = Opt(p, "out", "") ?? throw new ArgumentException("--out is required (.gguf or .safetensors)");
        var r = QuantRunnerCompat.Convert(input, output, new QuantRunnerCompat.ConvertOptions
        {
            Dtype = Opt(p, "dtype", "f16"),
            GgmlType = Opt(p, "ggml-type", "auto"),
            Shards = int.Parse(Opt(p, "shards", "1")),
            LayersPerShard = int.Parse(Opt(p, "layers-per-shard", "0")),
        });
        Console.WriteLine($"{r.Kind}: {r.Tensors} tensors → {Path.GetFullPath(r.Output)} ({r.FileBytes:N0} B, {r.Detail})");
        return 0;
    }

    private static int CmdQwAnalyze(string[] args)
    {
        var p = Parse(args);
        string input = Opt(p, "in", "") ?? throw new ArgumentException("--in is required (.qw)");
        string? json = p.TryGetValue("o", out var o) ? o : null;
        var r = QuantRunnerCompat.Analyze(input, json, new QuantRunnerCompat.AnalyzeOptions
        {
            Formats = Opt(p, "formats", "q4_0,q4_k,q6_k,q8_0,tri,b1,b1x,t1e,t1e_lo"),
            TargetRelL2 = double.Parse(Opt(p, "target-rell2", "0.05"), CultureInfo.InvariantCulture),
        });
        Console.WriteLine($"analyze: {input} (target relL2 ≤ {r.TargetRelL2}, incl. QuantRunner ladder)");
        Console.WriteLine($"{"tensor",-36} {"src",-6} {"src bytes",-10} {"recommended",-12} {"rec bytes",-10} candidates");
        Console.WriteLine(new string('-', 100));
        foreach (var row in r.Rows.Take(24))
        {
            string cands = string.Join("  ", row.Candidates.Select(c => $"{c.Format} {c.RelL2:F3}@{c.Bytes:N0}"));
            Console.WriteLine($"{Trunc(row.Name, 36),-36} {row.SourceType,-6} {row.SourceBytes,-10:N0} {row.Recommended,-12} {row.RecommendedBytes,-10:N0} {cands}");
        }
        if (r.Rows.Count > 24) Console.WriteLine($"  … {r.Rows.Count - 24} more tensors");
        Console.WriteLine($"source {r.TotalSourceBytes:N0} B → recommended {r.TotalRecommendedBytes:N0} B ({r.PotentialRatio:F2}× potential)");
        if (json is not null) Console.WriteLine($"report: {Path.GetFullPath(json)}  →  qw-requant --in … --out … --from-report …");
        return 0;
    }

    private static int CmdQwInfo(string[] args)
    {
        var p = Parse(args);
        Console.WriteLine(QuantRunnerCompat.Info(Opt(p, "file", Opt(p, "in", "") ?? throw new ArgumentException("--file is required"))));
        return 0;
    }

    private static int CmdQwRun(string[] args)
    {
        var p = Parse(args);
        string qw = FirstOf(p, "qw", "in") ?? throw new ArgumentException("--qw is required");
        string prompt = Opt(p, "p", "the cat");
        int n = int.Parse(Opt(p, "n", "16"));
        float temp = float.Parse(Opt(p, "temp", "0.8"), CultureInfo.InvariantCulture);
        int topk = int.Parse(Opt(p, "topk", "0"));
        int seed = int.Parse(Opt(p, "seed", "1234"));
        var sw = System.Diagnostics.Stopwatch.StartNew();
        var model = QuantRunnerCompat.Load(qw);
        Console.WriteLine($"loaded {Path.GetFileName(qw)}: {model.Model.Cfg.Layers} block(s), dim {model.Model.Cfg.Dim}, " +
                          $"vocab {model.Tok.VocabSize} ({sw.ElapsedMilliseconds} ms)");
        Console.WriteLine($"prompt  : \"{prompt}\"");
        Console.WriteLine($"continuation ({n} tokens): \"{model.Run(prompt, n, temp, topk, seed)}\"");
        return 0;
    }

    private static int CmdCognifyExport(string[] args)
    {
        var p = Parse(args);
        string outDir = Opt(p, "out", "mind");
        int steps = int.Parse(Opt(p, "steps", "300"));
        var (dim, heads, layers, ffn, ctx) = LlmShape(p);
        var mind = new Mind
        {
            Name = Opt(p, "name", "quantanet-mind"),
            Persona = Opt(p, "persona", "a small, deterministic mind trained by QuantaNet"),
            ThinkingLevel = Opt(p, "thinking", "medium"),
            Capabilities = (Opt(p, "capabilities", "chat,completion,selfcheck") ?? "")
                .Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToList(),
            Tools = (Opt(p, "tools", "") ?? "")
                .Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToList(),
        };
        foreach (var pair in (Opt(p, "traits", "curiosity=0.7,patience=0.8,precision=0.6,warmth=0.5") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries))
        {
            var kv = pair.Split('=', 2);
            if (kv.Length == 2 && float.TryParse(kv[1], NumberStyles.Float, CultureInfo.InvariantCulture, out float v))
                mind.Personality[kv[0].Trim()] = v;
        }

        Console.WriteLine($"training the mind ({steps} steps, dim {dim}) …");
        var llm = QuantNet.TrainLlm(steps, dim, heads, layers, ffn, ctx, onStep: (e, loss) =>
        {
            if (e % Math.Max(1, steps / 5) == 0) Console.WriteLine($"  step {e}/{steps}  loss {loss:F3}");
        });
        mind.Transformer = llm.Model;
        mind.Tokenizer = llm.Tok;

        var bundle = MindExporter.ExportBundle(mind, outDir, new ExportOptions
        {
            GgmlType = QuantNet.ParseType(Opt(p, "type", "q8_0")),
        });
        Console.WriteLine($"cognify mind bundle → {Path.GetFullPath(bundle.Directory)}");
        foreach (var f in bundle.Files)
            Console.WriteLine($"  {f,-40} {new FileInfo(Path.Combine(bundle.Directory, f)).Length,10:N0} B");
        Console.WriteLine($"  chat template embeds enable_thinking: {mind.GenerateChatTemplate().Contains("enable_thinking")}");
        var reloaded = QuantNet.LoadGguf(Path.Combine(bundle.Directory, $"{mind.Name.ToLowerInvariant().Replace(" ", "-")}.cognify.gguf"));
        Console.WriteLine($"  self-test: cognify archive → \"{reloaded.Run("the cat", 8, 0.8f, 0, 1234)}\"");
        return 0;
    }

    private static int CmdQwSynthesize(string[] args)
    {
        var p = Parse(args);
        string output = FirstOf(p, "out") ?? "synthetic.qw";
        var r = QuantRunnerCompat.Synthesize(output, new QuantRunnerCompat.SynthesizeOptions
        {
            Dim = int.Parse(Opt(p, "dim", "512"), CultureInfo.InvariantCulture),
            Layers = int.Parse(Opt(p, "layers", "4"), CultureInfo.InvariantCulture),
            Heads = int.Parse(Opt(p, "heads", "8"), CultureInfo.InvariantCulture),
            Ffn = int.Parse(Opt(p, "ffn", "1408"), CultureInfo.InvariantCulture),
            Vocab = int.Parse(Opt(p, "vocab", "1024"), CultureInfo.InvariantCulture),
            Fmt = Opt(p, "fmt", "q4_k"),
            Seed = int.Parse(Opt(p, "seed", "42"), CultureInfo.InvariantCulture),
            ReserveMb = int.Parse(Opt(p, "reserve-mb", "0"), CultureInfo.InvariantCulture),
        });
        Console.WriteLine($"synthesize → {Path.GetFullPath(r.Path)} ({r.FileBytes:N0} B, {r.Tensors} tensors, {r.Detail})");
        return 0;
    }

    private static int CmdQwBench(string[] args)
    {
        var p = Parse(args);
        int iters = int.Parse(Opt(p, "n", "4"), CultureInfo.InvariantCulture);
        Console.WriteLine($"bench: 512×512 float32, {iters} iteration(s) per format (QuantRunner ladder included)");
        Console.WriteLine($"{"format",-8} {"bytes",-10} {"quant MB/s",-12} {"dequant MB/s",-14} cosine");
        foreach (var row in QuantRunnerCompat.Bench(iters))
            Console.WriteLine($"{row.Format,-8} {row.Bytes,-10:N0} {row.QuantizeMBs,-12:F1} {row.DequantizeMBs,-14:F1} {row.Cosine:F5}");
        return 0;
    }

    private static int Unknown(string cmd)
    {
        Console.Error.WriteLine($"unknown command '{cmd}' — run `quantanet help`");
        return 2;
    }

    private static int PrintHelp()
    {
        Console.WriteLine("""
            quantanet — experimental AI model library with quantization (C# / .NET 8)

              quantanet selftest                                run all verification tests
              quantanet demo                                    train toy MLP, walk the F32 → 1/100 quant ladder
              quantanet demo-llm [--out DIR] [--dim 64 --heads 4 --layers 1 --ffn 128 --ctx 16]
                                    train tiny GPT-2-style transformer, export GGUF + HF bundle
              quantanet export-hf   --out DIR [--method nf4] [--group-size 64]
                                    [--source mlp|llm|model.safetensors] [--shards 1] [--steps N]
              quantanet export-gguf --out M.gguf [--type q8_0] [--source mlp|llm] [--steps N]
                                    [--dim 64 --heads 4 --layers 1 --ffn 128 --ctx 16]
                                    types: f32 f16 q8_0 q4_0 q4_1 q5_0 q5_1 q2_k q4_k q6_k
                                    (K-quants need ne[0] % 256 == 0 → use --dim 256 e.g.)
              quantanet quantize-st --in M.safetensors --out M.q.safetensors
                                    [--method nf4] [--group-size 64] [--int-bits 4]
                                    [--xq-group 16] [--xq-codebook 16] [--skip regex] [--min-elements 1024]
              quantanet info        --file model.safetensors | model.gguf
              quantanet dequant     --in M.q.safetensors --out M.dequant.safetensors

              quantanet requant     --in A.gguf [--out B.gguf | A-{type}.gguf] --type q4_k
                                    [--only regex] [--exclude regex] [--max-rell2 0.15] [--dry-run]
                                    (default --out substitutes the type: A-Q4_K.gguf)
                                    one dequant→requant pass; metadata (incl. tokenizer) preserved;
                                    1-D tensors stay F32; a tensor exceeding the relL2 gate keeps its type
              quantanet analyze     --in A.gguf [--formats q4_0,q4_k,q6_k,q8_0]
                                    [--target-rell2 0.05] [-o report.json]
                                    per-tensor relL2/bytes matrix; `-o` writes the report that
                                    `requant --from-report` consumes
              quantanet requant     --in A.gguf --out B.gguf --from-report report.json [--dry-run]
              quantanet convert     --in M.gguf --out M.safetensors | --in M.safetensors --out M.gguf [--type q8_0]
              quantanet synthesize  --out S.gguf [--dim 256 --heads 4 --layers 2 --ffn 512 --ctx 32]
                                    [--vocab 128] [--type q6_k] [--seed 42]
                                    seeded random-init GPT-2-style GGUF, runnable without training
              quantanet run         --gguf M.gguf -p "the cat" [-n 16] [--temp 0.8] [--topk 40] [--seed 1234]
              quantanet logits      --gguf M.gguf -p "the cat" [-k 5]
              quantanet bench       [--iterations 4]
              quantanet qw-quantize  --in M.gguf --out M.qw [--fmt q8_0] [--qattn t] [--qffn t]
                                     [--qemb t] [--qhead t] [--min-elems N] [--layers re] [--only re] [--exclude re]
              quantanet qw-requant   --in M.qw --out S.qw [--fmt q4_k] [--qattn/--qffn/--qemb/--qhead t]
                                     [--only re] [--exclude re] [--max-rell2 0.15] [--from-report r.json] [--dry-run]
              quantanet qw-convert   --in M.qw --out X.gguf [--ggml-type auto] | --out X.safetensors [--dtype f16|f32|bf16]
                                     [--shards N | --layers-per-shard N]
              quantanet qw-analyze   --in M.qw [--formats q4_0,q4_k,q6_k,q8_0,tri,b1,b1x,t1e,t1e_lo]
                                     [--target-rell2 0.05] [-o report.json]
              quantanet qw-info      --file M.qw          parameter budget (QuantRunner-style)
              quantanet qw-run       --qw M.qw -p "text" [-n 16] [--temp 0.8] [--topk 40] [--seed 1234]
              quantanet qw-synthesize [--out synthetic.qw] [--dim 512] [--layers 4] [--heads 8] [--ffn 1408]
                                     [--vocab 1024] [--fmt q4_k] [--seed 42] [--reserve-mb N]
              quantanet qw-bench     [-n 4]
              quantanet cognify-export --out DIR [--name yume] [--persona "..."] [--traits k=v,…]
                                     [--capabilities list] [--tools list] [--thinking level] [--type q8_0]
                                     cognify Mind/MindExporter surface (same files as export-mind)

              quantanet export-mind --out DIR [--name yume] [--persona "..."]
                                    [--traits "curiosity=0.7,patience=0.8"] [--capabilities "chat,completion"]
                                    [--tools "..."] [--thinking medium] [--type q8_0] [--steps N]
                                    cognify-style bundle: cognify.gguf + llamacpp.gguf + safetensors +
                                    tokenizer.json + train_config/finetune.sh/quantize.sh + data split

            methods: f32 f16 bf16 int2..int8 nf4 ternary binary levels100 xq (≈1/100 compression)
            ggml types: f32 f16 q8_0 q4_0 q4_1 q5_0 q5_1 q2_k q4_k q6_k
            """);
        return 0;
    }

    // ---- tiny arg parsing ------------------------------------------------------

    private static Dictionary<string, string> Parse(string[] args)
    {
        var d = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        for (int i = 0; i < args.Length; i++)
        {
            var a = args[i];
            if (a.StartsWith("--"))
            {
                var key = a[2..];
                if (i + 1 < args.Length && !args[i + 1].StartsWith("--")) { d[key] = args[i + 1]; i++; }
                else d[key] = "true";
            }
        }
        return d;
    }

    private static string Opt(Dictionary<string, string> d, string key, string def) =>
        d.TryGetValue(key, out var v) ? v : def;

    /// <summary>Reads --dim/--heads/--layers/--ffn/--ctx (K-quants need dim % 256 == 0
    /// for 2-D weights to super-block quantize).</summary>
    private static (int Dim, int Heads, int Layers, int Ffn, int Ctx) LlmShape(Dictionary<string, string> p) =>
    (
        int.Parse(Opt(p, "dim", "64")),
        int.Parse(Opt(p, "heads", "4")),
        int.Parse(Opt(p, "layers", "1")),
        int.Parse(Opt(p, "ffn", "128")),
        int.Parse(Opt(p, "ctx", "16"))
    );

    // ---- demo: the quantization ladder ------------------------------------------

    private static int CmdDemo(string[] args)
    {
        var p = Parse(args);
        int steps = int.Parse(Opt(p, "steps", "300"));
        Console.WriteLine("training MLP [2, 32, 32, 3] on the 3-class spiral …");
        var (train, test) = ToyData.Spiral();
        var mlp = TrainMlp(steps);
        double acc0 = mlp.Accuracy(test);
        Console.WriteLine($"  baseline F32 accuracy: {acc0:P1}");
        Console.WriteLine();
        Console.WriteLine($"{"method",-11} {"bits/w",-7} {"bytes",-9} {"ratio",-7} {"acc",-7} {"Δacc",-8} {"cosine",-8}");
        Console.WriteLine(new string('-', 62));

        var methods = new List<(string Name, QuantMethod M, QuantOptions O)>
        {
            ("f32", QuantMethod.F32, new QuantOptions { GroupSize = 32 }),
            ("f16", QuantMethod.F16, new QuantOptions { GroupSize = 32 }),
            ("bf16", QuantMethod.BF16, new QuantOptions { GroupSize = 32 }),
            ("int8", QuantMethod.IntBits, new QuantOptions { IntBits = 8, GroupSize = 32 }),
            ("int4", QuantMethod.IntBits, new QuantOptions { IntBits = 4, GroupSize = 32 }),
            ("int3", QuantMethod.IntBits, new QuantOptions { IntBits = 3, GroupSize = 32 }),
            ("int2", QuantMethod.IntBits, new QuantOptions { IntBits = 2, GroupSize = 32 }),
            ("nf4", QuantMethod.NF4, new QuantOptions { GroupSize = 64 }),
            ("ternary", QuantMethod.Ternary, new QuantOptions { GroupSize = 64 }),
            ("binary", QuantMethod.Binary, new QuantOptions { GroupSize = 64 }),
            ("levels100", QuantMethod.Levels100, new QuantOptions { GroupSize = 32 }),
            ("xq(1/100)", QuantMethod.XQ, new QuantOptions { XqGroupSize = 16, XqCodebookSize = 16, Seed = 7 }),
        };

        foreach (var (label, method, opt) in methods)
        {
            // quantize every parameter, rebuild, evaluate
            var quantized = new List<(string, Tensor)>();
            long bytes = 0; double bpwSum = 0, cosSum = 0; int count = 0;
            foreach (var (name, t) in mlp.Parameters())
            {
                var qt = Quantizer.Quantize(t.Data, t.Shape, method, opt);
                bytes += qt.ToBytes().LongLength;
                bpwSum += qt.BitsPerWeight; count++;
                if (method != QuantMethod.F32)
                {
                    var deq = qt.Dequantize();
                    cosSum += QuantMetrics.Compute(t.Data, deq).CosineSimilarity;
                }
                else cosSum += 1;
                quantized.Add((name, new Tensor(qt.Dequantize(), t.Shape)));
            }
            var mlpQ = new Mlp(new[] { 2, 32, 32, 3 }, softmaxOutput: true, seed: 5);
            mlpQ.LoadParameters(quantized);
            double acc = mlpQ.Accuracy(test);
            double ratio = 32.0 / (bpwSum / count);
            Console.WriteLine($"{label,-11} {bpwSum / count,-7:F3} {bytes,-9} {ratio,-7:F1} {acc,-7:P1} {acc - acc0,+8:P1} {cosSum / count,-8:F4}");
        }

        Console.WriteLine();
        Console.WriteLine("read: quantize → dequantize → reload into a fresh model → evaluate on the test split.");
        Console.WriteLine("The XQ preset stores each group of 16 weights as one of 16 trained centroid vectors");
        Console.WriteLine("(4 bits per group ≈ 0.25 bits/weight) — the ≥100:1 \"1/100 quant\" compression mode.");

        // ---- GGML ladder on a realistic tensor size (format overhead amortized) ----
        Console.WriteLine();
        Console.WriteLine("GGML block formats on a 512×512 tensor (262,144 weights — export-ready sizes):");
        Console.WriteLine($"{"ggml",-7} {"bytes",-9} {"bits/w",-7} {"ratio",-7} {"cosine",-8} {"max err",-8}");
        Console.WriteLine(new string('-', 50));
        var rng2 = new Random(42);
        var big = new float[512 * 512];
        for (int i = 0; i < big.Length; i++)
        {
            double u1 = 1.0 - rng2.NextDouble(), u2 = rng2.NextDouble();
            big[i] = (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2));
        }
        foreach (var type in new uint[]
                 { GgmlType.F32, GgmlType.F16, GgmlType.Q8_0, GgmlType.Q4_0, GgmlType.Q5_1,
                   GgmlType.Q2_K, GgmlType.Q4_K, GgmlType.Q6_K })
        {
            var packed = GgmlQuant.QuantizeRow(big, type);
            var deq = GgmlQuant.DequantizeRow(packed, type, big.Length);
            double dot = 0, na = 0, nb = 0, maxErr = 0;
            for (int i = 0; i < big.Length; i++)
            {
                dot += (double)big[i] * deq[i];
                na += (double)big[i] * big[i];
                nb += (double)deq[i] * deq[i];
                maxErr = Math.Max(maxErr, Math.Abs(big[i] - deq[i]));
            }
            double bpw = packed.LongLength * 8.0 / big.Length;
            double cos = dot / Math.Sqrt(na * nb);
            Console.WriteLine($"{GgmlType.Name(type),-7} {packed.LongLength,-9:N0} {bpw,-7:F3} {32.0 / bpw,-7:F1} {cos,-8:F5} {maxErr,-8:F4}");
        }
        return 0;
    }

    private static Mlp TrainMlp(int steps = 300)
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

    // ---- demo-llm -----------------------------------------------------------------

    private static (TinyTransformer Model, WordTokenizer Tok) TrainLlm(int steps,
        int dim = 64, int heads = 4, int layers = 1, int ffn = 128, int ctx = 16)
    {
        var llm = QuantNet.TrainLlm(steps, dim, heads, layers, ffn, ctx, onStep: (e, loss) =>
        {
            if (e % Math.Max(1, steps / 5) == 0)
                Console.WriteLine($"  step {e}/{steps}  loss {loss:F3}");
        });
        return (llm.Model, llm.Tok);
    }

    private static int CmdDemoLlm(string[] args)
    {
        var p = Parse(args);
        int steps = int.Parse(Opt(p, "steps", "600"));
        string outDir = Opt(p, "out", "demo-llm");
        Console.WriteLine($"training tiny GPT-2-style transformer (dim 48, 1 block, ctx 16) for {steps} steps …");
        var (dim, heads, layers, ffn, ctx) = LlmShape(p);
        var (model, tok) = TrainLlm(steps, dim, heads, layers, ffn, ctx);

        string prompt = "the cat";
        var ids = model.Sample(tok.Encode(prompt, addBos: true), 14, temperature: 0.7f, seed: 9);
        Console.WriteLine($"\nsample (temperature 0.7): \"{prompt}\" → {tok.Decode(ids)}");

        string dir = Directory.CreateDirectory(outDir).FullName;
        Console.WriteLine($"\nexporting GGUF (gpt2 architecture) …");
        var gguf = GgufExporters.ExportTransformerForLlamaCpp(model, tok, Path.Combine(dir, "tiny-llm.gguf"), GgmlType.Q8_0);
        Console.WriteLine($"  {gguf.Path}  ({gguf.FileBytes:N0} bytes, {gguf.Tensors} tensors: {gguf.TypeReport})");

        Console.WriteLine("exporting Hugging Face bundle (NF4) …");
        var hf = HuggingFaceExporter.Export(Path.Combine(dir, "hf-bundle"),
            new HfModelSpec
            {
                Name = model.Name,
                Architecture = "QuantaNetTinyGPT",
                Tokenizer = tok,
                Config = new Dictionary<string, object?>
                {
                    ["vocab_size"] = tok.VocabSize,
                    ["n_positions"] = model.Cfg.Context,
                    ["n_embd"] = model.Cfg.Dim,
                    ["n_head"] = model.Cfg.Heads,
                    ["n_layer"] = model.Cfg.Layers,
                    ["n_inner"] = model.Cfg.Ffn,
                    ["layer_norm_epsilon"] = model.Cfg.LnEps,
                },
                Description = "Tiny GPT-2-style transformer trained with QuantaNet (word-level vocab, " +
                              "tied embeddings), exported with NF4-quantized weights in QuantaNet QNP payloads.",
            },
            model.ExportTensors(), QuantMethod.NF4, new QuantOptions { GroupSize = 64 });
        Console.WriteLine($"  {hf.Directory}: {string.Join(", ", hf.Files)} ({hf.TotalBytes:N0} bytes)");
        Console.WriteLine("\nGGUF runs with llama.cpp / Unsloth (gpt2 graph); sample it with `quantanet run --gguf …` or inspect with `quantanet info`.");
        return 0;
    }

    // ---- export-hf ------------------------------------------------------------------

    private static int CmdExportHf(string[] args)
    {
        var p = Parse(args);
        string outDir = Opt(p, "out", "hf-bundle");
        var (method, bits) = QuantMethodNames.Parse(Opt(p, "method", "nf4"));
        var opt = OptionsFrom(p, bits);
        int shards = int.Parse(Opt(p, "shards", "1"));
        string source = Opt(p, "source", "mlp");
        int steps = int.Parse(Opt(p, "steps", "300"));

        HfModelSpec spec;
        List<(string, Tensor)> tensors;
        if (source == "mlp")
        {
            Console.WriteLine($"training MLP for {steps} steps …");
            var mlp = TrainMlp(steps);
            spec = new HfModelSpec
            {
                Name = "quantanet-mlp",
                Architecture = "QuantaNetMLP",
                Config = new Dictionary<string, object?>
                {
                    ["layer_sizes"] = string.Join("→", mlp.Sizes),
                    ["activation"] = "relu",
                    ["output"] = "softmax(3)",
                    ["dataset"] = "toy-spiral-3class",
                },
            };
            tensors = mlp.Parameters().Select(x => (x.Name, x.T)).ToList();
        }
        else if (source == "llm")
        {
            Console.WriteLine($"training tiny transformer for {steps} steps …");
            var (dim, heads, layers, ffn, ctx) = LlmShape(p);
            var (model, tok) = TrainLlm(Math.Max(300, steps), dim, heads, layers, ffn, ctx);
            spec = new HfModelSpec
            {
                Name = model.Name,
                Architecture = "QuantaNetTinyGPT",
                Tokenizer = tok,
                Config = new Dictionary<string, object?>
                {
                    ["vocab_size"] = tok.VocabSize,
                    ["n_positions"] = model.Cfg.Context,
                    ["n_embd"] = model.Cfg.Dim,
                    ["n_head"] = model.Cfg.Heads,
                    ["n_layer"] = model.Cfg.Layers,
                },
            };
            tensors = model.ExportTensors();
        }
        else
        {
            var st = SafetensorsModel.Load(source);
            tensors = new List<(string, Tensor)>();
            foreach (var t in st.Tensors)
            {
                if (t.IsQuantized) tensors.Add((t.Name, new Tensor(t.ToFloats(), t.Shape.Select(d => (int)d).ToArray())));
                else if (t.Dtype is "F32" or "F16" or "BF16" or "F64")
                    tensors.Add((t.Name, new Tensor(t.ToFloats(), t.Shape.Select(d => (int)d).ToArray())));
                else tensors.Add((t.Name, new Tensor(t.ToFloats(), t.Shape.Select(d => (int)d).ToArray())));
            }
            spec = new HfModelSpec
            {
                Name = Path.GetFileNameWithoutExtension(source),
                Architecture = "QuantaNetImported",
                Config = new Dictionary<string, object?> { ["source"] = source },
            };
        }

        var result = HuggingFaceExporter.Export(outDir, spec, tensors, method, opt, shards);
        long before = tensors.Sum(t => (long)t.Item2.ElementCount * 4);
        Console.WriteLine($"Hugging Face bundle written to {Path.GetFullPath(result.Directory)}");
        Console.WriteLine($"  files: {string.Join(", ", result.Files)}");
        Console.WriteLine($"  weights: {before:N0} bytes (F32) → {result.TotalBytes:N0} bytes on disk" +
                          $"  ({(double)before / Math.Max(1, result.TotalBytes):F1}× incl. metadata/overhead)");
        Console.WriteLine($"  quantization: {QuantMethodNames.Name(method, bits)} (group {opt.GroupSize})" +
                          (result.Shards > 1 ? $", {result.Shards} shards + index.json" : ""));
        if (result.TensorReports.Count > 0)
        {
            double worstCos = result.TensorReports.Min(r => r.Metrics.CosineSimilarity);
            Console.WriteLine($"  worst-tensor cosine similarity vs F32: {worstCos:F4} (see quantization_report.json)");
        }
        return 0;
    }

    // ---- export-gguf ------------------------------------------------------------------

    private static int CmdExportGguf(string[] args)
    {
        var p = Parse(args);
        string outPath = Opt(p, "out", "model.gguf");
        string typeName = Opt(p, "type", "q8_0").ToLowerInvariant();
        uint ggmlType = typeName switch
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
            _ => throw new ArgumentException($"unknown ggml type '{typeName}' — use f32 f16 q8_0 q4_0 q4_1 q5_0 q5_1 q2_k q4_k q6_k"),
        };
        string source = Opt(p, "source", "mlp");
        int steps = int.Parse(Opt(p, "steps", "300"));

        GgufExporters.ExportResult result;
        if (source == "llm")
        {
            Console.WriteLine($"training tiny transformer …");
            var (dim, heads, layers, ffn, ctx) = LlmShape(p);
            var (model, tok) = TrainLlm(Math.Max(300, steps), dim, heads, layers, ffn, ctx);
            result = GgufExporters.ExportTransformerForLlamaCpp(model, tok, outPath, ggmlType);
        }
        else if (source == "mlp")
        {
            var mlp = TrainMlp(steps);
            var meta = new Dictionary<string, string>
            {
                ["quantanet.model_type"] = "mlp",
                ["quantanet.layer_sizes"] = string.Join("→", mlp.Sizes),
                ["quantanet.activation"] = "relu",
            };
            result = GgufExporters.ExportArchive("quantanet-mlp", "quantanet",
                mlp.Parameters().Select(x => (x.Name, x.T)).ToList(), outPath, ggmlType, meta);
        }
        else
        {
            var st = SafetensorsModel.Load(source);
            var tensors = new List<(string, Tensor)>();
            foreach (var t in st.Tensors)
                tensors.Add((t.Name, new Tensor(t.ToFloats(), t.Shape.Select(d => (int)d).ToArray())));
            result = GgufExporters.ExportArchive(
                Path.GetFileNameWithoutExtension(source), "quantanet", tensors, outPath, ggmlType);
        }

        Console.WriteLine($"GGUF v3 written to {Path.GetFullPath(result.Path)}");
        Console.WriteLine($"  {result.FileBytes:N0} bytes, {result.Tensors} tensors ({result.TypeReport})");
        Console.WriteLine("  llama.cpp / Unsloth can load and requantize this file (llama-quantize).");
        return 0;
    }

    // ---- quantize-st ------------------------------------------------------------------

    private static int CmdQuantizeSt(string[] args)
    {
        var p = Parse(args);
        string input = Opt(p, "in", "") ?? throw new ArgumentException("--in is required");
        string output = Opt(p, "out", DefaultQuantizedName(input));
        var (method, bits) = QuantMethodNames.Parse(Opt(p, "method", "nf4"));
        var opt = OptionsFrom(p, bits);
        string? skip = p.TryGetValue("skip", out var s) ? s : SafetensorsRequantizer.DefaultSkipPattern;
        if (skip == "none") skip = null;
        int minElements = int.Parse(Opt(p, "min-elements", "1024"));

        Console.WriteLine($"requantizing {input} → {output}");
        Console.WriteLine($"  method {QuantMethodNames.Name(method, bits)}, group {opt.GroupSize}, " +
                          $"skip {(skip ?? "(none)")}, min-elements {minElements}");
        var report = SafetensorsRequantizer.Requantize(input, output, method, opt, skip, minElements);

        Console.WriteLine();
        Console.WriteLine($"{"tensor",-40} {"before",-10} {"after",-10} {"ratio",-7} result");
        foreach (var t in report.Tensors.Take(40))
        {
            string cos = t.Result.StartsWith("passthrough") ? "—" : $"{t.Metrics.CosineSimilarity:F4}";
            Console.WriteLine($"{Trunc(t.Name, 40),-40} {t.BytesBefore,-10:N0} {t.BytesAfter,-10:N0} " +
                              $"{(double)t.BytesBefore / Math.Max(1, t.BytesAfter),-7:F2} {t.Result} cos={cos}");
        }
        if (report.Tensors.Count > 40) Console.WriteLine($"  … {report.Tensors.Count - 40} more tensors");
        Console.WriteLine();
        Console.WriteLine($"total: {report.BytesBefore:N0} → {report.BytesAfter:N0} bytes  " +
                          $"({report.OverallRatio:F2}× smaller)");
        Console.WriteLine($"saved {Path.GetFullPath(output)}");
        Console.WriteLine("QuantaNet loads this file directly (StTensor.ToFloats dequantizes QNP tensors);");
        Console.WriteLine("`quantanet dequant` restores a plain F32 safetensors for anything else.");
        return 0;
    }

    private static string DefaultQuantizedName(string input) =>
        Path.Combine(Path.GetDirectoryName(Path.GetFullPath(input)) ?? ".",
            Path.GetFileNameWithoutExtension(input) + ".quantized.safetensors");

    private static string Trunc(string s, int n) => s.Length <= n ? s : s[..(n - 3)] + "...";

    // ---- info / dequant ------------------------------------------------------------

    private static int CmdInfo(string[] args)
    {
        var p = Parse(args);
        string file = Opt(p, "file", "");
        if (file.Length == 0) throw new ArgumentException("--file is required");
        var bytes = File.ReadAllBytes(file);
        if (bytes.Length >= 4 && bytes[0] == 'G' && bytes[1] == 'G' && bytes[2] == 'U' && bytes[3] == 'F')
        {
            var report = GgufDiagnostics.Inspect(file);
            Console.WriteLine(report.Render());
            var reader = new GgufReader(file);
            foreach (var (name, info) in reader.Tensors)
                Console.WriteLine($"  {name,-44} ne=[{string.Join(',', info.Ne)}] {GgmlType.Name(info.Type),-5} offset={info.Offset}");
            return 0;
        }
        var model = SafetensorsModel.Load(file);
        Console.WriteLine($"safetensors {file}: {model.Tensors.Count} tensor(s), {model.Metadata.Count} metadata key(s)");
        if (model.Metadata.Count > 0)
            foreach (var kv in model.Metadata.Take(12))
                Console.WriteLine($"  [{kv.Key}] = {kv.Value}");
        long totalBytes = 0;
        foreach (var t in model.Tensors)
        {
            totalBytes += t.Data.LongLength;
            string kind = t.IsQuantized ? $"QUANT({QuantMethodNames.Name(t.Quantized.Method, t.Quantized.Bits)}, g={t.Quantized.GroupSize}, {t.Quantized.CompressionRatio:F1}×)" : t.Dtype;
            Console.WriteLine($"  {Trunc(t.Name, 44),-44} [{string.Join(',', t.Shape)}] {kind,26} {t.Data.LongLength,10:N0} B");
        }
        Console.WriteLine($"  payload total: {totalBytes:N0} bytes");
        return 0;
    }

    private static int CmdDequant(string[] args)
    {
        var p = Parse(args);
        string input = Opt(p, "in", "") ?? throw new ArgumentException("--in is required");
        string output = Opt(p, "out", Path.Combine(
            Path.GetDirectoryName(Path.GetFullPath(input)) ?? ".",
            Path.GetFileNameWithoutExtension(input) + ".dequant.safetensors"));
        var model = SafetensorsModel.Load(input);
        var outModel = new SafetensorsModel();
        foreach (var kv in model.Metadata)
            if (kv.Key.StartsWith("quantanet.")) outModel.Metadata[kv.Key] = kv.Value;
        outModel.Metadata["quantanet.dequantized_from"] = Path.GetFileName(input);
        foreach (var t in model.Tensors)
        {
            var floats = t.ToFloats();
            // keep the ORIGINAL logical shape when the tensor is a QNP payload
            var shape = t.IsQuantized ? t.Quantized.Shape.Select(d => (long)d).ToArray() : t.Shape;
            outModel.AddRaw(SafetensorsModel.RawFromFloats(t.Name, floats, shape));
        }
        outModel.Write(output);
        Console.WriteLine($"dequantized {model.Tensors.Count} tensors → {Path.GetFullPath(output)} (plain F32)");
        return 0;
    }


    // ---- requant / analyze / convert (QuantRunner-style) -----------------------

    private static int CmdRequant(string[] args)
    {
        var p = Parse(args);
        string input = Opt(p, "in", "") ?? throw new ArgumentException("--in is required");
        bool fromReport = p.ContainsKey("from-report");
        string? output = p.TryGetValue("out", out var o) ? o : null;   // null → A-{type}.gguf sibling default
        bool dryRun = p.ContainsKey("dry-run");
        double maxRelL2 = double.Parse(Opt(p, "max-rell2", "1.0"), CultureInfo.InvariantCulture);

        GgufRequantizer.RequantReport report = fromReport
            ? GgufRequantizer.RequantFromReport(input, output ?? DefaultSiblingName(input, ".requant.gguf"),
                Opt(p, "from-report", "quantization_report.json"), dryRun: dryRun)
            : QuantNet.Requant(input, output, QuantNet.ParseType(Opt(p, "type", "q4_k")),
                Opt(p, "only", null), Opt(p, "exclude", null), maxRelL2, dryRun);

        Console.WriteLine($"{(dryRun ? "plan (dry run)" : "requant")}: {input} → {report.OutputPath ?? "(not written)"}");
        Console.WriteLine($"{"tensor",-40} {"from→to",-15} {"relL2",-8} {"before",-9} {"after",-9} decision");
        Console.WriteLine(new string('-', 88));
        foreach (var r in report.Rows.Take(40))
        {
            string rel = double.IsNaN(r.RelL2) ? "—" : r.RelL2.ToString("F4");
            Console.WriteLine($"{Trunc(r.Name, 40),-40} {r.FromType}→{r.ToType,-10} {rel,-8} {r.BytesBefore,-9:N0} {r.BytesAfter,-9:N0} {r.Decision}");
        }
        if (report.Rows.Count > 40) Console.WriteLine($"  … {report.Rows.Count - 40} more tensors");
        Console.WriteLine();
        Console.WriteLine($"total: {report.BytesBefore:N0} → {report.BytesAfter:N0} bytes  ({report.OverallRatio:F2}× smaller)");
        if (!dryRun) Console.WriteLine($"saved {Path.GetFullPath(report.OutputPath!)}");
        return 0;
    }

    private static int CmdAnalyze(string[] args)
    {
        var p = Parse(args);
        string input = Opt(p, "in", "") ?? throw new ArgumentException("--in is required");
        string formats = Opt(p, "formats", "q4_0,q4_k,q6_k,q8_0");
        double target = double.Parse(Opt(p, "target-rell2", "0.05"), CultureInfo.InvariantCulture);
        string? jsonPath = p.TryGetValue("o", out var o) ? o : (p.TryGetValue("out", out var o2) ? o2 : null);
        var report = QuantNet.Analyze(input, formats, target, jsonPath);

        Console.WriteLine($"analyze: {input}  (target relL2 ≤ {target}, formats {formats})");
        Console.WriteLine($"{"tensor",-38} {"src",-6} {"src bytes",-10} {"recommended",-12} {"rec bytes",-10} candidates (relL2 @ bytes)");
        Console.WriteLine(new string('-', 104));
        foreach (var r in report.Rows.Take(24))
        {
            string cands = string.Join("  ", r.Candidates.Select(c => $"{c.Format} {c.RelL2:F3}@{c.Bytes:N0}"));
            Console.WriteLine($"{Trunc(r.Name, 38),-38} {r.SourceType,-6} {r.SourceBytes,-10:N0} {r.Recommended,-12} {r.RecommendedBytes,-10:N0} {cands}");
        }
        if (report.Rows.Count > 24) Console.WriteLine($"  … {report.Rows.Count - 24} more tensors");
        Console.WriteLine();
        Console.WriteLine($"source {report.TotalSourceBytes:N0} B → recommended {report.TotalRecommendedBytes:N0} B " +
                          $"({report.PotentialRatio:F2}× potential shrink)");
        if (jsonPath is not null) Console.WriteLine($"report: {Path.GetFullPath(jsonPath)}  (requant --in … --out … --from-report …)");
        return 0;
    }

    private static int CmdConvert(string[] args)
    {
        var p = Parse(args);
        string input = Opt(p, "in", "") ?? throw new ArgumentException("--in is required");
        bool toGguf = !input.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase);
        string output = Opt(p, "out", DefaultSiblingName(input, toGguf ? ".conv.gguf" : ".conv.safetensors"));
        if (toGguf)
        {
            var result = QuantNet.SafetensorsToGguf(input, output, Opt(p, "type", "q8_0"));
            Console.WriteLine($"safetensors → GGUF: {result.Tensors} tensors, {result.FileBytes:N0} bytes ({result.TypeReport})");
        }
        else
        {
            int count = QuantNet.GgufToSafetensors(input, output);
            Console.WriteLine($"GGUF → safetensors: {count} tensors written as plain F32");
        }
        Console.WriteLine($"saved {Path.GetFullPath(output)}");
        return 0;
    }

    private static int CmdSynthesize(string[] args)
    {
        var p = Parse(args);
        string outPath = Opt(p, "out", "synthetic.gguf");
        var (dim, heads, layers, ffn, ctx) = LlmShape(p);
        int vocab = int.Parse(Opt(p, "vocab", "128"));
        int seed = int.Parse(Opt(p, "seed", "42"));
        var result = QuantNet.Synthesize(outPath, dim, heads, layers, ffn, ctx, Opt(p, "type", "q6_k"), seed, vocab);
        Console.WriteLine($"synthetic GGUF written: {Path.GetFullPath(result.Path)}");
        Console.WriteLine($"  {result.FileBytes:N0} bytes, {result.Tensors} tensors ({result.TypeReport}), seed {seed}");
        Console.WriteLine("  runnable right away:");
        string text = GgufModel.Load(result.Path).Run("the cat", 8, 0.8f, 0, 1234);
        Console.WriteLine($"  quantanet run --gguf {Path.GetFileName(result.Path)} -p \"the cat\" → \"{text}\"");
        return 0;
    }

    // ---- run / logits / bench ---------------------------------------------------

    private static int CmdRun(string[] args)
    {
        var p = Parse(args);
        string gguf = FirstOf(p, "gguf", "in") ?? throw new ArgumentException("--gguf is required");
        string prompt = Opt(p, "p", "the cat");
        int n = int.Parse(Opt(p, "n", "16"));
        float temp = float.Parse(Opt(p, "temp", "0.8"), CultureInfo.InvariantCulture);
        int topk = int.Parse(Opt(p, "topk", "0"));
        int seed = int.Parse(Opt(p, "seed", "1234"));

        var sw = Stopwatch.StartNew();
        var m = GgufModel.Load(gguf);
        Console.WriteLine($"loaded {Path.GetFileName(gguf)}: arch '{m.Architecture}', {m.Model.Cfg.Layers} block(s), " +
                          $"dim {m.Model.Cfg.Dim}, vocab {m.Tok.VocabSize}, ctx {m.Model.Cfg.Context} " +
                          $"[{string.Join(", ", m.Diagnostics.TensorTypes.Select(t => $"{t.Count}× {t.Type}"))}] " +
                          $"({sw.ElapsedMilliseconds} ms)");
        string text = m.Run(prompt, n, temp, topk, seed);
        Console.WriteLine($"prompt  : \"{prompt}\"");
        Console.WriteLine($"continuation ({n} tokens, temp {temp}{(topk > 0 ? $", top-k {topk}" : "")}): \"{text}\"");
        return 0;
    }

    private static int CmdLogits(string[] args)
    {
        var p = Parse(args);
        string gguf = FirstOf(p, "gguf", "in") ?? throw new ArgumentException("--gguf is required");
        string prompt = Opt(p, "p", "the cat");
        int k = int.Parse(Opt(p, "k", "5"));
        var m = GgufModel.Load(gguf);
        Console.WriteLine($"top-{k} next-token probabilities after \"{prompt}\":");
        foreach (var (token, id, prob) in m.TopK(prompt, k))
            Console.WriteLine($"  {id,-5} {Trunc(token, 20),-20} {prob,8:P2}");
        return 0;
    }

    private static int CmdBench(string[] args)
    {
        var p = Parse(args);
        int iterations = int.Parse(Opt(p, "iterations", "4"));
        Console.WriteLine($"quantize/dequantize throughput, 512×512 F32 tensor, {iterations} iteration(s):");
        Console.WriteLine($"{"format",-8} {"bytes",-10} {"quantize",-12} {"dequantize",-12} {"cosine",-8}");
        Console.WriteLine(new string('-', 54));
        foreach (var r in QuantNet.Bench(iterations))
            Console.WriteLine($"{r.Format,-8} {r.Bytes,-10:N0} {r.QuantizeMBs,9:F1} MB/s {r.DequantizeMBs,9:F1} MB/s {r.Cosine,-8:F5}");
        return 0;
    }

    // ---- export-mind (cognify bundle) --------------------------------------------

    private static int CmdExportMind(string[] args)
    {
        var p = Parse(args);
        string outDir = Opt(p, "out", "mind");
        int steps = int.Parse(Opt(p, "steps", "300"));
        var (dim, heads, layers, ffn, ctx) = LlmShape(p);
        var profile = new MindProfile
        {
            Name = Opt(p, "name", "quantanet-mind"),
            Persona = Opt(p, "persona", "a small, deterministic mind trained by QuantaNet"),
            ThinkingLevel = Opt(p, "thinking", "medium"),
            Capabilities = (Opt(p, "capabilities", "chat,completion,selfcheck") ?? "")
                .Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToList(),
            Tools = (Opt(p, "tools", "") ?? "")
                .Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).ToList(),
            Personality = new Dictionary<string, float>(),
        };
        foreach (var pair in (Opt(p, "traits", "curiosity=0.7,patience=0.8,precision=0.6,warmth=0.5") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries))
        {
            var kv = pair.Split('=', 2);
            if (kv.Length == 2 && float.TryParse(kv[1], NumberStyles.Float, CultureInfo.InvariantCulture, out float v))
                profile.Personality[kv[0].Trim()] = v;
        }

        Console.WriteLine($"training the mind's transformer ({steps} steps, dim {dim}) …");
        var llm = QuantNet.TrainLlm(steps, dim, heads, layers, ffn, ctx, onStep: (e, loss) =>
        {
            if (e % Math.Max(1, steps / 5) == 0) Console.WriteLine($"  step {e}/{steps}  loss {loss:F3}");
        });
        var bundle = llm.ExportCognifyBundle(outDir, profile, Opt(p, "type", "q8_0"));
        Console.WriteLine($"cognify mind bundle → {Path.GetFullPath(bundle.Directory)}");
        foreach (var f in bundle.Files)
            Console.WriteLine($"  {f,-40} {new FileInfo(Path.Combine(bundle.Directory, f)).Length,10:N0} B");
        Console.WriteLine($"  cognify archive: {bundle.CognifyGguf.Tensors} tensors ({bundle.CognifyGguf.TypeReport})");
        Console.WriteLine($"  llama.cpp twin : {bundle.LlamaGguf.Tensors} tensors ({bundle.LlamaGguf.TypeReport})");

        // prove the archive is a live mind, not just a container
        var reloaded = GgufModel.Load(bundle.CognifyGguf.Path);
        string text = reloaded.Run("the cat", 8, 0.8f, 0, 1234);
        Console.WriteLine($"  self-test: cognify.gguf → \"{text}\"");
        return 0;
    }

    // ---- shared helpers ------------------------------------------------------------

    private static string? FirstOf(Dictionary<string, string> p, params string[] keys)
    {
        foreach (var k in keys) if (p.TryGetValue(k, out var v) && v != "true") return v;
        return null;
    }

    private static QuantizationType ParseGgmlType(string name) => QuantNet.ParseType(name);

    private static string DefaultSiblingName(string input, string suffix) =>
        Path.Combine(Path.GetDirectoryName(Path.GetFullPath(input)) ?? ".",
            Path.GetFileNameWithoutExtension(input) + suffix);

    private static QuantOptions OptionsFrom(Dictionary<string, string> p, int bits) => new()
    {
        IntBits = bits > 0 ? bits : int.Parse(Opt(p, "int-bits", "8")),
        GroupSize = int.Parse(Opt(p, "group-size", "64")),
        XqGroupSize = int.Parse(Opt(p, "xq-group", "16")),
        XqCodebookSize = int.Parse(Opt(p, "xq-codebook", "16")),
        Seed = int.Parse(Opt(p, "seed", "1234")),
    };
}
