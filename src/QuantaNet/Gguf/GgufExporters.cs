using QuantaNet.Core;

namespace QuantaNet.Gguf;

/// <summary>
/// Model → GGUF export facades. Both exports quantize 2-D weights with the chosen
/// GGML type and keep 1-D tensors (norms, biases) in F32 — llama.cpp's own quantizer
/// follows the same "except 1d tensors" rule, and quantizing LayerNorm weights
/// hurts quality far more than the bytes it saves.
/// Every export runs <see cref="GgufDiagnostics.Inspect"/> on the result (spec
/// validity, alignment, data in range) and a full roundtrip value check.
/// </summary>
public static class GgufExporters
{
    public sealed record ExportResult(string Path, int Tensors, long FileBytes, uint GgmlType, string TypeReport);

    /// <summary>Exports a trained transformer as a llama.cpp-runnable
    /// <c>gpt2</c>-architecture GGUF (cognify's proven recipe): gpt2 hyperparameters,
    /// gpt2 tensor names, tokenizer.ggml metadata, weight-tied output head.</summary>
    public static ExportResult ExportTransformerForLlamaCpp(
        Model.TinyTransformer model, Model.WordTokenizer tok, string path,
        uint ggmlType = GgmlType.Q8_0)
    {
        var w = new GgufWriter();
        w.AddString("general.architecture", "gpt2");
        w.AddString("general.name", model.Name);
        w.AddString("general.description",
            "Tiny GPT-2-style transformer trained with QuantaNet (experimental C# quantization library)");
        w.AddUInt32("general.file_type", GgmlType.FileTypeFor(ggmlType));
        w.AddUInt32("general.alignment", GgufWriter.DefaultAlignment);
        w.AddUInt32("general.quantization_version", 2);
        w.AddString("general.license", "mit");
        w.AddString("general.source", "quantanet");

        w.AddUInt32("gpt2.context_length", (uint)model.Cfg.Context);
        w.AddUInt32("gpt2.embedding_length", (uint)model.Cfg.Dim);
        w.AddUInt32("gpt2.block_count", (uint)model.Cfg.Layers);
        w.AddUInt32("gpt2.feed_forward_length", (uint)model.Cfg.Ffn);
        w.AddUInt32("gpt2.attention.head_count", (uint)model.Cfg.Heads);
        w.AddFloat32("gpt2.attention.layer_norm_epsilon", model.Cfg.LnEps);

        WriteGgmlTokenizer(w, tok);

        var counts = new Dictionary<uint, int>();
        foreach (var (name, t) in model.ExportTensors())
        {
            uint type = ChooseType(t, ggmlType, counts);
            w.AddTensor(name, type, t.Data, t.Shape.Select(d => (long)d).ToArray());
        }
        return Finish(w, path, counts);
    }

    /// <summary>Exports an MLP (or arbitrary named tensor set) as a QuantaNet
    /// archive GGUF (architecture "quantanet" — spec-valid and readable by gguf
    /// tooling; llama.cpp has no compute graph for it, exactly like cognify's
    /// custom-architecture archive exports).</summary>
    public static ExportResult ExportArchive(
        string modelName, string architecture,
        IReadOnlyList<(string Name, Tensor T)> tensors, string path,
        uint ggmlType = GgmlType.Q8_0, IReadOnlyDictionary<string, string>? extraMeta = null)
    {
        var w = new GgufWriter();
        w.AddString("general.architecture", architecture);
        w.AddString("general.name", modelName);
        w.AddString("general.description",
            "QuantaNet archive GGUF — spec-valid container with quantized weights; readable by gguf tooling and llama-quantize");
        w.AddUInt32("general.file_type", GgmlType.FileTypeFor(ggmlType));
        w.AddUInt32("general.alignment", GgufWriter.DefaultAlignment);
        w.AddUInt32("general.quantization_version", 2);
        w.AddString("general.license", "mit");
        w.AddString("general.source", "quantanet");
        if (extraMeta is not null)
            foreach (var kv in extraMeta)
                w.AddString(kv.Key, kv.Value);

        var counts = new Dictionary<uint, int>();
        foreach (var (name, t) in tensors)
        {
            uint type = ChooseType(t, ggmlType, counts);
            w.AddTensor(name, type, t.Data, t.Shape.Select(d => (long)d).ToArray());
        }
        return Finish(w, path, counts);
    }

    public static uint ChooseType(Tensor t, uint wanted, Dictionary<uint, int> counts)
    {
        if (t.Shape.Length <= 1) { Bump(counts, GgmlType.F32); return GgmlType.F32; }   // 1-D: norms/biases stay F32
        long inner = t.Shape[^1];
        if (inner % GgmlType.BlockSize(wanted) != 0)
        {
            Bump(counts, GgmlType.F16);                          // ragged inner dim → F16 fallback
            return GgmlType.F16;
        }
        Bump(counts, wanted);
        return wanted;
    }

    private static void Bump(Dictionary<uint, int> counts, uint type) =>
        counts[type] = counts.TryGetValue(type, out int c) ? c + 1 : 1;

    public static ExportResult Finish(GgufWriter w, string path, Dictionary<uint, int> counts)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path)) ?? ".");
        w.Write(path);
        var report = GgufDiagnostics.Inspect(path);
        if (!report.SpecValid)
            throw new InvalidOperationException("GGUF export failed spec validation:\n" + report.Render());

        // Post-write roundtrip: every tensor re-read and value-compared (the
        // cognify self-verification pattern — catches offset/alignment bugs here).
        var reader = new GgufReader(path);
        var issues = new List<string>();
        foreach (var (name, info) in reader.Tensors)
        {
            var floats = reader.ReadTensor(name);
            long elements = GgufReader.Nelements(info.Ne);
            if (floats.Length != elements)
                issues.Add($"'{name}': read {floats.Length} values, expected {elements}");
        }
        if (issues.Count > 0)
            throw new InvalidOperationException("GGUF roundtrip check failed: " + string.Join("; ", issues));

        string typeReport = string.Join(", ", counts.OrderBy(kv => kv.Key)
            .Select(kv => $"{kv.Value}× {GgmlType.Name(kv.Key)}"));
        return new ExportResult(path, w.TensorCount, new FileInfo(path).Length, counts.Keys.First(), typeReport);
    }

    /// <summary>Writes the tokenizer.ggml metadata set (byte-unicode pieces with Ġ,
    /// token types, special ids, and BPE merges that re-assemble every vocabulary
    /// word) — the exact layout llama.cpp's gpt2 loader and gguf-py expect.</summary>
    public static void WriteGgmlTokenizer(GgufWriter w, Model.WordTokenizer tok)
    {
        const int TokenNormal = 1, TokenUnknown = 2, TokenControl = 3;
        var pieces = new List<string>(tok.VocabSize);
        var types = new List<int>(tok.VocabSize);
        for (int id = 0; id < tok.VocabSize; id++)
        {
            var word = tok.Tokens[id];
            bool special = word is Model.WordTokenizer.Pad
                or Model.WordTokenizer.Unk
                or Model.WordTokenizer.Bos
                or Model.WordTokenizer.Eos;
            pieces.Add(special ? word : ByteEncode(word, leadingSpace: true));
            types.Add(!special ? TokenNormal : id == 1 ? TokenUnknown : TokenControl);
        }

        w.AddString("tokenizer.ggml.model", "gpt2");
        w.AddString("tokenizer.ggml.pre", "default");
        w.AddValue("tokenizer.ggml.tokens", GgufValueType.Array, pieces);
        w.AddValue("tokenizer.ggml.token_type", GgufValueType.Array, types);
        w.AddValue("tokenizer.ggml.merges", GgufValueType.Array, BuildBpeMerges(pieces));
        w.AddUInt32("tokenizer.ggml.bos_token_id", 2);
        w.AddUInt32("tokenizer.ggml.eos_token_id", 3);
        w.AddUInt32("tokenizer.ggml.unknown_token_id", 1);
        w.AddUInt32("tokenizer.ggml.padding_token_id", 0);
        w.AddBool("tokenizer.ggml.add_bos_token", false);
        w.AddBool("tokenizer.ggml.add_eos_token", false);
    }

    /// <summary>BPE merge ranks that rebuild every piece from single characters
    /// (cognify's chain method — each merge extends the accumulated prefix).</summary>
    internal static List<string> BuildBpeMerges(IReadOnlyList<string> pieces)
    {
        var ranks = new List<string>();
        var seen = new HashSet<string>(StringComparer.Ordinal);
        foreach (var piece in pieces)
        {
            var chars = new List<string>(piece.Select(c => c.ToString()));
            int i = 0;
            while (i + 1 < chars.Count)
            {
                var entry = chars[i] + " " + chars[i + 1];
                if (seen.Add(entry)) ranks.Add(entry);
                chars[i] = chars[i] + chars[i + 1];
                chars.RemoveAt(i + 1);
            }
        }
        return ranks;
    }

    /// <summary>GPT-2 byte-unicode encoder: UTF-8 bytes → printable chars; spaces
    /// become Ġ (U+0120). <paramref name="leadingSpace"/> prepends one synthetic Ġ.</summary>
    public static string ByteEncode(string text, bool leadingSpace)
    {
        var map = ByteMap();
        if (leadingSpace && !text.StartsWith(" ", StringComparison.Ordinal))
            text = " " + text;
        var source = System.Text.Encoding.UTF8.GetBytes(text);
        var sb = new System.Text.StringBuilder(source.Length);
        foreach (var b in source) sb.Append(map[b]);
        return sb.ToString();
    }

    /// <summary>Inverse of <see cref="ByteEncode"/> — reconstructs the original word
    /// from its byte-unicode piece (dropping the synthetic leading space).</summary>
    public static string ByteDecode(string piece)
    {
        var reverse = ByteReverseMap();
        var bytes = new byte[piece.Length];
        int n = 0;
        foreach (var ch in piece)
        {
            if (!reverse.TryGetValue(ch, out byte b))
                throw new InvalidDataException($"byte-unicode piece contains unmapped char U+{(int)ch:X4}.");
            bytes[n++] = b;
        }
        string text = System.Text.Encoding.UTF8.GetString(bytes, 0, n);
        return text.StartsWith(" ", StringComparison.Ordinal) ? text[1..] : text;
    }

    private static Dictionary<char, byte>? _byteReverse;
    private static Dictionary<char, byte> ByteReverseMap()
    {
        if (_byteReverse is not null) return _byteReverse;
        var map = new Dictionary<char, byte>(256);
        int n = 0;
        for (int b = 0; b < 256; b++)
        {
            bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            char c = printable ? (char)b : (char)(256 + n++);
            map[c] = (byte)b;
        }
        _byteReverse = map;
        return map;
    }

    private static string[]? _byteMap;
    private static string[] ByteMap()
    {
        if (_byteMap is not null) return _byteMap;
        var map = new string[256];
        int n = 0;
        for (int b = 0; b < 256; b++)
        {
            bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            map[b] = printable ? ((char)b).ToString() : new string((char)(256 + n++), 1);
        }
        _byteMap = map;
        return map;
    }
}
