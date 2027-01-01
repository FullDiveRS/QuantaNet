using System.Buffers.Binary;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using QuantaNet.Gguf;

namespace QuantaNet.Compat.QuantRunner;

/// <summary>
/// Tensor-name mapping between QuantaNet GGUFs (gpt2 naming, optionally the
/// <c>cognify.</c> prefix) and the QuantRunner canonical scheme (ported from NameMapper,
/// MIT, https://github.com/FullDiveRS/QauntRunner):
///
///   tok_emb, lm_head?, final_norm, l{i}.attn_norm, l{i}.wq/wk/wv/wo,
///   l{i}.ffn_norm, l{i}.w_up/w_down, l{i}.router (MoE)
///
/// Fused projections: our gpt2 attention is a fused qkv — rows are contiguous
/// (q rows | k rows | v rows, QuantRunner's QKV convention), split into wq/wk/wv on
/// write and merged on read. QuantaNet-specific tensors that the canonical scheme has
/// no slot for (position embeddings, biases) are stored under <c>qnet.</c>-prefixed
/// names — the reference engine ignores unknown tensors, and the inverse mapping
/// restores them for <c>qw → gguf</c> conversion.
/// </summary>
public static class QwNames
{
    /// <summary>Strip the cognify archive prefix if present.</summary>
    public static string StripPrefix(string name) =>
        name.StartsWith("cognify.transformer.", StringComparison.Ordinal)
            ? name["cognify.transformer.".Length..]
            : name;

    /// <summary>Map a QuantaNet GGUF tensor name to its canonical .qw name.
    /// Returns null for tensors that are not part of the model (metadata-only).</summary>
    public static string? ToQw(string ggufName) => ToQw(ggufName, out _);

    public static string? ToQw(string ggufName, out string kind)
    {
        kind = "weight";
        string n = StripPrefix(ggufName);
        switch (n)
        {
            case "token_embd.weight": return "tok_emb";
            case "output.weight": return "lm_head";
            case "output_norm.weight": return "final_norm";
            case "output_norm.bias": kind = "ext"; return "qnet.final_norm.bias";
            case "position_embd.weight": kind = "ext"; return "qnet.pos_emb";
        }
        var m = Regex.Match(n, @"^blk\.(\d+)\.(.+)$");
        if (!m.Success) return null;
        int i = int.Parse(m.Groups[1].Value);
        string rest = m.Groups[2].Value;
        switch (rest)
        {
            case "attn_norm.weight": return $"l{i}.attn_norm";
            case "attn_norm.bias": kind = "ext"; return $"qnet.l{i}.attn_norm.bias";
            case "attn_qkv.weight": kind = "qkv"; return $"QKV:{i}";
            case "attn_qkv.bias": kind = "ext"; return $"qnet.l{i}.bqkv";
            case "attn_output.weight": return $"l{i}.wo";
            case "attn_output.bias": kind = "ext"; return $"qnet.l{i}.bo";
            case "ffn_norm.weight": return $"l{i}.ffn_norm";
            case "ffn_norm.bias": kind = "ext"; return $"qnet.l{i}.ffn_norm.bias";
            case "ffn_up.weight": return $"l{i}.w_up";
            case "ffn_up.bias": kind = "ext"; return $"qnet.l{i}.b1";
            case "ffn_down.weight": return $"l{i}.w_down";
            case "ffn_down.bias": kind = "ext"; return $"qnet.l{i}.b2";
        }
        return null;
    }

    /// <summary>Inverse mapping: canonical .qw name → QuantaNet GGUF name. The fused
    /// wq/wk/wv triple merges back into blk.{i}.attn_qkv.weight; qnet.* extensions
    /// restore their original names. Returns null for names that are not part of a
    /// QuantaNet model (e.g. QuantRunner llama tensors) — the converter skips those
    /// with a note instead of guessing.</summary>
    public static string? ToGguf(string qwName) => ToGguf(qwName, out _);

    public static string? ToGguf(string qwName, out string kind)
    {
        kind = "weight";
        if (qwName.StartsWith("qnet.", StringComparison.Ordinal))
            qwName = qwName["qnet.".Length..];
        switch (qwName)
        {
            case "tok_emb": return "token_embd.weight";
            case "lm_head": return "output.weight";
            case "final_norm": return "output_norm.weight";
            case "final_norm.bias": kind = "ext"; return "output_norm.bias";
            case "pos_emb": kind = "ext"; return "position_embd.weight";
        }
        var m = Regex.Match(qwName, @"^l(\d+)\.(.+)$");
        if (!m.Success) return null;
        int i = int.Parse(m.Groups[1].Value);
        string rest = m.Groups[2].Value;
        switch (rest)
        {
            case "attn_norm": return $"blk.{i}.attn_norm.weight";
            case "attn_norm.bias": kind = "ext"; return $"blk.{i}.attn_norm.bias";
            case "wq": case "wk": case "wv": kind = "qkv-part"; return $"blk.{i}.attn_qkv.weight";
            case "bqkv": kind = "ext"; return $"blk.{i}.attn_qkv.bias";
            case "wo": return $"blk.{i}.attn_output.weight";
            case "bo": kind = "ext"; return $"blk.{i}.attn_output.bias";
            case "ffn_norm": return $"blk.{i}.ffn_norm.weight";
            case "ffn_norm.bias": kind = "ext"; return $"blk.{i}.ffn_norm.bias";
            case "w_up": return $"blk.{i}.ffn_up.weight";
            case "b1": kind = "ext"; return $"blk.{i}.ffn_up.bias";
            case "w_down": return $"blk.{i}.ffn_down.weight";
            case "b2": kind = "ext"; return $"blk.{i}.ffn_down.bias";
        }
        return null;
    }

    /// <summary>Split part name for a fused-QKV pseudo name: "QKV:{i}" → "l{i}.wq|wk|wv"
    /// (contiguous row blocks, q | k | v — the reference engine's convention).</summary>
    public static string PartName(string qkvName, int part)
    {
        int i = int.Parse(qkvName["QKV:".Length..]);
        return $"l{i}.{(part == 0 ? "wq" : part == 1 ? "wk" : "wv")}";
    }

    /// <summary>Byte-level tokenizer metadata stored under config.extra (QuantaNet
    /// convention): config.extra.qnet_tokens = JSON array of byte-encoded pieces.</summary>
    public static List<string> ReadTokens(JsonElement config)
    {
        if (config.TryGetProperty("extra", out var extra) &&
            extra.TryGetProperty("qnet_tokens", out var tokens) &&
            tokens.ValueKind == JsonValueKind.Array)
            return tokens.EnumerateArray().Select(t => t.GetString() ?? "").ToList();
        // synthesized (reference-engine) models carry the mini BPE under gguf_kvs —
        // decode the base64 GGUF KV section and pull tokenizer.ggml.tokens
        if (config.TryGetProperty("gguf_kvs", out var kvs) &&
            kvs.TryGetProperty("b64", out var b64))
            return ReadTokensFromGgufKvs(kvs.GetProperty("b64").GetString() ?? "");
        return new List<string>();
    }

    private static List<string> ReadTokensFromGgufKvs(string b64)
    {
        byte[] wire;
        try { wire = Convert.FromBase64String(b64); }
        catch { return new List<string>(); }
        return new GgufKvParser(wire).FindTokens();
    }

    /// <summary>The reference engine's bytes_to_unicode reverse table. NOTE: it differs
    /// from the gpt2 standard — bytes 161..172 and 174..255 are ALSO remapped to 256+n
    /// (in bs order: 33..126, 161..172, 174..255, then 0..32, 127..160, 173), so its
    /// vocabulary spans U+0100..U+01A1. gguf_kvs vocabularies are always decoded with
    /// this table, never with QuantaNet's own.</summary>
    private static Dictionary<char, byte>? _refReverse;

    internal static string RefByteDecode(string piece)
    {
        _refReverse ??= BuildRefReverse();
        var bytes = new byte[piece.Length];
        int n = 0;
        foreach (var ch in piece)
        {
            if (!_refReverse.TryGetValue(ch, out byte b))
                throw new InvalidDataException($"reference byte-unicode piece contains unmapped char U+{(int)ch:X4}.");
            bytes[n++] = b;
        }
        return Encoding.UTF8.GetString(bytes, 0, n);
    }

    private static Dictionary<char, byte> BuildRefReverse()
    {
        var map = new Dictionary<char, byte>(256);
        var bs = new List<int>();
        for (int b = '!'; b <= '~'; b++) bs.Add(b);
        for (int b = 0xA1; b <= 0xAC; b++) bs.Add(b);
        for (int b = 0xAE; b <= 0xFF; b++) bs.Add(b);
        for (int b = 0; b < 256; b++) if (!bs.Contains(b)) bs.Add(b);
        int n = 0;
        foreach (int b in bs)
        {
            char c = (char)b;
            if (c < '!' || c > '~') c = (char)(256 + n++);
            map[c] = (byte)b;
        }
        return map;
    }

    /// <summary>Minimal forward parser over the base64-encoded GGUF KV wire bytes
    /// embedded in config.gguf_kvs (reference-engine synthesized models).</summary>
    private sealed class GgufKvParser(byte[] wire)
    {
        private int _p;

        public List<string> FindTokens()
        {
            var tokens = new List<string>();
            try
            {
                while (_p + 12 <= wire.Length)
                {
                    string key = ReadString();
                    uint type = BinaryPrimitives.ReadUInt32LittleEndian(wire.AsSpan(_p)); _p += 4;
                    if (key == "tokenizer.ggml.tokens" && type == 9)
                    {
                        // array header: element type u32, then count u64
                        uint elemType = BinaryPrimitives.ReadUInt32LittleEndian(wire.AsSpan(_p)); _p += 4;
                        ulong n = BinaryPrimitives.ReadUInt64LittleEndian(wire.AsSpan(_p)); _p += 8;
                        if (elemType != 8)
                            throw new InvalidDataException($"tokenizer.ggml.tokens: expected string array, got elem type {elemType}");
                        for (ulong i = 0; i < n; i++) tokens.Add(RefByteDecode(ReadString()));
                        return tokens;
                    }
                    SkipValue(type);
                }
            }
            catch { /* truncated metadata — return what we have */ }
            return tokens;
        }

        private string ReadString()
        {
            ulong len = BinaryPrimitives.ReadUInt64LittleEndian(wire.AsSpan(_p)); _p += 8;
            string s = Encoding.UTF8.GetString(wire, _p, (int)len); _p += (int)len;
            return s;
        }

        private void SkipValue(uint type)
        {
            switch (type)
            {
                case 8: ReadString(); break;                                   // String
                case 4: case 5: case 6: case 10: _p += 4; break;               // U32/I32/F32/U64
                case 9:                                                        // Array
                {
                    uint elemType = BinaryPrimitives.ReadUInt32LittleEndian(wire.AsSpan(_p)); _p += 4;
                    ulong n = BinaryPrimitives.ReadUInt64LittleEndian(wire.AsSpan(_p)); _p += 8;
                    for (ulong i = 0; i < n; i++)
                    {
                        if (elemType == 8) ReadString();
                        else if (elemType == 4 || elemType == 5 || elemType == 10) _p += 4;
                        else throw new InvalidDataException("unsupported array element type in gguf_kvs");
                    }
                    break;
                }
                default: throw new InvalidDataException($"unsupported gguf kv type {type}");
            }
        }
    }
}
