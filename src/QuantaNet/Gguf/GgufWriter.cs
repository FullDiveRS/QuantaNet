using System.Buffers.Binary;
using System.Text;

namespace QuantaNet.Gguf;

/// <summary>GGUF v3 value types (GGUF spec, section "Value types").</summary>
public enum GgufValueType : uint
{
    UInt8 = 0, Int8 = 1, UInt16 = 2, Int16 = 3, UInt32 = 4, Int32 = 5,
    Float32 = 6, Bool = 7, String = 8, Array = 9, UInt64 = 10, Int64 = 11, Float64 = 12,
}

/// <summary>
/// A spec-compliant <b>GGUF v3</b> writer with native GGML quantization, following
/// the exact rules cognify's GgufWriter documents (and llama.cpp enforces):
/// <list type="bullet">
/// <item>Magic "GGUF" (u32 LE 0x46554747), version 3, tensor_count (u64), kv_count (u64).</item>
/// <item>KV metadata: string key + u32 value type + value.</item>
/// <item>Tensor infos: name, n_dims (u32), ne (u64 each, GGML order — ne[0] is the
/// FASTEST-varying dimension, i.e. the logical shape written reversed), ggml type
/// (u32), offset (u64 <b>relative to the start of the data section</b> — absolute
/// offsets are the classic export bug that makes every reader land on wrong bytes).</item>
/// <item>The data section starts at the next <c>general.alignment</c> boundary AFTER
/// the info block (its size must be precomputed because it depends on all names).
/// Each tensor's offset is aligned; padding is 0x00 (alignment must be a multiple of 8).</item>
/// <item>Quantized GGML types (Q4_0/Q4_1/Q5_0/Q5_1/Q8_0) are written by
/// <see cref="GgmlQuant"/> — bit-exact ports of llama.cpp's reference quantizers —
/// and require ne[0] (the innermost dimension) to be a multiple of 32; the writer
/// refuses otherwise instead of emitting a file llama.cpp cannot map.</item>
/// </list>
/// </summary>
public sealed class GgufWriter
{
    private readonly List<(string Key, GgufValueType Type, object Value)> _kv = new();
    private readonly Dictionary<string, (uint GgmlType, float[] Data, long[] LogicalShape)> _tensors = new();

    public const uint DefaultAlignment = 32;

    // ---- metadata -----------------------------------------------------------

    public GgufWriter AddValue(string key, GgufValueType type, object value)
    {
        _kv.Add((key, type, value));
        return this;
    }
    public GgufWriter AddString(string key, string value) => AddValue(key, GgufValueType.String, value ?? "");
    public GgufWriter AddUInt32(string key, uint value) => AddValue(key, GgufValueType.UInt32, value);
    public GgufWriter AddInt32(string key, int value) => AddValue(key, GgufValueType.Int32, value);
    public GgufWriter AddFloat32(string key, float value) => AddValue(key, GgufValueType.Float32, value);
    public GgufWriter AddBool(string key, bool value) => AddValue(key, GgufValueType.Bool, value);
    public GgufWriter AddUInt64(string key, ulong value) => AddValue(key, GgufValueType.UInt64, value);
    public GgufWriter AddStringArray(string key, IReadOnlyList<string> values) => AddValue(key, GgufValueType.Array, values.ToList());
    public GgufWriter AddInt32Array(string key, IReadOnlyList<int> values) => AddValue(key, GgufValueType.Array, values.ToList());
    public GgufWriter AddUInt32Array(string key, IReadOnlyList<uint> values) => AddValue(key, GgufValueType.Array, values.ToList());

    // ---- tensors ------------------------------------------------------------

    /// <summary>Registers a tensor. <paramref name="logicalShape"/> is outer-dimension
    /// first (e.g. [rows, cols]); ne is written reversed. For quantized ggml types
    /// the innermost dimension must be a multiple of 32.</summary>
    public GgufWriter AddTensor(string name, uint ggmlType, float[] data, long[] logicalShape)
    {
        if (_tensors.ContainsKey(name))
            throw new InvalidOperationException($"Duplicate tensor name '{name}'.");
        long elements = 1;
        foreach (var d in logicalShape) elements *= d;
        if (elements != data.LongLength)
            throw new ArgumentException($"Tensor '{name}': shape [{string.Join(',', logicalShape)}] implies {elements} elements but {data.LongLength} were given.");
        if (!GgmlType.IsUniversal(ggmlType))
        {
            int blck = GgmlType.BlockSize(ggmlType);
            long inner = logicalShape[^1];
            if (inner % blck != 0 || elements % blck != 0)
                throw new ArgumentException(
                    $"Tensor '{name}': ggml type {GgmlType.Name(ggmlType)} blocks {blck} elements along ne[0], " +
                    $"but ne[0]={inner} (total {elements}) is not a multiple of {blck}. " +
                    $"Fix the architecture (pad/reshape) or export that tensor as F16/F32.");
        }
        _tensors[name] = (ggmlType, data, logicalShape);
        return this;
    }

    public int TensorCount => _tensors.Count;

    /// <summary>Writes the complete GGUF v3 file, then validates it by re-parsing
    /// (see <see cref="GgufDiagnostics.Inspect"/>) — an invalid file throws HERE,
    /// not inside llama.cpp. Set <paramref name="selfVerify"/> to false to skip.</summary>
    public void Write(string path, bool selfVerify = true)
    {
        uint alignment = DefaultAlignment;
        foreach (var (key, type, value) in _kv)
            if (key == "general.alignment")
            {
                // a malformed alignment silently produces a file every reader maps wrong — reject it here
                if (type != GgufValueType.UInt32 || value is not uint a || a == 0 || a % 8 != 0)
                    throw new InvalidOperationException(
                        $"general.alignment must be a UInt32 multiple of 8 (got type {type}, value {value}).");
                alignment = a;
            }

        using (var stream = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None))
        using (var w = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: false))
        {
            // ---- header ----
            w.Write(0x46554747u);                       // "GGUF"
            w.Write(3u);                                // version
            w.Write((ulong)_tensors.Count);
            w.Write((ulong)_kv.Count);

            // ---- KV metadata (in registration order) ----
            foreach (var (key, type, value) in _kv)
            {
                WriteString(w, key);
                w.Write((uint)type);
                switch (type)
                {
                    case GgufValueType.UInt8: w.Write(Convert.ToByte(value)); break;
                    case GgufValueType.Int8: w.Write(Convert.ToSByte(value)); break;
                    case GgufValueType.UInt16: w.Write(Convert.ToUInt16(value)); break;
                    case GgufValueType.Int16: w.Write(Convert.ToInt16(value)); break;
                    case GgufValueType.UInt32: w.Write(Convert.ToUInt32(value)); break;
                    case GgufValueType.Int32: w.Write(Convert.ToInt32(value)); break;
                    case GgufValueType.Float32: w.Write(Convert.ToSingle(value)); break;
                    case GgufValueType.Bool: w.Write(Convert.ToBoolean(value)); break;
                    case GgufValueType.String: WriteString(w, (string)value); break;
                    case GgufValueType.UInt64: w.Write(Convert.ToUInt64(value)); break;
                    case GgufValueType.Int64: w.Write(Convert.ToInt64(value)); break;
                    case GgufValueType.Float64: w.Write(Convert.ToDouble(value)); break;
                    case GgufValueType.Array:
                    {
                        var items = ((System.Collections.IEnumerable)value).Cast<object>().ToList();
                        var elemType = items.Count == 0 ? GgufValueType.String : ValueTypeOf(items[0]);
                        w.Write((uint)elemType);
                        w.Write((ulong)items.Count);
                        foreach (var item in items) WriteScalar(w, elemType, item);
                        break;
                    }
                    default:
                        throw new InvalidOperationException($"Unsupported GGUF value type {type}.");
                }
            }

            // ---- tensor infos (offsets precomputed — data section size depends on ALL names) ----
            long infoSize = 0;
            foreach (var (name, (_, _, shape)) in _tensors)
            {
                infoSize += 8 + Encoding.UTF8.GetByteCount(name);
                infoSize += 4;                            // n_dims
                infoSize += 8L * shape.Length;            // ne
                infoSize += 4;                            // ggml type
                infoSize += 8;                            // offset
            }
            long dataStart = Align(w.BaseStream.Position + infoSize, alignment);

            long offset = 0;
            foreach (var (name, (ggmlType, _, shape)) in _tensors)
            {
                WriteString(w, name);
                w.Write((uint)shape.Length);
                for (int d = shape.Length - 1; d >= 0; d--)
                    w.Write((ulong)shape[d]);             // ne[0] = innermost
                w.Write(ggmlType);
                w.Write((ulong)offset);                   // RELATIVE to data section
                long bytes = TensorByteSize(ggmlType, shape);
                offset = Align(offset + bytes, alignment);
            }

            // ---- pad to alignment, then write tensor payloads ----
            WritePadding(w, w.BaseStream.Position, alignment);
            foreach (var (name, (ggmlType, data, shape)) in _tensors)
            {
                WritePadding(w, w.BaseStream.Position, alignment);
                var payload = ggmlType switch
                {
                    GgmlType.F32 => GgmlQuant.ToF32Bytes(data),
                    GgmlType.F16 => GgmlQuant.ToF16Bytes(data),
                    _ => GgmlQuant.QuantizeRow(data, ggmlType),
                };
                w.Write(payload);
            }
            w.Flush();
        }

        if (selfVerify)
        {
            var report = GgufDiagnostics.Inspect(path);
            if (!report.SpecValid)
                throw new InvalidOperationException("GGUF export self-check failed — the file is not spec-valid:\n" + report.Render());
        }
    }

    // ---- helpers ------------------------------------------------------------

    public static long TensorByteSize(uint ggmlType, long[] logicalShape)
    {
        long elements = 1;
        foreach (var d in logicalShape) elements *= d;
        return GgmlType.IsUniversal(ggmlType)
            ? elements * GgmlType.TypeSize(ggmlType)
            : elements / GgmlType.BlockSize(ggmlType) * GgmlType.TypeSize(ggmlType);
    }

    private static GgufValueType ValueTypeOf(object value) => value switch
    {
        byte => GgufValueType.UInt8,
        sbyte => GgufValueType.Int8,
        ushort => GgufValueType.UInt16,
        short => GgufValueType.Int16,
        uint => GgufValueType.UInt32,
        int => GgufValueType.Int32,
        float => GgufValueType.Float32,
        bool => GgufValueType.Bool,
        string => GgufValueType.String,
        ulong => GgufValueType.UInt64,
        long => GgufValueType.Int64,
        double => GgufValueType.Float64,
        _ => throw new InvalidOperationException($"Unsupported array element type {value.GetType()}."),
    };

    private static void WriteScalar(BinaryWriter w, GgufValueType type, object value)
    {
        switch (type)
        {
            case GgufValueType.UInt8: w.Write(Convert.ToByte(value)); break;
            case GgufValueType.Int8: w.Write(Convert.ToSByte(value)); break;
            case GgufValueType.UInt16: w.Write(Convert.ToUInt16(value)); break;
            case GgufValueType.Int16: w.Write(Convert.ToInt16(value)); break;
            case GgufValueType.UInt32: w.Write(Convert.ToUInt32(value)); break;
            case GgufValueType.Int32: w.Write(Convert.ToInt32(value)); break;
            case GgufValueType.Float32: w.Write(Convert.ToSingle(value)); break;
            case GgufValueType.Bool: w.Write(Convert.ToBoolean(value)); break;
            case GgufValueType.String: WriteString(w, (string)value); break;
            case GgufValueType.UInt64: w.Write(Convert.ToUInt64(value)); break;
            case GgufValueType.Int64: w.Write(Convert.ToInt64(value)); break;
            case GgufValueType.Float64: w.Write(Convert.ToDouble(value)); break;
            default: throw new InvalidOperationException($"Unsupported array element type {type}.");
        }
    }

    private static void WriteString(BinaryWriter w, string s)
    {
        var bytes = Encoding.UTF8.GetBytes(s);
        w.Write((ulong)bytes.Length);
        w.Write(bytes);
    }

    private static long Align(long value, long alignment) =>
        (value + alignment - 1) / alignment * alignment;

    private static void WritePadding(BinaryWriter w, long current, long alignment)
    {
        long remainder = current % alignment;
        for (long i = remainder == 0 ? 0 : alignment - remainder; i > 0; i--) w.Write((byte)0);
    }
}

/// <summary>
/// Tolerant GGUF reader: parses any v2/v3 file (all value types, tensor infos),
/// exposes raw payloads and dequantized float views for the types QuantaNet
/// understands (F32/F16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0) — the post-write roundtrip
/// verification cognify performs on every export.
/// </summary>
public sealed class GgufReader
{
    public sealed record TensorInfo(string Name, long[] Ne, uint Type, long Offset, long DataStart, long Bytes);

    public uint Version { get; }
    public Dictionary<string, object> Metadata { get; } = new(StringComparer.Ordinal);
    public Dictionary<string, TensorInfo> Tensors { get; } = new(StringComparer.Ordinal);
    public byte[] Raw { get; }
    public uint Alignment { get; }

    public GgufReader(string path)
    {
        Raw = File.ReadAllBytes(path);
        int pos = 0;
        uint magic = ReadU32(Raw, ref pos);
        if (magic != 0x46554747u) throw new InvalidDataException("Not a GGUF file (bad magic).");
        Version = ReadU32(Raw, ref pos);
        if (Version is < 2 or > 3) throw new InvalidDataException($"Unsupported GGUF version {Version}.");
        ulong nTensors = ReadU64(Raw, ref pos);
        ulong nKv = ReadU64(Raw, ref pos);

        for (ulong i = 0; i < nKv; i++)
        {
            string key = ReadString(Raw, ref pos);
            var vtype = (GgufValueType)ReadU32(Raw, ref pos);
            Metadata[key] = ReadValue(Raw, ref pos, vtype);
        }
        uint alignment = 32;
        if (Metadata.TryGetValue("general.alignment", out var a) && a is uint u && u > 0) alignment = u;
        Alignment = alignment;

        for (ulong i = 0; i < nTensors; i++)
        {
            string name = ReadString(Raw, ref pos);
            uint nDims = ReadU32(Raw, ref pos);
            var ne = new long[nDims];
            for (int d = 0; d < nDims; d++) ne[d] = (long)ReadU64(Raw, ref pos);
            uint type = ReadU32(Raw, ref pos);
            long offset = (long)ReadU64(Raw, ref pos);
            Tensors[name] = new TensorInfo(name, ne, type, offset, 0, 0);
        }
        long dataStart = (pos + alignment - 1) / alignment * alignment;   // after ALL tensor infos
        foreach (var (name, info) in Tensors)
        {
            long bytes = ComputeBytes(info.Type, info.Ne);
            Tensors[name] = info with { DataStart = dataStart + info.Offset, Bytes = bytes };
        }
    }

    private static long ComputeBytes(uint type, long[] ne)
    {
        long elements = 1;
        foreach (var d in ne) elements *= d;
        if (type == GgmlType.F32) return elements * 4;
        if (type == GgmlType.F16) return elements * 2;
        return elements / GgmlType.BlockSize(type) * GgmlType.TypeSize(type);
    }

    public TensorInfo Info(string name) => Tensors.TryGetValue(name, out var t)
        ? t : throw new KeyNotFoundException($"Tensor '{name}' not in GGUF.");

    /// <summary>Dequantized float view (logical shape = ne reversed to outer-first).</summary>
    public float[] ReadTensor(string name)
    {
        var info = Info(name);
        var payload = new byte[info.Bytes];
        Array.Copy(Raw, info.DataStart, payload, 0, info.Bytes);
        var floats = GgmlQuant.DequantizeRow(payload, info.Type, Nelements(info.Ne));
        return floats;
    }

    public static long Nelements(long[] ne) { long t = 1; foreach (var d in ne) t *= d; return t; }

    private static uint ReadU32(byte[] b, ref int pos) { uint v = BitConverter.ToUInt32(b, pos); pos += 4; return v; }
    private static ulong ReadU64(byte[] b, ref int pos) { ulong v = BitConverter.ToUInt64(b, pos); pos += 8; return v; }
    private static string ReadString(byte[] b, ref int pos)
    {
        ulong len = ReadU64(b, ref pos);
        string s = Encoding.UTF8.GetString(b, pos, (int)len);
        pos += (int)len;
        return s;
    }
    private static object ReadValue(byte[] b, ref int pos, GgufValueType type)
    {
        switch (type)
        {
            case GgufValueType.UInt8: return b[pos++];
            case GgufValueType.Int8: return (sbyte)b[pos++];
            case GgufValueType.UInt16: { var v = BitConverter.ToUInt16(b, pos); pos += 2; return v; }
            case GgufValueType.Int16: { var v = BitConverter.ToInt16(b, pos); pos += 2; return v; }
            case GgufValueType.UInt32: return ReadU32(b, ref pos);
            case GgufValueType.Int32: return (int)ReadU32(b, ref pos);
            case GgufValueType.Float32: return BitConverter.UInt32BitsToSingle(ReadU32(b, ref pos));
            case GgufValueType.Bool: return b[pos++] != 0;
            case GgufValueType.String: return ReadString(b, ref pos);
            case GgufValueType.UInt64: return ReadU64(b, ref pos);
            case GgufValueType.Int64: return (long)ReadU64(b, ref pos);
            case GgufValueType.Float64: return BitConverter.Int64BitsToDouble((long)ReadU64(b, ref pos));
            case GgufValueType.Array: return ReadArray(b, ref pos);
            default: throw new InvalidDataException($"Unknown GGUF value type {type}.");
        }
    }
    private static object ReadArray(byte[] b, ref int pos)
    {
        var elemType = (GgufValueType)ReadU32(b, ref pos);
        ulong count = ReadU64(b, ref pos);
        var items = new List<object>();
        for (ulong i = 0; i < count; i++) items.Add(ReadValue(b, ref pos, elemType));
        return items;
    }
}

/// <summary>
/// GGUF conformance diagnostics (the cognify GgufDiagnostics pattern): validates
/// spec structure (magic, version, dims, per-tensor alignment, data in range) and
/// reports the quantization types actually present — so a quantization/export bug
/// surfaces as a precise message here instead of a crash inside llama.cpp.
/// </summary>
public sealed class GgufDiagnosticsReport
{
    public uint Version { get; init; }
    public string Architecture { get; init; } = "";
    public uint Alignment { get; init; } = 32;
    public int TensorCount { get; init; }
    public List<(string Type, int Count)> TensorTypes { get; init; } = new();
    public List<string> Issues { get; init; } = new();
    public bool SpecValid { get; init; }

    public string Render()
    {
        var sb = new StringBuilder();
        sb.Append($"GGUF v{Version}, arch '{Architecture}', {TensorCount} tensor(s), {MetadataKvCount} kv, alignment {Alignment}");
        if (TensorTypes.Count > 0)
            sb.Append(" — tensors: ").Append(string.Join(", ", TensorTypes.Select(t => $"{t.Count}× {t.Type}")));
        sb.AppendLine();
        foreach (var issue in Issues) sb.AppendLine("  [issue] " + issue);
        sb.Append("  verdict: ").Append(SpecValid ? "spec-valid" : "INVALID");
        return sb.ToString();
    }
    private long MetadataKvCount;

    public GgufDiagnosticsReport WithKvCount(long c) { MetadataKvCount = c; return this; }
}

public static class GgufDiagnostics
{
    public static GgufDiagnosticsReport Inspect(string path)
    {
        var issues = new List<string>();
        bool valid = true;
        uint version = 0, alignment = 32;
        string arch = "";
        var typeCounts = new SortedDictionary<uint, int>();
        int tensorCount = 0;
        long kvCount = 0;
        var tensors = new Dictionary<string, (long[] Ne, uint Type, long Offset)>();

        try
        {
            byte[] bytes = File.ReadAllBytes(path);
            int pos = 0;
            uint magic = BitConverter.ToUInt32(bytes, pos); pos += 4;
            if (magic != 0x46554747u) { issues.Add("bad magic — not a GGUF file"); valid = false; }
            else
            {
                version = BitConverter.ToUInt32(bytes, pos); pos += 4;
                if (version is < 2 or > 3) { issues.Add($"GGUF version {version} outside the 2..3 readers support"); valid = false; }
                ulong nTensors = BitConverter.ToUInt64(bytes, pos); pos += 8;
                ulong nKv = BitConverter.ToUInt64(bytes, pos); pos += 8;
                kvCount = (long)nKv;
                for (ulong i = 0; i < nKv; i++)
                {
                    string key = ReadString(bytes, ref pos);
                    var vt = (GgufValueType)BitConverter.ToUInt32(bytes, pos); pos += 4;
                    object value = ReadValue(bytes, ref pos, vt);
                    if (key == "general.architecture") arch = value?.ToString() ?? "";
                    if (key == "general.alignment" && value is uint a2 && a2 > 0) alignment = a2;
                }

                for (ulong i = 0; i < nTensors; i++)
                {
                    string name = ReadString(bytes, ref pos);
                    uint nDims = BitConverter.ToUInt32(bytes, pos); pos += 4;
                    if (nDims == 0 || nDims > 4)
                    {
                        issues.Add($"tensor '{name}': {nDims} dimensions (spec allows 1..4)");
                        valid = false;
                        break;
                    }
                    var ne = new long[nDims];
                    for (int d = 0; d < nDims; d++) { ne[d] = (long)BitConverter.ToUInt64(bytes, pos); pos += 8; }
                    uint type = BitConverter.ToUInt32(bytes, pos); pos += 4;
                    long offset = (long)BitConverter.ToUInt64(bytes, pos); pos += 8;
                    tensors[name] = (ne, type, offset);
                    typeCounts[type] = typeCounts.TryGetValue(type, out int c) ? c + 1 : 1;
                    if (alignment > 0 && offset % alignment != 0)
                    {
                        issues.Add($"tensor '{name}': offset {offset} not aligned to {alignment}");
                        valid = false;
                    }
                    tensorCount++;
                }

                long dataStart = (pos + alignment - 1) / alignment * alignment;
                long lastEnd = 0;
                foreach (var (_, (ne, type, off)) in tensors)
                    lastEnd = Math.Max(lastEnd, off + GgufWriter.TensorByteSize(type, ne));
                if (dataStart + lastEnd > bytes.Length)
                {
                    issues.Add($"tensor data runs past end of file ({dataStart + lastEnd} > {bytes.Length}) — " +
                               "truncated file or ABSOLUTE instead of data-relative offsets (the classic export bug)");
                    valid = false;
                }
            }
        }
        catch (Exception ex)
        {
            issues.Add("could not parse: " + ex.Message);
            valid = false;
        }

        return new GgufDiagnosticsReport
        {
            Version = version,
            Architecture = arch,
            Alignment = alignment,
            TensorCount = tensorCount,
            TensorTypes = typeCounts.Select(kv => (GgmlType.Name(kv.Key), kv.Value)).ToList(),
            Issues = issues,
            SpecValid = valid,
        }.WithKvCount(kvCount);
    }

    private static string ReadString(byte[] b, ref int pos)
    {
        ulong len = BitConverter.ToUInt64(b, pos); pos += 8;
        string s = Encoding.UTF8.GetString(b, pos, (int)len);
        pos += (int)len;
        return s;
    }

    private static object ReadValue(byte[] b, ref int pos, GgufValueType t)
    {
        switch (t)
        {
            case GgufValueType.UInt8: return b[pos++];
            case GgufValueType.Int8: return (sbyte)b[pos++];
            case GgufValueType.UInt16: { var v = BitConverter.ToUInt16(b, pos); pos += 2; return v; }
            case GgufValueType.Int16: { var v = BitConverter.ToInt16(b, pos); pos += 2; return v; }
            case GgufValueType.UInt32: { var v = BitConverter.ToUInt32(b, pos); pos += 4; return v; }
            case GgufValueType.Int32: { var v = BitConverter.ToInt32(b, pos); pos += 4; return v; }
            case GgufValueType.Float32: { var v = BitConverter.UInt32BitsToSingle(BitConverter.ToUInt32(b, pos)); pos += 4; return v; }
            case GgufValueType.Bool: return b[pos++] != 0;
            case GgufValueType.String: return ReadString(b, ref pos);
            case GgufValueType.UInt64: { var v = BitConverter.ToUInt64(b, pos); pos += 8; return v; }
            case GgufValueType.Int64: { var v = BitConverter.ToInt64(b, pos); pos += 8; return v; }
            case GgufValueType.Float64: { var v = BitConverter.ToDouble(b, pos); pos += 8; return v; }
            case GgufValueType.Array: return ReadArray(b, ref pos);
            default: throw new InvalidDataException("unknown value type");
        }
    }

    private static object ReadArray(byte[] b, ref int pos)
    {
        var elemType = (GgufValueType)BitConverter.ToUInt32(b, pos); pos += 4;
        ulong count = BitConverter.ToUInt64(b, pos); pos += 8;
        for (ulong i = 0; i < count; i++) ReadValue(b, ref pos, elemType);
        return new List<object>();
    }
}
