using System.Buffers.Binary;
using System.Text;
using System.Text.Json;

namespace QuantaNet.Compat.QuantRunner;

/// <summary>
/// The QuantRunner .qw container (QWR1) — streaming-first, 64-bit offsets, zero-copy
/// design. Ported from QuantRunner.Core's ModelStore / ModelStoreBuilder /
/// ModelStoreAppender (MIT, https://github.com/FullDiveRS/QauntRunner) so files are
/// byte-compatible in both directions:
///
///   [0..3]   magic "QWR1"
///   [4..7]   int32 header length
///   [8..]    UTF-8 JSON header: { "config": {...}, "data_offset"?, "tensors":
///            [ { "name", "dims": [rows, cols], "format": int, "offset" (rel to data
///            start), "size" } ] }
///   [data..] tensor data, first tensor 64-byte aligned
///
/// When the header carries an absolute "data_offset", the header region is RESERVED:
/// the JSON can grow (new tensors appended later) without moving the data region, so
/// shards assemble into one .qw with <see cref="QwAppender"/> — zero bytes of tensor
/// data copied. Dims are [rows, cols] row-major (GGUF ne order is normalized at
/// convert time). This implementation reads via FileStream rather than mmap (QuantaNet
/// models are small) but the on-disk layout is identical.
/// </summary>
public sealed class QwStore
{
    public const string Magic = "QWR1";
    public const long Align = 64;

    private readonly byte[] _raw;
    private readonly long _dataStart;

    public JsonElement ConfigJson { get; }
    public IReadOnlyDictionary<string, QwTensorView> Tensors { get; }

    private QwStore(byte[] raw)
    {
        _raw = raw;
        if (raw.Length < 12 || raw[0] != 'Q' || raw[1] != 'W' || raw[2] != 'R' || raw[3] != '1')
            throw new InvalidDataException("not a QuantRunner .qw file (bad magic, expected QWR1)");
        int headerLen = BinaryPrimitives.ReadInt32LittleEndian(raw.AsSpan(4));
        if (headerLen < 2 || 8L + headerLen > raw.Length)
            throw new InvalidDataException($".qw corrupt header length {headerLen}");
        var doc = JsonDocument.Parse(_raw.AsMemory(8, headerLen));
        var root = doc.RootElement;
        // explicit data_offset (reserved-header files) wins; otherwise derive from header length
        long dataStart = root.TryGetProperty("data_offset", out var dOff) && dOff.TryGetInt64(out long v)
            ? v
            : 8L + headerLen;
        dataStart = (dataStart + 63) & ~63L;   // align data to 64
        if (dataStart < 8L + headerLen)
            throw new InvalidDataException($".qw corrupt header (data_offset {dataStart} < header end {8L + headerLen})");
        if (dataStart > raw.Length)
            throw new InvalidDataException(".qw truncated (data_offset past end of file)");
        _dataStart = dataStart;
        ConfigJson = root.GetProperty("config").Clone();

        var tensors = new Dictionary<string, QwTensorView>(StringComparer.Ordinal);
        foreach (var te in root.GetProperty("tensors").EnumerateArray())
        {
            var dims = te.GetProperty("dims").EnumerateArray().Select(d => d.GetInt64()).ToArray();
            long offset = te.GetProperty("offset").GetInt64();
            long size = te.GetProperty("size").GetInt64();
            var fmt = (QwFormat)te.GetProperty("format").GetInt32();
            string name = te.GetProperty("name").GetString()
                ?? throw new InvalidDataException(".qw tensor entry without a name");
            if (_dataStart + offset + size > raw.Length)
                throw new InvalidDataException($".qw tensor '{name}' extends past end of file (truncated?)");
            tensors[name] = new QwTensorView(name, dims, fmt, _dataStart + offset, size);
        }
        Tensors = tensors;
    }

    public static QwStore Open(string path) => new(File.ReadAllBytes(path));

    public long FileLength => _raw.Length;
    public bool Has(string name) => Tensors.ContainsKey(name);
    public QwTensorView Get(string name) => Tensors.TryGetValue(name, out var t)
        ? t : throw new KeyNotFoundException($"tensor '{name}' not found in .qw");

    public byte[] RawBytes(QwTensorView t)
    {
        var bytes = new byte[t.SizeBytes];
        Array.Copy(_raw, t.Offset, bytes, 0, t.SizeBytes);
        return bytes;
    }

    /// <summary>Dequantizes a tensor to float32 [rows, cols] row-major.</summary>
    public float[] ReadFloats(QwTensorView t)
    {
        long n = 1;
        foreach (var d in t.Dims) n *= d;
        var dst = new float[n];
        QwKernels.Dequantize(t.Format, _raw.AsSpan((int)t.Offset, (int)t.SizeBytes), dst);
        return dst;
    }

    public float[] ReadFloats(string name) => ReadFloats(Get(name));
}

/// <summary>A tensor view inside a .qw file: dims are [rows, cols] row-major.</summary>
public sealed record QwTensorView(string Name, long[] Dims, QwFormat Format, long Offset, long SizeBytes)
{
    public long NumElements
    {
        get
        {
            long n = 1;
            foreach (var d in Dims) n *= d;
            return n;
        }
    }
}

/// <summary>Header entry for building a .qw file (sizes computed up-front so the header is exact).</summary>
public sealed record QwTensorPlan(string Name, long[] Dims, QwFormat Format)
{
    public long NumElements
    {
        get
        {
            long n = 1;
            foreach (var d in Dims) n *= d;
            return n;
        }
    }

    public long SizeBytes => QwDtypes.TensorBytes(NumElements, Format);
}

/// <summary>Streams tensors into a .qw file. Set <paramref name="headerReserveBytes"/> to
/// pad the header region so shards can be appended later via <see cref="QwAppender"/>
/// (an absolute "data_offset" is recorded). The header JSON serialization matches the
/// reference engine exactly (Dictionary insertion order: config, tensors, [data_offset]).</summary>
public sealed class QwBuilder : IDisposable
{
    private readonly FileStream _fs;
    private readonly List<QwTensorPlan> _plans = new();
    private readonly JsonElement _config;
    private readonly long _headerReserveBytes;
    private bool _headerWritten;

    public QwBuilder(string path, JsonElement config, long headerReserveBytes = 0)
    {
        _fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20);
        _config = config;
        _headerReserveBytes = Math.Max(0, headerReserveBytes);
    }

    public QwTensorPlan Plan(string name, long[] dims, QwFormat fmt)
    {
        if (_headerWritten) throw new InvalidOperationException("cannot plan after writing started");
        var p = new QwTensorPlan(name, dims, fmt);
        _plans.Add(p);
        return p;
    }

    /// <summary>Write header, then stream tensor bodies in plan order.</summary>
    public void Commit(Action<QwTensorPlan, Stream> writeTensorData)
    {
        if (_headerWritten) throw new InvalidOperationException("already committed");
        _headerWritten = true;

        long offset = 0;
        var entries = new object[_plans.Count];
        for (int i = 0; i < _plans.Count; i++)
        {
            var p = _plans[i];
            entries[i] = new Dictionary<string, object>
            {
                ["name"] = p.Name,
                ["dims"] = p.Dims,
                ["format"] = (int)p.Format,
                ["offset"] = offset,
                ["size"] = p.SizeBytes,
            };
            offset += p.SizeBytes;
        }
        var headerObj = new Dictionary<string, object>
        {
            ["config"] = JsonSerializer.Deserialize<JsonElement>(_config.GetRawText()),
            ["tensors"] = entries,
        };
        var headerBytes = JsonSerializer.SerializeToUtf8Bytes(headerObj);

        long dataStart;
        if (_headerReserveBytes > 0)
        {
            dataStart = (8 + _headerReserveBytes + 63) & ~63L;
            if (8 + headerBytes.Length > dataStart)
                throw new IOException($"header needs {headerBytes.Length} bytes, reserved region only {_headerReserveBytes}");
            headerObj["data_offset"] = dataStart;
            headerBytes = JsonSerializer.SerializeToUtf8Bytes(headerObj);   // re-serialize with data_offset
        }
        else
        {
            dataStart = (8 + headerBytes.Length + 63) & ~63L;
        }

        _fs.Write(Encoding.ASCII.GetBytes(QwStore.Magic));
        Span<byte> len = stackalloc byte[4];
        BinaryPrimitives.WriteInt32LittleEndian(len, headerBytes.Length);
        _fs.Write(len);
        _fs.Write(headerBytes);
        while (_fs.Position < dataStart) _fs.WriteByte(0);

        foreach (var p in _plans)
        {
            long before = _fs.Position;
            writeTensorData(p, _fs);
            long written = _fs.Position - before;
            if (written != p.SizeBytes)
                throw new IOException($"tensor '{p.Name}': wrote {written} bytes, planned {p.SizeBytes}");
        }
        _fs.Flush();
    }

    public void Dispose() => _fs.Dispose();
}

/// <summary>
/// Adds tensors to an existing .qw that was built with a reserved header region
/// (absolute "data_offset" in the JSON). The header is rewritten in place and new
/// tensor bodies are appended at end-of-file — existing tensor data is NEVER copied,
/// so a sharded checkpoint assembles one shard at a time (QuantRunner's
/// `quantize --append` workflow).
/// </summary>
public sealed class QwAppender : IDisposable
{
    private readonly FileStream _fs;
    private JsonElement _config;
    private readonly long _dataOffset;
    private readonly List<(QwTensorPlan Plan, long Offset)> _existing = new();
    private readonly List<(QwTensorPlan Plan, long Offset)> _added = new();
    private bool _committed;

    public int ExistingCount => _existing.Count;
    public JsonElement ConfigJson => _config;

    /// <summary>Replace the stored header config (used by --append healing).</summary>
    public void ReplaceConfig(JsonElement cfg) => _config = cfg.Clone();

    public QwAppender(string path)
    {
        _fs = new FileStream(path, FileMode.Open, FileAccess.ReadWrite, FileShare.None, 1 << 20);
        Span<byte> magic = stackalloc byte[4];
        if (_fs.Read(magic) != 4 || magic[0] != 'Q' || magic[1] != 'W' || magic[2] != 'R' || magic[3] != '1')
            throw new InvalidDataException($"{path}: not a QuantRunner .qw file");
        Span<byte> lenBuf = stackalloc byte[4];
        if (_fs.Read(lenBuf) != 4) throw new InvalidDataException($"{path}: truncated header");
        int headerLen = BinaryPrimitives.ReadInt32LittleEndian(lenBuf);
        if (headerLen < 2 || 8L + headerLen > _fs.Length)
            throw new InvalidDataException($"{path}: corrupt header length {headerLen}");
        var headerBytes = new byte[headerLen];
        int got = 0;
        while (got < headerLen)
        {
            int r = _fs.Read(headerBytes, got, headerLen - got);
            if (r <= 0) throw new EndOfStreamException($"{path}: header");
            got += r;
        }
        var doc = JsonDocument.Parse(headerBytes);
        _config = doc.RootElement.GetProperty("config").Clone();
        if (!doc.RootElement.TryGetProperty("data_offset", out var dOff) || !dOff.TryGetInt64(out _dataOffset))
            throw new InvalidDataException(
                $"{path}: was created without a reserved header region — tensors cannot be appended. " +
                "Re-create it with a --reserve-mb header.");
        _dataOffset = (_dataOffset + 63) & ~63L;
        if (_dataOffset < 8L + headerLen || _dataOffset > _fs.Length)
            throw new InvalidDataException($"{path}: corrupt data_offset {_dataOffset}");

        long dataLen = _fs.Length - _dataOffset;
        foreach (var te in doc.RootElement.GetProperty("tensors").EnumerateArray())
        {
            var dims = te.GetProperty("dims").EnumerateArray().Select(d => d.GetInt64()).ToArray();
            long offset = te.GetProperty("offset").GetInt64();
            long size = te.GetProperty("size").GetInt64();
            if (offset + size > dataLen)
                throw new InvalidDataException($"{path}: tensor '{te.GetProperty("name")}' extends past end of file (truncated?)");
            _existing.Add((new QwTensorPlan(te.GetProperty("name").GetString()!, dims,
                (QwFormat)te.GetProperty("format").GetInt32()), offset));
        }
    }

    public bool Has(string name) =>
        _existing.Any(e => e.Plan.Name == name) || _added.Any(e => e.Plan.Name == name);

    /// <summary>Existing tensor plan by canonical name, or null.</summary>
    public QwTensorPlan? Find(string name) =>
        _existing.Concat(_added).FirstOrDefault(e => e.Plan.Name == name).Plan;

    private long DataEndRelative => _existing.Concat(_added).Select(e => e.Offset + e.Plan.SizeBytes).DefaultIfEmpty(0).Max();

    /// <summary>Queue a new tensor. Throws if the name already exists.</summary>
    public QwTensorPlan Plan(string name, long[] dims, QwFormat fmt)
    {
        if (_committed) throw new InvalidOperationException("already committed");
        if (Has(name)) throw new InvalidOperationException($"tensor '{name}' already present");
        long rel = (DataEndRelative + 63) & ~63L;   // 64-byte align relative to data start
        var p = new QwTensorPlan(name, dims, fmt);
        _added.Add((p, rel));
        return p;
    }

    /// <summary>Rewrite the header (old + new tensors) in place, then stream new tensor
    /// bodies at EOF. Header JSON order matches the reference appender: config,
    /// data_offset, tensors.</summary>
    public void Commit(Action<QwTensorPlan, Stream> writeTensorData)
    {
        if (_committed) throw new InvalidOperationException("already committed");
        _committed = true;

        var entries = new object[_existing.Count + _added.Count];
        int i = 0;
        foreach (var (plan, off) in _existing.Concat(_added))
        {
            entries[i++] = new Dictionary<string, object>
            {
                ["name"] = plan.Name,
                ["dims"] = plan.Dims,
                ["format"] = (int)plan.Format,
                ["offset"] = off,
                ["size"] = plan.SizeBytes,
            };
        }
        var headerObj = new Dictionary<string, object>
        {
            ["config"] = JsonSerializer.Deserialize<JsonElement>(_config.GetRawText()),
            ["data_offset"] = _dataOffset,
            ["tensors"] = entries,
        };
        var headerBytes = JsonSerializer.SerializeToUtf8Bytes(headerObj);
        if (8 + headerBytes.Length > _dataOffset)
            throw new IOException(
                $"header needs {headerBytes.Length + 8} bytes but the reserved region is {_dataOffset} — " +
                "re-create the file with a larger --reserve-mb");

        // header rewrite in place (old data region untouched)
        _fs.Position = 0;
        _fs.Write(Encoding.ASCII.GetBytes(QwStore.Magic));
        Span<byte> len = stackalloc byte[4];
        BinaryPrimitives.WriteInt32LittleEndian(len, headerBytes.Length);
        _fs.Write(len);
        _fs.Write(headerBytes);
        long padEnd = _dataOffset;
        var zeros = new byte[4096];
        while (_fs.Position < padEnd)
        {
            int n = (int)Math.Min(zeros.Length, padEnd - _fs.Position);
            _fs.Write(zeros, 0, n);
        }

        // append new bodies right after the existing data; planned offsets are 64-byte
        // aligned, so honor each tensor's planned position (gaps are zero-filled).
        long finalLen = _dataOffset + DataEndRelative;
        _fs.SetLength(finalLen);
        foreach (var (plan, off) in _added)
        {
            long target = _dataOffset + off;
            if (_fs.Position > target)
                throw new IOException($"internal error — write position passed planned offset for '{plan.Name}'");
            _fs.Position = target;
            long before = _fs.Position;
            writeTensorData(plan, _fs);
            long written = _fs.Position - before;
            if (written != plan.SizeBytes)
                throw new IOException($"tensor '{plan.Name}': wrote {written} bytes, planned {plan.SizeBytes}");
        }
        _fs.Flush(true);
    }

    public void Dispose() => _fs.Dispose();
}
