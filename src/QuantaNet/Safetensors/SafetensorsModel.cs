using System.Buffers.Binary;
using System.Text;
using System.Text.Json;

namespace QuantaNet.Safetensors;

/// <summary>A raw safetensors tensor entry: dtype string, logical shape, payload bytes.</summary>
public sealed class StTensor
{
    public string Name { get; }
    public string Dtype { get; }            // "F32", "F16", "BF16", "I8", "U8", "I64", ...
    public long[] Shape { get; }
    public byte[] Data { get; }             // payload exactly as stored (offsets-span bytes)

    public StTensor(string name, string dtype, long[] shape, byte[] data)
    {
        Name = name; Dtype = dtype; Shape = shape; Data = data;
    }

    public long ElementCount { get { long t = 1; foreach (var d in Shape) t *= d; return t; } }

    public static long BytesPerElement(string dtype) => dtype switch
    {
        "F64" or "I64" or "U64" => 8,
        "F32" or "I32" or "U32" => 4,
        "F16" or "BF16" or "I16" or "U16" => 2,
        "I8" or "U8" or "BOOL" => 1,
        _ => throw new NotSupportedException($"Unsupported safetensors dtype '{dtype}'."),
    };

    /// <summary>True when the payload is a QuantaNet QNP packed quant tensor
    /// (stored as dtype U8 with the "QNP1" magic).</summary>
    public bool IsQuantized => Dtype == "U8" && Data.Length >= 4 &&
        Data[0] == (byte)'Q' && Data[1] == (byte)'N' && Data[2] == (byte)'P' && Data[3] == 1;

    public Quant.QuantizedTensor Quantized => Quant.QuantizedTensor.FromBytes(Data);

    /// <summary>Float view: converts any supported dtype, dequantizing QNP payloads.</summary>
    public float[] ToFloats()
    {
        if (IsQuantized) return Quantized.Dequantize();
        long n = ElementCount;
        var f = new float[n];
        switch (Dtype)
        {
            case "F32":
                for (long i = 0; i < n; i++) f[i] = BitConverter.UInt32BitsToSingle(BitConverter.ToUInt32(Data, (int)(i * 4)));
                break;
            case "F64":
                for (long i = 0; i < n; i++) f[i] = (float)BitConverter.Int64BitsToDouble(BitConverter.ToInt64(Data, (int)(i * 8)));
                break;
            case "F16":
                for (long i = 0; i < n; i++) f[i] = Core.Float16.ToFloat(BitConverter.ToUInt16(Data, (int)(i * 2)));
                break;
            case "BF16":
                for (long i = 0; i < n; i++) f[i] = Core.BFloat16.ToFloat(BitConverter.ToUInt16(Data, (int)(i * 2)));
                break;
            case "I8":
                for (long i = 0; i < n; i++) f[i] = (sbyte)Data[i];
                break;
            case "U8":
                for (long i = 0; i < n; i++) f[i] = Data[i];
                break;
            case "I16":
                for (long i = 0; i < n; i++) f[i] = BitConverter.ToInt16(Data, (int)(i * 2));
                break;
            case "U16":
                for (long i = 0; i < n; i++) f[i] = BitConverter.ToUInt16(Data, (int)(i * 2));
                break;
            case "I32":
                for (long i = 0; i < n; i++) f[i] = BitConverter.ToInt32(Data, (int)(i * 4));
                break;
            case "U32":
                for (long i = 0; i < n; i++) f[i] = BitConverter.ToUInt32(Data, (int)(i * 4));
                break;
            case "I64":
                for (long i = 0; i < n; i++) f[i] = BitConverter.ToInt64(Data, (int)(i * 8));
                break;
            case "U64":
                for (long i = 0; i < n; i++) f[i] = BitConverter.ToUInt64(Data, (int)(i * 8));
                break;
            case "BOOL":
                for (long i = 0; i < n; i++) f[i] = Data[i] != 0 ? 1f : 0f;
                break;
            default:
                throw new NotSupportedException($"Unsupported safetensors dtype '{Dtype}'.");
        }
        return f;
    }
}

/// <summary>
/// A parsed (or in-memory) safetensors file: ordered tensor entries + the
/// "__metadata__" dictionary. The writer produces spec-compliant files: 8-byte
/// little-endian header length, JSON header padded with spaces to a multiple of
/// 8, contiguous ascending data_offsets relative to the byte region (the same
/// layout rules cognify's SafetensorsWriter enforces).
/// </summary>
public sealed class SafetensorsModel
{
    public List<StTensor> Tensors { get; } = new();
    public Dictionary<string, string> Metadata { get; } = new(StringComparer.Ordinal);

    public StTensor? Find(string name) => Tensors.FirstOrDefault(t => t.Name == name);

    // ---- writer -------------------------------------------------------------

    public void AddFloat32(string name, float[] data, params long[] shape) =>
        Tensors.Add(RawFromFloats(name, data, shape.Length > 0 ? shape : new[] { (long)data.Length }));

    /// <summary>Adds a quantized tensor under a given name (shape preserved logically
    /// inside the QNP payload; the safetensors-level shape is the byte length as U8).</summary>
    public void AddQuantized(string name, Quant.QuantizedTensor qt)
    {
        var bytes = qt.ToBytes();
        Tensors.Add(new StTensor(name, "U8", new[] { (long)bytes.Length }, bytes));
    }

    public void AddRaw(StTensor tensor) => Tensors.Add(tensor);

    /// <summary>Writes the file. Throws when offsets would not be contiguous/ascending.</summary>
    public void Write(string path)
    {
        var header = new Dictionary<string, object?>(StringComparer.Ordinal);
        if (Metadata.Count > 0) header["__metadata__"] = Metadata;
        long offset = 0;
        foreach (var t in Tensors)
        {
            header[t.Name] = new Dictionary<string, object?>(StringComparer.Ordinal)
            {
                ["dtype"] = t.Dtype,
                ["shape"] = t.Shape,
                ["data_offsets"] = new long[] { offset, offset + t.Data.LongLength },
            };
            offset += t.Data.LongLength;
        }
        var jsonOptions = new JsonSerializerOptions
        {
            Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        };
        byte[] headerBytes = JsonSerializer.SerializeToUtf8Bytes(header, jsonOptions);
        int padding = (8 - (int)(headerBytes.Length % 8)) % 8;
        byte[] padded = new byte[headerBytes.Length + padding];
        Array.Copy(headerBytes, padded, headerBytes.Length);
        for (int i = headerBytes.Length; i < padded.Length; i++) padded[i] = (byte)' ';

        using var stream = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
        Span<byte> lengthPrefix = stackalloc byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(lengthPrefix, (ulong)padded.Length);
        stream.Write(lengthPrefix);
        stream.Write(padded, 0, padded.Length);
        foreach (var t in Tensors) stream.Write(t.Data, 0, t.Data.Length);
        stream.Flush();
    }

    // ---- reader -------------------------------------------------------------

    /// <summary>Loads a safetensors file, validating the header (dtype/shape/offset
    /// consistency, in-range offsets) the way the spec requires. Throws with a
    /// precise message on malformed files instead of silently reading garbage.</summary>
    public static SafetensorsModel Load(string path)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        Span<byte> prefix = stackalloc byte[8];
        if (fs.Read(prefix) != 8)
            throw new InvalidDataException($"{path}: too small to be a safetensors file.");
        ulong headerLen = BinaryPrimitives.ReadUInt64LittleEndian(prefix);
        if (headerLen == 0 || headerLen > (ulong)(fs.Length - 8))
            throw new InvalidDataException($"{path}: header length {headerLen} exceeds file size.");
        byte[] headerBytes = new byte[headerLen];
        if (fs.Read(headerBytes, 0, (int)headerLen) != (int)headerLen)
            throw new InvalidDataException($"{path}: truncated header.");
        long dataStart = 8 + (long)headerLen;

        var model = new SafetensorsModel();
        using var doc = JsonDocument.Parse(headerBytes);
        long lastStart = -1, lastEnd = 0;
        foreach (var prop in doc.RootElement.EnumerateObject())
        {
            if (prop.Name == "__metadata__")
            {
                foreach (var m in prop.Value.EnumerateObject())
                    model.Metadata[m.Name] = m.Value.GetString() ?? "";
                continue;
            }
            var v = prop.Value;
            string dtype = v.GetProperty("dtype").GetString()
                ?? throw new InvalidDataException($"{path}: tensor '{prop.Name}' has no dtype.");
            var shape = v.GetProperty("shape").EnumerateArray().Select(e => e.GetInt64()).ToArray();
            var offs = v.GetProperty("data_offsets").EnumerateArray().Select(e => e.GetInt64()).ToArray();
            long elements = 1; foreach (var d in shape) elements *= d;
            long expectBytes = elements * StTensor.BytesPerElement(dtype);
            if (offs[1] - offs[0] != expectBytes)
                throw new InvalidDataException(
                    $"{path}: tensor '{prop.Name}' ({dtype}) offsets span {offs[1] - offs[0]} bytes but shape implies {expectBytes}.");
            if (offs[0] < lastEnd && lastStart >= 0)
                throw new InvalidDataException(
                    $"{path}: tensor '{prop.Name}' overlaps the previous tensor (non-ascending data_offsets).");
            if (offs[0] < 0 || offs[1] > fs.Length - dataStart)
                throw new InvalidDataException(
                    $"{path}: tensor '{prop.Name}' data_offsets [{offs[0]}, {offs[1]}] run outside the byte region.");
            lastStart = offs[0]; lastEnd = offs[1];

            byte[] data = new byte[offs[1] - offs[0]];
            fs.Position = dataStart + offs[0];
            if (fs.Read(data, 0, data.Length) != data.Length)
                throw new InvalidDataException($"{path}: truncated data for tensor '{prop.Name}'.");
            model.Tensors.Add(new StTensor(prop.Name, dtype, shape, data));
        }
        return model;
    }

    // ---- helpers ------------------------------------------------------------

    public static byte[] FloatsToF32Bytes(float[] data)
    {
        var b = new byte[data.LongLength * 4];
        for (int i = 0; i < data.Length; i++)
            BitConverter.GetBytes(data[i]).CopyTo(b, i * 4);
        return b;
    }

    public static StTensor RawFromFloats(string name, float[] data, long[] shape) =>
        new(name, "F32", shape, FloatsToF32Bytes(data));
}
