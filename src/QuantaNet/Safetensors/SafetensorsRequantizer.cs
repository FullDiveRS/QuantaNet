using QuantaNet.Quant;
using System.Text.RegularExpressions;

namespace QuantaNet.Safetensors;

/// <summary>
/// Takes ANY existing safetensors file (e.g. a model downloaded from Hugging Face)
/// and requantizes its tensors into a smaller safetensors file: each eligible
/// tensor is stored as a QuantaNet QNP payload (dtype U8) and dequantizes back
/// through <see cref="StTensor.ToFloats"/>. Non-float tensors and tensors matched
/// by the skip pattern (norms/biases by default — quantizing them hurts models
/// far more than the bytes save) are copied through untouched.
/// </summary>
public static class SafetensorsRequantizer
{
    public sealed record TensorReport(string Name, string SourceDtype, string Result,
        long BytesBefore, long BytesAfter, QuantMetrics Metrics);

    public sealed record RequantizeReport(string InputPath, string OutputPath, QuantMethod Method,
        long BytesBefore, long BytesAfter, IReadOnlyList<TensorReport> Tensors)
    {
        public double OverallRatio => BytesBefore == 0 ? 1 : (double)BytesBefore / Math.Max(1, BytesAfter);
    }

    /// <summary>Default skip pattern: keep norms, biases, embeddings and small
    /// per-channel tensors in full precision.</summary>
    public const string DefaultSkipPattern =
        @"(?i)(bias|norm|ln_|layernorm|embedding|embd|lora|shared)";

    public static RequantizeReport Requantize(
        string inputPath, string outputPath, QuantMethod method, QuantOptions? options = null,
        string? skipPattern = DefaultSkipPattern, int minTensorElements = 1024, string? modelName = null)
    {
        options ??= QuantOptions.Default;
        var model = SafetensorsModel.Load(inputPath);
        var skip = string.IsNullOrEmpty(skipPattern) ? null : new Regex(skipPattern, RegexOptions.Compiled);

        var outModel = new SafetensorsModel();
        var reports = new List<TensorReport>();
        long before = 0, after = 0;
        int quantizedCount = 0, passthroughCount = 0;

        foreach (var t in model.Tensors)
        {
            long tensorBytes = t.Data.LongLength;
            before += tensorBytes;

            bool isFloat = t.Dtype is "F32" or "F16" or "BF16" or "F64";
            bool eligible = isFloat
                            && t.ElementCount >= minTensorElements
                            && (skip is null || !skip.IsMatch(t.Name))
                            && !t.IsQuantized;

            if (!eligible)
            {
                outModel.AddRaw(t);                    // copy through untouched
                after += tensorBytes;
                passthroughCount++;
                reports.Add(new TensorReport(t.Name, t.Dtype, "passthrough", tensorBytes, tensorBytes,
                    new QuantMetrics(0, 0, double.PositiveInfinity, 1.0)));
                continue;
            }

            var floats = t.ToFloats();
            var qt = Quantizer.Quantize(floats, ShapeToInt(t.Shape), method, options);
            var bytes = qt.ToBytes();
            outModel.AddQuantized(t.Name, qt);
            after += bytes.LongLength;
            quantizedCount++;
            var deq = qt.Dequantize();
            reports.Add(new TensorReport(t.Name, t.Dtype,
                $"{QuantMethodNames.Name(qt.Method, qt.Bits)} (g={qt.GroupSize})",
                tensorBytes, bytes.LongLength, QuantMetrics.Compute(floats, deq)));
        }

        outModel.Metadata["format"] = "quantanet-qnp-v1";
        outModel.Metadata["quantanet.model"] = modelName ?? Path.GetFileNameWithoutExtension(inputPath);
        outModel.Metadata["quantanet.method"] = QuantMethodNames.Name(method);
        outModel.Metadata["quantanet.group_size"] = options.GroupSize.ToString();
        outModel.Metadata["quantanet.xq_group"] = options.XqGroupSize.ToString();
        outModel.Metadata["quantanet.xq_codebook"] = options.XqCodebookSize.ToString();
        outModel.Metadata["quantanet.int_bits"] = options.IntBits.ToString();
        outModel.Metadata["quantanet.tensors_quantized"] = quantizedCount.ToString();
        outModel.Metadata["quantanet.tensors_passthrough"] = passthroughCount.ToString();
        outModel.Metadata["quantanet.source_bytes"] = before.ToString();
        outModel.Metadata["quantanet.quantized_bytes"] = after.ToString();
        outModel.Metadata["quantanet.dequant_hint"] =
            "load with QuantaNet (StTensor.ToFloats dequantizes automatically); `quantanet dequant` writes a plain F32 safetensors";

        outModel.Write(outputPath);
        return new RequantizeReport(inputPath, outputPath, method, before, after, reports);
    }

    private static int[] ShapeToInt(long[] shape) => Array.ConvertAll(shape, d => (int)Math.Min(d, int.MaxValue));
}
