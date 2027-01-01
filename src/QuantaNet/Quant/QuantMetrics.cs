namespace QuantaNet.Quant;

/// <summary>Quality metrics comparing an original tensor to its dequantized version.</summary>
public readonly record struct QuantMetrics(double Mse, double MaxAbsError, double SnrDb, double CosineSimilarity)
{
    public static QuantMetrics Compute(float[] original, float[] dequantized)
    {
        if (original.Length != dequantized.Length)
            throw new ArgumentException("length mismatch");
        double sumSqErr = 0, sumSqSig = 0, maxAbs = 0, dot = 0, normA = 0, normB = 0;
        for (int i = 0; i < original.Length; i++)
        {
            float a = original[i], b = dequantized[i];
            double e = (double)a - b;
            sumSqErr += e * e;
            sumSqSig += (double)a * a;
            maxAbs = Math.Max(maxAbs, Math.Abs(e));
            dot += (double)a * b;
            normA += (double)a * a;
            normB += (double)b * b;
        }
        double snr = sumSqErr > 0 ? 10.0 * Math.Log10(sumSqSig / sumSqErr) : double.PositiveInfinity;
        double cosine = normA > 0 && normB > 0 ? dot / Math.Sqrt(normA * normB) : 1.0;
        return new QuantMetrics(sumSqErr / Math.Max(1, original.Length), maxAbs, snr, cosine);
    }
}
