namespace QuantaNet.Quant;

/// <summary>
/// LSB-first bit packer used by every sub-byte quant format (int2..int7, binary,
/// ternary, NF4, Levels100 and the XQ group-index stream). Values are written
/// one after another, starting from the least-significant bit of byte 0 — the
/// same convention GGML uses for its nibble arrays.
/// </summary>
public static class BitPacker
{
    /// <summary>Packs <paramref name="values"/> (each masked to <paramref name="bits"/>
    /// bits) into a byte array of exactly <c>ceil(count*bits/8)</c> bytes.</summary>
    public static byte[] Pack(uint[] values, int bits)
    {
        long totalBits = (long)values.LongLength * bits;
        var dst = new byte[(totalBits + 7) / 8];
        int bitPos = 0;
        foreach (var v in values)
        {
            uint payload = bits >= 32 ? v : (v & ((1u << bits) - 1));
            int byteIdx = bitPos >> 3;
            int bitOff = bitPos & 7;
            dst[byteIdx] |= (byte)(payload << bitOff);
            if (bitOff + bits > 8)
                dst[byteIdx + 1] |= (byte)(payload >> (8 - bitOff));
            if (bitOff + bits > 16)
                dst[byteIdx + 2] |= (byte)(payload >> (16 - bitOff));
            if (bitOff + bits > 24)
                dst[byteIdx + 3] |= (byte)(payload >> (24 - bitOff));
            bitPos += bits;
        }
        return dst;
    }

    /// <summary>Unpacks <paramref name="count"/> values of <paramref name="bits"/>
    /// bits each from the LSB-first packed stream.</summary>
    public static uint[] Unpack(byte[] src, int bits, int count)
    {
        var values = new uint[count];
        int bitPos = 0;
        for (int i = 0; i < count; i++)
        {
            int byteIdx = bitPos >> 3;
            int bitOff = bitPos & 7;
            uint acc = src[byteIdx];
            if (bitOff + bits > 8) acc |= (uint)src[byteIdx + 1] << 8;
            if (bitOff + bits > 16) acc |= (uint)src[byteIdx + 2] << 16;
            if (bitOff + bits > 24) acc |= (uint)src[byteIdx + 3] << 24;
            values[i] = (acc >> bitOff) & (bits >= 32 ? uint.MaxValue : ((1u << bits) - 1));
            bitPos += bits;
        }
        return values;
    }
}
