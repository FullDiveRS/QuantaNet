using System.Text;

namespace QuantaNet.Model;

/// <summary>
/// Word-level tokenizer with the four specials llama.cpp expects
/// (&lt;pad&gt;=0, &lt;unk&gt;=1, &lt;bos&gt;=2, &lt;eos&gt;=3). Words are ranked by
/// frequency (ties broken alphabetically for determinism). This is the same
/// word-level approach cognify's transformer uses, so the exported GGUF tokenizer
/// metadata (tokens + BPE merges) can re-assemble every vocabulary word exactly.
/// </summary>
public sealed class WordTokenizer
{
    public const string Pad = "<pad>", Unk = "<unk>", Bos = "<bos>", Eos = "<eos>";

    public List<string> Tokens { get; }
    public Dictionary<string, int> Ids { get; }
    public int VocabSize => Tokens.Count;

    private WordTokenizer(List<string> tokens)
    {
        Tokens = tokens;
        Ids = new Dictionary<string, int>(StringComparer.Ordinal);
        for (int i = 0; i < tokens.Count; i++) Ids[tokens[i]] = i;
    }

    public static WordTokenizer Build(IEnumerable<string> corpusLines, int maxVocab = 512)
    {
        var counts = new Dictionary<string, long>(StringComparer.Ordinal);
        foreach (var line in corpusLines)
            foreach (var w in Split(line))
                counts[w] = counts.TryGetValue(w, out long c) ? c + 1 : 1;

        var words = counts.Keys.OrderBy(w => -counts[w]).ThenBy(w => w, StringComparer.Ordinal)
            .Take(Math.Max(0, maxVocab - 4)).ToList();
        return new WordTokenizer(new List<string> { Pad, Unk, Bos, Eos }.Concat(words).ToList());
    }

    /// <summary>Rebuilds a tokenizer from an explicit vocabulary (GGUF roundtrip:
    /// the first four entries must be &lt;pad&gt;/&lt;unk&gt;/&lt;bos&gt;/&lt;eos&gt;,
    /// matching the ids QuantaNet's exporter writes).</summary>
    public static WordTokenizer FromTokenList(IReadOnlyList<string> tokens)
    {
        for (int i = 0; i < 4 && i < tokens.Count; i++)
        {
            string expected = i switch { 0 => Pad, 1 => Unk, 2 => Bos, _ => Eos };
            if (tokens[i] != expected)
                throw new ArgumentException($"token id {i} is '{tokens[i]}', expected '{expected}' — not a QuantaNet vocabulary.");
        }
        return new WordTokenizer(tokens.ToList());
    }

    /// <summary>Whitespace + punctuation split (punctuation kept as its own token).</summary>
    public static IEnumerable<string> Split(string line)
    {
        var sb = new StringBuilder();
        foreach (var ch in line)
        {
            if (char.IsLetterOrDigit(ch) || ch == '\'') sb.Append(ch);
            else if (!char.IsWhiteSpace(ch))
            {
                if (sb.Length > 0) { yield return sb.ToString(); sb.Clear(); }
                yield return ch.ToString();
            }
            else if (sb.Length > 0) { yield return sb.ToString(); sb.Clear(); }
        }
        if (sb.Length > 0) yield return sb.ToString();
    }

    public int[] Encode(string text, bool addBos = false, bool addEos = false)
    {
        var ids = new List<int>();
        if (addBos) ids.Add(Ids[Bos]);
        foreach (var w in Split(text))
            ids.Add(Ids.TryGetValue(w, out int id) ? id : Ids[Unk]);
        if (addEos) ids.Add(Ids[Eos]);
        return ids.ToArray();
    }

    public string Decode(IReadOnlyList<int> ids)
    {
        var sb = new StringBuilder();
        foreach (var id in ids)
        {
            if (id < 0 || id >= Tokens.Count) continue;
            var t = Tokens[id];
            if (t is Pad or Bos or Eos) continue;
            if (sb.Length > 0 && t.Length > 0 && (char.IsLetterOrDigit(t[0]) || t[0] == '\'')) sb.Append(' ');
            sb.Append(t);
        }
        return sb.ToString();
    }
}

/// <summary>Deterministic toy corpus: a tiny "world description" dataset the
/// transformer trains on. Vocabulary lands around ~120 words.</summary>
public static class ToyCorpus
{
    public static string[] Lines { get; } = new[]
    {
        "the cat sits on the mat .",
        "the dog runs in the garden .",
        "a bird flies over the trees .",
        "the sun rises in the morning .",
        "the moon glows at night .",
        "the rain falls on the roof .",
        "the wind blows through the field .",
        "a fish swims in the pond .",
        "the child plays with a ball .",
        "the teacher reads a book .",
        "the student writes a letter .",
        "the baker makes warm bread .",
        "the farmer plants green seeds .",
        "the driver stops the car .",
        "the doctor helps the patient .",
        "the singer sings a soft song .",
        "the painter draws a blue sky .",
        "the runner follows the long road .",
        "the river flows to the sea .",
        "the mountain stands over the valley .",
        "the forest hides many small animals .",
        "the city sleeps under the stars .",
        "the train arrives at the station .",
        "the plane flies above the clouds .",
        "the boat sails on the lake .",
        "the horse walks along the path .",
        "the bee visits every bright flower .",
        "the ant carries a heavy leaf .",
        "the owl waits in the dark tree .",
        "the fox hides near the old fence .",
        "the bear sleeps in the cold cave .",
        "the wolf howls at the red moon .",
        "the mouse runs under the table .",
        "the frog jumps into the water .",
        "the duck floats on the quiet river .",
        "the hen lays a small egg .",
        "the cow eats fresh grass .",
        "the sheep stands on the green hill .",
        "the goat climbs the rocky slope .",
        "the rabbit digs a deep hole .",
        "morning light warms the cold room .",
        "evening shadows grow over the park .",
        "night silence covers the small town .",
        "spring rain wakes the sleeping garden .",
        "summer sun dries the long grass .",
        "autumn wind takes the last leaves .",
        "winter snow covers the quiet street .",
        "a good book is a warm friend .",
        "a soft song makes the night kind .",
        "a blue sky makes the day bright .",
        "the small cat drinks warm milk .",
        "the old dog sleeps by the fire .",
        "the young bird leaves the nest .",
        "the tall tree gives cool shade .",
        "the deep lake holds clear water .",
        "the long road goes over the hill .",
        "the bright star guides the lost boat .",
        "the quiet river knows every stone .",
        "the gentle wind moves the green leaves .",
        "the warm bread feeds the whole family .",
        "the kind doctor helps every child .",
        "the fast train leaves the old station .",
        "the small boat follows the calm water .",
        "the brave horse walks the rocky path .",
        "the happy child runs to the garden .",
        "the tired farmer rests under the tree .",
        "the wise teacher reads the old book .",
        "the hungry bear looks for sweet berries .",
        "the small mouse hides from the owl .",
        "the red fox waits by the dark forest .",
        "the white snow falls on the mountain .",
        "the golden sun warms the blue sea .",
        "the quiet night hides a thousand stars .",
        "the morning train carries sleepy people .",
        "the little fish swims under the old boat .",
        "the green frog sits on the warm stone .",
        "the small bee sings in the bright flower .",
        "the old wolf walks alone in the winter .",
        "the tall mountain watches over the quiet valley .",
    };
}
