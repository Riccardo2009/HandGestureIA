using System.Text;

namespace HandGestureIA.Core;

/// <summary>
/// Convenzione etichette: lettere = 1 carattere ("A".."Z"), parole = testo ("ciao", "grazie").
/// Lettere consecutive si fondono in una parola ("C","I","A","O" -> "CIAO"); le parole sono separate da spazio.
/// </summary>
public sealed class SentenceBuilder
{
    private readonly List<string> _tokens = new();

    public int Count => _tokens.Count;
    public void Add(string token) => _tokens.Add(token);
    public void RemoveLast() { if (_tokens.Count > 0) _tokens.RemoveAt(_tokens.Count - 1); }
    public void Clear() => _tokens.Clear();

    public static bool IsLetter(string t) => t.Length == 1 && char.IsLetter(t[0]);

    public override string ToString()
    {
        var sb = new StringBuilder();
        for (int i = 0; i < _tokens.Count; i++)
        {
            var t = _tokens[i];
            if (i > 0 && !(IsLetter(t) && IsLetter(_tokens[i - 1]))) sb.Append(' ');
            sb.Append(t);
        }
        return sb.ToString();
    }

    public string ToSpeechText() => ToString().ToLowerInvariant();
}
