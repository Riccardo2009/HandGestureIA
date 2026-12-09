using System.Globalization;
using System.Text;
using System.Text.Json;
using HandGestureIA.Core;

namespace HandGestureIA.Data;

/// <summary>
/// Salva i campioni su disco in due file:
///  - features.csv   : una riga per campione = finestra già ricampionata a N frame (quella che vede il modello).
///                     Colonne: label, session, duration_ms, f0..f3959. È il file da caricare su Colab.
///  - sequences.jsonl: la sequenza ORIGINALE (pre-resampling) con timestamp, per poter cambiare N o il
///                     resampling in futuro senza ri-registrare tutto.
/// </summary>
public sealed class DatasetRecorder
{
    private static readonly UTF8Encoding Utf8NoBom = new(false);   // un BOM romperebbe il nome della prima colonna in pandas
    private static readonly CultureInfo Inv = CultureInfo.InvariantCulture;
    private readonly string _csv;
    private readonly string _jsonl;

    public string Directory { get; }

    public DatasetRecorder(string directory)
    {
        Directory = directory;
        System.IO.Directory.CreateDirectory(directory);
        _csv = Path.Combine(directory, "features.csv");
        _jsonl = Path.Combine(directory, "sequences.jsonl");
    }

    public void Save(string label, string session, float[] window, IReadOnlyList<TimedFrame> rawSequence)
    {
        label = Clean(label);
        session = Clean(session);
        double duration = rawSequence.Count > 1 ? rawSequence[^1].TMs - rawSequence[0].TMs : 0;

        var sb = new StringBuilder();
        if (!File.Exists(_csv))
        {
            sb.Append("label,session,duration_ms");
            for (int i = 0; i < Constants.WindowDim; i++) sb.Append(",f").Append(i);
            sb.Append('\n');
        }
        sb.Append(label).Append(',').Append(session).Append(',').Append(duration.ToString("F0", Inv));
        foreach (var v in window) sb.Append(',').Append(v.ToString("G7", Inv));
        sb.Append('\n');
        File.AppendAllText(_csv, sb.ToString(), Utf8NoBom);

        var obj = new
        {
            label,
            session,
            t_ms = rawSequence.Select(f => Math.Round(f.TMs, 1)).ToArray(),
            frames = rawSequence.Select(f => f.Features).ToArray()
        };
        File.AppendAllText(_jsonl, JsonSerializer.Serialize(obj) + "\n", Utf8NoBom);
    }

    /// <summary>Elimina l'ultimo campione registrato (sbaglio di segno / mano non visibile).</summary>
    public bool UndoLast()
    {
        bool done = false;
        foreach (var path in new[] { _csv, _jsonl })
        {
            if (!File.Exists(path)) continue;
            var lines = File.ReadAllLines(path).ToList();
            int keep = path == _csv ? 1 : 0;          // l'intestazione del CSV resta
            if (lines.Count <= keep) continue;
            lines.RemoveAt(lines.Count - 1);
            File.WriteAllLines(path, lines, Utf8NoBom);
            done = true;
        }
        return done;
    }

    public Dictionary<string, int> CountByLabel()
    {
        var counts = new Dictionary<string, int>();
        if (!File.Exists(_csv)) return counts;
        foreach (var line in File.ReadLines(_csv).Skip(1))
        {
            int comma = line.IndexOf(',');
            if (comma <= 0) continue;
            var label = line[..comma];
            counts[label] = counts.GetValueOrDefault(label) + 1;
        }
        return counts;
    }

    private static string Clean(string s) => s.Trim().Replace(',', ' ').Replace('\n', ' ').Replace('\r', ' ');
}
