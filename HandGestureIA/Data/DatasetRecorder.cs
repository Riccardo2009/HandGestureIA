using System.Globalization;
using System.IO;
using System.Text;
using System.Text.Json;
using HandGestureIA.Core;

namespace HandGestureIA.Data;

/// <summary>
/// Salva i campioni su disco in due file separati per ciascun PC (evita conflitti su Google Drive):
///  - features_NOMEPC.csv   : finestra già ricampionata a N frame.
///  - sequences_NOMEPC.jsonl: sequenza ORIGINALE (pre-resampling) con timestamp.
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
        var host = Clean(Environment.MachineName);
        _csv = Path.Combine(directory, $"features_{host}.csv");
        _jsonl = Path.Combine(directory, $"sequences_{host}.jsonl");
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

    /// <summary>Elimina l'ultimo campione registrato su questo PC.</summary>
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

    /// <summary>Conta i campioni totali unendo tutti i file features*.csv nella cartella (tuoi + del compagno).</summary>
    public Dictionary<string, int> CountByLabel()
    {
        var counts = new Dictionary<string, int>();
        if (!System.IO.Directory.Exists(Directory)) return counts;

        foreach (var file in System.IO.Directory.GetFiles(Directory, "features*.csv"))
        {
            foreach (var line in File.ReadLines(file).Skip(1))
            {
                int comma = line.IndexOf(',');
                if (comma <= 0) continue;
                var label = line[..comma];
                counts[label] = counts.GetValueOrDefault(label) + 1;
            }
        }
        return counts;
    }

    private static string Clean(string s) => s.Trim().Replace(',', '_').Replace(' ', '_').Replace('\n', '_').Replace('\r', '_');
}
