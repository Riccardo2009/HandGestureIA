using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using Emgu.CV;
using Emgu.CV.CvEnum;
using Emgu.CV.Structure;
using HandGestureIA.Core;
using HandGestureIA.Data;
using HandGestureIA.Inference;
using HandGestureIA.Speech;
using HandGestureIA.Vision;

namespace HandGestureIA;

public partial class MainWindow : Window
{
    private const string PalmModel = "palm_detection_mediapipe_2023feb.onnx";
    private const string HandModel = "handpose_estimation_mediapipe_2023feb.onnx";

    private readonly string _modelsDir = Path.Combine(AppContext.BaseDirectory, "Models");
    private readonly SentenceBuilder _sentence = new();
    private readonly SpeechService _speech = new();
    private readonly Stopwatch _clock = Stopwatch.StartNew();

    private readonly List<TimedFrame> _buffer = new();
    private readonly object _bufLock = new();
    private volatile bool _capturing;
    private double _captureStartMs;

    private HandTracker? _tracker;
    private SignClassifier? _classifier;
    private DatasetRecorder? _recorder;
    private CancellationTokenSource? _cts;
    private Task? _loop;
    private WriteableBitmap? _bmp;
    private bool _closing;

    public MainWindow() => InitializeComponent();

    private bool RecordingDataset => RecordMode.IsChecked == true;
    private bool TypingInTextBox => Keyboard.FocusedElement is TextBox;

    // ───────────────────────── avvio / chiusura ─────────────────────────

    private static string GetSharedDriveFolder(string subFolder)
    {
        foreach (var drive in DriveInfo.GetDrives())
        {
            try
            {
                var candidate = Path.Combine(drive.Name, "Il mio Drive", "HandGestureIA_Data", subFolder);
                if (Directory.Exists(candidate)) return candidate;
            }
            catch { /* ignora unità non pronte */ }
        }
        return "";
    }

    private void Window_Loaded(object sender, RoutedEventArgs e)
    {
        try
        {
            _tracker = new HandTracker(Path.Combine(_modelsDir, PalmModel), Path.Combine(_modelsDir, HandModel));
        }
        catch (Exception ex)
        {
            MessageBox.Show($"Impossibile caricare i modelli delle mani:\n{ex.Message}\n\nVedi Models/README.txt",
                            "HandGestureIA", MessageBoxButton.OK, MessageBoxImage.Error);
            Close();
            return;
        }

        var sharedDataDir = GetSharedDriveFolder("Dataset");
        var dataDir = !string.IsNullOrEmpty(sharedDataDir)
            ? sharedDataDir
            : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments), "HandGestureIA", "Data");

        _recorder = new DatasetRecorder(dataDir);
        SessionBox.Text = $"{Environment.MachineName}_{DateTime.Now:yyyyMMdd_HHmm}";

        LoadClassifier();
        if (!_speech.HasItalianVoice)
            SetStatus("Attenzione: nessuna voce italiana SAPI installata (Impostazioni > Ora e lingua > Voce).");

        _cts = new CancellationTokenSource();
        _loop = Task.Run(() => CaptureLoop(_cts.Token));
    }

    private async void Window_Closing(object? sender, CancelEventArgs e)
    {
        if (_closing) return;
        e.Cancel = true;                  // si chiude solo quando il thread webcam ha finito
        _closing = true;
        _cts?.Cancel();
        if (_loop != null) { try { await _loop; } catch { /* ignorato in chiusura */ } }
        _tracker?.Dispose();
        _classifier?.Dispose();
        _speech.Dispose();
        Close();
    }

    private void LoadClassifier()
    {
        try
        {
            _classifier?.Dispose();
            _classifier = null;

            var sharedModelsDir = GetSharedDriveFolder("Models");
            var activeModelsDir = !string.IsNullOrEmpty(sharedModelsDir)
                                  && File.Exists(Path.Combine(sharedModelsDir, "sign_model.onnx"))
                ? sharedModelsDir
                : _modelsDir;

            var model = Path.Combine(activeModelsDir, "sign_model.onnx");
            var labels = Path.Combine(activeModelsDir, "labels.json");
            if (File.Exists(model) && File.Exists(labels))
            {
                _classifier = new SignClassifier(model, labels);
                SetStatus($"Modello caricato: {_classifier.Labels.Count} segni.");
            }
            else
            {
                SetStatus("Nessun modello di riconoscimento (sign_model.onnx + labels.json): usa la modalità registrazione.");
            }
        }
        catch (Exception ex)
        {
            SetStatus("Errore nel modello: " + ex.Message);
        }
    }

    // ───────────────────────── thread webcam + inferenza ─────────────────────────

    private void CaptureLoop(CancellationToken ct)
    {
        using var cap = new VideoCapture(0, VideoCapture.API.DShow);
        if (!cap.IsOpened)
        {
            Dispatcher.Invoke(() => SetStatus("Webcam non trovata."));
            return;
        }
        cap.Set(CapProp.FrameWidth, 640);
        cap.Set(CapProp.FrameHeight, 480);

        using var frame = new Mat();
        using var view = new Mat();
        double fpsT0 = _clock.Elapsed.TotalMilliseconds;
        int fpsCount = 0;
        double fps = 0;

        while (!ct.IsCancellationRequested)
        {
            if (!cap.Read(frame) || frame.IsEmpty) { Thread.Sleep(5); continue; }

            double now = _clock.Elapsed.TotalMilliseconds;

            // Il frame NON viene specchiato prima del detector: lo specchio è solo per la visualizzazione.
            List<HandResult> hands;
            try { hands = _tracker!.Detect(frame); }
            catch (Exception ex)
            {
                Dispatcher.Invoke(() => SetStatus("Errore nel tracker delle mani: " + ex.Message));
                break;
            }
            var feat = FeatureBuilder.BuildFrame(hands, frame.Cols, frame.Rows);

            if (_capturing)
            {
                lock (_bufLock) _buffer.Add(new TimedFrame(now, feat));
                if (now - _captureStartMs > Constants.MaxRecordMs)
                    Dispatcher.BeginInvoke(new Action(FinishCapture));   // idempotente
            }

            HandTracker.Draw(frame, hands);
            CvInvoke.Flip(frame, view, FlipType.Horizontal);
            if (_capturing) CvInvoke.Circle(view, new System.Drawing.Point(24, 24), 10, new MCvScalar(0, 0, 255), -1);

            fpsCount++;
            if (now - fpsT0 >= 1000) { fps = fpsCount * 1000.0 / (now - fpsT0); fpsCount = 0; fpsT0 = now; }

            try
            {
                Dispatcher.Invoke(() =>
                {
                    ShowFrame(view);
                    InfoText.Text = $"Mani: {hands.Count}   |   {fps:F0} fps";
                });
            }
            catch (TaskCanceledException) { break; }   // app in chiusura
        }
    }

    private void ShowFrame(Mat m)
    {
        if (_bmp == null || _bmp.PixelWidth != m.Cols || _bmp.PixelHeight != m.Rows)
        {
            _bmp = new WriteableBitmap(m.Cols, m.Rows, 96, 96, PixelFormats.Bgr24, null);
            CameraView.Source = _bmp;
        }
        _bmp.WritePixels(new Int32Rect(0, 0, m.Cols, m.Rows), m.DataPointer, m.Step * m.Rows, m.Step);
    }

    // ───────────────────────── segmentazione manuale (tastiera) ─────────────────────────

    private void Window_PreviewKeyDown(object sender, KeyEventArgs e)
    {
        if (TypingInTextBox)
        {
            if (e.Key is Key.Enter or Key.Escape) { Keyboard.ClearFocus(); Focus(); e.Handled = true; }
            return;
        }
        switch (e.Key)
        {
            case Key.Space: if (!e.IsRepeat) StartCapture(); e.Handled = true; break;
            case Key.Back: UndoLast(); e.Handled = true; break;
            case Key.Enter: Speak(); e.Handled = true; break;
            case Key.Delete: ClearAll(); e.Handled = true; break;
        }
    }

    private void Window_PreviewKeyUp(object sender, KeyEventArgs e)
    {
        if (e.Key == Key.Space && !TypingInTextBox) { FinishCapture(); e.Handled = true; }
    }

    private void StartCapture()
    {
        if (_capturing) return;
        if (RecordingDataset)
        {
            if (string.IsNullOrWhiteSpace(LabelBox.Text)) { SetStatus("Inserisci prima l'etichetta del segno."); return; }
        }
        else if (_classifier == null)
        {
            SetStatus("Nessun modello caricato: registra dei campioni e addestra su Colab.");
            return;
        }
        lock (_bufLock) _buffer.Clear();
        _captureStartMs = _clock.Elapsed.TotalMilliseconds;
        _capturing = true;
        SetStatus("● Registrazione del segno... rilascia SPAZIO alla fine.");
    }

    private void FinishCapture()
    {
        if (!_capturing) return;
        _capturing = false;

        List<TimedFrame> seq;
        lock (_bufLock) { seq = new List<TimedFrame>(_buffer); _buffer.Clear(); }

        // Qualsiasi durata -> esattamente N frame (identico in raccolta e in inferenza).
        var window = TemporalResampler.Resample(seq);
        if (window == null) { SetStatus("Segno troppo corto o mani non rilevate: riprova."); return; }

        if (RecordingDataset) SaveSample(window, seq);
        else Recognize(window);
    }

    private void SaveSample(float[] window, List<TimedFrame> seq)
    {
        var label = LabelBox.Text.Trim();
        _recorder!.Save(label, SessionBox.Text, window, seq);
        RefreshCounts();
        SetStatus($"Salvato campione \"{label}\" ({seq.Count} frame -> {Constants.WindowFrames}).");
    }

    private void Recognize(float[] window)
    {
        var p = _classifier!.Predict(window);
        var top = string.Join("  ", p.Top.Select(t => $"{t.Label} {t.Probability:P0}"));
        LastPredText.Text = "Top 3: " + top;
        if (p.Probability < Constants.MinConfidence)
        {
            SetStatus($"Segno non riconosciuto con sicurezza ({p.Probability:P0}). Riprova.");
            return;
        }
        _sentence.Add(p.Label);
        SentenceText.Text = _sentence.ToString();
        SetStatus($"Riconosciuto: {p.Label} ({p.Probability:P0})");
    }
    // ───────────────────────── azioni ─────────────────────────
    private void UndoLast()
    {
        if (RecordingDataset)
        {
            SetStatus(_recorder!.UndoLast() ? "Ultimo campione eliminato dal dataset." : "Nessun campione da eliminare.");
            RefreshCounts();
        }
        else
        {
            _sentence.RemoveLast();
            SentenceText.Text = _sentence.ToString();
        }
    }
    private void ClearAll()
    {
        _sentence.Clear();
        SentenceText.Text = "";
    }
    private void Speak()
    {
        var text = _sentence.ToSpeechText();
        if (text.Length == 0) return;
        _speech.SpeakAsync(text);
        SetStatus("Lettura: " + text);
    }
    private void RefreshCounts()
    {
        var c = _recorder!.CountByLabel();
        CountsText.Text = c.Count == 0
        ? "Nessun campione nel dataset."
        : "Campioni: " + string.Join(", ", c.OrderBy(k => k.Key).Select(k => $"{k.Key}={k.Value}")) +
        $"\nCartella: {_recorder.Directory}";
    }
    private void RecordMode_Changed(object sender, RoutedEventArgs e)
    {
        RecordPanel.Visibility = RecordingDataset ? Visibility.Visible : Visibility.Collapsed;
        if (RecordingDataset && _recorder != null) RefreshCounts();
    }
    private void SetStatus(string s) => StatusText.Text = s;
    private void Speak_Click(object sender, RoutedEventArgs e) => Speak();
    private void Undo_Click(object sender, RoutedEventArgs e) => UndoLast();
    private void Clear_Click(object sender, RoutedEventArgs e) => ClearAll();
    private void Reload_Click(object sender, RoutedEventArgs e) => LoadClassifier();
}