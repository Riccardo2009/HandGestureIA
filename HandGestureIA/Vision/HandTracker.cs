using System.Drawing;
using Emgu.CV;
using Emgu.CV.Structure;
using HandGestureIA.Core;

namespace HandGestureIA.Vision;

/// <summary>Pipeline a due stadi: palm detection -> hand landmarks. Restituisce fino a 2 mani.</summary>
public sealed class HandTracker : IDisposable
{
    private readonly PalmDetector _palm;
    private readonly HandLandmarker _landmarker;

    public float PalmScoreThreshold { get; set; } = 0.6f;
    public float LandmarkScoreThreshold { get; set; } = 0.6f;
    public int MaxHands { get; set; } = 2;

    public HandTracker(string palmModelPath, string handModelPath)
    {
        _palm = new PalmDetector(palmModelPath);
        _landmarker = new HandLandmarker(handModelPath);
    }

    public List<HandResult> Detect(Mat bgr)
    {
        // Si rilevano fino a MaxHands+1 palme: alcune possono essere falsi positivi scartati dal landmarker.
        var palms = _palm.Detect(bgr, PalmScoreThreshold, 0.3f, MaxHands + 1);

        var hands = new List<HandResult>();
        foreach (var p in palms)
        {
            var h = _landmarker.Run(bgr, p, LandmarkScoreThreshold);
            if (h != null) hands.Add(h);
        }

        // La stessa mano reale può uscire due volte: si tiene quella con score migliore.
        hands.Sort((a, b) => b.Score.CompareTo(a.Score));
        var kept = new List<HandResult>();
        foreach (var h in hands)
        {
            bool dup = kept.Any(k => WristDistance(k, h) < 0.5f * HandSize(k));
            if (!dup) kept.Add(h);
            if (kept.Count >= MaxHands) break;
        }
        return kept;
    }

    private static float HandSize(HandResult h)
    {
        float dx = h.Landmarks[27] - h.Landmarks[0], dy = h.Landmarks[28] - h.Landmarks[1];
        return MathF.Sqrt(dx * dx + dy * dy);
    }

    private static float WristDistance(HandResult a, HandResult b)
    {
        float dx = a.Landmarks[0] - b.Landmarks[0], dy = a.Landmarks[1] - b.Landmarks[1];
        return MathF.Sqrt(dx * dx + dy * dy);
    }

    private static readonly (int, int)[] Bones =
    {
        (0,1),(1,2),(2,3),(3,4), (0,5),(5,6),(6,7),(7,8), (5,9),(9,10),(10,11),(11,12),
        (9,13),(13,14),(14,15),(15,16), (13,17),(17,18),(18,19),(19,20), (0,17)
    };

    /// <summary>Disegna lo scheletro delle mani sul frame (verde = Destra, arancio = Sinistra, in BGR).</summary>
    public static void Draw(Mat img, IEnumerable<HandResult> hands)
    {
        foreach (var h in hands)
        {
            var color = h.IsRight ? new MCvScalar(0, 220, 0) : new MCvScalar(0, 140, 255);
            Point P(int i) => new((int)h.Landmarks[i * 3], (int)h.Landmarks[i * 3 + 1]);
            foreach (var (a, b) in Bones) CvInvoke.Line(img, P(a), P(b), color, 2);
            for (int i = 0; i < Constants.Landmarks; i++) CvInvoke.Circle(img, P(i), 3, new MCvScalar(255, 255, 255), -1);
        }
    }

    public void Dispose()
    {
        _palm.Dispose();
        _landmarker.Dispose();
    }
}
