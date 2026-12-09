using Emgu.CV;
using System.Drawing;
using Emgu.CV.CvEnum;
using Emgu.CV.Structure;
using HandGestureIA.Core;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace HandGestureIA.Vision;

/// <summary>
/// MediaPipe hand landmark (ONNX, input 224x224): ritaglia e ruota la ROI della mano (dita verso l'alto),
/// esegue il modello e rimappa i 21 landmark nelle coordinate pixel dell'immagine originale.
/// </summary>
internal sealed class HandLandmarker : IDisposable
{
    private const int S = 224;
    private readonly InferenceSession _session;
    private readonly string _inputName;
    private readonly bool _nchw;
    private readonly float[] _input = new float[S * S * 3];

    public HandLandmarker(string modelPath)
    {
        _session = OnnxHelpers.CreateSession(modelPath);
        _inputName = _session.InputMetadata.Keys.First();
        _nchw = OnnxHelpers.IsNchw(_session);
    }

    public HandResult? Run(Mat bgr, in Palm palm, float minScore)
    {
        // Rotazione: il vettore polso -> base del medio deve puntare verso l'alto nel ritaglio.
        var p0 = palm.Kp[0];
        var p2 = palm.Kp[2];
        double theta = Math.Atan2(p2.Y - p0.Y, p2.X - p0.X);
        double phi = theta + Math.PI / 2.0;
        double c = Math.Cos(phi), sn = Math.Sin(phi);

        // ROI come in MediaPipe: centro spostato di 0.5*H verso le dita, lato = 2.6 x lato lungo del box.
        double cx = palm.Cx + 0.5 * palm.H * sn;
        double cy = palm.Cy - 0.5 * palm.H * c;
        double roi = 2.6 * Math.Max(palm.W, palm.H);
        double s = roi / S;

        // Matrice dst(ritaglio) -> src(immagine), da usare con Warp.InverseMap.
        using var a = new Mat(2, 3, Emgu.CV.CvEnum.DepthType.Cv64F, 1);
        a.SetTo(new double[] {
    s * c, -s * sn, cx - s * (S / 2.0) * (c - sn),
    s * sn, s * c,  cy - s * (S / 2.0) * (sn + c)
});



        using var crop = new Mat();
        CvInvoke.WarpAffine(bgr, crop, a, new Size(S, S), Inter.Linear, Warp.InverseMap,
                            BorderType.Constant, new MCvScalar(0, 0, 0));

        OnnxHelpers.FillTensor(crop, _input, _nchw);
        var dims = _nchw ? new[] { 1, 3, S, S } : new[] { 1, S, S, 3 };
        var tensor = new DenseTensor<float>(_input, dims);

        float[]? lm = null;
        var scalars = new List<float>();
        using (var results = _session.Run(new[] { NamedOnnxValue.CreateFromTensor(_inputName, tensor) }))
        {
            // Ordine atteso (come in opencv_zoo): landmark[63], presenza[1], handedness[1], world[63].
            foreach (var r in results)
            {
                var arr = r.AsTensor<float>().ToArray();
                if (arr.Length == 63 && lm == null) lm = arr;
                else if (arr.Length == 1) scalars.Add(arr[0]);
            }
        }
        if (lm == null || scalars.Count < 2)
            throw new InvalidOperationException("Output del hand landmark inattesi (attesi 63, 1, 1, 63 float).");

        float conf = Prob(scalars[0]);
        float handed = Prob(scalars[1]);
        if (conf < minScore) return null;

        var hand = new HandResult
        {
            Score = conf,
            IsRight = (handed > 0.5f) ^ Constants.SwapHandedness
        };
        for (int i = 0; i < Constants.Landmarks; i++)
        {
            double lx = lm[i * 3] - S / 2.0;
            double ly = lm[i * 3 + 1] - S / 2.0;
            hand.Landmarks[i * 3] = (float)(cx + s * (c * lx - sn * ly));
            hand.Landmarks[i * 3 + 1] = (float)(cy + s * (sn * lx + c * ly));
            hand.Landmarks[i * 3 + 2] = (float)(lm[i * 3 + 2] * s);
        }
        return hand;
    }

    /// <summary>Alcune conversioni emettono già probabilità, altre logit: se fuori da [0,1] si applica la sigmoide.</summary>
    private static float Prob(float v) => (v >= 0f && v <= 1f) ? v : OnnxHelpers.Sigmoid(v);

    public void Dispose() => _session.Dispose();
}
