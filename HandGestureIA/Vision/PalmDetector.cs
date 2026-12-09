using Emgu.CV;
using System.Drawing;
using Emgu.CV.CvEnum;
using Emgu.CV.Structure;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace HandGestureIA.Vision;

/// <summary>Palma rilevata, in pixel dell'immagine originale. Kp = 7 keypoint (0 = polso, 2 = base del medio).</summary>
public readonly record struct Palm(float Score, float Cx, float Cy, float W, float H, PointF[] Kp);

/// <summary>
/// MediaPipe palm detection (ONNX, input 192x192, 2016 anchor SSD, output box+7 keypoint).
/// </summary>
internal sealed class PalmDetector : IDisposable
{
    private const int S = 192;
    private const int RegStride = 18;                 // 4 box + 7 keypoint * 2
    private readonly InferenceSession _session;
    private readonly string _inputName;
    private readonly bool _nchw;
    private readonly float[] _input = new float[S * S * 3];
    private readonly (float X, float Y)[] _anchors = BuildAnchors();

    public PalmDetector(string modelPath)
    {
        _session = OnnxHelpers.CreateSession(modelPath);
        _inputName = _session.InputMetadata.Keys.First();
        _nchw = OnnxHelpers.IsNchw(_session);
    }

    public List<Palm> Detect(Mat bgr, float scoreThr, float nmsThr, int maxPalms)
    {
        // Letterbox (mantiene le proporzioni) con una sola warpAffine src->dst.
        float scale = S / (float)Math.Max(bgr.Cols, bgr.Rows);
        float padL = (S - bgr.Cols * scale) / 2f;
        float padT = (S - bgr.Rows * scale) / 2f;

        using var m = new Mat(2, 3, Emgu.CV.CvEnum.DepthType.Cv64F, 1);
        m.SetTo(new double[] {
    scale, 0,     padL,
    0,     scale, padT
});

        using var dst = new Mat();
        CvInvoke.WarpAffine(bgr, dst, m, new Size(S, S), Inter.Linear, Warp.Default,
                            BorderType.Constant, new MCvScalar(0, 0, 0));

        OnnxHelpers.FillTensor(dst, _input, _nchw);
        var dims = _nchw ? new[] { 1, 3, S, S } : new[] { 1, S, S, 3 };
        var tensor = new DenseTensor<float>(_input, dims);

        float[]? reg = null, sc = null;
        using (var results = _session.Run(new[] { NamedOnnxValue.CreateFromTensor(_inputName, tensor) }))
        {
            foreach (var r in results)
            {
                var t = r.AsTensor<float>();
                int last = t.Dimensions[t.Dimensions.Length - 1];
                if (last == RegStride) reg = t.ToArray();
                else if (last == 1) sc = t.ToArray();
            }
        }
        if (reg == null || sc == null || sc.Length != _anchors.Length)
            throw new InvalidOperationException("Output del palm detector inattesi (attesi [1,2016,18] e [1,2016,1]).");

        var cands = new List<Palm>();
        for (int i = 0; i < _anchors.Length; i++)
        {
            float p = OnnxHelpers.Sigmoid(sc[i]);
            if (p < scoreThr) continue;

            int o = i * RegStride;
            var (ax, ay) = _anchors[i];
            float cx = reg[o] / S + ax, cy = reg[o + 1] / S + ay;
            float w = reg[o + 2] / S, h = reg[o + 3] / S;

            var kp = new PointF[7];
            for (int k = 0; k < 7; k++)
            {
                float nx = reg[o + 4 + 2 * k] / S + ax;
                float ny = reg[o + 5 + 2 * k] / S + ay;
                kp[k] = new PointF((nx * S - padL) / scale, (ny * S - padT) / scale);
            }
            cands.Add(new Palm(p, (cx * S - padL) / scale, (cy * S - padT) / scale, w * S / scale, h * S / scale, kp));
        }

        cands.Sort((a, b) => b.Score.CompareTo(a.Score));
        var keep = new List<Palm>();
        foreach (var c in cands)
        {
            bool suppressed = false;
            foreach (var k in keep)
                if (IoU(c, k) > nmsThr) { suppressed = true; break; }
            if (suppressed) continue;
            keep.Add(c);
            if (keep.Count >= maxPalms) break;
        }
        return keep;
    }

    private static float IoU(in Palm a, in Palm b)
    {
        float ax1 = a.Cx - a.W / 2, ay1 = a.Cy - a.H / 2, ax2 = a.Cx + a.W / 2, ay2 = a.Cy + a.H / 2;
        float bx1 = b.Cx - b.W / 2, by1 = b.Cy - b.H / 2, bx2 = b.Cx + b.W / 2, by2 = b.Cy + b.H / 2;
        float iw = Math.Max(0, Math.Min(ax2, bx2) - Math.Max(ax1, bx1));
        float ih = Math.Max(0, Math.Min(ay2, by2) - Math.Max(ay1, by1));
        float inter = iw * ih;
        float union = a.W * a.H + b.W * b.H - inter;
        return union <= 0 ? 0 : inter / union;
    }

    /// <summary>Anchor SSD di MediaPipe per il palm detector (192x192): 24x24x2 + 12x12x6 = 2016 centri normalizzati.</summary>
    private static (float X, float Y)[] BuildAnchors()
    {
        var list = new List<(float, float)>(2016);
        foreach (var (grid, perCell) in new[] { (24, 2), (12, 6) })
            for (int y = 0; y < grid; y++)
                for (int x = 0; x < grid; x++)
                    for (int a = 0; a < perCell; a++)
                        list.Add(((x + 0.5f) / grid, (y + 0.5f) / grid));
        return list.ToArray();
    }

    public void Dispose() => _session.Dispose();
}
