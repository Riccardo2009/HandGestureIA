using System.Runtime.InteropServices;
using Emgu.CV;
using Microsoft.ML.OnnxRuntime;

namespace HandGestureIA.Vision;

internal static class OnnxHelpers
{
    public static InferenceSession CreateSession(string path, int threads = 2)
    {
        if (!File.Exists(path))
            throw new FileNotFoundException($"Modello ONNX mancante: {path}");
        var opt = new SessionOptions
        {
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            IntraOpNumThreads = threads
        };
        return new InferenceSession(path, opt);
    }

    /// <summary>I modelli convertiti da TFLite sono tipicamente NHWC; lo leggiamo dai metadati invece di assumerlo.</summary>
    public static bool IsNchw(InferenceSession s)
    {
        var dims = s.InputMetadata.First().Value.Dimensions;
        return dims.Length == 4 && dims[1] == 3;
    }

    /// <summary>Mat BGR 8-bit continua -> tensore float RGB in [0,1], NHWC o NCHW.</summary>
    public static void FillTensor(Mat bgr, float[] dst, bool nchw)
    {
        int n = bgr.Cols * bgr.Rows;
        var bytes = new byte[n * 3];
        Marshal.Copy(bgr.DataPointer, bytes, 0, bytes.Length);
        const float k = 1f / 255f;
        if (nchw)
        {
            for (int i = 0; i < n; i++)
            {
                dst[i] = bytes[i * 3 + 2] * k;
                dst[n + i] = bytes[i * 3 + 1] * k;
                dst[2 * n + i] = bytes[i * 3] * k;
            }
        }
        else
        {
            for (int i = 0; i < n; i++)
            {
                dst[i * 3] = bytes[i * 3 + 2] * k;
                dst[i * 3 + 1] = bytes[i * 3 + 1] * k;
                dst[i * 3 + 2] = bytes[i * 3] * k;
            }
        }
    }

    public static float Sigmoid(float x) => 1f / (1f + MathF.Exp(-Math.Clamp(x, -80f, 80f)));
}
