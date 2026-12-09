namespace HandGestureIA.Core;

/// <summary>
/// Porta una registrazione di durata qualsiasi (pressione tasto) a esattamente N frame,
/// per interpolazione lineare sui timestamp. Usata identica in raccolta dati e in inferenza.
/// </summary>
public static class TemporalResampler
{
    /// <returns>float[N * 132] oppure null se la registrazione è troppo corta / senza mani.</returns>
    public static float[]? Resample(IReadOnlyList<TimedFrame> input, int n = Constants.WindowFrames, int maxGap = 4)
    {
        var frames = TrimEmpty(input);
        if (frames.Count < Constants.MinValidFrames) return null;

        var feats = frames.Select(fr => (float[])fr.Features.Clone()).ToArray();
        var t = frames.Select(fr => fr.TMs).ToArray();
        FillShortGaps(feats, t, maxGap);

        var output = new float[n * Constants.FrameDim];
        double t0 = t[0], t1 = t[^1];
        if (t1 - t0 < 1e-6)
        {
            for (int k = 0; k < n; k++) Array.Copy(feats[0], 0, output, k * Constants.FrameDim, Constants.FrameDim);
            return output;
        }

        int seg = 0;
        for (int k = 0; k < n; k++)
        {
            double target = t0 + (t1 - t0) * k / (n - 1);
            while (seg < t.Length - 2 && target > t[seg + 1]) seg++;
            double span = t[seg + 1] - t[seg];
            float w = span < 1e-9 ? 0f : (float)Math.Clamp((target - t[seg]) / span, 0.0, 1.0);
            Blend(feats[seg], feats[seg + 1], w, output.AsSpan(k * Constants.FrameDim, Constants.FrameDim));
        }
        return output;
    }

    /// <summary>Per mano: interpola solo se presente in ENTRAMBI i frame, altrimenti prende il frame più vicino (niente "mani fantasma").</summary>
    private static void Blend(float[] a, float[] b, float w, Span<float> dst)
    {
        for (int hnd = 0; hnd < 2; hnd++)
        {
            int off = hnd * Constants.HandDim;
            bool pa = a[off + Constants.PresenceIdx] > 0.5f;
            bool pb = b[off + Constants.PresenceIdx] > 0.5f;
            if (pa && pb)
            {
                for (int j = 0; j < Constants.HandDim; j++)
                    dst[off + j] = a[off + j] + (b[off + j] - a[off + j]) * w;
            }
            else
            {
                var src = w < 0.5f ? a : b;
                for (int j = 0; j < Constants.HandDim; j++) dst[off + j] = src[off + j];
            }
        }
    }

    /// <summary>Toglie i frame iniziali/finali senza alcuna mano (tasto premuto prima di alzare la mano).</summary>
    private static List<TimedFrame> TrimEmpty(IReadOnlyList<TimedFrame> input)
    {
        static bool Any(float[] f) =>
            f[Constants.LeftOffset + Constants.PresenceIdx] > 0.5f ||
            f[Constants.RightOffset + Constants.PresenceIdx] > 0.5f;

        int s = 0, e = input.Count - 1;
        while (s <= e && !Any(input[s].Features)) s++;
        while (e >= s && !Any(input[e].Features)) e--;
        var list = new List<TimedFrame>();
        for (int i = s; i <= e; i++) list.Add(input[i]);
        return list;
    }

    /// <summary>Buchi brevi di detection (<= maxGap frame) tra due frame con mano presente vengono interpolati.</summary>
    private static void FillShortGaps(float[][] feats, double[] t, int maxGap)
    {
        int n = feats.Length;
        for (int hnd = 0; hnd < 2; hnd++)
        {
            int off = hnd * Constants.HandDim;
            int i = 0;
            while (i < n)
            {
                if (feats[i][off + Constants.PresenceIdx] > 0.5f) { i++; continue; }
                int start = i;
                while (i < n && feats[i][off + Constants.PresenceIdx] <= 0.5f) i++;
                int end = i;
                if (start == 0 || end == n || end - start > maxGap) continue;

                int l = start - 1, r = end;
                double den = t[r] - t[l];
                for (int k = start; k < end; k++)
                {
                    float w = den < 1e-9 ? 0f : (float)((t[k] - t[l]) / den);
                    for (int j = 0; j < Constants.HandDim; j++)
                        feats[k][off + j] = feats[l][off + j] + (feats[r][off + j] - feats[l][off + j]) * w;
                }
            }
        }
    }
}
