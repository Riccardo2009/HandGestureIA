namespace HandGestureIA.Core;

public static class FeatureBuilder
{
    /// <summary>Costruisce il vettore di 132 float di un frame: slot fissi [Sinistra | Destra], zeri se la mano manca.</summary>
    public static float[] BuildFrame(IReadOnlyList<HandResult> hands, int imgW, int imgH)
    {
        var f = new float[Constants.FrameDim];
        HandResult? left = null, right = null;

        if (hands.Count == 1)
        {
            if (hands[0].IsRight) right = hands[0]; else left = hands[0];
        }
        else if (hands.Count >= 2)
        {
            var a = hands[0];
            var b = hands[1];
            if (a.IsRight != b.IsRight)
            {
                if (a.IsRight) { right = a; left = b; } else { left = a; right = b; }
            }
            else
            {
                // Stessa etichetta su entrambe: si decide con la posizione del polso (x in pixel).
                var leftmost = a.Landmarks[0] <= b.Landmarks[0] ? a : b;
                var rightmost = ReferenceEquals(leftmost, a) ? b : a;
                if (Constants.LeftHandAppearsOnImageRight) { left = rightmost; right = leftmost; }
                else { left = leftmost; right = rightmost; }
            }
        }

        if (left != null) FillHand(f, Constants.LeftOffset, left, imgW, imgH);
        if (right != null) FillHand(f, Constants.RightOffset, right, imgW, imgH);
        return f;
    }

    private static void FillHand(float[] f, int off, HandResult h, int imgW, int imgH)
    {
        var L = h.Landmarks;
        float x0 = L[0], y0 = L[1], z0 = L[2];

        // Scala = distanza polso -> base del medio (landmark 9) nel piano immagine:
        // rende i dati invarianti alla distanza dalla webcam.
        float dx = L[27] - x0, dy = L[28] - y0;
        float scale = MathF.Sqrt(dx * dx + dy * dy);
        if (scale < 1e-3f) scale = 1e-3f;

        for (int i = 0; i < Constants.Landmarks; i++)
        {
            f[off + i * 3 + 0] = (L[i * 3 + 0] - x0) / scale;
            f[off + i * 3 + 1] = (L[i * 3 + 1] - y0) / scale;
            f[off + i * 3 + 2] = (L[i * 3 + 2] - z0) / scale;
        }
        // Posizione assoluta del polso: serve per i segni con movimento nello spazio.
        f[off + Constants.ShapeDim + 0] = x0 / imgW;
        f[off + Constants.ShapeDim + 1] = y0 / imgH;
        f[off + Constants.PresenceIdx] = 1f;
    }
}
