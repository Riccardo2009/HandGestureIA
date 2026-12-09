namespace HandGestureIA.Core;

/// <summary>Una mano rilevata: 21 landmark (x,y,z) in PIXEL dell'immagine originale.</summary>
public sealed class HandResult
{
    public float[] Landmarks { get; } = new float[Constants.ShapeDim];
    public bool IsRight { get; set; }
    public float Score { get; set; }
}

/// <summary>Vettore feature di un frame (132 float) con timestamp in ms.</summary>
public readonly record struct TimedFrame(double TMs, float[] Features);
