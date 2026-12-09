namespace HandGestureIA.Core;

/// <summary>
/// Layout del vettore feature. NON cambiare questi valori dopo aver raccolto dati
/// senza rigenerare dataset e modello: devono coincidere con il notebook Colab.
///
/// Frame  = [ Mano SINISTRA (66) | Mano DESTRA (66) ]  = 132 float
/// Blocco = [ 21 landmark x (x,y,z) relativi al polso e divisi per la scala mano (63)
///            | wrist_x, wrist_y normalizzati 0..1 nell'immagine (2)
///            | flag presenza 0/1 (1) ]
/// Finestra = N frame x 132, row-major (frame 0 per primo) = 3960 float
/// </summary>
public static class Constants
{
    public const int WindowFrames = 30;                      // N
    public const int Landmarks = 21;
    public const int ShapeDim = Landmarks * 3;               // 63
    public const int HandDim = ShapeDim + 3;                 // 66
    public const int FrameDim = HandDim * 2;                 // 132
    public const int WindowDim = WindowFrames * FrameDim;    // 3960
    public const int LeftOffset = 0;
    public const int RightOffset = HandDim;
    public const int PresenceIdx = HandDim - 1;              // 65, dentro il blocco

    public const int MaxRecordMs = 4000;     // stop automatico se Spazio resta premuto troppo
    public const int MinValidFrames = 4;     // sotto questa soglia il segno viene scartato
    public const float MinConfidence = 0.60f;

    /// <summary>
    /// Se true inverte l'etichetta Left/Right restituita dal modello.
    /// Il modello assume una immagine "a specchio"; con frame NON specchiati la mano destra
    /// reale può risultare "Left". L'importante è restare coerenti tra raccolta dati e inferenza.
    /// </summary>
    public static bool SwapHandedness { get; set; } = false;

    /// <summary>Usato solo se il detector assegna la stessa etichetta a entrambe le mani nello stesso frame.</summary>
    public static bool LeftHandAppearsOnImageRight { get; set; } = true;
}
