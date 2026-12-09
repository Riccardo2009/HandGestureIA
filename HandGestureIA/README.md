# HandGestureIA – riconoscimento LIS offline (C# / .NET 8 / WPF)

## 1. Architettura end-to-end

```
┌───────────────────────── APP WINDOWS (C#, 100% offline) ─────────────────────────┐
│ Webcam ─(Emgu CV)─▶ HandTracker ─▶ ≤ 2 mani × 21 landmark (pixel)                │
│        palm detection 192² → ROI ruotata → hand landmark 224²  (ONNX Runtime)    │
│                         │                                                        │
│            FeatureBuilder: slot fissi Sinistra|Destra, normalizzazione al polso  │
│                         │  → 132 float per frame                                 │
│     SPAZIO premuto: i frame vengono accumulati con timestamp (ms)                │
│                         │  rilascio                                              │
│            TemporalResampler: qualsiasi durata → esattamente 30 frame            │
│                         │  → finestra 30 × 132 (3960 float)                      │
│        ┌────────────────┴──────────────────┐                                     │
│  REGISTRAZIONE DATASET               RICONOSCIMENTO                              │
│  DatasetRecorder                     SignClassifier (sign_model.onnx, ORT)       │
│   · features.csv (30×132)             softmax, soglia 0.60 → "non riconosciuto"  │
│   · sequences.jsonl (pre-resample)         │                                     │
│                                      SentenceBuilder (lettere → parole)          │
│                                           │  Invio                               │
│                                      SpeechService (System.Speech, voce it-IT)   │
└──────────────────────────────────────────────────────────────────────────────────┘
        │ features.csv                                   ▲ sign_model.onnx + labels.json
        ▼                                                │
┌──────────────── GOOGLE COLAB (colab/train_sign_model.ipynb) ────────────────────┐
│ carica CSV → split per sessione → augmentation → Conv1D+BiGRU → ONNX (opset 17) │
│ verifica di parità PyTorch ↔ ONNX Runtime → download modello + labels.json       │
└──────────────────────────────────────────────────────────────────────────────────┘
```

Scelte principali:
- **ONNX Runtime diretto, senza ML.NET.** `Microsoft.ML` / `Microsoft.ML.OnnxTransformer` non servono: aggiungono peso e un secondo riferimento a ONNX Runtime senza dare nulla in più per un singolo tensore in ingresso.
- **Un solo classificatore** per lettere statiche, lettere con movimento e parole: tutte sono finestre 30×132. Una lettera statica è semplicemente una finestra quasi costante.
- **Vocabolario scalabile**: le classi stanno in `labels.json`, non nel codice.
- **Zero skew train/inferenza**: il CSV contiene esattamente il tensore prodotto dal C# (stessa normalizzazione e stesso resampling).

## 2. Vettore dati (Core/Constants.cs)

| Livello | Dimensione | Contenuto |
|---|---|---|
| Finestra | 30 × 132 = 3960 | frame 0 per primo, row-major |
| Frame | 132 | `[ Mano SINISTRA (66) \| Mano DESTRA (66) ]` |
| Blocco mano | 66 | 63 forma + 2 posizione + 1 presenza |

Blocco mano (indici 0..65):
- `0..62` – 21 landmark × (x, y, z), **relativi al polso** e **divisi per la scala della mano** (distanza polso → base del medio, landmark 9, nel piano immagine). Il polso è sempre (0,0,0). Invariante a posizione nello schermo e distanza dalla webcam.
- `63..64` – x, y del polso normalizzati 0..1 nell'immagine. **Aggiunta rispetto alla richiesta**: con la sola normalizzazione al polso la traiettoria della mano nello spazio sparisce, e i segni/lettere *con movimento* diventerebbero indistinguibili. Se vuoi invarianza alla posizione, sottrai la media nel notebook/modello, non nel C#.
- `65` – flag di presenza (1 = mano rilevata). Distingue "mano assente" da una mano reale.

**Slot fissi**: la mano assente è riempita con zeri. Lo slot si decide con l'etichetta *Handedness* del modello; se in un frame entrambe le mani hanno la stessa etichetta (succede) si usa la posizione x del polso (`Constants.LeftHandAppearsOnImageRight`).

**Resampling** (`TemporalResampler`): interpolazione lineare sui **timestamp**, quindi robusta anche se gli fps oscillano.
1. scarta i frame iniziali/finali senza mani (tasto premuto prima di alzare la mano);
2. riempie per interpolazione i buchi di detection ≤ 4 frame;
3. per ogni mano interpola solo se è presente in *entrambi* i frame adiacenti, altrimenti prende il frame più vicino (niente "mani a metà");
4. campiona esattamente N = 30 punti equispaziati tra primo e ultimo frame.
Meno di 4 frame utili → campione scartato.

## 3. Setup

**Pacchetti NuGet** (già nel `.csproj`):

| Pacchetto | Versione | Uso |
|---|---|---|
| Emgu.CV | 4.12.0.5764 | webcam, warpAffine, disegno |
| Emgu.CV.runtime.windows | 4.12.0.5764 | DLL native OpenCV (x64) |
| Microsoft.ML.OnnxRuntime | 1.27.1 | palm detector, hand landmark, classificatore |
| System.Speech | 8.0.0 | TTS (in .NET 8 non fa parte del runtime) |

Se un restore fallisce, prova `dotnet add package <nome>` senza versione per prendere l'ultima disponibile.

**Modelli mani** (da scaricare una volta, poi tutto offline): vedi `Models/README.txt`.

**Voce italiana**: `System.Speech` vede solo le voci SAPI5 installate. Controlla in Impostazioni → Ora e lingua → Voce. L'app avvisa se non ne trova una italiana.

**Build**: Visual Studio 2022, piattaforma **x64**, `dotnet build -c Release`.

## 4. Workflow

1. **Registra**: spunta *Modalità registrazione*, scrivi l'etichetta (`A`, `B`… oppure `ciao`), tieni premuto SPAZIO durante il segno, rilascia. Backspace annulla l'ultimo campione.
2. **Addestra**: apri `colab/train_sign_model.ipynb` su Colab, carica `Documenti\HandGestureIA\Data\features.csv`, esegui tutte le celle.
3. **Distribuisci**: copia `sign_model.onnx` e `labels.json` in `Models/`, ricompila (o sovrascrivili in bin e premi *Ricarica modello*).
4. **Nuova parola**: registra nuovi campioni con la nuova etichetta → riaddestra → sostituisci i due file. Nessuna modifica al codice.

Etichette: lettere = 1 carattere maiuscolo; parole = testo minuscolo. Lettere consecutive si fondono (`C I A O` → "CIAO").

Per un buon dataset: almeno 30–50 campioni per classe, in più sessioni, variando distanza, angolo e luce; idealmente più persone. Cambia il nome della sessione quando cambi condizioni: il notebook valida per sessione.

## 5. Da verificare al primo avvio (non ho potuto compilare né eseguire i modelli)

- Il codice C# è stato scritto senza poterlo compilare. La matematica di ritaglio/rotazione/rimappatura, le 2016 anchor e l'algoritmo di resampling sono stati collaudati in Python/OpenCV; il resto è da compilare e provare.
- **I/O dei modelli ONNX**: il codice assume palm detector con input [0,1] e output di forma [1,2016,18] + [1,2016,1], hand landmark con output nell'ordine landmark(63), presenza(1), handedness(1), world(63), input [0,1]. Layout NHWC/NCHW letto dai metadati. Se il tracking non funziona, confronta con `mp_palmdet.py` e `mp_handpose.py` in OpenCV Zoo (normalizzazione ed ordine output).
- **Handedness**: con frame non specchiati la mano destra reale può essere etichettata "Left". Alza la mano destra e guarda il colore dello scheletro (verde = Destra). Se è invertito imposta `Constants.SwapHandedness = true` **prima** di registrare i dati, e non cambiarlo dopo.
- **Prestazioni**: palm detection a ogni frame + un landmark per mano; misura gli fps. Ottimizzazione futura: usare i landmark del frame precedente per calcolare la ROI ed eseguire il palm detector solo se si perde la mano.
- Il notebook (PyTorch) non è stato eseguito qui.

## 6. Dataset esterni

- **SignIT** (Univ. Catania, 2025): 94 segni LIS in 5 categorie (animali, cibo, colori, emozioni, famiglia), 644 video segmentati, con keypoint 2D (21 per mano). **Non contiene l'alfabeto.** Sito: https://fpv-iplab.github.io/SignIT/ . Controlla licenza/condizioni d'uso e se l'ordine dei 21 punti coincide con quello di MediaPipe prima di mescolarlo ai tuoi dati; andrebbe convertito con la stessa normalizzazione e lo stesso resampling del C#.
- **LIS Corpus** (corpus linguistico, video, non pensato per classificazione di segni isolati).
- Su Kaggle non ho trovato un dataset LIS (alfabeto o parole) con landmark: probabilmente conviene registrare il proprio.
