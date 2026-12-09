using System.Text.Json;
using HandGestureIA.Core;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace HandGestureIA.Inference;

public sealed record Prediction(string Label, float Probability, (string Label, float Probability)[] Top);

/// <summary>
/// Classificatore dei segni (lettere statiche, lettere con movimento, parole): input [1, 30, 132], output logit.
/// Le etichette stanno in labels.json (array di stringhe nell'ordine degli indici di classe):
/// aggiungere una parola = riaddestrare su Colab e sostituire sign_model.onnx + labels.json.
/// </summary>
public sealed class SignClassifier : IDisposable
{
    private readonly InferenceSession _session;
    private readonly string _inputName;

    public IReadOnlyList<string> Labels { get; }

    public SignClassifier(string modelPath, string labelsPath)
    {
        Labels = JsonSerializer.Deserialize<string[]>(File.ReadAllText(labelsPath))
                 ?? throw new InvalidDataException("labels.json vuoto o non valido.");
        _session = new InferenceSession(modelPath);
        _inputName = _session.InputMetadata.Keys.First();

        var d = _session.InputMetadata[_inputName].Dimensions;
        if (d.Length != 3 || (d[1] > 0 && d[1] != Constants.WindowFrames) || (d[2] > 0 && d[2] != Constants.FrameDim))
            throw new InvalidDataException(
                $"Il modello attende input [{string.Join(",", d)}], l'app produce [1,{Constants.WindowFrames},{Constants.FrameDim}].");
    }

    public Prediction Predict(float[] window)
    {
        var tensor = new DenseTensor<float>(window, new[] { 1, Constants.WindowFrames, Constants.FrameDim });
        using var results = _session.Run(new[] { NamedOnnxValue.CreateFromTensor(_inputName, tensor) });
        var logits = results.First().AsTensor<float>().ToArray();
        if (logits.Length != Labels.Count)
            throw new InvalidDataException($"Il modello ha {logits.Length} classi ma labels.json ne ha {Labels.Count}.");

        var probs = Softmax(logits);
        var order = Enumerable.Range(0, probs.Length).OrderByDescending(i => probs[i]).Take(3).ToArray();
        var top = order.Select(i => (Labels[i], probs[i])).ToArray();
        return new Prediction(top[0].Item1, top[0].Item2, top);
    }

    private static float[] Softmax(float[] x)
    {
        float max = x.Max();
        var e = x.Select(v => MathF.Exp(v - max)).ToArray();
        float sum = e.Sum();
        return e.Select(v => v / sum).ToArray();
    }

    public void Dispose() => _session.Dispose();
}
