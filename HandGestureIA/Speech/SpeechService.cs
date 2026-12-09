using System.Runtime.Versioning;
using System.Speech.Synthesis;

namespace HandGestureIA.Speech;

/// <summary>TTS offline con System.Speech (SAPI5). Richiede una voce italiana installata in Windows.</summary>
[SupportedOSPlatform("windows")]
public sealed class SpeechService : IDisposable
{
    private readonly SpeechSynthesizer _synth = new();

    public bool HasItalianVoice { get; }
    public string VoiceName { get; } = "(predefinita)";

    public SpeechService()
    {
        var it = _synth.GetInstalledVoices()
            .FirstOrDefault(v => v.Enabled && v.VoiceInfo.Culture.TwoLetterISOLanguageName == "it");
        if (it != null)
        {
            _synth.SelectVoice(it.VoiceInfo.Name);
            VoiceName = it.VoiceInfo.Name;
            HasItalianVoice = true;
        }
        _synth.SetOutputToDefaultAudioDevice();
        _synth.Rate = 0;
    }

    public void SpeakAsync(string text)
    {
        _synth.SpeakAsyncCancelAll();
        _synth.SpeakAsync(text);
    }

    public void Dispose() => _synth.Dispose();
}
