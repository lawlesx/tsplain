"""Voice tests use stand-in audio and stand-in services: no microphone, model download or API key."""
import json
import sys
from types import SimpleNamespace

import pytest

from tsplain import cli, datasets, parser, runner
from tsplain.data import inspect
from tsplain.outline import Outline
from tsplain.voice import _http, spoken, stt, tts
from tsplain.voice.record import write_wav


@pytest.fixture
def clip():
    return write_wav(b"\x00\x00" * 1600)  # 0.1 s of silence


def outline(request="arima on infl", sample="us_macro_quarterly"):
    path = datasets.sample_path(sample)
    return Outline.create(request, path, parser.parse(request, inspect(path)))


# ---------------------------------------------------------------- understanding speech
@pytest.mark.parametrize("heard,edits", [
    ("Set the horizon to twelve.", [("horizon", "12")]),
    ("change p to 2 and set q to zero", [("p", "2"), ("q", "0")]),
    ("ninety percent interval", [("confidence", "90")]),
    ("make the confidence level ninety five point five percent", [("confidence", "95.5")]),
    ("eight quarters ahead", [("horizon", "8")]),
    ("set trend to constant", [("trend", "c")]),
    ("set series to inflation and unemployment", [("series", "infl,unemp")]),
    ("use a garch model", [("model", "garch")]),
])
def test_spoken_changes(heard, edits):
    cmd = spoken.interpret(heard, outline())
    assert cmd.kind == "set" and cmd.edits == edits


@pytest.mark.parametrize("heard,kind", [
    ("Run it.", "run"), ("okay go ahead", "run"), ("show the outline again", "show"), ("quit", "quit"),
    ("forecast unemployment with a VAR on inflation and unemployment", "request"), ("hello there", "unclear"),
])
def test_spoken_commands(heard, kind):
    assert spoken.interpret(heard, outline()).kind == kind


def test_seasonal_capital_letters_by_voice():
    cmd = spoken.interpret("set seasonal p to one", outline("sarima on co2", "co2_monthly"))
    assert cmd.edits == [("sp", "1")]


def test_mishearings_are_fixed():
    assert stt.fix_terms("forecast inflation with an a rima model") == "forecast inflation with an arima model"
    assert parser.detect_model(stt.fix_terms("fit a vec m on these"))[0] == "vecm"
    assert parser.detect_model(stt.fix_terms("gar ch volatility"))[0] == "garch"


def test_outline_and_result_are_spoken(tmp_path):
    o = outline("ARIMA(1,0,1) on infl for 4 quarters, 90% interval")
    text = spoken.outline_speech(o)
    assert "Order 1, 0, 1" in text and "Horizon 4 steps" in text and "90 percent" in text and "Say run" in text
    o.confirm()
    result = runner.run(o, out_dir=tmp_path / "r")
    said = spoken.result_speech(result)
    assert said.startswith("Done.") and "infl: next" in said and "between" in said


# ---------------------------------------------------------------- providers
def test_whisper_transcriber_uses_cache_folder_and_vocabulary(monkeypatch, clip, tsplain_home):
    seen = {}

    class FakeWhisper:
        def __init__(self, size, device, compute_type, download_root):
            seen.update(size=size, root=download_root)

        def transcribe(self, path, initial_prompt, language, vad_filter):
            seen["prompt"] = initial_prompt
            return [SimpleNamespace(text=" forecast infl with a rima (1,1,1)")], None

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=FakeWhisper))
    text = stt.WhisperTranscriber("small.en")(clip, columns=["infl", "tbilrate"])
    assert text == "forecast infl with arima (1,1,1)"
    assert seen["root"].startswith(str(tsplain_home)) and "models" in seen["root"]
    assert "ARIMA" in seen["prompt"] and "tbilrate" in seen["prompt"]


def test_elevenlabs_speech_to_text_request(monkeypatch, clip):
    sent = {}

    def fake_send(req, timeout):
        sent["url"], sent["headers"], sent["body"] = req.full_url, dict(req.headers), req.data
        return json.dumps({"text": "VAR with two lags on inflation"}).encode()

    monkeypatch.setattr(_http, "_send", fake_send)
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-key")
    monkeypatch.setenv("ELEVENLABS_KEYTERMS", "1")
    assert stt.default_stt() == "elevenlabs"
    text = stt.transcribe(clip, columns=["interest_rate"])
    assert text == "VAR with two lags on inflation"
    assert sent["url"] == "https://api.elevenlabs.io/v1/speech-to-text"
    assert sent["headers"]["Xi-api-key"] == "test-key"
    body = sent["body"].decode(errors="replace")
    assert 'name="model_id"' in body and "scribe_v2" in body and 'name="file"' in body
    assert body.count('name="keyterms"') > 5 and "interest rate" in body


def test_elevenlabs_needs_a_key(monkeypatch):
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ELEVENLABS_API_KEY"):
        stt.get_transcriber("elevenlabs")


def test_elevenlabs_voice_caches_audio(monkeypatch):
    calls = []

    def fake_send(req, timeout):
        calls.append((req.full_url, json.loads(req.data)))
        return b"ID3fake-mp3"

    monkeypatch.setattr(_http, "_send", fake_send)
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-key")
    voice = tts.get_voice()
    assert voice.name == "elevenlabs"
    assert voice.synthesize("Order 1, 1, 1.") == (b"ID3fake-mp3", "audio/mpeg")
    voice.synthesize("Order 1, 1, 1.")
    assert len(calls) == 1  # second time came from the cache
    assert "/v1/text-to-speech/" in calls[0][0] and calls[0][1]["model_id"] == "eleven_multilingual_v2"


def test_defaults_without_key(monkeypatch):
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    monkeypatch.delenv("TSPLAIN_STT", raising=False)
    monkeypatch.delenv("TSPLAIN_TTS", raising=False)
    assert stt.default_stt() == "whisper" and tts.default_tts() == "system"
    assert tts.get_voice("off").synthesize("x") == (b"", "audio/wav")


# ---------------------------------------------------------------- command line
class FakeTranscriber:
    def __init__(self, texts):
        self.texts = list(texts)

    def __call__(self, audio, columns=None):
        return self.texts.pop(0)


def test_ask_from_audio_file(monkeypatch, clip, tmp_path, capsys):
    monkeypatch.setattr(stt, "get_transcriber", lambda name=None: FakeTranscriber(["ARIMA one zero one on infl for four quarters"]))
    code = cli.main(["ask", "--audio", str(clip), "--data", "sample:us_macro_quarterly",
                     "--set", "p=1; d=0; q=1", "--yes", "--out", str(tmp_path / "o")])
    out = capsys.readouterr().out
    assert code == 0, out
    assert 'Heard: "ARIMA one zero one on infl for four quarters"' in out
    assert (tmp_path / "o" / "forecast.csv").exists()


def test_voice_edits_then_spoken_run_needs_enter(monkeypatch, clip, tmp_path, capsys):
    import tsplain.voice.record as record

    monkeypatch.setattr(record, "record_until_enter", lambda prompt="": clip)
    fake = FakeTranscriber(["set the horizon to three", "run it"])
    monkeypatch.setattr(stt, "get_transcriber", lambda name=None: fake)
    said = []
    monkeypatch.setattr(tts, "get_voice", lambda name=None: SimpleNamespace(name="fake", speak=said.append))
    keys = iter(["voice", "voice", "", "q"])  # two spoken commands, then Enter confirms the spoken run
    monkeypatch.setattr("builtins.input", lambda prompt="": next(keys))
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: True))
    code = cli.main(["ask", "ARIMA(1,0,0) on infl", "--data", "sample:us_macro_quarterly", "--speak",
                     "--out", str(tmp_path / "o")])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "set Forecast horizon (steps) = 3" in out and (tmp_path / "o" / "forecast.csv").exists()
    assert any("Horizon 3 steps" in s for s in said) and any(s.startswith("Done.") for s in said)


def test_spoken_run_can_be_cancelled(monkeypatch, clip, tmp_path, capsys):
    import tsplain.voice.record as record

    monkeypatch.setattr(record, "record_until_enter", lambda prompt="": clip)
    monkeypatch.setattr(stt, "get_transcriber", lambda name=None: FakeTranscriber(["run it"]))
    keys = iter(["v", "no", "q"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(keys))
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: True))
    cli.main(["ask", "ARIMA(1,0,0) on infl", "--data", "sample:us_macro_quarterly", "--out", str(tmp_path / "o")])
    assert "Not run." in capsys.readouterr().out and not (tmp_path / "o").exists()


def test_voice_status_command(capsys):
    assert cli.main(["voice"]) == 0
    assert "Speech to text" in capsys.readouterr().out
