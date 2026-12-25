"""Chatterbox: isolated-venv discovery, input resolution, and worker protocol.

A fake `chatterbox`/`torch`/`perth` trio stands in for the real packages, but
the real worker script runs in a real subprocess.
"""

import subprocess
import sys
import wave
from pathlib import Path

import pytest

from tools.audio import chatterbox_tts as module
from tools.audio.chatterbox_tts import ChatterboxTTS, detect_language, split_text
from tools.base_tool import ToolStatus

ARABIC = "مرحباً بكم في هذا الفيديو. هل أنتم مستعدون؟ لنبدأ الآن."

FAKE_MODEL = '''
import json, os, numpy as np
class _Wav:
    def __init__(self, a): self.a = a
    def squeeze(self, _): return self
    def cpu(self): return self
    def numpy(self): return self.a
class _Model:
    sr = 24000
    @classmethod
    def from_pretrained(cls, device):
        print("noise on stdout")
        return cls()
    def prepare_conditionals(self, path, exaggeration):
        self._log(["prepare", os.path.isfile(path), exaggeration])
    def generate(self, text, **kw):
        if text.startswith("OOM"):
            raise RuntimeError("CUDA out of memory.")
        self._log(["generate", type(self).__name__, text, kw])
        return _Wav(np.full(24000, 0.1, dtype=np.float32))
    def _log(self, item):
        with open(os.environ["FAKE_LOG"], "a", encoding="utf-8") as f:
            f.write(json.dumps(item) + "\\n")
'''


@pytest.fixture
def home(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("CHATTERBOX_PYTHON", raising=False)
    monkeypatch.delenv("CHATTERBOX_VOICES_DIR", raising=False)
    monkeypatch.setattr(module.importlib.util, "find_spec", lambda name: None)
    (tmp_path / ".chatterbox" / "voices").mkdir(parents=True)
    return tmp_path


@pytest.fixture
def fake_worker(home, monkeypatch):
    """Run the real worker against fake packages; returns a reader for its calls."""
    import json

    pkgs = home / "pkgs"
    (pkgs / "chatterbox").mkdir(parents=True)
    (pkgs / "chatterbox" / "__init__.py").write_text(FAKE_MODEL)
    (pkgs / "chatterbox" / "tts.py").write_text(
        "from chatterbox import _Model\nclass ChatterboxTTS(_Model): pass\n"
    )
    (pkgs / "chatterbox" / "mtl_tts.py").write_text(
        "from chatterbox import _Model\nclass ChatterboxMultilingualTTS(_Model): pass\n"
    )
    (pkgs / "perth.py").write_text("PerthImplicitWatermarker = object\n")
    (pkgs / "torch.py").write_text(
        "__version__ = '2.6.0+cpu'\n"
        "class cuda:\n    is_available = staticmethod(lambda: False)\n"
        "class backends: pass\n"
        "def manual_seed(s): pass\n"
    )
    log = home / "log.jsonl"
    monkeypatch.setenv("CHATTERBOX_PYTHON", sys.executable)
    monkeypatch.setenv("FAKE_LOG", str(log))
    real_run = subprocess.run

    def run(cmd, **kwargs):
        if "-I" in cmd:  # -I ignores PYTHONPATH, so inject the fakes via -c
            script, *rest = cmd[cmd.index("utf8") + 1 :]
            boot = (
                f"import sys, runpy; sys.path.insert(0, {str(pkgs)!r}); "
                f"sys.argv = {[script, *rest]!r}; runpy.run_path({script!r}, run_name='__main__')"
            )
            cmd = [cmd[0], "-I", "-X", "utf8", "-c", boot]
        return real_run(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "run", run)
    return lambda: [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


def record(path: Path, seconds: float = 12) -> Path:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x01" * int(16000 * seconds))
    return path


# ---- Discovery ----


def test_unavailable_without_install(home):
    assert ChatterboxTTS().get_status() == ToolStatus.UNAVAILABLE
    result = ChatterboxTTS().execute({"text": "Hi"})
    assert not result.success and "pip install" in result.error


@pytest.mark.parametrize(
    "python, packages",
    [
        ("bin/python", "lib/python3.11/site-packages"),
        ("Scripts/python.exe", "Lib/site-packages"),
    ],
)
def test_default_venv_is_found_only_once_chatterbox_is_in_it(home, python, packages):
    venv = home / ".chatterbox" / "venv"
    (venv / python).parent.mkdir(parents=True)
    (venv / python).touch()
    assert ChatterboxTTS().get_status() == ToolStatus.UNAVAILABLE
    (venv / packages / "chatterbox").mkdir(parents=True)
    assert ChatterboxTTS._find_python() == str(venv / python)


def test_bad_configured_python_is_unavailable(home, monkeypatch):
    monkeypatch.setenv("CHATTERBOX_PYTHON", str(home / "missing"))
    assert ChatterboxTTS().get_status() == ToolStatus.UNAVAILABLE


# ---- Text ----


@pytest.mark.parametrize(
    "text, expected",
    [(ARABIC, "ar"), ("Hello there", "en"), ("نستخدم Remotion في هذا المشروع", "ar"), ("123", "en")],
)
def test_detect_language(text, expected):
    assert detect_language(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "One short line.",
        "This costs 3.14 dollars, roughly. " * 40,
        ARABIC * 1 + " " + "هذه جملة عربية طويلة، وفيها فواصل كثيرة؛ ثم تنتهي هنا. " * 30,
        "word " * 300,
        "这是一个句子。" * 100,
    ],
)
def test_split_text_loses_nothing_and_respects_limit(text):
    chunks = split_text(text)
    assert all(0 < len(chunk) <= module.MAX_CHUNK_CHARS for chunk in chunks)
    assert "".join("".join(chunks).split()) == "".join(text.split())


def test_split_text_keeps_decimals_and_breaks_at_arabic_question_mark():
    assert split_text("Pi is 3.14 today. Yes it is.", limit=20) == ["Pi is 3.14 today.", "Yes it is."]
    assert split_text("هل أنتم مستعدون؟ لنبدأ الآن.", limit=20) == ["هل أنتم مستعدون؟", "لنبدأ الآن."]


# ---- Input resolution ----


def test_language_routes_model(home):
    resolve = ChatterboxTTS._resolve
    assert resolve({"text": "Hello"})["model"] == "chatterbox"
    assert resolve({"text": ARABIC})["model"] == "chatterbox-multilingual"
    assert resolve({"text": "x", "language_code": "ar-EG"})["language"] == "ar"
    assert resolve({"text": "Hi", "model": "chatterbox-multilingual"})["language"] == "en"


@pytest.mark.parametrize(
    "inputs, message",
    [
        ({"text": "  "}, "empty"),
        ({"text": "x", "language": "xx"}, "Unsupported language"),
        ({"text": ARABIC, "model": "chatterbox"}, "only speaks English"),
        ({"text": "x", "model": "eleven_v3"}, "Unknown model"),
        ({"text": "x", "voice": "nobody"}, "No recording found"),
        ({"text": "x", "voice": "../secret"}, "No recording found"),
        ({"text": "x", "cfg_weight": 3}, "out of range"),
        ({"text": "x", "temperature": 0}, "out of range"),
    ],
)
def test_invalid_inputs(home, inputs, message):
    with pytest.raises(ValueError, match=message):
        ChatterboxTTS._resolve(inputs)


def test_saved_voice_prefers_matching_language(home):
    voices = home / ".chatterbox" / "voices"
    record(voices / "me.wav")
    record(voices / "me.ar.wav")
    assert Path(ChatterboxTTS._resolve({"text": ARABIC, "voice": "me"})["voice"]).name == "me.ar.wav"
    assert Path(ChatterboxTTS._resolve({"text": "Hi", "voice_id": "me"})["voice"]).name == "me.wav"


def test_cache_key_tracks_recording_content_and_defaults(home):
    clip = record(home / ".chatterbox" / "voices" / "me.wav")
    tool, inputs = ChatterboxTTS(), {"text": "Hi", "voice": "me", "output_path": "a.wav"}
    before = tool.cache_key(inputs)
    assert tool.cache_key({**inputs, "cfg_weight": 0.5, "language": "en"}) == before
    record(clip, seconds=11)
    assert tool.cache_key(inputs) != before


# ---- Worker ----


def test_cloned_arabic_narration(fake_worker, home):
    clip = record(home / "me.wav")
    out = home / "out" / "narration.wav"
    result = ChatterboxTTS().execute(
        {"text": ARABIC * 20, "voice": str(clip), "exaggeration": 0.7, "output_path": str(out)}
    )
    assert result.success, result.error
    calls = fake_worker()
    generated = [c for c in calls if c[0] == "generate"]
    assert calls[0] == ["prepare", True, 0.7]
    assert sum(c[0] == "prepare" for c in calls) == 1
    assert len(generated) == result.data["chunks"] > 1
    assert {c[1] for c in generated} == {"ChatterboxMultilingualTTS"}
    assert all(c[3]["language_id"] == "ar" for c in generated)
    with wave.open(str(out)) as wav:
        seconds = wav.getnframes() / wav.getframerate()
    n = result.data["chunks"]
    assert seconds == pytest.approx(n + 0.25 * (n - 1), abs=0.01)
    assert result.data["voice_cloned"] and "Ran on CPU" in result.data["warnings"][0]


def test_english_zero_cfg_is_never_sent_as_zero(fake_worker, home):
    result = ChatterboxTTS().execute(
        {"text": "Hello.", "cfg_weight": 0, "output_path": str(home / "o.mp3")}
    )
    assert result.success, result.error
    (_, model, _, options), = fake_worker()
    assert model == "ChatterboxTTS" and 0 < options["cfg_weight"] < 1e-3
    assert "language_id" not in options
    assert (home / "o.mp3").read_bytes()[:4] != b"RIFF"


def test_worker_failures_are_reported(fake_worker, home):
    out = str(home / "o.wav")
    oom = ChatterboxTTS().execute({"text": "OOM", "output_path": out})
    assert not oom.success and "device='cpu'" in oom.error
    no_gpu = ChatterboxTTS().execute({"text": "Hi", "device": "cuda", "output_path": out})
    assert not no_gpu.success and "CUDA build" in no_gpu.error
    assert not Path(out).exists()


def test_short_reference_is_rejected(fake_worker, home):
    result = ChatterboxTTS().execute(
        {"text": "Hi", "voice": str(record(home / "s.wav", 1)), "output_path": str(home / "o.wav")}
    )
    assert not result.success and "1.0s" in result.error
