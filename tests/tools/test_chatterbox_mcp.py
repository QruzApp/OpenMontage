"""Chatterbox's Claude connection: the installer's decisions and the MCP server."""

import importlib.util
import json
import time
from pathlib import Path

import pytest

from tools.audio.chatterbox_tts import ChatterboxTTS
from tools.base_tool import ToolResult

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---- Installer ----


@pytest.mark.parametrize(
    "gpu, windows, indexes",
    [
        ("NVIDIA GeForce RTX 4060 Laptop GPU", True, ["cu124", None]),
        ("NVIDIA GeForce RTX 4060 Laptop GPU", False, [None]),
        ("NVIDIA GeForce RTX 5070 Laptop GPU", True, [None, "cu128"]),
        ("NVIDIA RTX PRO 5000 Blackwell", True, [None, "cu128"]),
        ("NVIDIA RTX 5000 Ada Generation", True, ["cu124", None]),
        ("NVIDIA GeForce GTX 1650", True, ["cu124", None]),
        (None, True, [None]),
    ],
)
def test_pytorch_build_matches_gpu(gpu, windows, indexes):
    steps = load("setup_chatterbox").pip_steps(gpu, windows)
    assert [s[-1].rsplit("/", 1)[-1] if "--index-url" in s else None for s in steps] == indexes


def test_desktop_config_keeps_other_settings_and_a_backup(tmp_path):
    setup, config = load("setup_chatterbox"), tmp_path / "claude_desktop_config.json"
    before = {"theme": "dark", "mcpServers": {"other": {"command": "x"}}}
    config.write_text(json.dumps(before), encoding="utf-8")
    entry = {"command": "py", "args": ["s.py"]}
    setup.add_to_desktop(config, entry)
    setup.add_to_desktop(config, entry)  # running again must not replace the backup
    after = json.loads(config.read_text(encoding="utf-8"))
    assert after == {"theme": "dark", "mcpServers": {"other": {"command": "x"}, "chatterbox": entry}}
    backup = tmp_path / "claude_desktop_config.json.before-chatterbox"
    assert json.loads(backup.read_text(encoding="utf-8")) == before


def test_broken_desktop_config_is_left_alone(tmp_path):
    config = tmp_path / "claude_desktop_config.json"
    config.write_text("{ not json", encoding="utf-8")
    with pytest.raises(ValueError):
        load("setup_chatterbox").add_to_desktop(config, {})
    assert config.read_text(encoding="utf-8") == "{ not json"


# ---- Server ----


@pytest.fixture
def server(monkeypatch, tmp_path):
    pytest.importorskip("mcp.server.mcpserver")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("CHATTERBOX_VOICES_DIR", raising=False)
    module = load("chatterbox_mcp")
    monkeypatch.setattr(module, "WAIT_SECONDS", 0.05)
    return module


def test_slow_speech_becomes_a_job(server, monkeypatch, tmp_path):
    def slow(self, inputs):
        time.sleep(0.2)
        return ToolResult(success=True, data={"output": inputs["output_path"]})

    monkeypatch.setattr(ChatterboxTTS, "execute", slow)
    started = server.generate_speech("Hi", output_path="intro.mp3")
    assert started["status"] == "running"
    monkeypatch.setattr(server, "WAIT_SECONDS", 5)
    done = server.get_speech(started["job_id"])
    assert done["status"] == "done"
    assert done["output"] == str(tmp_path / "Chatterbox" / "intro.mp3")
    with pytest.raises(server.ToolError, match="No pending job"):
        server.get_speech(started["job_id"])


def test_failures_reach_the_user(server, monkeypatch):
    monkeypatch.setattr(
        ChatterboxTTS, "execute", lambda self, inputs: ToolResult(success=False, error="GPU is full")
    )
    with pytest.raises(server.ToolError, match="GPU is full"):
        server.generate_speech("Hi")
    with pytest.raises(server.ToolError, match="output_path"):
        server.generate_speech("Hi", output_path="notes.txt")


def test_list_voices_ignores_other_files(server, tmp_path):
    folder = tmp_path / ".chatterbox" / "voices"
    folder.mkdir(parents=True)
    for name in ("me.ar.wav", "me.en.m4a", "readme.txt"):
        (folder / name).touch()
    assert server.list_voices()["recordings"] == ["me.ar.wav", "me.en.m4a"]
