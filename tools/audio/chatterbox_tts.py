"""Chatterbox local text-to-speech and voice cloning (Resemble AI).

Chatterbox pins exact torch/transformers versions, so it runs in its own
virtual environment through a subprocess worker instead of being imported here.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

from tools.base_tool import (
    BaseTool,
    Determinism,
    ExecutionMode,
    ResourceProfile,
    RetryPolicy,
    ToolResult,
    ToolRuntime,
    ToolStability,
    ToolStatus,
    ToolTier,
)

ENGLISH_MODEL = "chatterbox"
MULTILINGUAL_MODEL = "chatterbox-multilingual"
LANGUAGES = (
    "ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "it", "ja",
    "ko", "ms", "nl", "no", "pl", "pt", "ru", "sv", "sw", "tr", "zh",
)
REFERENCE_EXTENSIONS = (".wav", ".mp3", ".m4a", ".flac", ".ogg")

# Upstream stops at 1000 speech tokens (40 s) per call and silently drops the
# rest, so chunks must stay comfortably below that.
MAX_CHUNK_CHARS = 280
MIN_REFERENCE_SECONDS = 3.0
RECOMMENDED_REFERENCE_SECONDS = 10.0

_ARABIC = re.compile(r"[\u0600-\u06FF\u0750-\u077F]")
_LETTER = re.compile(r"[^\W\d_]")
_SENTENCE_END = re.compile(r"(?<=[.!?؟؛…])\s+|(?<=[。！？])\s*")
_CLAUSE_END = re.compile(r"(?<=[,،;:])\s+|(?<=[，、；])\s*")


def split_text(text: str, limit: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split text into chunks of at most ``limit`` chars at natural pauses."""

    def pieces(part: str, level: int) -> list[str]:
        if len(part) <= limit:
            return [part]
        if level == 3:
            return [part[i : i + limit] for i in range(0, len(part), limit)]
        splitter = (_SENTENCE_END, _CLAUSE_END, re.compile(r"\s+"))[level]
        merged: list[str] = []
        for piece in filter(None, splitter.split(part)):
            for sub in pieces(piece, level + 1):
                if merged and len(merged[-1]) + 1 + len(sub) <= limit:
                    merged[-1] += " " + sub
                else:
                    merged.append(sub)
        return merged

    chunks: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = " ".join(paragraph.split())
        if paragraph:
            chunks.extend(pieces(paragraph, 0))
    return chunks


def detect_language(text: str) -> str:
    """Arabic when most letters are Arabic script, otherwise English."""
    letters = len(_LETTER.findall(text))
    return "ar" if letters and len(_ARABIC.findall(text)) * 2 > letters else "en"


class ChatterboxTTS(BaseTool):
    name = "chatterbox_tts"
    version = "0.1.0"
    tier = ToolTier.VOICE
    capability = "tts"
    provider = "chatterbox"
    stability = ToolStability.EXPERIMENTAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.SEEDED
    runtime = ToolRuntime.LOCAL_GPU

    dependencies: list[str] = []  # lives in its own venv; see get_status()
    install_instructions = (
        "Install Chatterbox in its own virtual environment at ~/.chatterbox/venv "
        "(it pins torch and transformers versions that can break other tools):\n"
        "  python3.11 -m venv ~/.chatterbox/venv\n"
        '  ~/.chatterbox/venv/bin/python -m pip install chatterbox-tts "setuptools<81"\n'
        "Windows needs a CUDA build of PyTorch first; see the Chatterbox section "
        "of docs/PROVIDERS.md. To use another location, set CHATTERBOX_PYTHON to "
        "that environment's Python executable."
    )
    fallback = "piper_tts"
    fallback_tools = ["piper_tts"]
    agent_skills = ["chatterbox-tts", "text-to-speech"]

    capabilities = [
        "text_to_speech",
        "voice_cloning",
        "multilingual",
        "offline_generation",
    ]
    supports = {
        "voice_cloning": True,
        "multilingual": True,
        "offline": True,  # after the first run has downloaded the weights
        "native_audio": True,
        "ssml": False,
    }
    best_for = [
        "free local voice cloning from a short recording",
        "Arabic and English narration in the same cloned voice",
        "privacy-sensitive narration on a GPU machine",
    ]
    not_good_for = [
        "CPU-only machines with long scripts",
        "SSML or exact timing control",
        "output that must not carry an AI watermark",
    ]

    input_schema = {
        "type": "object",
        "required": ["text"],
        "properties": {
            "text": {"type": "string"},
            "language": {
                "type": "string",
                "enum": list(LANGUAGES),
                "description": "Defaults to language_code, else Arabic or English by script.",
            },
            "language_code": {
                "type": "string",
                "description": "Selector alias for language; a region suffix is ignored (ar-EG = ar).",
            },
            "voice": {
                "type": "string",
                "description": (
                    "Voice to clone: a path to a recording, or a name saved in the voices "
                    "folder (~/.chatterbox/voices, or CHATTERBOX_VOICES_DIR). A name prefers "
                    "<name>.<language>.wav over <name>.wav. Omit for the built-in voice."
                ),
            },
            "voice_id": {"type": "string", "description": "Alias for voice."},
            "model": {
                "type": "string",
                "enum": [ENGLISH_MODEL, MULTILINGUAL_MODEL],
                "description": (
                    "Defaults to 'chatterbox' for English and 'chatterbox-multilingual' "
                    "for every other language."
                ),
            },
            "model_id": {"type": "string", "description": "Alias for model."},
            "exaggeration": {
                "type": "number",
                "default": 0.5,
                "minimum": 0,
                "maximum": 2,
                "description": "Emotional intensity. About 0.7 is dramatic; higher speaks faster.",
            },
            "cfg_weight": {
                "type": "number",
                "default": 0.5,
                "minimum": 0,
                "maximum": 1,
                "description": (
                    "Lower is slower and more deliberate. Use 0 when the reference recording "
                    "is in a different language from the text, to reduce accent carry-over."
                ),
            },
            "temperature": {
                "type": "number",
                "default": 0.8,
                "exclusiveMinimum": 0,
                "maximum": 2,
            },
            "chunk_silence": {
                "type": "number",
                "default": 0.25,
                "minimum": 0,
                "description": "Seconds of silence between chunks of a long script.",
            },
            "seed": {"type": "integer"},
            "device": {
                "type": "string",
                "enum": ["auto", "cuda", "mps", "cpu"],
                "default": "auto",
            },
            "output_path": {
                "type": "string",
                "description": "WAV natively; any other extension is encoded with FFmpeg.",
            },
        },
    }

    # vram_mb is an estimate, not a measurement.
    resource_profile = ResourceProfile(
        cpu_cores=2, ram_mb=8000, vram_mb=6000, disk_mb=15000, network_required=False
    )
    retry_policy = RetryPolicy(max_retries=0)
    idempotency_key_fields = [
        "text", "language", "model", "voice", "exaggeration", "cfg_weight",
        "temperature", "chunk_silence", "seed", "device",
    ]
    side_effects = [
        "writes audio file to output_path",
        "downloads model weights from Hugging Face on first use",
    ]
    user_visible_verification = [
        "Listen for skipped or repeated words, and for likeness to the reference voice",
    ]

    # ---- Environment ----

    @staticmethod
    def _home() -> Path:
        return Path.home() / ".chatterbox"

    @classmethod
    def _voices_dir(cls) -> Path:
        configured = os.environ.get("CHATTERBOX_VOICES_DIR", "").strip()
        return Path(configured).expanduser() if configured else cls._home() / "voices"

    @classmethod
    def _find_python(cls) -> str | None:
        """Interpreter that has Chatterbox. Checks files only; never imports torch."""
        configured = os.environ.get("CHATTERBOX_PYTHON", "").strip()
        if configured:
            path = Path(configured).expanduser()
            return str(path) if path.is_file() else None
        venv = cls._home() / "venv"
        for python, packages in (
            (venv / "bin" / "python", "lib/python*/site-packages"),
            (venv / "Scripts" / "python.exe", "Lib/site-packages"),
        ):
            if python.is_file() and any(venv.glob(f"{packages}/chatterbox")):
                return str(python)
        if importlib.util.find_spec("chatterbox") is not None:
            return sys.executable
        return None

    def get_status(self) -> ToolStatus:
        return ToolStatus.AVAILABLE if self._find_python() else ToolStatus.UNAVAILABLE

    # ---- Input resolution ----

    @classmethod
    def _resolve_voice(cls, voice: str, language: str) -> Path:
        path = Path(voice).expanduser()
        if path.is_file():
            return path.resolve()
        folder = cls._voices_dir()
        if path.name == voice:  # a bare name, not a path
            for stem in (f"{voice}.{language}", voice):
                for ext in REFERENCE_EXTENSIONS:
                    if (folder / f"{stem}{ext}").is_file():
                        return (folder / f"{stem}{ext}").resolve()
        saved = sorted(
            p.name for p in folder.glob("*") if p.suffix.lower() in REFERENCE_EXTENSIONS
        )
        raise ValueError(
            f"No recording found for voice {voice!r} (language {language!r}). "
            f"Pass a file path, or save it in {folder}. "
            f"Saved recordings: {', '.join(saved) or 'none'}."
        )

    @classmethod
    def _resolve(cls, inputs: dict[str, Any]) -> dict[str, Any]:
        """Validate inputs and fill every default that affects the audio."""
        text = str(inputs.get("text") or "")
        if not text.strip():
            raise ValueError("text is empty.")

        code = inputs.get("language") or inputs.get("language_code")
        language = re.split(r"[-_]", code)[0].lower() if code else detect_language(text)
        if language not in LANGUAGES:
            raise ValueError(f"Unsupported language {code!r}. Supported: {', '.join(LANGUAGES)}.")

        model = inputs.get("model") or inputs.get("model_id")
        if not model:
            model = ENGLISH_MODEL if language == "en" else MULTILINGUAL_MODEL
        if model not in (ENGLISH_MODEL, MULTILINGUAL_MODEL):
            raise ValueError(
                f"Unknown model {model!r}. Use {ENGLISH_MODEL!r} or {MULTILINGUAL_MODEL!r}."
            )
        if model == ENGLISH_MODEL and language != "en":
            raise ValueError(
                f"{ENGLISH_MODEL!r} only speaks English; use {MULTILINGUAL_MODEL!r} for {language!r}."
            )

        voice = inputs.get("voice") or inputs.get("voice_id")
        resolved: dict[str, Any] = {
            "text": text,
            "language": language,
            "model": model,
            "voice": str(cls._resolve_voice(voice, language)) if voice else None,
            "seed": inputs.get("seed"),
            "device": inputs.get("device") or "auto",
        }
        for field in ("exaggeration", "cfg_weight", "temperature", "chunk_silence"):
            spec = cls.input_schema["properties"][field]
            value = inputs.get(field)
            value = float(spec["default"] if value is None else value)
            too_low = value < spec.get("minimum", value) or value <= spec.get(
                "exclusiveMinimum", value - 1
            )
            if too_low or value > spec.get("maximum", value):
                raise ValueError(f"{field}={value} is out of range.")
            resolved[field] = value
        return resolved

    def idempotency_key(self, inputs: dict[str, Any]) -> str:
        return super().idempotency_key(self._resolve(inputs))

    def cache_key(self, inputs: dict[str, Any]) -> str:
        # Resolving first turns a voice name into its file, which the base class
        # fingerprints by content: re-recording a voice invalidates the cache.
        return super().cache_key(
            {**self._resolve(inputs), "output_path": inputs.get("output_path")}
        )

    # ---- Execution ----

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        python = self._find_python()
        if not python:
            return ToolResult(
                success=False, error="Chatterbox not available. " + self.install_instructions
            )
        start = time.time()
        try:
            result = self._generate(python, inputs)
        except Exception as exc:
            return ToolResult(success=False, error=f"Chatterbox TTS failed: {exc}")
        result.duration_seconds = round(time.time() - start, 2)
        return result

    def _prepare_reference(self, source: str, target: Path) -> float:
        """Normalize any recording (phone m4a included) to WAV; return its length."""
        self.run_command(
            ["ffmpeg", "-y", "-v", "error", "-i", source, "-vn",
             "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(target)],
            timeout=120,
        )
        with wave.open(str(target), "rb") as wav:
            seconds = wav.getnframes() / wav.getframerate()
        if seconds < MIN_REFERENCE_SECONDS:
            raise ValueError(
                f"Reference recording is {seconds:.1f}s; record at least "
                f"{RECOMMENDED_REFERENCE_SECONDS:.0f}s of clean speech."
            )
        return seconds

    def _generate(self, python: str, inputs: dict[str, Any]) -> ToolResult:
        request = self._resolve(inputs)
        source_voice = request.pop("voice")
        chunks = split_text(request.pop("text"))
        output_path = Path(inputs.get("output_path") or "chatterbox_tts.wav")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        warnings: list[str] = []

        with tempfile.TemporaryDirectory(prefix="chatterbox_") as tmp_name:
            tmp = Path(tmp_name)
            rendered = tmp / "speech.wav"
            request.update(chunks=chunks, output=str(rendered), reference=None)
            if source_voice:
                reference = tmp / "reference.wav"
                seconds = self._prepare_reference(source_voice, reference)
                request["reference"] = str(reference)
                if seconds < RECOMMENDED_REFERENCE_SECONDS:
                    warnings.append(
                        f"Reference recording is only {seconds:.1f}s; about "
                        f"{RECOMMENDED_REFERENCE_SECONDS:.0f}s clones more faithfully."
                    )

            worker_result = self._run_worker(python, request, tmp)

            if output_path.suffix.lower() == ".wav":
                output_path.write_bytes(rendered.read_bytes())
            else:
                self.run_command(
                    ["ffmpeg", "-y", "-v", "error", "-i", str(rendered), str(output_path)],
                    timeout=300,
                )

        if worker_result["device"] == "cpu" and request["device"] == "auto":
            torch_version = worker_result["torch_version"]
            fix = (
                "check its driver"
                if "+cu" in torch_version
                else "install a CUDA build of PyTorch (docs/PROVIDERS.md, Chatterbox)"
            )
            warnings.append(
                f"Ran on CPU, which is very slow: PyTorch {torch_version} found no "
                f"usable GPU. If this machine has one, {fix}."
            )
        return ToolResult(
            success=True,
            data={
                "provider": self.provider,
                "model": request["model"],
                "language": request["language"],
                "voice": source_voice or "built-in",
                "voice_cloned": bool(source_voice),
                "chunks": len(chunks),
                "device": worker_result["device"],
                "sample_rate": worker_result["sample_rate"],
                "audio_duration_seconds": worker_result["audio_duration_seconds"],
                "format": output_path.suffix.lstrip(".").lower() or "wav",
                "watermarked": True,
                "warnings": warnings,
                "output": str(output_path),
            },
            artifacts=[str(output_path)],
            seed=request["seed"],
            model=request["model"],
        )

    @staticmethod
    def _run_worker(python: str, request: dict[str, Any], tmp: Path) -> dict[str, Any]:
        request_path, result_path = tmp / "request.json", tmp / "result.json"
        request_path.write_text(json.dumps(request), encoding="utf-8")
        proc = subprocess.run(
            # -I keeps this repository's modules off the worker's import path.
            [python, "-I", "-X", "utf8",
             str(Path(__file__).with_name("_chatterbox_worker.py")),
             str(request_path), str(result_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            # Generous: the first run also downloads several GB of weights.
            timeout=3600 + 300 * len(request["chunks"]),
        )
        if not result_path.is_file():
            raise RuntimeError(
                f"worker exited with code {proc.returncode}: {proc.stderr.strip()[-1500:]}"
            )
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if not result["ok"]:
            error = result["error"]
            if "out of memory" in error.lower():
                error += " Close other GPU programs, or retry with device='cpu' (slower)."
            raise RuntimeError(error)
        return result
