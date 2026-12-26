"""Local MCP server that gives Claude a Chatterbox voice in every project.

Runs over stdio on the machine with the GPU, inside Chatterbox's own virtual
environment. Install and register it with scripts/setup_chatterbox.py.
"""

from __future__ import annotations

import sys
import uuid
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from tools.audio.chatterbox_tts import REFERENCE_EXTENSIONS, ChatterboxTTS
from tools.base_tool import ToolResult

# Some clients abandon a tool call after a few minutes, and the first run also
# downloads the model, so long work is handed back as a job to poll.
WAIT_SECONDS = 45
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}

server = MCPServer(
    "chatterbox",
    instructions=(
        "Local text-to-speech and voice cloning in 23 languages, including English and "
        "Arabic. Call list_voices before using a saved voice. Clone only the user's own "
        "voice or one they have permission to use. Tell the user where the audio was saved "
        "and pass on any warnings."
    ),
)
# One worker: two models at once would not fit on most laptop GPUs.
_executor = ThreadPoolExecutor(max_workers=1)
_jobs: dict[str, Future[ToolResult]] = {}


def _output_path(requested: str | None) -> Path:
    """Absolute destination; bare names and relative paths go in ~/Chatterbox."""
    default = f"speech_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:4]}.wav"
    path = Path(requested or default).expanduser()
    if path.suffix.lower() not in AUDIO_EXTENSIONS:
        raise ToolError(f"output_path must end in one of {', '.join(sorted(AUDIO_EXTENSIONS))}.")
    return path if path.is_absolute() else Path.home() / "Chatterbox" / path


def _wait(job_id: str) -> dict[str, Any]:
    try:
        result = _jobs[job_id].result(timeout=WAIT_SECONDS)
    except TimeoutError:
        return {
            "status": "running",
            "job_id": job_id,
            "next_step": "Call get_speech with this job_id. The first run also downloads the model.",
        }
    del _jobs[job_id]
    if not result.success:
        raise ToolError(result.error or "Speech generation failed.")
    return {"status": "done", "seconds_taken": result.duration_seconds, **result.data}


@server.tool()
def generate_speech(
    text: str,
    language: str | None = None,
    voice: str | None = None,
    output_path: str | None = None,
    model: Literal["chatterbox", "chatterbox-multilingual"] | None = None,
    exaggeration: float = 0.5,
    cfg_weight: float = 0.5,
    seed: int | None = None,
) -> dict[str, Any]:
    """Speak text on the local GPU and save it as an audio file.

    language: code such as "en" or "ar"; detected from the script when omitted.
    voice: a saved voice name from list_voices, or a path to a 10-20 s recording to clone.
        Omit for the built-in voice.
    output_path: .wav, .mp3, .m4a, .flac or .ogg; relative paths go in ~/Chatterbox.
    exaggeration: emotional intensity; 0.7 or more is dramatic.
    cfg_weight: lower is slower; use 0 if the recording is in another language than the text.
    seed: fix it to repeat a take, change it to get another.

    Write numbers and abbreviations as words, and use one language per call.
    Returns the saved path, or a job_id to pass to get_speech if it is still running.
    """
    inputs = {
        "text": text, "language": language, "voice": voice, "model": model,
        "exaggeration": exaggeration, "cfg_weight": cfg_weight, "seed": seed,
        "output_path": str(_output_path(output_path)),
    }
    job_id = uuid.uuid4().hex[:8]
    _jobs[job_id] = _executor.submit(ChatterboxTTS().execute, inputs)
    return _wait(job_id)


@server.tool()
def get_speech(job_id: str) -> dict[str, Any]:
    """Wait for a generate_speech job that was still running, and return its result."""
    if job_id not in _jobs:
        raise ToolError(f"No pending job {job_id!r}. Finished results are returned only once.")
    return _wait(job_id)


@server.tool()
def list_voices() -> dict[str, Any]:
    """List the recordings available for cloning and the folder that holds them."""
    folder = ChatterboxTTS._voices_dir()
    return {
        "folder": str(folder),
        "recordings": sorted(
            p.name for p in folder.glob("*") if p.suffix.lower() in REFERENCE_EXTENSIONS
        ),
        "naming": "<name>.<language>.wav, for example sam.en.wav and sam.ar.wav; use voice='sam'.",
    }


if __name__ == "__main__":
    server.run()
