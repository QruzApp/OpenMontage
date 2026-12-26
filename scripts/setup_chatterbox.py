"""Install Chatterbox and connect it to Claude on this computer.

    Windows:      py -3.11 scripts/setup_chatterbox.py
    macOS/Linux:  python3.11 scripts/setup_chatterbox.py

Safe to run again. Creates ~/.chatterbox/venv, registers the MCP server for all
your projects in Claude Code and in the Claude desktop app, then speaks a test line.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HOME = Path.home() / ".chatterbox"
SERVER = REPO / "scripts" / "chatterbox_mcp.py"
WINDOWS = platform.system() == "Windows"
TORCH_INDEX = "https://download.pytorch.org/whl/"
PACKAGES = ["chatterbox-tts==0.1.7", "setuptools<81", "mcp>=2.4,<3"]


def venv_python() -> Path:
    return HOME / "venv" / ("Scripts/python.exe" if WINDOWS else "bin/python")


def nvidia_gpu() -> str | None:
    if not shutil.which("nvidia-smi"):
        return None
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True, text=True,
    )
    return out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else None


def pip_steps(gpu: str | None, windows: bool) -> list[list[str]]:
    """Arguments for each `pip install`, in order."""
    if gpu and re.search(r"\bRTX (50[5-9]0|PRO \d{4})\b", gpu):
        # Newer than Chatterbox's pinned PyTorch 2.6, so replace that afterwards.
        newer = ["torch==2.7.1", "torchaudio==2.7.1", "--index-url", TORCH_INDEX + "cu128"]
        return [PACKAGES, newer]
    if gpu and windows:
        # PyPI's Windows build of PyTorch has no GPU support.
        cuda = ["torch==2.6.0", "torchaudio==2.6.0", "--index-url", TORCH_INDEX + "cu124"]
        return [cuda, PACKAGES]
    return [PACKAGES]


def desktop_configs() -> list[Path]:
    """Config files of installed Claude desktop apps (the file itself may not exist yet)."""
    if WINDOWS:
        folders = [Path(os.environ.get("APPDATA", "")) / "Claude"]
        packages = Path(os.environ.get("LOCALAPPDATA", "")) / "Packages"
        folders += packages.glob("Claude_*/LocalCache/Roaming/Claude")
    elif platform.system() == "Darwin":
        folders = [Path.home() / "Library/Application Support/Claude"]
    else:
        folders = [Path.home() / ".config/Claude"]
    return [folder / "claude_desktop_config.json" for folder in folders if folder.is_dir()]


def add_to_desktop(config: Path, entry: dict) -> None:
    """Add the server to a desktop config, keeping everything else and a backup."""
    text = config.read_text(encoding="utf-8-sig") if config.exists() else ""
    data = json.loads(text) if text.strip() else {}
    servers = data.setdefault("mcpServers", {})
    if servers.get("chatterbox") == entry:
        return
    if text:
        shutil.copy2(config, config.with_name(config.name + ".before-chatterbox"))
    servers["chatterbox"] = entry
    config.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def register(entry: dict) -> None:
    claude = shutil.which("claude")
    if claude:
        done = subprocess.run(
            [claude, "mcp", "add", "--scope", "user", "chatterbox", "--",
             entry["command"], *entry["args"]],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        message = (done.stdout + done.stderr).strip()
        if done.returncode == 0 or "already exists" in message:
            print("  Claude Code: connected for all your projects.")
        else:
            print(f"  Claude Code: could not register. {message}")
    else:
        print("  Claude Code command line: not found, skipped.")

    configs = desktop_configs()
    for config in configs:
        try:
            add_to_desktop(config, entry)
            print(f"  Claude desktop app: connected ({config}).")
        except (OSError, ValueError, AttributeError) as exc:
            print(f"  Claude desktop app: left {config} unchanged ({exc}).")
            print("  Add this under mcpServers yourself:")
            print(json.dumps({"chatterbox": entry}, indent=2))
    if not configs:
        print("  Claude desktop app: not found, skipped.")


TEST_CODE = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from tools.audio.chatterbox_tts import ChatterboxTTS
out = Path.home() / "Chatterbox" / "setup_test.wav"
r = ChatterboxTTS().execute({"text": "Your new voice is ready.", "output_path": str(out)})
if not r.success:
    sys.exit(r.error)
print(f"  Saved {out} using {r.data['device']}.")
for warning in r.data["warnings"]:
    print("  Warning:", warning)
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-test", action="store_true", help="do not download a model or speak a test line")
    args = parser.parse_args()

    if not (3, 10) <= sys.version_info[:2] <= (3, 13):
        return f"Chatterbox needs Python 3.10 to 3.13 (3.11 is best); this is {platform.python_version()}."
    if not shutil.which("ffmpeg"):
        return "FFmpeg is required. On Windows run: winget install Gyan.FFmpeg   Then open a new terminal."

    gpu = nvidia_gpu()
    print(f"[1/4] GPU: {gpu or 'no NVIDIA GPU found'}")
    python = venv_python()
    if not python.is_file():
        subprocess.run([sys.executable, "-m", "venv", str(HOME / "venv")], check=True)
    (HOME / "voices").mkdir(exist_ok=True)

    print("[2/4] Installing Chatterbox (several GB, please wait)")
    for step in pip_steps(gpu, WINDOWS):
        subprocess.run([str(python), "-m", "pip", "install", *step], check=True)

    print("[3/4] Connecting to Claude")
    register({"command": str(python), "args": [str(SERVER)]})

    if args.skip_test:
        print("[4/4] Test skipped")
    else:
        print("[4/4] Speaking a test line (the first run downloads about 3 GB)")
        subprocess.run([str(python), "-c", TEST_CODE, str(REPO)], check=True)

    print(f"\nDone. Put your voice recordings in {HOME / 'voices'}")
    print("Fully quit and reopen Claude, then ask it to list your Chatterbox voices.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as exc:
        sys.exit(f"\nSetup stopped: a step failed with exit code {exc.returncode}. See the messages above.")
