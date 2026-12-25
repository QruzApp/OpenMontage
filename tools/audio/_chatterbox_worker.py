"""Chatterbox inference worker, run by chatterbox_tts in Chatterbox's own venv.

Usage: python -I _chatterbox_worker.py request.json result.json

Must stay importable without OpenMontage or torch installed: the interpreter
running it usually has Chatterbox and nothing from this repository. Results go
to a file because Chatterbox and its dependencies print to stdout.
"""

from __future__ import annotations

import json
import sys
import wave

ENGLISH_MODEL = "chatterbox"
# Upstream's English model only builds the two-row batch its sampler expects
# when cfg_weight > 0, so an exact 0 crashes. This is numerically equivalent.
MIN_ENGLISH_CFG = 1e-6


def pick_device(torch, requested: str) -> str:
    cuda = torch.cuda.is_available()
    mps_backend = getattr(torch.backends, "mps", None)
    mps = bool(mps_backend and mps_backend.is_available())
    if requested == "auto":
        return "cuda" if cuda else "mps" if mps else "cpu"
    if (requested == "cuda" and not cuda) or (requested == "mps" and not mps):
        raise RuntimeError(
            f"device={requested!r} requested but this PyTorch build "
            f"({torch.__version__}) cannot use it. See docs/PROVIDERS.md "
            "(Chatterbox) for installing a CUDA build of PyTorch."
        )
    return requested


def write_wav(path: str, samples, sample_rate: int) -> None:
    import numpy as np

    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(path, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(sample_rate)
        out.writeframes(pcm.tobytes())


def run(request: dict) -> dict:
    import numpy as np
    import perth
    import torch

    if perth.PerthImplicitWatermarker is None:
        # perth swallows its own ImportError when pkg_resources is missing.
        raise RuntimeError(
            "Chatterbox's watermarker failed to load. In the Chatterbox "
            'environment run: python -m pip install "setuptools<81"'
        )

    device = pick_device(torch, request["device"])
    english = request["model"] == ENGLISH_MODEL
    if english:
        from chatterbox.tts import ChatterboxTTS as Model
    else:
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS as Model
    model = Model.from_pretrained(device=device)

    if request.get("seed") is not None:
        torch.manual_seed(request["seed"])

    if request.get("reference"):
        # Once, not per chunk: every chunk then shares identical conditioning.
        model.prepare_conditionals(
            request["reference"], exaggeration=request["exaggeration"]
        )

    options = {
        "exaggeration": request["exaggeration"],
        "cfg_weight": request["cfg_weight"],
        "temperature": request["temperature"],
    }
    if english:
        options["cfg_weight"] = max(options["cfg_weight"], MIN_ENGLISH_CFG)
    else:
        options["language_id"] = request["language"]

    gap = np.zeros(int(model.sr * request["chunk_silence"]), dtype=np.float32)
    parts = []
    for chunk in request["chunks"]:
        audio = model.generate(chunk, **options).squeeze(0).cpu().numpy()
        if parts:
            parts.append(gap)
        parts.append(audio)

    samples = np.concatenate(parts)
    write_wav(request["output"], samples, model.sr)
    return {
        "device": device,
        "torch_version": torch.__version__,
        "sample_rate": model.sr,
        "audio_duration_seconds": round(len(samples) / model.sr, 3),
    }


def main(argv: list[str]) -> int:
    request_path, result_path = argv
    with open(request_path, encoding="utf-8") as f:
        request = json.load(f)
    try:
        result = {"ok": True, **run(request)}
    except Exception as exc:
        import traceback

        traceback.print_exc()
        result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
