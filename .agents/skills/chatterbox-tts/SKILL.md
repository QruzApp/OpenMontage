---
name: chatterbox-tts
description: Generate free local narration and cloned-voice speech with Chatterbox (Resemble AI) in English, Arabic, and 21 other languages. Use when the user wants to clone their own voice locally, needs Arabic narration without a cloud provider, or asks for Chatterbox.
---

# Chatterbox TTS

Runs on the user's machine through `chatterbox_tts`. No API key and no per-use cost.
Setup is `scripts/setup_chatterbox.py`; details are in `docs/PROVIDERS.md` (Chatterbox).
Inside OpenMontage productions use the tool below, not the `chatterbox` MCP server, which is
for other projects.

## Models

| `model` | Languages | Chosen by default for |
|---|---|---|
| `chatterbox` | English only | English |
| `chatterbox-multilingual` | 23, including Arabic and English | everything else |

Each is a separate download of several GB on first use. For a bilingual project where the
voice must match closely across languages, sample English on both models and let the user pick.

## Voice cloning

Clone only the user's own voice, or one whose owner has given permission.

1. Record 10-20 seconds of natural speech in a quiet room, one speaker, no music. The model
   copies pace, tone, and room echo as well as the voice.
2. Record once **per language**. An English reference gives Arabic speech an English accent.
3. Save the recordings outside the repository:
   `~/.chatterbox/voices/<name>.en.wav` and `~/.chatterbox/voices/<name>.ar.wav`
   (`.m4a`, `.mp3`, `.flac`, and `.ogg` also work).
4. Pass `voice: "<name>"`. The recording matching the text's language is chosen automatically.

With only a different-language recording available, save it as `<name>.wav` and set
`cfg_weight: 0` to reduce accent carry-over.

An unknown voice is an error; the tool never substitutes the built-in voice.

## Delivery

| Goal | `exaggeration` | `cfg_weight` |
|---|---|---|
| Normal narration | 0.5 | 0.5 |
| Dramatic | 0.7+ | 0.3 |
| Reference speaker talks fast | 0.5 | 0.3 |

There is no speed or pitch control, SSML, or inline emotion tags; tags are read aloud.

## Writing the script

- Write numbers, dates, and abbreviations as words, in the language being spoken.
- Arabic: add diacritics to words that could be read more than one way.
- Do not mix languages in one call. Transliterate a brand name into Arabic script, or
  generate the English part separately.
- Long text is split at sentence ends automatically. A blank line always starts a new chunk.

## Use

Generate one short sample per language for approval before the full narration.

```python
from tools.audio.tts_selector import TTSSelector

result = TTSSelector().execute({
    "preferred_provider": "chatterbox",
    "allowed_providers": ["chatterbox"],  # never fall back to another voice
    "text": "مرحباً بكم في هذا الفيديو.",
    "language": "ar",
    "voice": "<name>",
    "seed": 7,
    "output_path": "projects/my-video/assets/audio/narration_ar.wav",
})
```

- Every call reloads the model, so prefer one call per section over one per sentence.
- Pass on anything in `data.warnings`, such as falling back to the CPU.
- Generation is stochastic. Listen for skipped or repeated words and retry with another `seed`.
- All output carries Resemble AI's inaudible PerTh watermark.
