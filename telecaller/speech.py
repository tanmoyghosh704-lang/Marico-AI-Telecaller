"""Sarvam speech REST calls for the Streamlit app (push-to-talk).

The LiveKit voice agent uses Sarvam's streaming endpoints through the LiveKit
plugin instead; this module is only for request/response style turns.
"""
from __future__ import annotations

import base64

import requests

from . import config


def _headers(api_key: str) -> dict:
    return {"api-subscription-key": api_key}


def transcribe(audio: bytes, api_key: str, language: str | None = None, filename: str = "audio.wav") -> dict:
    """Speech -> text with Saaras. language=None lets the model auto-detect (helps language switches)."""
    code = config.LANGUAGE_CODES.get(language or "", "unknown")
    data = {"model": config.STT_MODEL, "language_code": code, "mode": "codemix" if code in {"hi-IN", "unknown"} else "transcribe"}
    r = requests.post(config.SARVAM_STT_URL, headers=_headers(api_key), data=data,
                      files={"file": (filename, audio, "audio/wav")}, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"Sarvam STT {r.status_code}: {r.text[:300]}")
    j = r.json()
    return {"text": (j.get("transcript") or "").strip(), "language_code": j.get("language_code"),
            "language_probability": j.get("language_probability")}


def synthesize(text: str, api_key: str, language: str = "Hindi", speaker: str | None = None) -> bytes:
    """Text -> MP3 bytes with Bulbul."""
    code = config.LANGUAGE_CODES.get(language, "hi-IN")
    payload = {
        "text": text[:2400],
        "target_language_code": code,
        "speaker": speaker or config.TTS_SPEAKER,
        "model": config.TTS_MODEL,
        "pace": 1.05,
        "speech_sample_rate": 22050,
        "output_audio_codec": "mp3",
    }
    r = requests.post(config.SARVAM_TTS_URL, headers={**_headers(api_key), "Content-Type": "application/json"},
                      json=payload, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"Sarvam TTS {r.status_code}: {r.text[:300]}")
    return b"".join(base64.b64decode(a) for a in r.json().get("audios", []))
