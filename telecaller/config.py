"""Central configuration: paths, simulation date, language codes, LLM settings."""
from __future__ import annotations

import os
from datetime import date
from pathlib import Path

try:  # .env is optional (Streamlit Cloud uses st.secrets / env vars instead)
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = Path(os.getenv("DATA_FILE", ROOT / "data" / "Marico_Synthetic_Data.xlsx"))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", ROOT / "outputs"))

# The workbook is a snapshot: every Order_Date + Days_Since_Last_Order lands on
# 2026-11-20, which is also the inventory Last_Updated date. We treat that as "today".
REFERENCE_DATE = date.fromisoformat(os.getenv("REFERENCE_DATE", "2026-11-20"))

# ---------------------------------------------------------------- languages
# BCP-47 codes used by Sarvam. Odia is "od-IN" for TTS and REST/legacy STT.
LANGUAGE_CODES = {
    "Hindi": "hi-IN",
    "English": "en-IN",
    "Tamil": "ta-IN",
    "Gujarati": "gu-IN",
    "Marathi": "mr-IN",
    "Telugu": "te-IN",
    "Kannada": "kn-IN",
    "Malayalam": "ml-IN",
    "Bengali": "bn-IN",
    "Odia": "od-IN",
    "Assamese": "as-IN",
    "Punjabi": "pa-IN",
}

# Bulbul v3 has no Assamese voice (docs, Nov 2026). Until a voice is available the
# agent speaks Hindi to Assamese-preferring retailers and offers English.
# Set ASSAMESE_TTS=as-IN to try bulbul:v4-flash's Assamese speakers instead.
TTS_LANGUAGE_FALLBACK = {"Assamese": os.getenv("ASSAMESE_TTS_FALLBACK", "Hindi")}

# ---------------------------------------------------------------- business rules
DUE_THRESHOLD = float(os.getenv("DUE_THRESHOLD", "0.75"))      # SKU is "due" at 75% of its cycle
CALL_DUE_THRESHOLD = float(os.getenv("CALL_DUE_THRESHOLD", "0.8"))
MAX_RECOMMENDATIONS = 3          # items read out on a phone call, more is noise
MAX_CROSS_SELL_PER_CALL = 1
ORDER_VALUE_REVIEW_MULTIPLE = 3  # order > 3x typical value -> flag for human review
MAX_UNITS_PER_LINE = 500         # sanity limit on a single line
# Mishearing guard ("pandrah" heard as "pachaas"): a quantity above max(4 x usual, 30) is repeated back once.
UNUSUAL_QTY_MULTIPLE = 4
UNUSUAL_QTY_MIN = 30
UNUSUAL_QTY_DEFAULT_USUAL = 10   # for a SKU the shop has never bought

# ---------------------------------------------------------------- LLM
# Any OpenAI-compatible chat-completions endpoint with tool calling works.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "sarvam").lower()
_DEFAULTS = {
    "sarvam": ("https://api.sarvam.ai/v1", "sarvam-105b-conversations", "SARVAM_API_KEY"),
    "openai": ("https://api.openai.com/v1", "gpt-5-mini", "OPENAI_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-2.5-flash", "GEMINI_API_KEY"),
}
_base, _model, _key_env = _DEFAULTS.get(LLM_PROVIDER, _DEFAULTS["sarvam"])
LLM_BASE_URL = os.getenv("LLM_BASE_URL", _base)
LLM_MODEL = os.getenv("LLM_MODEL", _model)
LLM_API_KEY_ENV = os.getenv("LLM_API_KEY_ENV", _key_env)
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))
MAX_TOOL_STEPS = int(os.getenv("MAX_TOOL_STEPS", "8"))

# ---------------------------------------------------------------- speech (Sarvam)
SARVAM_STT_URL = "https://api.sarvam.ai/speech-to-text"
SARVAM_TTS_URL = "https://api.sarvam.ai/text-to-speech"
STT_MODEL = os.getenv("STT_MODEL", "saaras:v4")
TTS_MODEL = os.getenv("TTS_MODEL", "bulbul:v3")
TTS_SPEAKER = os.getenv("TTS_SPEAKER", "priya")  # female bulbul:v3 voice, matches the "Asha" persona


def api_key(env_name: str | None = None) -> str | None:
    """Read an API key from env vars, falling back to Streamlit secrets if present."""
    name = env_name or LLM_API_KEY_ENV
    val = os.getenv(name)
    if val:
        return val
    try:  # Streamlit Cloud
        import streamlit as st

        return st.secrets.get(name)  # type: ignore[attr-defined]
    except Exception:
        return None
