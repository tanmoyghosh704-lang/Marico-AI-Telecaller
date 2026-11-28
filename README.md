# Marico AI Telecaller

AI sales agent that calls a General Trade retailer, recommends from purchase history, checks
distributor stock, captures and confirms the order, and escalates when it should.

**Tanmoy Ghosh · MA25M026 · M.Tech, IIT Madras**

**Live app:** https://marico-ai-telecaller.streamlit.app — passcode `marico2026`
Pick a retailer, press **Call**, and play the shopkeeper. Type or speak.

---

## How it works

```mermaid
flowchart LR
  A["Channels<br/>Streamlit · LiveKit voice · CLI"] --> B["Sarvam AI<br/>STT · LLM · TTS"]
  B --> C["Order engine<br/>17 tools"]
  C --> B
  C --> D["Outputs<br/>order JSON · tickets"]
  E[("Excel data<br/>retailers · products<br/>history · stock")] --> C
```

The LLM holds the conversation. It cannot state a price, a stock level or a quantity on its own —
it can only call one of 17 tools, and the tools are ordinary Python that refuse anything against the
rules (no ordering above distributor stock, no guessing how many pieces are in a box, no confirming
an order that was not read back).

## Technology used

| Tool | What it does here |
|---|---|
| **Sarvam Saaras v4** | Speech to text. 22 Indian languages and Hinglish, detects the language itself. |
| **Sarvam-105B** | The conversation and the tool calls. Swappable for OpenAI or Gemini via `LLM_PROVIDER`. |
| **Sarvam Bulbul v3** | Text to speech. Indian voices, 11 languages. |
| **LiveKit Agents** | Real-time phone-style voice: carries audio both ways, handles turn-taking and interruptions, SIP-ready. |
| **Streamlit** | The web app a reviewer uses to play the retailer and watch the engine decide. |
| **pandas / openpyxl** | Reads the supplied Excel workbook into typed records. |
| **rapidfuzz** | Matches what the retailer says to an SKU ("Parachute chhota" → which pack?). |
| **pytest** | Offline tests for the order engine. |

## Run it locally

Requires Python 3.10+ and a Sarvam API key (https://dashboard.sarvam.ai).

```powershell
git clone https://github.com/tanmoyghosh704-lang/Marico-AI-Telecaller.git
cd Marico-AI-Telecaller
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

copy .env.example .env      # then put your key in SARVAM_API_KEY
```

```powershell
streamlit run streamlit_app.py            # the web app
python -m telecaller chat --retailer R044 # the same agent in the terminal
python -m telecaller plan                 # who to call today, and why
python -m telecaller check                # data loads + API key works
python -m pytest -q                       # offline tests, no API key needed
```

Real-time voice (optional) needs LiveKit credentials in `.env`:

```powershell
pip install -r requirements-voice.txt
python voice_agent.py console
```

## Files

```
telecaller/
  data.py          Excel → typed records
  catalog.py       what the retailer said → SKU
  quantity.py      units: piece, dozen, litre/kg → packs; box → must ask
  recommender.py   due items, suggested quantity, one cross-sell
  planner.py       today's call list: who, when, why
  order.py         order state machine (DRAFT → READ_BACK → CONFIRMED) + OMS record
  inventory.py     distributor stock with reservation
  session.py       one call: the 17 tools, tickets, audit trail
  tools.py         tool schemas + dispatcher
  prompts.py       agent persona and rules
  agent.py         tool-calling loop
  llm.py           retries and pacing on API rate limits
  speech.py        Sarvam STT/TTS for the Streamlit app
  scenarios.py     automated call tests
streamlit_app.py   reviewer web app
voice_agent.py     LiveKit real-time voice agent
tests/             offline tests
data/              the supplied Excel workbook
```

All data is the synthetic workbook supplied with the challenge. No real calls are made.
