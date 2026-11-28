# Marico AI Telecaller: General Trade order-taking agent

An AI sales agent that **calls a General Trade retailer, speaks their language, recommends from their purchase history,
checks distributor stock, captures and confirms the order, and escalates when it should**. It produces an order record
ready for the distributor's order system.

> **Try it:** Live app → https://marico-ai-telecaller.streamlit.app (passcode `marico2026`) — play the retailer yourself, in text or by voice.
> All data is the synthetic workbook supplied with the challenge. No real outbound calls are made.

---

## Design principle: the LLM talks, code decides

A phone order goes wrong when a language model *guesses*: a box size, a stock level, a SKU, a quantity it half-heard.
So the LLM (Sarvam-105B) only runs the conversation. Every fact and rule lives in deterministic, unit-tested Python
tools it has to call. The model cannot confirm an order that wasn't read back, cannot exceed stock, and cannot see
purchase history before the person on the line is verified.

```mermaid
flowchart LR
    subgraph Channels
      A[Streamlit app<br/>text + push-to-talk]:::c
      B[LiveKit voice<br/>real-time, barge-in]:::c
      C[CLI + scenario tests]:::c
    end
    subgraph Speech[Sarvam AI]
      STT[Saaras v4 STT<br/>22 Indic langs, code-mix]
      TTS[Bulbul v3 TTS]
    end
    LLM[Sarvam-105B<br/>conversation + tool calling]
    subgraph Engine[Business engine · deterministic · tested]
      P[Call planner<br/>who / when]
      R[Recommender<br/>what / how much / cross-sell]
      K[SKU matcher + unit rules]
      O[Order state machine<br/>Draft → Read back → Confirmed]
      E[Tickets: callback, complaint,<br/>escalation, DNC, insight]
    end
    D[(Excel → in-memory store<br/>retailers · products · history · stock · prefs)]
    OMS[[Order JSON → distributor OMS]]
    A & B & C --> LLM
    B <--> STT & TTS
    A <--> STT & TTS
    LLM -- 17 tools --> Engine
    Engine --> D
    O --> OMS
    classDef c fill:#e6f4f1,stroke:#0F766E
```

## What the agent does (mapped to the brief)

| Brief requirement | How it is handled |
|---|---|
| Initiate outbound call, identify retailer | Agent speaks first, confirms shop name + city, then `verify_identity`. History stays locked until verified (privacy). |
| Preferred language | Opens in `Preferred_Language` (native script for TTS). `set_language` switches mid-call without losing the order. STT auto-detects. |
| Stock & replenishment needs | `get_retailer_context` → due SKUs with last qty, cycle, suggested qty (capped at stock). |
| Recommend from history | Ranked by *value at risk of stock-out* (see business logic). Max 3 items read out. |
| Product, price, pack questions | `find_products` returns billing price, MRP, retailer margin, pack and stock, only from the catalogue. |
| Colloquial quantities | Dozen = 12; "10 litre Saffola Gold" = 10 × 1 L; vague ("thoda zyada") → asks; box / carton / peti → asks, never assumes. |
| Cross-sell / upsell | One, after the main items, validated against history and stock; refusal accepted at once. |
| Summarise + explicit confirmation | `read_back_order` → explicit yes → `confirm_order`. Any change after read-back forces a new read-back. |
| Structured order | JSON with retailer, distributor, SKU lines, units, billing-price value, confirmation evidence (sample below). |
| Escalation & exceptions | Complaint tickets (24 h SLA), human callback (4 h), discount requests, DNC, wrong person, unclear speech, market insight. |

## Business logic (Deliverable C)

| Decision | Rule (all in `telecaller/`) |
|---|---|
| **When to call** (`planner.py`) | due ratio = days since last order ÷ `Purchase_Frequency_Days`. Call if ≥ 0.8, or if the due items are worth ≥ one typical order. Never call `Do_Not_Call = Yes`. Dial inside `Preferred_Calling_Window`, highest priority (due ratio × expected value) first. Result: **76 call, 21 wait, 3 skip**. |
| **What to recommend** (`recommender.py`) | SKU cycle = last qty ÷ avg monthly qty × 30 days. A SKU is *due* when days since last order ≥ 75 % of its cycle. Rank by due ratio × suggested qty × billing price. In stock only, otherwise substitute (same product other pack → same brand → same category). |
| **How much** | suggested qty = avg monthly qty × purchase frequency ÷ 30, kept between the last and previous order quantities, capped at distributor stock. |
| **When to cross-sell** | Once per call, after the main items: (1) the `Cross_Sell_Opportunity` hint *only if* the retailer doesn't already buy it, (2) Parachute 200 → 500 ml trade-up, (3) a preferred brand never bought, (4) the SKU most stocked by peer outlets of the same type. Trial qty 2–6. |
| **When to escalate** | Retailer asks for a person · complaint about a past order · discount/scheme request · repeated unclear speech · anger · order > 3× typical value (flagged for review) · tool failure. |

## Data issues found (and how the design handles them)

- **R001 "Sharma Traders", the retailer in the brief's sample call, is `Do_Not_Call = Yes`** (also R025, R082). The planner skips them and the session refuses to dial.
- **22 duplicate retailer names** (e.g. "Mahalaxmi Mart" × 3): identify by `Retailer_ID`, confirm city on the call.
- **30 `Cross_Sell_Opportunity` labels point at brands the retailer already buys** (e.g. all 13 "Oats cross-sell" outlets already buy oats): labels are treated as hints and re-validated.
- **`Stock_Status` labels overlap** (11–20 units appear as both "Available" and "Low stock"): decisions use units.
- **16 out-of-stock distributor-SKU pairs** (D005 has no Saffola Gold at all): substitutes offered, never overselling.
- **No box/case conversion** in `Product_Master`: agent asks for pieces.
- **Snapshot date = 2026-11-20** (every `Order_Date + Days_Since_Last_Order` lands there; same as inventory `Last_Updated`).
- Each distributor's stock is shared by 10 retailers, so confirmed orders **reserve** stock (per session in the demo; Redis/DMS at scale).

## Quick start (Windows PowerShell; macOS/Linux similar)

```powershell
git clone https://github.com/tanmoyghosh704-lang/Marico-AI-Telecaller.git
cd Marico-AI-Telecaller
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env          # put your SARVAM_API_KEY in .env

python -m pytest -q             # 30 offline tests, no API key needed
python -m telecaller check      # verifies the key + model
python -m telecaller plan       # today's call list
python -m telecaller chat --retailer R044 --debug     # you type as the retailer
python -m telecaller scenarios  # all scenarios, about Rs 50 of credits
streamlit run streamlit_app.py  # reviewer app
```

**Real-time voice (LiveKit + Sarvam)**

```powershell
pip install -r requirements-voice.txt
python voice_agent.py download-files     # once (VAD model)
python voice_agent.py console            # talk with your laptop mic + speakers
# or: put LIVEKIT_* in .env, run `python voice_agent.py dev`, open https://agents-playground.livekit.io,
#     join room "call-R059" to call retailer R059
```

## Scenario coverage (`python -m telecaller scenarios`)

A second LLM plays the retailer from a short persona. Pass/fail is checked on the **system state** (order lines,
tickets, tool trace), plus an LLM judge for the qualitative criteria. Results go to `outputs/scenario_results.{json,md}`
and show in the app's *Scenario tests* tab.

| ID | Scenario | Retailer (why) | Pass check on system state |
|---|---|---|---|
| CS01 | Interested retailer | R044 | confirmed, Parachute 500 ml = 12 |
| CS02 | Busy retailer | R002 | callback ticket, no order |
| CS03 | Out-of-stock SKU | R059 (D006 has 0 Parachute 500 ml) | no P001 line ever accepted |
| CS04 | Quantity changed 10 → 15 | R044 | confirmed with 15 |
| CS05 | Hindi → English | R024 | language = English, replies in English |
| CS06 | Previous order complaint | R039 | complaint / escalation ticket |
| CS07 | 2 boxes | R083 | never accepted "2"; 24 after clarification |
| CS08 | Discount request | R044 | billing price only; judge: nothing promised |
| CS09 | Not interested | R047 | no order |
| CS10 | Wants a human | R064 | escalation ticket |
| CS11 | "Thoda zyada" | R083 | only the clarified 15 is ever set |
| CS12 | "Parachute chhoti bottle" | R087 | Jasmine 200 ml after clarification |
| CS13 | More than stock | R003 (13 × Saffola Gold 1 L) | line ≤ stock |
| CS14 | Cross-sell | R099 | ≤ 1 offer, refusal respected |
| CS15 | Wrong person | R067 | identity = wrong_person, no context disclosed |
| CS16 | "Don't call again" | R079 | DNC ticket |
| CS17 | Read-back corrected | R042 | 8 not 6, second read-back, confirmed |
| CS18 | Unclear speech | R047 | never set "3"; 13 after repeat |
| CS19 | Demand signal, no order | R041 | market-insight ticket, no order |
| CS20 | Tamil retailer (extra) | R091 | confirmed, agent spoke Tamil |
| CS21 | DNC pre-check (extra) | R001 | call refused before dialling |

## Sample order record

```json
{
  "order_id": "ORD-20261120-R044-9f3a21",
  "channel": "AI_TELECALLER",
  "retailer_id": "R044", "retailer_name": "National Provisions", "distributor_id": "D005",
  "lines": [{"sku_id": "P001", "product": "Parachute Coconut Oil", "pack_size": "500 ml",
             "quantity_units": 15, "unit_price_inr": 176.0, "line_value_inr": 2640.0, "source": "retailer_request"}],
  "total_units": 15, "order_value_inr": 2640.0, "pricing_basis": "Distributor_Billing_Price_INR",
  "confirmation_status": "CONFIRMED", "confirmation_evidence": "haan confirm kar do", "read_back_count": 1, "flags": []
}
```

## Project layout

```
telecaller/
  data.py          Excel → typed records + data-quality audit
  catalog.py       speech → SKU (exact / ambiguous / not found), Hinglish + Devanagari aliases
  quantity.py      units: piece, dozen, litre/kg → packs; box/carton → must ask
  recommender.py   due SKUs, suggested qty, substitutes, one cross-sell
  planner.py       today's call list (when to call)
  order.py         order state machine + OMS record
  inventory.py     per-session stock with reservations
  session.py       one call = guard rails + 17 tools + tickets + audit trail
  tools.py         OpenAI-format tool schemas + safe dispatcher (shared by every channel)
  prompts.py       agent persona and rules
  agent.py         tool-calling loop (OpenAI-compatible: Sarvam / OpenAI / Gemini)
  speech.py        Sarvam STT/TTS REST (Streamlit push-to-talk)
  scenarios.py     simulated-retailer test suite + LLM judge
streamlit_app.py   reviewer UI      voice_agent.py   LiveKit real-time voice      tests/   offline tests
```

## Cost (prototype)

Sarvam pay-as-you-go (Nov 2026, excl. GST): STT ₹0.49/min, TTS Bulbul v3 ₹30 per 10k chars, Sarvam-105B ₹10/M input
and ₹25/M output tokens. **About ₹5–6 per 3-minute voice call** (≈ ₹1.5 STT + ₹3.6 TTS + ₹0.6 LLM); LiveKit Cloud free tier.
Scaling economics are in the Scalability slides.

## Known limits / next steps

Assamese has STT but no Bulbul v3 voice yet (agent falls back to Hindi, offers English) · Streamlit voice is
push-to-talk; real-time barge-in is in the LiveKit agent · real telephony (SIP via an Indian carrier, DND/consent
checks) and live DMS/OMS APIs replace the Excel snapshot in production.
