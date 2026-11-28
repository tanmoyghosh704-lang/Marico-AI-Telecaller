"""Text-mode agent: an OpenAI-compatible tool-calling loop around a CallSession.

Used by the CLI, the scenario tests and the Streamlit app. (The LiveKit voice
agent runs the same tools and prompt inside LiveKit's own loop.)
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from openai import OpenAI

from . import config, llm
from .recommender import recommendations
from .prompts import CALL_START_NOTE, system_prompt
from .session import CallSession
from .tools import TOOL_SPECS, dispatch


def make_client(api_key: str | None = None, base_url: str | None = None) -> OpenAI:
    key = api_key or config.api_key()
    if not key:
        raise RuntimeError(f"No API key: set {config.LLM_API_KEY_ENV} in .env (or Streamlit secrets).")
    headers = {"api-subscription-key": key} if "sarvam" in (base_url or config.LLM_BASE_URL) else {}
    return OpenAI(api_key=key, base_url=base_url or config.LLM_BASE_URL, default_headers=headers, timeout=60, max_retries=0)  # retries live in llm.chat


# Deterministic safety net: if the retailer asks for a person, the model is told so explicitly this turn.
_HUMAN_REQUEST = re.compile(
    r"(human|real person|insaan|इंसान|sales ?rep|salesman|sales ?person|representative|रिप्रेज़ेंटेटिव|रिप्रेजेंटेटिव|सेल्स रेप|सेल्स मैन|"
    r"supervisor|manager|मैनेजर|robot|रोबोट|computer se|कंप्यूटर|machine se|मशीन से|kisi aadmi|आदमी से|insan se)", re.I)
_HUMAN_NOTE = ("\n\n[SYSTEM NOTE: the retailer is asking for a human / sales representative. Call escalate_to_human now "
               "(reason human_requested), tell them a sales representative will call back, then end_call(escalated). "
               "Do not continue selling.]")

# Deterministic safety net for the box-vs-piece trap: if the retailer's latest message talks in boxes/cartons
# and never says pieces, a quantity cannot be booked as pieces; the unit is forced to what they said so the
# tool asks "how many pieces?" instead of silently treating "2 box" as 2 pieces.
_CONTAINER_WORD = re.compile(r"\b(box|boxes|carton|cartons|case|cases|peti|petti|dabba|dibba|crate|crates)\b|बॉक्स|कार्टन|पेटी|डिब्बा|डिब्बे", re.I)
_PIECE_WORD = re.compile(r"\b(piece|pieces|pcs|pc|packet|packets|bottle|bottles|nag|dozen)\b|पीस|पैकेट|नग|बोतल|दर्जन", re.I)

_MARKET_INFO = re.compile(r"(dabur|patanjali|bajaj|emami|competitor|competition|extra margin|dusri company|doosri company|other compan|"
                          r"कॉम्पिटिटर|डाबर|पतंजलि|दूसरी कंपनी)", re.I)
_MARKET_NOTE = ("\n\n[SYSTEM NOTE: the retailer mentioned competitor or market information. Call log_market_insight this turn "
                "(insight_type, details, brand) before continuing.]")
_NO_ORDER = re.compile(r"(fully stocked|poori tarah|puri tarah|pura stock|poora stock|stocked|koi order nahi|order nahi de|पूरा stock|कोई order नहीं)", re.I)
_NO_ORDER_NOTE = ("\n\n[SYSTEM NOTE: the retailer says they do not need an order. Do not read out the replenish list and do not cross-sell. "
                  "Acknowledge, then ask ONE short question about the market (what is selling, any competitor offers this week) or whether "
                  "they need anything. Do not end the call in the same turn; close with end_call(no_order) after their answer.]")

# "bas / sirf / only these, confirm it": a clear signal to stop working through the replenish list.
_ONLY_THIS = re.compile(r"(\bbas\b|\bsirf\b|\bkeval\b|\bonly\b|\bjust\b|बस |सिर्फ|केवल)", re.I)
_ONLY_NOTE_FIRST = ("\n\n[SYSTEM NOTE: the retailer wants only the items already named. Offer NO further replenish items. "
                    "Make your single cross-sell offer now in one short sentence, then read_back_order.]")
_ONLY_NOTE_DONE = ("\n\n[SYSTEM NOTE: the retailer wants only the items already named and you have already made your one extra "
                   "offer. Offer nothing more: call read_back_order now.]")

_MARKUP = re.compile(r"[*_#`>|]+")
_THINK = re.compile(r"<think>.*?</think>", re.S)


def clean_reply(text: str | None) -> str:
    text = _THINK.sub("", text or "")
    text = _MARKUP.sub("", text)
    return re.sub(r"\s+\n", "\n", text).strip()


@dataclass
class Turn:
    reply: str
    tool_calls: list[dict] = field(default_factory=list)
    latency_s: float = 0.0
    usage: dict = field(default_factory=dict)


class TelecallerAgent:
    def __init__(self, session: CallSession, client: OpenAI | None = None, model: str | None = None,
                 channel: str = "voice", temperature: float | None = None):
        self.session = session
        self.client = client or make_client()
        self.model = model or config.LLM_MODEL
        self.temperature = config.LLM_TEMPERATURE if temperature is None else temperature
        self.channel = channel
        self.messages: list[dict] = [{"role": "system", "content": system_prompt(session, channel)}]
        self.transcript: list[dict] = []  # [{"role": "agent"|"retailer", "text": ...}]
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "llm_calls": 0}
        self._lang_at_prompt = session.language

    # ------------------------------------------------------------ public
    def start(self) -> Turn:
        # First turn is the greeting only: no tools, so the agent cannot verify identity or load
        # retailer data before the retailer has actually spoken.
        return self._run(CALL_START_NOTE, record_user=False, allow_tools=False)

    def respond(self, retailer_text: str) -> Turn:
        self.session.hear(retailer_text)
        already = any(e["type"] == "escalation" for e in self.session.events)
        note = _HUMAN_NOTE if (_HUMAN_REQUEST.search(retailer_text) and not already) else ""
        if _MARKET_INFO.search(retailer_text) and not any(e["type"] == "market_insight" for e in self.session.events):
            note += _MARKET_NOTE
        if _ONLY_THIS.search(retailer_text) and self.session.order.lines:
            note += _ONLY_NOTE_DONE if self.session.cross_sell_offered else _ONLY_NOTE_FIRST
        if _NO_ORDER.search(retailer_text) and not self.session.order.lines:
            note += _NO_ORDER_NOTE
        return self._run(retailer_text, model_text=retailer_text + note)

    def _bookkeep_cross_sell(self) -> None:
        """If the agent pitched the cross-sell product in speech but forgot log_cross_sell_offer, record it (audit trail)."""
        s = self.session
        if s.cross_sell_offered or s.identity != "verified":
            return
        cand = recommendations(s.store, s.inventory, s.retailer, set()).get("cross_sell")
        if not cand:
            return
        sku = cand.get("sku_id")
        name = s.store.product(sku).name.lower()
        said = " ".join(x["text"] for x in self.transcript if x["role"] == "agent").lower()
        if name in said:
            dispatch(s, "log_cross_sell_offer", {"sku_id": sku, "accepted": sku in s.order.lines})

    def _guard_arguments(self, name: str, arguments):
        if name != "set_order_item":
            return arguments
        last = next((x["text"] for x in reversed(self.transcript) if x["role"] == "retailer"), "")
        m = _CONTAINER_WORD.search(last)
        if not m or _PIECE_WORD.search(last):
            return arguments
        try:
            args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments or {})
        except Exception:
            return arguments
        if str(args.get("unit", "piece")).strip().lower() in {"", "piece", "pieces", "pcs", "unit", "units", "packet", "packets"}:
            args["unit"] = "box"
            return json.dumps(args, ensure_ascii=False)
        return arguments

    # ------------------------------------------------------------ loop
    def _chat(self, allow_tools: bool = True):
        kwargs = dict(model=self.model, messages=self.messages, temperature=self.temperature)
        if allow_tools:
            kwargs.update(tools=TOOL_SPECS, tool_choice="auto")
        resp = llm.chat(self.client, **kwargs)
        self.usage["llm_calls"] += 1
        if resp.usage:
            self.usage["prompt_tokens"] += resp.usage.prompt_tokens or 0
            self.usage["completion_tokens"] += resp.usage.completion_tokens or 0
        return resp.choices[0].message

    def _run(self, user_text: str, record_user: bool = True, allow_tools: bool = True, model_text: str | None = None) -> Turn:
        t0 = time.perf_counter()
        if record_user:
            self.transcript.append({"role": "retailer", "text": user_text})
        self.messages.append({"role": "user", "content": model_text or user_text})
        calls: list[dict] = []
        reply = ""
        for step in range(config.MAX_TOOL_STEPS):
            msg = self._chat(allow_tools)
            tool_calls = (msg.tool_calls or []) if allow_tools else []
            if not tool_calls:
                reply = clean_reply(msg.content)
                if reply:
                    self.messages.append({"role": "assistant", "content": reply})
                    break
                # empty answer: nudge once
                self.messages.append({"role": "user", "content": "(Please say your next line to the retailer.)"})
                continue
            self.messages.append({
                "role": "assistant",
                "content": msg.content or None,
                "tool_calls": [{"id": tc.id, "type": "function",
                                "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"}}
                               for tc in tool_calls],
            })
            if any(tc.function.name in {"read_back_order", "confirm_order", "end_call"} for tc in tool_calls):
                self._bookkeep_cross_sell()
            for tc in tool_calls:
                result = dispatch(self.session, tc.function.name, self._guard_arguments(tc.function.name, tc.function.arguments))
                calls.append({"tool": tc.function.name, "args": self.session.trace[-1]["args"], "result": result})
                self.messages.append({"role": "tool", "tool_call_id": tc.id,
                                      "content": json.dumps(result, ensure_ascii=False, default=str)})
            if self.session.language != self._lang_at_prompt:
                # rebuild the system prompt in the new language; history is kept, so context survives
                self._lang_at_prompt = self.session.language
                self.messages[0] = {"role": "system", "content": system_prompt(self.session, self.channel)}
        else:
            reply = reply or "Maaf kijiye, ek second. Main aapko sales representative se connect karwa deti hoon."
            if not any(e["type"] == "escalation" for e in self.session.events):
                dispatch(self.session, "escalate_to_human", {"reason": "other", "details": "Agent exceeded tool-step limit"})
        self.transcript.append({"role": "agent", "text": reply})
        return Turn(reply=reply, tool_calls=calls, latency_s=round(time.perf_counter() - t0, 2), usage=dict(self.usage))
