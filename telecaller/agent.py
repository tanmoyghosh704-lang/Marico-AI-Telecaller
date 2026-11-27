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

from . import config
from .prompts import CALL_START_NOTE, system_prompt
from .session import CallSession
from .tools import TOOL_SPECS, dispatch


def make_client(api_key: str | None = None, base_url: str | None = None) -> OpenAI:
    key = api_key or config.api_key()
    if not key:
        raise RuntimeError(f"No API key: set {config.LLM_API_KEY_ENV} in .env (or Streamlit secrets).")
    headers = {"api-subscription-key": key} if "sarvam" in (base_url or config.LLM_BASE_URL) else {}
    return OpenAI(api_key=key, base_url=base_url or config.LLM_BASE_URL, default_headers=headers, timeout=60, max_retries=2)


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
        return self._run(CALL_START_NOTE, record_user=False)

    def respond(self, retailer_text: str) -> Turn:
        return self._run(retailer_text)

    # ------------------------------------------------------------ loop
    def _chat(self):
        kwargs = dict(model=self.model, messages=self.messages, tools=TOOL_SPECS, tool_choice="auto",
                      temperature=self.temperature)
        resp = self.client.chat.completions.create(**kwargs)
        self.usage["llm_calls"] += 1
        if resp.usage:
            self.usage["prompt_tokens"] += resp.usage.prompt_tokens or 0
            self.usage["completion_tokens"] += resp.usage.completion_tokens or 0
        return resp.choices[0].message

    def _run(self, user_text: str, record_user: bool = True) -> Turn:
        t0 = time.perf_counter()
        if record_user:
            self.transcript.append({"role": "retailer", "text": user_text})
        self.messages.append({"role": "user", "content": user_text})
        calls: list[dict] = []
        reply = ""
        for step in range(config.MAX_TOOL_STEPS):
            msg = self._chat()
            tool_calls = msg.tool_calls or []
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
            for tc in tool_calls:
                result = dispatch(self.session, tc.function.name, tc.function.arguments)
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
