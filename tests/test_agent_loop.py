"""Runs a full call through TelecallerAgent with a scripted fake LLM (no network).

Checks the OpenAI-format plumbing: tool calls are executed, tool results are fed
back with matching ids, and the order ends up confirmed.
"""
import json
from types import SimpleNamespace as NS

from telecaller.agent import TelecallerAgent
from telecaller.data import load_store
from telecaller.session import CallSession


def _tc(i, name, args):
    return NS(id=f"call-{i}", type="function", function=NS(name=name, arguments=json.dumps(args)))


def _msg(content=None, tool_calls=None):
    return NS(choices=[NS(message=NS(content=content, tool_calls=tool_calls))], usage=NS(prompt_tokens=100, completion_tokens=20))


class FakeLLM:
    """Returns pre-scripted responses and records every request."""

    def __init__(self, script):
        self.script, self.requests = list(script), []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        self.requests.append(json.loads(json.dumps(kw["messages"], default=str)))
        return self.script.pop(0)


def test_full_call_with_fake_llm():
    script = [
        _msg("नमस्ते जी, मैं Marico से आशा बोल रही हूँ। क्या मेरी बात National Provisions, Indore से हो रही है?"),
        _msg(tool_calls=[_tc(1, "verify_identity", {"is_correct_retailer": True}), _tc(2, "get_retailer_context", {})]),
        _msg("धन्यवाद जी! क्या दो मिनट बात कर सकते हैं?"),
        _msg(tool_calls=[_tc(3, "find_products", {"query": "Parachute coconut oil 500 ml"})]),
        _msg(tool_calls=[_tc(4, "set_order_item", {"sku_id": "P001", "quantity": 15, "unit": "piece"})]),
        _msg(tool_calls=[_tc(5, "read_back_order", {})]),
        _msg("Parachute 500 ml के 15 पीस, कुल 2640 रुपये। क्या मैं ऑर्डर कन्फर्म कर दूँ?"),
        _msg(tool_calls=[_tc(6, "confirm_order", {"retailer_confirmation": "haan confirm"})]),
        _msg(tool_calls=[_tc(7, "end_call", {"outcome": "order_placed"})]),
        _msg("धन्यवाद जी, आपका ऑर्डर हो गया।"),
    ]
    fake = FakeLLM(script)
    s = CallSession.start("R044", store=load_store(), persist=False)
    a = TelecallerAgent(s, client=fake, model="fake")
    assert "Marico" in a.start().reply
    a.respond("Haan ji, bol raha hoon")
    t = a.respond("Parachute 500 ml ke 15 bhej do")
    assert "15" in t.reply
    a.respond("Haan confirm")
    assert s.order.status == "CONFIRMED" and s.order.lines["P001"].quantity_units == 15
    assert s.ended and s.outcome == "order_placed"
    # every tool result was returned with the id of the call that produced it
    last = fake.requests[-1]
    ids = {tc["id"] for m in last if m["role"] == "assistant" and m.get("tool_calls") for tc in m["tool_calls"]}
    answered = {m["tool_call_id"] for m in last if m["role"] == "tool"}
    assert ids == answered and len(ids) == 7


def test_language_switch_rebuilds_prompt():
    script = [
        _msg("Namaste ji"),
        _msg(tool_calls=[_tc(1, "verify_identity", {"is_correct_retailer": True}), _tc(2, "set_language", {"language": "English"})]),
        _msg("Sure, we can continue in English."),
    ]
    s = CallSession.start("R024", store=load_store(), persist=False)
    a = TelecallerAgent(s, client=FakeLLM(script), model="fake")
    a.start()
    a.respond("Can we talk in English?")
    assert s.language == "English" and "speak English" in a.messages[0]["content"]
