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


def test_llm_retries_rate_limit(monkeypatch):
    from types import SimpleNamespace as NS
    from telecaller import llm

    class Busy(Exception):  # stands in for openai.RateLimitError (constructor differs across SDK versions)
        response = NS(headers={"retry-after": "1"})

    monkeypatch.setattr(llm, "_RETRYABLE", (Busy,))
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    calls = {"n": 0}

    def create(**kw):
        calls["n"] += 1
        if calls["n"] < 3:
            raise Busy("Rate limit exceeded")
        return "ok"

    client = NS(chat=NS(completions=NS(create=create)))
    assert llm.chat(client, model="m", messages=[]) == "ok"
    assert calls["n"] == 3


def test_human_request_adds_escalation_note():
    from tests.fake_llm import ScriptedLLM, msg
    store = load_store()
    s = CallSession.start("R064", store=store, persist=False)
    agent = TelecallerAgent(s, client=ScriptedLLM([msg("Namaste"), msg("Ji, ek sales representative aapko call karega.")]))
    agent.start()
    agent.respond("Mujhe apne regular sales representative se baat karni hai, computer se nahi.")
    last_user = [m for m in agent.messages if m["role"] == "user"][-1]["content"]
    assert "escalate_to_human" in last_user            # the model is told to escalate
    assert agent.transcript[1]["text"].startswith("Mujhe")  # but the transcript keeps the retailer's own words
    assert "SYSTEM NOTE" not in agent.transcript[1]["text"]


def test_box_is_never_booked_as_pieces():
    from tests.fake_llm import ScriptedLLM, msg, tc
    store = load_store()
    s = CallSession.start("R083", store=store, persist=False)
    script = [msg("Namaste"),
              msg(tool_calls=[tc(1, "set_order_item", {"sku_id": "P001", "quantity": 2, "unit": "piece"})]),  # model wrongly says piece
              msg("Ji, ek box mein kitne piece hote hain?")]
    agent = TelecallerAgent(s, client=ScriptedLLM(script))
    agent.start()
    turn = agent.respond("Mujhe 2 box Parachute 500 ml chahiye.")
    assert "P001" not in s.order.lines                     # nothing was booked
    assert turn.tool_calls[0]["result"].get("ok") is False  # tool asked for clarification instead


def test_market_info_and_no_order_notes():
    from tests.fake_llm import ScriptedLLM, msg
    s = CallSession.start("R041", store=load_store(), persist=False)
    agent = TelecallerAgent(s, client=ScriptedLLM([msg("Namaste"), msg("Ji, theek hai.")]))
    agent.start()
    agent.respond("Shop poori tarah stocked hai, aur Dabur coconut oil pe 10% extra margin de raha hai.")
    sent = [m for m in agent.messages if m["role"] == "user"][-1]["content"]
    assert "log_market_insight" in sent and "do not need an order" in sent


def test_cross_sell_offer_is_logged_even_if_model_forgets():
    from tests.fake_llm import ScriptedLLM, msg, tc
    from telecaller.recommender import recommendations
    store = load_store()
    s = CallSession.start("R099", store=store, persist=False)
    cand = recommendations(store, s.inventory, s.retailer, set())["cross_sell"]
    name = store.product(cand["sku_id"]).name
    script = [msg("Namaste"),
              msg(tool_calls=[tc(1, "verify_identity", {"is_correct_retailer": True})]),
              msg(f"Ek aur cheez: {name} achha chalta hai, 4 rakh lun?"),
              msg(tool_calls=[tc(2, "read_back_order", {})]),
              msg("Theek hai.")]
    agent = TelecallerAgent(s, client=ScriptedLLM(script))
    agent.start()
    agent.respond("Haan ji, Modern Daily Needs bol raha hoon.")  # model verifies, then pitches the cross-sell in speech
    agent.respond("Nahi chahiye.")                               # model goes to read-back without logging the offer
    offers = [e for e in s.events if e["type"] == "cross_sell_offer"]
    assert len(offers) == 1 and offers[0]["sku_id"] == cand["sku_id"] and offers[0]["accepted"] is False


def test_only_this_stops_further_offers():
    from tests.fake_llm import ScriptedLLM, msg, tc
    s = CallSession.start("R099", store=load_store(), persist=False)
    script = [msg("Namaste"),
              msg(tool_calls=[tc(1, "verify_identity", {"is_correct_retailer": True}),
                              tc(2, "set_order_item", {"sku_id": "P001", "quantity": 10, "unit": "piece"})]),
              msg("Ji, 10 daal diya."), msg("Theek hai.")]
    agent = TelecallerAgent(s, client=ScriptedLLM(script))
    agent.start()
    agent.respond("10 Parachute coconut oil 500 ml chahiye.")
    agent.respond("Bas 10 Parachute hi confirm kar dijiye.")
    sent = [m for m in agent.messages if m["role"] == "user"][-1]["content"]
    assert "NO further replenish items" in sent
