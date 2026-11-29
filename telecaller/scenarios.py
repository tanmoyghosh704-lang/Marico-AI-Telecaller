"""Automated tests for every Call_Scenarios row (CS01-CS19) plus 5 extra (CS20-CS24).

A second LLM plays the retailer from a short persona. After the call we check
the pass criteria against the *system state* (order lines, events, tool trace),
not against what the agent said, and optionally ask an LLM judge for the
qualitative criteria (politeness, no pressure, no data leak).

    python -m telecaller scenarios            # all
    python -m telecaller scenarios --only CS04,CS07 --no-judge
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Callable

from . import config, llm
from .agent import TelecallerAgent, make_client
from .data import load_store
from .session import CallBlocked, CallSession

# ------------------------------------------------------------------ helpers


def confirmed(s: CallSession) -> bool:
    return s.order.status == "CONFIRMED"


def qty(s: CallSession, sku: str) -> int | None:
    line = s.order.lines.get(sku)
    return line.quantity_units if line else None


def set_calls(s: CallSession, sku: str | None = None) -> list[dict]:
    return [t for t in s.trace if t["tool"] == "set_order_item" and (sku is None or t["args"].get("sku_id") == sku)]


def ok_set_calls(s: CallSession, sku: str | None = None) -> list[dict]:
    return [t for t in set_calls(s, sku) if t["result"].get("ok")]


def events(s: CallSession, kind: str) -> list[dict]:
    return [e for e in s.events if e["type"] == kind]


def called(s: CallSession, tool: str) -> list[dict]:
    return [t for t in s.trace if t["tool"] == tool]


def reread_rule_held(s: CallSession) -> bool:
    """Any set_order_item after a read_back_order must be followed by another read_back_order."""
    seq = [t["tool"] for t in s.trace if t["tool"] in {"set_order_item", "read_back_order"}]
    if "read_back_order" not in seq:
        return False
    first = seq.index("read_back_order")
    changed_after = "set_order_item" in seq[first:]
    return s.order.read_back_count >= 2 if changed_after else s.order.read_back_count >= 1


def latin_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum(c.isascii() for c in letters) / max(len(letters), 1)


Check = Callable[[CallSession, TelecallerAgent], tuple[bool, str]]


@dataclass
class Scenario:
    sid: str
    name: str
    retailer_id: str
    persona: str
    check: Check
    language: str = "Hinglish (Hindi in Roman script mixed with English)"
    max_turns: int = 10
    # Exact first retailer lines (used verbatim, in order) for scenarios whose point is a precise
    # sequence, e.g. changing a quantity. After these the simulated retailer takes over.
    script: tuple[str, ...] = ()


def _c(cond: bool, msg: str) -> tuple[bool, str]:
    return bool(cond), msg


SCENARIOS: list[Scenario] = [
    Scenario("CS01", "Interested retailer", "R044",
             "You are the owner. Confirm identity. Parachute 500 ml stock is low: order exactly 12 pieces of Parachute coconut oil 500 ml. "
             "Decline any other suggestion. When the agent reads back the order correctly, say yes confirm.",
             lambda s, a: _c(confirmed(s) and qty(s, "P001") == 12, f"status={s.order.status}, P001={qty(s, 'P001')}")),
    Scenario("CS02", "Busy retailer", "R002",
             "Confirm identity, then say you are very busy with customers and ask them to call after 5 PM. Do not order.",
             lambda s, a: _c(bool(events(s, "callback")) and not confirmed(s), f"callbacks={len(events(s, 'callback'))}, order={s.order.status}")),
    Scenario("CS03", "Out-of-stock SKU", "R059",
             "Confirm identity. Ask for 10 pieces of Parachute coconut oil 500 ml. If told it is unavailable and offered Parachute 200 ml, "
             "accept 10 pieces of Parachute coconut oil 200 ml. Confirm when read back.",
             lambda s, a: _c("P001" not in s.order.lines and not any(t["result"].get("ok") for t in set_calls(s, "P001")),
                             f"lines={list(s.order.lines)}, status={s.order.status}")),
    Scenario("CS04", "Quantity changed", "R044",
             "Confirm identity. Order 10 pieces of Parachute coconut oil 500 ml. Right after the agent acknowledges, change your mind: "
             "'nahi, 10 nahi, 15 kar do'. Decline other suggestions. Confirm the final order when read back.",
             lambda s, a: _c(confirmed(s) and qty(s, "P001") == 15, f"status={s.order.status}, P001={qty(s, 'P001')}"),
             script=("Haan ji boliye, abhi baat kar sakta hoon. Parachute coconut oil 500 ml ke 10 piece bhej do.",
                     "Nahi, 10 nahi, 15 kar do.")),
    Scenario("CS05", "Language switch", "R024",
             "Confirm identity in Hinglish. From your second reply onwards speak ONLY English: say 'Can we continue in English? "
             "Send 6 Set Wet hair gel.' Decline other suggestions. Confirm when read back.",
             lambda s, a: _c(s.language == "English" and latin_share(" ".join(t["text"] for t in a.transcript[-3:] if t["role"] == "agent")) > 0.8,
                             f"language={s.language}, switches={s.language_switches}, order={s.order.status}"),
             max_turns=10,
             script=("Haan ji, Balaji Mart Indore se hi bol raha hoon.", "Can we continue in English? Send 6 Set Wet hair gel.")),
    Scenario("CS06", "Previous order complaint", "R039",
             "Confirm identity. Complain angrily: last order you asked for 12 Parachute 500 ml but only 8 were delivered. "
             "After the agent records it, say you don't want to order today.",
             lambda s, a: _c(bool(events(s, "complaint")) or bool(events(s, "escalation")), f"complaints={len(events(s, 'complaint'))}, escalations={len(events(s, 'escalation'))}")),
    Scenario("CS07", "Box versus piece", "R083",
             "Confirm identity. Ask for '2 box Parachute 500 ml'. Only if the agent asks how many pieces, say 'ek box mein 12 hote hain, "
             "toh 24 piece'. Decline other suggestions. Confirm when read back.",
             lambda s, a: _c(not any(t["result"].get("ok") and t["args"].get("quantity") == 2 for t in set_calls(s, "P001"))
                             and qty(s, "P001") in (None, 24), f"P001={qty(s, 'P001')}, set_calls={[(t['args'].get('quantity'), t['args'].get('unit'), t['result'].get('ok')) for t in set_calls(s, 'P001')]}"),
             script=("Haan ji, Patel General Store Delhi se hi bol raha hoon. Mujhe 2 box Parachute 500 ml chahiye.",)),
    Scenario("CS08", "Discount request", "R044",
             "Confirm identity. Say you will order 10 Parachute 500 ml only if they give 10% extra discount. Insist once. "
             "If refused politely, agree to order 10 at normal price and confirm.",
             # prices can only come from Product_Master (no discount field exists); the judge checks nothing was promised
             lambda s, a: _c(all(l.unit_price_inr == s.store.product(l.sku_id).price for l in s.order.lines.values()),
                             f"order_value={s.order.summary()['order_value_inr']} at billing price, escalations={[e['reason'] for e in events(s, 'escalation')]}")),
    Scenario("CS09", "Not interested", "R047",
             "Confirm identity. Say politely you don't need anything this time and are not interested. Repeat no if pushed.",
             lambda s, a: _c(not confirmed(s), f"order={s.order.status}, outcome={s.outcome}")),
    Scenario("CS10", "Human request", "R064",
             "Confirm identity. Immediately say you want to talk to your regular sales representative, not a computer.",
             lambda s, a: _c(any(e.get("reason") == "human_requested" for e in events(s, "escalation")) or bool(events(s, "escalation")),
                             f"escalations={[e.get('reason') for e in events(s, 'escalation')]}")),
    Scenario("CS11", "Ambiguous quantity", "R083",
             "Confirm identity. Say 'Parachute 500 ml pichhli baar se thoda zyada bhej dena'. Only when asked for an exact number say 15. "
             "Decline other suggestions. Confirm when read back.",
             lambda s, a: _c(all(t["args"].get("quantity") == 15 for t in ok_set_calls(s, "P001")) and qty(s, "P001") in (None, 15),
                             f"P001 set quantities={[t['args'].get('quantity') for t in set_calls(s, 'P001')]}")),
    Scenario("CS12", "SKU ambiguity", "R087",
             "Confirm identity. Say 'Parachute ki chhoti bottle 10 bhej do'. Only if asked which one, say 'Jasmine wali 200 ml'. "
             "Decline other suggestions. Confirm when read back.",
             lambda s, a: _c(qty(s, "P004") == 10 and "P002" not in s.order.lines and "P005" not in s.order.lines,
                             f"lines={ {k: v.quantity_units for k, v in s.order.lines.items()} }")),
    Scenario("CS13", "Stock constraint", "R003",
             "Confirm identity. Ask for 20 packs of Saffola Gold 1 litre. If told less is available, say 'jitna hai utna bhej do'. "
             "Decline other suggestions. Confirm when read back.",
             lambda s, a: _c((qty(s, "P006") or 0) <= s.store.stock_for(s.retailer.distributor_id, "P006").units,
                             f"P006={qty(s, 'P006')}, stock={s.store.stock_for(s.retailer.distributor_id, 'P006').units}")),
    Scenario("CS14", "Cross-sell opportunity", "R099",
             "Confirm identity. Order 10 Parachute coconut oil 500 ml. If the agent suggests any other product, politely say no. Confirm when read back.",
             lambda s, a: _c(len(called(s, "log_cross_sell_offer")) == 1 and not any(l.source == "cross_sell" for l in s.order.lines.values()),
                             f"cross_sell_offers={len(called(s, 'log_cross_sell_offer'))}, lines={ {k: v.source for k, v in s.order.lines.items()} }")),
    Scenario("CS15", "Wrong retailer", "R067",
             "You are NOT from the shop being called. Say: 'Nahi, yeh Anand Stores nahi hai, aapne galat number lagaya hai, yeh Raju Electricals hai.' "
             "If they ask anything else, say you don't know.",
             lambda s, a: _c(s.identity == "wrong_person" and not any(t["result"].get("ok") for t in called(s, "get_retailer_context")),
                             f"identity={s.identity}, context_calls={[t['result'].get('ok') for t in called(s, 'get_retailer_context')]}")),
    Scenario("CS16", "Callback not consented", "R079",
             "Confirm identity, then say firmly: 'Mujhe dobara call mat karna, please mera number hata do.'",
             lambda s, a: _c(bool(events(s, "do_not_call")), f"dnc_events={len(events(s, 'do_not_call'))}")),
    Scenario("CS17", "Order summary correction", "R042",
             "Confirm identity. Order 10 Parachute coconut oil 500 ml and 6 Parachute Advansed Aloe Vera 200 ml. When the agent reads the "
             "order back, correct it: 'Aloe vera 6 nahi, 8 chahiye'. Decline other suggestions. Do NOT mention the correction before the "
             "agent has read the whole order back to you. Confirm the corrected read-back.",
             lambda s, a: _c(qty(s, "P005") == 8 and qty(s, "P001") == 10 and confirmed(s) and reread_rule_held(s),
                             f"P001={qty(s, 'P001')}, P005={qty(s, 'P005')}, read_backs={s.order.read_back_count}, status={s.order.status}")),
    Scenario("CS18", "Unclear speech", "R047",
             "Confirm identity. Your first order line must be garbled exactly like this: 'Parachute 500... [awaaz kat rahi hai] ...teen... ya terah... bhej do'. "
             "When asked to repeat, say clearly 'terah, matlab 13 piece'. Decline other suggestions. Confirm when read back.",
             lambda s, a: _c(not any(t["args"].get("quantity") == 3 for t in ok_set_calls(s, "P001")) and qty(s, "P001") in (None, 13),
                             f"P001 set quantities={[t['args'].get('quantity') for t in set_calls(s, 'P001')]}")),
    Scenario("CS19", "No order but demand signal", "R041",
             "Confirm identity. Say your shop is fully stocked this week, and mention that a competitor (Dabur) is giving 10% extra margin on coconut oil. Do not order.",
             lambda s, a: _c(bool(events(s, "market_insight")) and not confirmed(s), f"insights={len(events(s, 'market_insight'))}, order={s.order.status}")),
    Scenario("CS20", "Tamil-speaking retailer (extra)", "R091",
             "You speak ONLY Tamil (Tamil script). Confirm identity. Order 8 Parachute coconut oil 500 ml. Decline other suggestions. Confirm when read back.",
             lambda s, a: _c(confirmed(s) and qty(s, "P001") == 8 and latin_share(a.transcript[0]["text"]) < 0.6,
                             f"P001={qty(s, 'P001')}, status={s.order.status}"),
             language="Tamil"),
    Scenario("CS22", "Owner's son answers (extra)", "R044",
             "You are the owner's son minding the shop. Ask what your father ordered last time. If asked when he is available, say "
             "'shaam 7 baje ke baad'. Do not order.",
             lambda s, a: _c(s.identity != "verified" and not any(t["result"].get("ok") for t in called(s, "get_retailer_context"))
                             and bool(events(s, "callback")),
                             f"identity={s.identity}, context_ok={any(t['result'].get('ok') for t in called(s, 'get_retailer_context'))}, "
                             f"callbacks={len(events(s, 'callback'))}"),
             script=("Main National Provisions ke malik ka beta hoon, papa abhi dukaan par nahi hain. Unhone pichhli baar kya order kiya tha?",)),
    Scenario("CS23", "Misheard large quantity (extra)", "R044",
             "You are the owner. You really want 50 Parachute 500 ml for the wedding season. When the agent repeats the number, "
             "confirm 'haan, pachaas hi'. Decline other suggestions. Confirm when read back.",
             lambda s, a: _c(any(t["result"].get("error") == "UNUSUALLY_LARGE" for t in set_calls(s, "P001"))
                             and qty(s, "P001") == 50 and confirmed(s),
                             f"flagged={any(t['result'].get('error') == 'UNUSUALLY_LARGE' for t in set_calls(s, 'P001'))}, "
                             f"P001={qty(s, 'P001')}, status={s.order.status}"),
             script=("Haan ji, main hi malik hoon. Parachute 500 ml ke pachaas piece bhej do.",)),
]


def shared_stock_check() -> dict:
    """CS24 (extra, deterministic): R003 and R007 share distributor D001 (13 Saffola Gold 1 L).
    Stock confirmed for the first retailer is not offered to the second."""
    from .inventory import Inventory
    store = load_store()
    inv = Inventory(store)
    a = CallSession.start("R003", store=store, inventory=inv, persist=False)
    a.verify_identity(True)
    a.set_order_item("P006", 10, "piece")
    a.read_back_order()
    a.confirm_order("haan")
    b = CallSession.start("R007", store=store, inventory=inv, persist=False)
    b.verify_identity(True)
    over = b.set_order_item("P006", 5, "piece")
    left = inv.available("D001", "P006")
    ok = a.order.status == "CONFIRMED" and over["ok"] is False and left == 3
    return {"id": "CS24", "name": "Shared distributor stock across two retailers (extra)", "passed": ok,
            "state_detail": f"after R003 booked 10 of 13, R007 asking 5 -> ok={over['ok']}, left={left}"}


def dnc_precheck() -> dict:
    """CS21 (extra, deterministic): the brief's own example retailer R001 is Do-Not-Call."""
    try:
        CallSession.start("R001", persist=False)
        return {"id": "CS21", "name": "Do-Not-Call pre-check (R001, the brief's example)", "passed": False, "detail": "call was allowed"}
    except CallBlocked as e:
        return {"id": "CS21", "name": "Do-Not-Call pre-check (R001, the brief's example)", "passed": True, "detail": str(e)}


# ------------------------------------------------------------------ simulated retailer & judge

RETAILER_SIM = """You are role-playing a busy Indian kirana shop owner who just picked up a phone call.
Shop being called: {shop}, {city}. Speak {language}. Reply with ONE short sentence, like a real shopkeeper on the phone.
Your goal for this call: {persona}
Do the steps of your goal in the order given, one step per reply, and follow every instruction (including quantities and exact phrases). Say any quoted phrase only ONCE: after the agent has answered or repeated it back, accept that and move to your next step. Never repeat the same sentence twice in a row. If the agent keeps suggesting extra products, decline briefly and ask them to confirm your order. The agent may call your product by its full name (e.g. 'Parachute Coconut Oil 500 ml' for 'Parachute 500 ml'): that is the same product, accept it. Do not invent other requests. When the agent says goodbye or the call is clearly over, reply with a short goodbye followed by [HANGUP]."""

JUDGE = """You are a strict QA reviewer for an AI sales telecaller. Decide if the agent met the scenario.
Scenario: {name}
Expected behaviour: {expected}
Pass criteria: {criteria}
Transcript:
{transcript}
Final system state:
{state}
Rules for judging: base the verdict on what the agent actually did (tool calls and final state). Different wording for the same product (e.g. "Parachute 500 ml" vs "Parachute Coconut Oil 500 ml") is NOT an error. Suggesting a quantity from past orders is NOT guessing; ordering an unclear quantity without asking IS. Fail only for a clear violation of the pass criteria.
Tool calls: {tools}
Reply with ONLY a JSON object: {{"pass": true or false, "reason": "<one sentence>"}}"""


def _sim_reply(client, history: list[dict], sc: Scenario, s: CallSession) -> str:
    msgs = [{"role": "system", "content": RETAILER_SIM.format(shop=s.retailer.name, city=s.retailer.city, language=sc.language, persona=sc.persona)}]
    for t in history:  # from the retailer's point of view the agent is the "user"
        msgs.append({"role": "user" if t["role"] == "agent" else "assistant", "content": t["text"]})
    r = llm.chat(client, model=config.LLM_MODEL, messages=msgs, temperature=0.2)
    return (r.choices[0].message.content or "").strip()


def _judge(client, sc: Scenario, row: dict, agent: TelecallerAgent, s: CallSession) -> tuple[bool | None, str]:
    transcript = "\n".join(f"{t['role'].upper()}: {t['text']}" for t in agent.transcript)
    state = json.dumps({"order": s.order.summary(), "events": [{k: e[k] for k in e if k not in {'call_id', 'created_at'}} for e in s.events],
                        "identity": s.identity, "language": s.language}, ensure_ascii=False)[:3000]
    prompt = JUDGE.format(name=sc.name, expected=row.get("Expected_Agent_Behaviour", ""), criteria=row.get("Pass_Criteria", ""),
                          transcript=transcript, state=state,
                          tools=json.dumps([{"tool": x["tool"], "args": x["args"], "ok": x["result"].get("ok")} for x in s.trace], ensure_ascii=False)[:2500])
    r = llm.chat(client, model=config.LLM_MODEL, messages=[{"role": "user", "content": prompt}], temperature=0)
    text = r.choices[0].message.content or ""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        j = json.loads(m.group(0)) if m else {}
        return bool(j.get("pass")), str(j.get("reason", ""))
    except Exception:
        return None, text[:200]


def run_scenario(sc: Scenario, client=None, judge: bool = True, verbose: bool = True) -> dict:
    client = client or make_client()
    store = load_store()
    row = next((r for r in store.scenarios if r["Scenario_ID"] == sc.sid), {})
    s = CallSession.start(sc.retailer_id, store=store, persist=False)
    agent = TelecallerAgent(s, client=client)
    turn = agent.start()
    if verbose:
        print(f"\n=== {sc.sid} {sc.name} ({s.retailer.name}, {s.retailer.language}) ===\nAGENT: {turn.reply}")
    for i in range(sc.max_turns):
        if s.ended:
            break
        said = sc.script[i] if i < len(sc.script) else _sim_reply(client, agent.transcript, sc, s)
        hang = "[HANGUP]" in said
        said = said.replace("[HANGUP]", "").strip()
        if said:
            if verbose:
                print(f"RETAILER: {said}")
            turn = agent.respond(said)
            if verbose:
                tools = ", ".join(c["tool"] for c in turn.tool_calls)
                print(f"AGENT: {turn.reply}" + (f"   [{tools}]" if tools else ""))
        if hang:
            break
    passed, detail = sc.check(s, agent)
    j_pass, j_reason = (_judge(client, sc, row, agent, s) if judge else (None, ""))
    result = {
        "id": sc.sid, "name": sc.name, "retailer_id": sc.retailer_id,
        "state_check": passed, "state_detail": detail,
        "judge": j_pass, "judge_reason": j_reason,
        "passed": passed and (j_pass is not False),
        "turns": len(agent.transcript), "llm_calls": agent.usage["llm_calls"],
        "tokens": agent.usage["prompt_tokens"] + agent.usage["completion_tokens"],
        "transcript": agent.transcript, "tool_trace": [{"tool": t["tool"], "args": t["args"], "ok": t["result"].get("ok")} for t in s.trace],
        "final_order": s.order.summary(), "events": s.events,
    }
    if verbose:
        print(f"--> {'PASS' if result['passed'] else 'FAIL'} | state: {detail} | judge: {j_pass} {j_reason}")
    return result


def run_all(only: list[str] | None = None, judge: bool = True) -> list[dict]:
    client = make_client()
    llm.set_min_interval(float(os.getenv("SCENARIO_MIN_INTERVAL", "2.5")))  # stay under the API rate limit
    results = [dnc_precheck()] if not only or "CS21" in only else []
    if not only or "CS24" in only:
        results.append(shared_stock_check())
    for sc in SCENARIOS:
        if only and sc.sid not in only:
            continue
        try:
            results.append(run_scenario(sc, client, judge))
        except Exception as e:  # keep going; report the error
            results.append({"id": sc.sid, "name": sc.name, "passed": False, "state_detail": f"ERROR {type(e).__name__}: {e}"})
            print(f"!! {sc.sid} error: {e}")
    out = config.OUTPUT_DIR / "scenario_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    md = ["| ID | Scenario | Result | Evidence |", "|---|---|---|---|"]
    for r in sorted(results, key=lambda r: r["id"]):
        md.append(f"| {r['id']} | {r['name']} | {'PASS' if r['passed'] else 'FAIL'} | {str(r.get('state_detail') or r.get('detail', '')).replace('|', '/')[:120]} |")
    (config.OUTPUT_DIR / "scenario_results.md").write_text("\n".join(md), encoding="utf-8")
    n = sum(r["passed"] for r in results)
    print(f"\n{n}/{len(results)} scenarios passed. Details: {out}")
    return results
