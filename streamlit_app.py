"""Marico AI Telecaller: reviewer app.

Pick a retailer, start the call, and play the retailer by typing or speaking.
Everything the agent decides is visible on the right: order state, retailer
context (only after identity is verified), tool calls, tickets and the final
JSON order record.

Run locally:  streamlit run streamlit_app.py
"""
from __future__ import annotations

import hashlib
import json
import os

import pandas as pd
import streamlit as st

from telecaller import config
from telecaller.agent import TelecallerAgent, make_client
from telecaller.data import load_store
from telecaller.inventory import Inventory
from telecaller.planner import call_plan
from telecaller.recommender import recommendations
from telecaller.session import CallBlocked, CallSession

st.set_page_config(page_title="Marico AI Telecaller", page_icon="📞", layout="wide")

MAX_TURNS = int(os.getenv("APP_MAX_TURNS", "40"))
MAX_CALLS = int(os.getenv("APP_MAX_CALLS", "20"))
DEMO_RETAILERS = {
    "R044": "Normal order (Hindi)",
    "R059": "Parachute 500 ml out of stock",
    "R003": "Low stock: Saffola Gold 1 L = 13",
    "R087": "'Parachute chhoti bottle' is ambiguous",
    "R024": "Try switching Hindi -> English",
    "R091": "Tamil-speaking retailer",
    "R080": "Assamese (voice falls back to Hindi)",
    "R001": "Do-Not-Call: call is blocked",
}
TRY_LINES = [
    ("Normal order", "Haan ji bol raha hoon. Parachute 500 ml ke 15 piece bhej do."),
    ("Box vs piece", "Parachute 500 ml ke 2 box bhej dena."),
    ("Vague quantity", "Pichhli baar se thoda zyada bhej dena."),
    ("Change midway", "Nahi nahi, 10 nahi 15 kar do."),
    ("Ambiguous SKU", "Parachute ki chhoti bottle 10 bhej do."),
    ("Discount", "10% extra discount doge toh order dunga."),
    ("Complaint", "Pichhli baar 12 manga tha, sirf 8 aaye!"),
    ("Busy", "Abhi busy hoon, 5 baje ke baad call karo."),
    ("Human", "Mujhe apne sales wale se baat karni hai."),
    ("Language switch", "Can we continue in English please?"),
    ("Wrong number", "Galat number hai, yeh Raju Electricals hai."),
    ("Do not call", "Mujhe dobara call mat karna."),
]


# ------------------------------------------------------------------ resources
@st.cache_resource
def get_store():
    return load_store()


def get_key(name: str) -> str | None:
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass
    return os.getenv(name)


FAKE = bool(os.getenv("TELECALLER_FAKE_LLM"))  # test hook for UI screenshots only


def get_client(key: str):
    if FAKE:
        from tests.fake_llm import ScriptedLLM

        return ScriptedLLM()
    return _real_client(key)


@st.cache_resource
def _real_client(key: str):
    return make_client(api_key=key)


store = get_store()
ss = st.session_state
ss.setdefault("calls", 0)

# ------------------------------------------------------------------ passcode gate
passcode = get_key("APP_PASSCODE")
if passcode and not ss.get("authed"):
    st.title("📞 Marico AI Telecaller")
    st.caption("Enter the passcode from the submission README / slides.")
    if st.text_input("Passcode", type="password") == passcode:
        ss.authed = True
        st.rerun()
    st.stop()

llm_key = get_key(config.LLM_API_KEY_ENV) or ("fake" if FAKE else None)
sarvam_key = get_key("SARVAM_API_KEY")


# ------------------------------------------------------------------ helpers
def retailer_label(rid: str) -> str:
    r = store.retailer(rid)
    tag = f" · ⭐ {DEMO_RETAILERS[rid]}" if rid in DEMO_RETAILERS else ""
    dnc = " · 🚫 DNC" if r.do_not_call else ""
    return f"{rid} · {r.name} · {r.city} · {r.language}{dnc}{tag}"


def speak(text: str, language: str) -> bytes | None:
    if not (ss.get("voice_on") and sarvam_key and text):
        return None
    try:
        from telecaller.speech import synthesize

        return synthesize(text, sarvam_key, language)
    except Exception as e:
        st.toast(f"TTS unavailable: {e}")
        return None


def add_agent_msg(text: str, tools: list[dict]):
    s: CallSession = ss.session
    ss.msgs.append({"role": "assistant", "text": text, "tools": tools, "audio": speak(text, s.speech_language), "new": True})


def start_call(rid: str, lang: str | None):
    ss.pop("start_error", None)
    if ss.calls >= MAX_CALLS:
        ss.start_error = "Call limit for this browser session reached. Refresh the page to start over."
        return
    try:
        s = CallSession.start(rid, store=store, inventory=Inventory(store), persist=False, override_language=lang)
    except CallBlocked as e:
        ss.session, ss.agent, ss.msgs = None, None, []
        ss.start_error = f"🚫 {e}\n\nThe planner never schedules this retailer and the session refuses to dial."
        return
    if not llm_key:
        ss.start_error = f"No LLM key configured. Add {config.LLM_API_KEY_ENV} to Streamlit secrets or .env."
        return
    ss.session, ss.msgs, ss.turns = s, [], 0
    ss.agent = TelecallerAgent(s, client=get_client(llm_key), channel="voice")
    ss.calls += 1
    with st.spinner("Dialling… Asha is greeting the retailer"):
        try:
            t = ss.agent.start()
            add_agent_msg(t.reply, t.tool_calls)
        except Exception as e:
            ss.start_error = f"LLM error: {e}"


def handle_retailer(text: str, via_voice: bool = False):
    s: CallSession = ss.session
    if not text or s is None or s.ended:
        return
    if ss.turns >= MAX_TURNS:
        st.warning("Turn limit reached for this call.")
        return
    ss.turns += 1
    ss.msgs.append({"role": "user", "text": text, "voice": via_voice})
    with st.spinner("Asha is thinking…"):
        try:
            t = ss.agent.respond(text)
            add_agent_msg(t.reply, t.tool_calls)
        except Exception as e:
            ss.msgs.append({"role": "assistant", "text": f"⚠️ LLM error: {e}", "tools": []})


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("📞 Start a call")
    ids = list(DEMO_RETAILERS) + [r for r in store.retailers if r not in DEMO_RETAILERS]
    rid = st.selectbox("Retailer (⭐ = good demo cases)", ids, format_func=retailer_label)
    lang_choice = st.radio("Conversation language", ["Retailer's preference", "English", "Hindi"], horizontal=True,
                           help="Override so you can follow a Tamil/Gujarati retailer in English or Hindi.")
    ss.voice_on = st.toggle("🔊 Speak replies (Sarvam Bulbul)", value=bool(sarvam_key), disabled=not sarvam_key)
    c1, c2 = st.columns(2)
    if c1.button("📞 Call", type="primary", use_container_width=True):
        start_call(rid, None if lang_choice.startswith("Retailer") else lang_choice)
    if c2.button("⏹ Hang up", use_container_width=True) and ss.get("session") and not ss.session.ended:
        ss.session.end_call("no_order", "Retailer hung up (UI)")
    with st.expander("💡 Lines to try (surprise scenarios)"):
        for name, line in TRY_LINES:
            st.markdown(f"**{name}**  \n`{line}`")
    st.caption(f"Model: {config.LLM_MODEL} · STT {config.STT_MODEL} · TTS {config.TTS_MODEL}  \n"
               f"Data snapshot: {config.REFERENCE_DATE} · All data synthetic.")

# ------------------------------------------------------------------ main
st.title("Marico AI Telecaller")
st.caption("An AI sales agent that calls General Trade retailers, recommends from purchase history, checks distributor stock, "
           "captures and confirms the order, and escalates when it should. You play the retailer.")

tab_call, tab_plan, tab_tests, tab_how = st.tabs(["📞 Live call", "📅 Today's call plan", "🧪 Scenario tests", "⚙️ How it works"])

with tab_call:
    if ss.get("start_error"):
        st.error(ss.start_error)
    s: CallSession | None = ss.get("session")
    if not s:
        st.info("Choose a retailer in the sidebar and press **Call**. Asha (the agent) speaks first, as on a real outbound call.")
    else:
        left, right = st.columns([3, 2], gap="large")
        with left:
            r = s.retailer
            badge = {"DRAFT": "🟡 Draft", "READ_BACK": "🔵 Read back", "CONFIRMED": "🟢 Confirmed", "CANCELLED": "⚪ Cancelled"}[s.order.status]
            st.subheader(f"{r.name}, {r.city}")
            st.caption(f"{r.retailer_id} · prefers {r.language} · speaking {s.speech_language} · distributor {r.distributor_id} · "
                       f"order {badge}" + (f" · call ended ({s.outcome})" if s.ended else ""))
            chat = st.container(height=480)
            if not s.ended:
                typed = st.chat_input("Reply as the retailer (Hindi, Hinglish, English, Tamil…)")
                audio = st.audio_input("…or speak your reply", key=f"mic_{s.call_id}") if sarvam_key else None
                if typed:
                    handle_retailer(typed)
                    st.rerun()  # redraw header + panels with the new state
                elif audio is not None:
                    data = audio.getvalue()
                    h = hashlib.md5(data).hexdigest()
                    if h != ss.get("last_audio"):
                        ss.last_audio = h
                        try:
                            from telecaller.speech import transcribe

                            with st.spinner("Transcribing (Sarvam Saaras)…"):
                                heard = transcribe(data, sarvam_key)
                            if heard["text"]:
                                handle_retailer(heard["text"], via_voice=True)
                                st.rerun()
                            else:
                                st.warning("Didn't catch that. Please try again.")
                        except Exception as e:
                            st.error(f"STT error: {e}")
            with chat:
                for m in ss.msgs:
                    with st.chat_message("assistant" if m["role"] == "assistant" else "user",
                                         avatar="🧑‍💼" if m["role"] == "assistant" else "🏪"):
                        st.write(("🎤 " if m.get("voice") else "") + m["text"])
                        if m.get("audio"):
                            st.audio(m["audio"], format="audio/mp3", autoplay=m.get("new", False))
                            m["new"] = False
                        if m.get("tools"):
                            st.caption("⚙️ " + " → ".join(
                                f"{c['tool']}{'' if c['result'].get('ok', True) else ' ✗'}" for c in m["tools"]))
        with right:
            t_order, t_ret, t_trace, t_events, t_json = st.tabs(["🧾 Order", "🏪 Retailer", "⚙️ Decisions", "🎫 Tickets", "{ } JSON"])
            with t_order:
                summ = s.order.summary()
                st.metric("Order value (billing price)", f"₹{summ['order_value_inr']:,.0f}", f"{summ['total_units']} units")
                if summ["lines"]:
                    st.dataframe(pd.DataFrame(summ["lines"])[["product", "pack_size", "quantity_units", "line_value_inr"]]
                                 .rename(columns={"quantity_units": "qty", "line_value_inr": "value ₹"}),
                                 hide_index=True, use_container_width=True)
                else:
                    st.caption("No lines yet.")
                st.caption(f"Status: **{s.order.status}** · read-backs: {s.order.read_back_count} · changes: {len(s.order.history)}")
                if s.order.status == "CONFIRMED":
                    st.success(f"Order {s.order.order_id} confirmed: \"{s.order.confirmation_evidence}\"")
            with t_ret:
                if s.identity != "verified":
                    st.info("🔒 Purchase history stays hidden until the person on the line is verified "
                            + ("(wrong person: nothing was disclosed)." if s.identity == "wrong_person" else "."))
                else:
                    st.markdown(f"**{r.name}** · {r.outlet_type} · {r.segment} · buys every ~{r.purchase_frequency_days} days · "
                                f"typical order ₹{r.typical_order_value:,.0f} · window {r.calling_window}")
                    rec = recommendations(store, s.inventory, r, set(s.cross_sell_offered))
                    st.markdown("**Due for replenishment** (suggested qty capped at stock)")
                    st.dataframe(pd.DataFrame(rec["replenish"])[["product", "last_qty", "suggested_qty", "available_units", "due_ratio"]]
                                 .rename(columns={"last_qty": "last", "suggested_qty": "suggest", "available_units": "stock", "due_ratio": "due"}),
                                 hide_index=True, use_container_width=True)
                    if rec["cross_sell"]:
                        cs = rec["cross_sell"]
                        st.markdown(f"**One cross-sell:** {cs['product']} × {cs['trial_qty']}: {cs['reason']} "
                                    f"(margin ₹{cs['retailer_margin_per_unit']:.0f}/unit)")
            with t_trace:
                if not s.trace:
                    st.caption("Tool calls appear here.")
                for i, t in enumerate(s.trace, 1):
                    ok = t["result"].get("ok", True)
                    with st.expander(f"{i}. {'✅' if ok else '⚠️'} {t['tool']}({', '.join(f'{k}={v}' for k, v in t['args'].items())})"[:110]):
                        st.json(t["result"], expanded=False)
            with t_events:
                if not s.events:
                    st.caption("Callbacks, complaints, escalations, DNC requests and market insights appear here.")
                for e in s.events:
                    st.markdown(f"**{e['type']}** `{e['event_id']}`  \n" + ", ".join(f"{k}: {v}" for k, v in e.items()
                                if k not in {"type", "event_id", "call_id", "retailer_id", "distributor_id", "created_at"}))
            with t_json:
                rec = s.call_record()
                if s.order.status == "CONFIRMED":
                    st.download_button("⬇️ Order JSON (for the distributor OMS)", json.dumps(s.order.record(), indent=2, ensure_ascii=False),
                                       file_name=f"{s.order.order_id}.json", mime="application/json", use_container_width=True)
                st.download_button("⬇️ Full call record", json.dumps({**rec, "transcript": ss.agent.transcript}, indent=2, ensure_ascii=False),
                                   file_name=f"{s.call_id}.json", mime="application/json", use_container_width=True)
                st.json(s.order.record() if s.order.status == "CONFIRMED" else rec, expanded=False)

with tab_plan:
    st.subheader("Who the agent calls today, and why")
    st.caption("Due ratio = days since the last order ÷ the retailer's purchase frequency. Do-Not-Call retailers are never dialled. "
               "Each call goes in the retailer's preferred window, highest expected value first.")
    plan = pd.DataFrame(call_plan(store))
    c1, c2, c3 = st.columns(3)
    c1.metric("Call today", int((plan.decision == "CALL").sum()))
    c2.metric("Wait", int((plan.decision == "WAIT").sum()))
    c3.metric("Skip (Do-Not-Call)", int((plan.decision == "SKIP").sum()))
    window = st.multiselect("Calling window", sorted(plan.calling_window.unique()))
    view = plan[plan.calling_window.isin(window)] if window else plan
    st.dataframe(view, hide_index=True, use_container_width=True)

with tab_tests:
    st.subheader("Automated scenario tests (all Call_Scenarios rows + 2 extra)")
    path = config.OUTPUT_DIR / "scenario_results.json"
    if path.exists():
        res = json.loads(path.read_text(encoding="utf-8"))
        st.metric("Passed", f"{sum(r['passed'] for r in res)}/{len(res)}")
        st.dataframe(pd.DataFrame([{"ID": r["id"], "Scenario": r["name"], "Result": "✅ PASS" if r["passed"] else "❌ FAIL",
                                    "System-state evidence": r.get("state_detail") or r.get("detail"),
                                    "Judge": r.get("judge_reason", "")} for r in sorted(res, key=lambda r: r["id"])]),
                     hide_index=True, use_container_width=True)
        for r in sorted(res, key=lambda r: r["id"]):
            if r.get("transcript"):
                with st.expander(f"{r['id']} {r['name']}: transcript"):
                    for t in r["transcript"]:
                        st.markdown(f"**{'Agent' if t['role'] == 'agent' else 'Retailer'}:** {t['text']}")
    else:
        st.info("Run `python -m telecaller scenarios` to generate outputs/scenario_results.json.")

with tab_how:
    st.subheader("How it works")
    st.markdown("""
**The LLM talks; deterministic code decides.** The model (Sarvam-105B) holds the conversation in the retailer's language.
Every business fact and rule lives in tested Python tools it must call:

| Decision | Rule |
|---|---|
| When to call | due ratio = days since last order ÷ purchase frequency; call if ≥ 0.8 or the due items are worth ≥ 1 typical order; never call Do-Not-Call; use the preferred window |
| What to recommend | SKUs where days since last order ≥ 75% of their cycle (last qty ÷ avg monthly qty × 30 days), ranked by value at risk; in stock only |
| How much | avg monthly qty × purchase frequency ÷ 30, kept within the last and previous order quantities, capped at distributor stock |
| When to cross-sell | once, after the main items: the validated opportunity, a 200 → 500 ml trade-up, an unbought preferred brand, or a peer best-seller; trial qty 2–6 |
| When to escalate | human requested, complaint, discount request, repeated unclear speech, anger, tool failure |
| Order safety | state machine Draft → Read back → Confirmed; any change forces a new read-back; quantity never exceeds stock; box/carton always clarified |
""")
    st.markdown("**Data issues found and handled**")
    for i in store.data_issues:
        st.markdown(f"- {i}")
