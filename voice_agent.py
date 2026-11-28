"""Real-time voice agent: LiveKit Agents + Sarvam (STT Saaras, LLM Sarvam-105B, TTS Bulbul).

Same prompt, same tools, same order state machine as the text agent: only the
I/O changes. Barge-in (interrupting the agent) and turn-taking come from LiveKit.

    python voice_agent.py download-files      # once: fetch the VAD model
    python voice_agent.py console             # talk through your laptop mic/speakers
    python voice_agent.py dev                 # connect to LiveKit Cloud -> use the Agents Playground

Which retailer is called: RETAILER_ID in .env (default R044), or a room named
"call-R059" when you join from the LiveKit Playground.
"""
from __future__ import annotations

import json
import logging
import os
import re

from livekit.agents import Agent, AgentServer, AgentSession, JobContext, JobProcess, cli, function_tool
from livekit.plugins import openai as lk_openai
from livekit.plugins import sarvam, silero

from telecaller import config
from telecaller.data import load_store
from telecaller.prompts import CALL_START_NOTE, system_prompt
from telecaller.session import CallBlocked, CallSession
from telecaller.tools import TOOL_SPECS, dispatch

log = logging.getLogger("marico-voice")


def build_tools(call: CallSession, agent_ref: dict) -> list:
    """Wrap every shared tool schema as a LiveKit raw function tool."""

    def make(name: str, description: str, parameters: dict):
        async def handler(raw_arguments: dict) -> str:
            result = dispatch(call, name, raw_arguments)
            if name == "set_language" and result.get("ok"):
                await switch_language(call, agent_ref)
            log.info("tool %s(%s) -> ok=%s", name, raw_arguments, result.get("ok"))
            return json.dumps(result, ensure_ascii=False, default=str)

        return function_tool(handler, raw_schema={"name": name, "description": description, "parameters": parameters})

    return [make(t["function"]["name"], t["function"]["description"], t["function"]["parameters"]) for t in TOOL_SPECS]


async def switch_language(call: CallSession, agent_ref: dict) -> None:
    """Retailer switched language: change the TTS voice language and the agent instructions, keep the context."""
    code = config.LANGUAGE_CODES.get(call.speech_language, "hi-IN")
    tts = agent_ref.get("tts")
    if tts is not None:
        tts.update_options(target_language_code=code)
    agent = agent_ref.get("agent")
    if agent is not None:
        await agent.update_instructions(system_prompt(call, "voice"))


def make_llm():
    if config.LLM_PROVIDER == "sarvam":
        return sarvam.LLM(model=config.LLM_MODEL, temperature=config.LLM_TEMPERATURE)
    return lk_openai.LLM(model=config.LLM_MODEL, base_url=config.LLM_BASE_URL, api_key=config.api_key(),
                         temperature=config.LLM_TEMPERATURE)


server = AgentServer()


def prewarm(proc: JobProcess) -> None:
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


@server.rtc_session(agent_name="marico-telecaller")
async def entrypoint(ctx: JobContext) -> None:
    m = re.search(r"R\d{3}", ctx.room.name or "")
    retailer_id = m.group(0) if m else os.getenv("RETAILER_ID", "R044")
    try:
        call = CallSession.start(retailer_id, store=load_store(), override_language=os.getenv("CALL_LANGUAGE") or None)
    except CallBlocked as e:
        log.warning("Call not placed: %s", e)
        return

    tts = sarvam.TTS(target_language_code=config.LANGUAGE_CODES.get(call.speech_language, "hi-IN"),
                     model=config.TTS_MODEL, speaker=config.TTS_SPEAKER)
    # language "unknown" = auto-detect, so a mid-call switch to English is still transcribed
    stt = sarvam.STT(language="unknown", model=config.STT_MODEL, mode="codemix")
    agent_ref: dict = {"tts": tts}
    agent = Agent(instructions=system_prompt(call, "voice"), tools=build_tools(call, agent_ref))
    agent_ref["agent"] = agent

    session = AgentSession(stt=stt, llm=make_llm(), tts=tts, vad=ctx.proc.userdata["vad"], max_tool_steps=config.MAX_TOOL_STEPS)

    @session.on("user_input_transcribed")
    def _heard(ev) -> None:  # what the retailer really said: lets the engine verify opt-out requests
        if getattr(ev, "is_final", True) and getattr(ev, "transcript", ""):
            call.hear(ev.transcript)

    async def on_shutdown() -> None:
        if not call.ended:
            call.end_call("no_order", "Line disconnected")
        log.info("Call record: %s", json.dumps(call.call_record(), ensure_ascii=False)[:2000])

    ctx.add_shutdown_callback(on_shutdown)
    log.info("Calling %s (%s, %s), speaking %s", call.retailer.name, call.retailer.city, call.retailer.retailer_id, call.speech_language)
    await session.start(room=ctx.room, agent=agent, record=False)
    await session.generate_reply(instructions=CALL_START_NOTE, tool_choice="none")  # greeting only, no tools


if __name__ == "__main__":
    cli.run_app(server)
