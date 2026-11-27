"""Command line entry point.

    python -m telecaller chat --retailer R044            # talk to the agent by typing
    python -m telecaller chat --retailer R044 --lang English
    python -m telecaller plan                            # today's call list
    python -m telecaller scenarios [--only CS04,CS07] [--no-judge]
    python -m telecaller check                           # verify API key + model reachability
"""
from __future__ import annotations

import argparse
import json
import sys


def _utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
        except Exception:
            pass


def cmd_chat(args) -> None:
    from .agent import TelecallerAgent
    from .session import CallBlocked, CallSession

    try:
        s = CallSession.start(args.retailer, override_language=args.lang)
    except CallBlocked as e:
        print(f"[BLOCKED] {e}")
        return
    agent = TelecallerAgent(s, channel="text")
    print(f"Calling {s.retailer.name}, {s.retailer.city} ({s.retailer.language}). Type your replies as the retailer. Ctrl+C to hang up.\n")
    turn = agent.start()
    print(f"AGENT: {turn.reply}\n")
    try:
        while not s.ended:
            said = input("YOU: ").strip()
            if not said:
                continue
            turn = agent.respond(said)
            if args.debug:
                for c in turn.tool_calls:
                    print(f"   -> {c['tool']}({json.dumps(c['args'], ensure_ascii=False)}) = {json.dumps(c['result'], ensure_ascii=False)[:300]}")
            print(f"AGENT: {turn.reply}   ({turn.latency_s}s)\n")
    except (KeyboardInterrupt, EOFError):
        print("\n[hung up]")
    if not s.ended:
        s.end_call("no_order", "Retailer hung up")
    print("\nCALL RECORD:")
    print(json.dumps(s.call_record(), indent=2, ensure_ascii=False)[:4000])


def cmd_plan(args) -> None:
    from .planner import call_plan

    rows = call_plan()
    print(f"{'ID':5} {'Retailer':26} {'City':12} {'Lang':9} {'Window':12} {'Decision':8} {'Exp. Rs':>8}  Reason")
    for r in rows[: args.top]:
        print(f"{r['retailer_id']:5} {r['retailer_name'][:26]:26} {r['city'][:12]:12} {r['language'][:9]:9} {r['calling_window']:12} "
              f"{r['decision']:8} {r['expected_order_value_inr']:>8}  {r['reason']}")


def cmd_scenarios(args) -> None:
    from .scenarios import run_all

    only = [x.strip().upper() for x in args.only.split(",")] if args.only else None
    run_all(only, judge=not args.no_judge)


def cmd_check(args) -> None:
    from . import config
    from .agent import make_client

    print(f"Provider={config.LLM_PROVIDER} base_url={config.LLM_BASE_URL} model={config.LLM_MODEL} key_env={config.LLM_API_KEY_ENV}")
    client = make_client()
    r = client.chat.completions.create(model=config.LLM_MODEL, messages=[{"role": "user", "content": "Say 'namaste' only."}])
    print("LLM OK:", (r.choices[0].message.content or "").strip()[:80])


def main() -> None:
    _utf8()
    p = argparse.ArgumentParser(prog="telecaller")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("chat"); c.add_argument("--retailer", default="R044"); c.add_argument("--lang"); c.add_argument("--debug", action="store_true")
    c.set_defaults(fn=cmd_chat)
    pl = sub.add_parser("plan"); pl.add_argument("--top", type=int, default=30); pl.set_defaults(fn=cmd_plan)
    sc = sub.add_parser("scenarios"); sc.add_argument("--only"); sc.add_argument("--no-judge", action="store_true"); sc.set_defaults(fn=cmd_scenarios)
    ck = sub.add_parser("check"); ck.set_defaults(fn=cmd_check)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
