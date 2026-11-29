"""Tool schemas (OpenAI function-calling format) and the dispatcher.

The same schemas are used by the text agent, the Streamlit app and the LiveKit
voice agent, so business behaviour is identical on every channel.
"""
from __future__ import annotations

import json
import time
from typing import Any

from .session import CallSession


def _fn(name: str, description: str, properties: dict | None = None, required: list[str] | None = None) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties or {}, "required": required or []},
        },
    }


TOOL_SPECS: list[dict] = [
    _fn("verify_identity",
        "Record whether the person who answered is from the retailer you are calling (name + city). Call once, right after they answer.",
        {"is_correct_retailer": {"type": "boolean"}, "note": {"type": "string", "description": "What they said."}},
        ["is_correct_retailer"]),
    _fn("get_retailer_context",
        "After identity is verified: retailer profile, items due for replenishment with suggested quantities, one cross-sell candidate, open issues."),
    _fn("get_recommendations",
        "Refresh replenishment and cross-sell suggestions (e.g. after the order changed)."),
    _fn("find_products",
        "Resolve what the retailer said to Marico SKUs. Pass brand + product + pack size in English, WITHOUT the quantity "
        "(e.g. 'Parachute coconut oil 500 ml', 'Saffola Gold', 'Parachute small bottle'). Returns candidates with price and stock.",
        {"query": {"type": "string"}}, ["query"]),
    _fn("check_stock",
        "Current distributor stock for a SKU (units) plus in-stock substitutes when low or zero.",
        {"sku_id": {"type": "string"}}, ["sku_id"]),
    _fn("set_order_item",
        "Add or change ONE order line. Quantity must be what the retailer explicitly said; never infer. "
        "unit is what they said: piece, packet, bottle, dozen, litre, ml, kg, g, box, carton... (box/carton will ask you to clarify). "
        "mode='set' sets the line total (use for corrections like '10 nahi 15'), 'add'/'subtract' change it relatively.",
        {"sku_id": {"type": "string"},
         "quantity": {"type": "number"},
         "unit": {"type": "string", "default": "piece"},
         "mode": {"type": "string", "enum": ["set", "add", "subtract"], "default": "set"},
         "source": {"type": "string", "enum": ["retailer_request", "recommendation", "cross_sell"], "default": "retailer_request"},
         "confirm_large": {"type": "boolean", "default": False,
                           "description": "true only after the retailer re-confirmed a number the tool flagged as unusually large"}},
        ["sku_id", "quantity", "unit"]),
    _fn("remove_order_item", "Remove a line from the order.", {"sku_id": {"type": "string"}}, ["sku_id"]),
    _fn("log_cross_sell_offer",
        "Record the ONE cross-sell/upsell you offered on this call and whether the retailer accepted.",
        {"sku_id": {"type": "string"}, "accepted": {"type": "boolean"}}, ["sku_id", "accepted"]),
    _fn("read_back_order",
        "Get the exact current order summary to read back. Must be called before confirm_order, and again after any change."),
    _fn("confirm_order",
        "Finalise the order. Only after you read back the latest order and the retailer clearly said yes.",
        {"retailer_confirmation": {"type": "string", "description": "The retailer's exact words of confirmation."}},
        ["retailer_confirmation"]),
    _fn("schedule_callback",
        "Retailer is busy or asks to be called later.",
        {"preferred_time": {"type": "string", "description": "e.g. 'today after 17:00'"}, "reason": {"type": "string"}},
        ["preferred_time"]),
    _fn("log_complaint",
        "Retailer reports a problem with a previous order/delivery/product.",
        {"category": {"type": "string", "enum": ["wrong_quantity", "wrong_product", "damaged", "late_delivery", "pricing", "other"]},
         "details": {"type": "string"},
         "sku_ids": {"type": "array", "items": {"type": "string"}}},
        ["category", "details"]),
    _fn("escalate_to_human",
        "Hand over to a human sales representative (they asked for a person, discount/scheme request, complaint needing action, "
        "repeated misunderstanding, anger, or anything you cannot handle).",
        {"reason": {"type": "string", "enum": ["human_requested", "discount_request", "complaint", "unclear_communication", "angry_customer", "credit_or_payment", "other"]},
         "details": {"type": "string"}},
        ["reason"]),
    _fn("update_do_not_call", "Retailer asks not to be called again.", {"note": {"type": "string"}}),
    _fn("log_market_insight",
        "Record useful market information (competitor promotion, stock levels, demand, prices) mentioned by the retailer.",
        {"insight_type": {"type": "string", "enum": ["competitor_promotion", "competitor_price", "demand_signal", "stock_level", "other"]},
         "details": {"type": "string"}, "brand": {"type": "string"}},
        ["insight_type", "details"]),
    _fn("set_language",
        "Retailer switched language (e.g. Hindi to English). Switch and continue the same conversation.",
        {"language": {"type": "string", "description": "English, Hindi, Tamil, Telugu, Kannada, Malayalam, Marathi, Gujarati, Bengali, Odia, Assamese"}},
        ["language"]),
    _fn("end_call",
        "Close the call record. Call this as the last step of every call.",
        {"outcome": {"type": "string", "enum": ["order_placed", "callback_scheduled", "not_interested", "escalated", "complaint_logged", "wrong_number", "do_not_call", "no_order"]},
         "summary": {"type": "string"}},
        ["outcome"]),
]

TOOL_NAMES = {t["function"]["name"] for t in TOOL_SPECS}


def dispatch(session: CallSession, name: str, arguments: str | dict | None) -> dict:
    """Execute a tool call safely and record it in the session trace."""
    t0 = time.perf_counter()
    if isinstance(arguments, str):
        try:
            args = json.loads(arguments or "{}")
        except json.JSONDecodeError:
            result: dict[str, Any] = {"ok": False, "error": "Arguments were not valid JSON. Call the tool again."}
            session.trace.append({"tool": name, "args": arguments, "result": result, "ms": 0})
            return result
    else:
        args = arguments or {}
    if name not in TOOL_NAMES:
        result = {"ok": False, "error": f"Unknown tool {name}."}
    else:
        try:
            result = getattr(session, name)(**args)
        except TypeError as e:
            result = {"ok": False, "error": f"Bad arguments for {name}: {e}"}
        except Exception as e:  # never let a tool crash the call
            result = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    session.trace.append({"tool": name, "args": args, "result": result, "ms": round((time.perf_counter() - t0) * 1000, 1)})
    return result
