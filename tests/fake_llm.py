"""Scripted stand-in for the LLM, used by tests and UI screenshots (TELECALLER_FAKE_LLM=1). Never used in production."""
import json
from types import SimpleNamespace as NS


def tc(i, name, args):
    return NS(id=f"call-{i}", type="function", function=NS(name=name, arguments=json.dumps(args)))


def msg(content=None, tool_calls=None):
    return NS(choices=[NS(message=NS(content=content, tool_calls=tool_calls))], usage=NS(prompt_tokens=100, completion_tokens=20))


def demo_script():
    return [
        msg("नमस्ते जी, मैं Marico से आशा बोल रही हूँ। क्या मेरी बात National Provisions, Indore से हो रही है?"),
        msg(tool_calls=[tc(1, "verify_identity", {"is_correct_retailer": True}), tc(2, "get_retailer_context", {})]),
        msg("धन्यवाद जी! पिछली बार आपने Parachute 500 ml के 12 पीस लिए थे। इस बार कितने भेज दूँ?"),
        msg(tool_calls=[tc(3, "find_products", {"query": "Parachute coconut oil 500 ml"})]),
        msg(tool_calls=[tc(4, "set_order_item", {"sku_id": "P001", "quantity": 15, "unit": "piece"})]),
        msg("15 पीस नोट कर लिए। एक सुझाव: आपके यहाँ Saffola Oats भी अच्छा चलता है, क्या 4 पैकेट जोड़ दूँ?"),
        msg(tool_calls=[tc(5, "log_cross_sell_offer", {"sku_id": "P010", "accepted": False}), tc(6, "read_back_order", {})]),
        msg("ठीक है जी। तो आपका ऑर्डर: Parachute Coconut Oil 500 ml के 15 पीस, कुल 2,640 रुपये। क्या मैं ऑर्डर कन्फर्म कर दूँ?"),
        msg(tool_calls=[tc(7, "confirm_order", {"retailer_confirmation": "haan confirm kar do"})]),
        msg(tool_calls=[tc(8, "end_call", {"outcome": "order_placed", "summary": "15 x Parachute 500 ml"})]),
        msg("धन्यवाद जी! आपका ऑर्डर कन्फर्म हो गया है, डिलीवरी आपके डिस्ट्रीब्यूटर से आएगी। नमस्ते!"),
    ]


class ScriptedLLM:
    def __init__(self, script=None):
        self.script, self.requests = list(script or demo_script()), []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        self.requests.append(json.loads(json.dumps(kw["messages"], default=str)))
        if not self.script:
            return msg("(script finished)")
        return self.script.pop(0)
