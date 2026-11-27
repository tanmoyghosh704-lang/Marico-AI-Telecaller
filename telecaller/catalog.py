"""Maps what a retailer says ("Parachute chhota", "Saffola Gold 5 litre") to SKUs.

The rule: never guess. One clear match -> 'exact'. Several plausible SKUs ->
'ambiguous' and the agent must ask which one. Nothing -> 'not_found'.
"""
from __future__ import annotations

import re

from rapidfuzz import fuzz

from .data import DataStore, Product, parse_pack_size

BRAND_ALIASES = {
    "parachute": "Parachute", "parashoot": "Parachute", "पैराशूट": "Parachute",
    "saffola": "Saffola", "safola": "Saffola", "सफोला": "Saffola", "सफ़ोला": "Saffola",
    "livon": "Livon", "लिवॉन": "Livon", "लिवोन": "Livon",
    "set wet": "Set Wet", "setwet": "Set Wet", "सेट वेट": "Set Wet",
    "nihar": "Nihar", "निहार": "Nihar",
}

# concept -> words that signal it; each SKU lists the concepts it satisfies
CONCEPT_WORDS = {
    "coconut": ["coconut", "nariyal", "naariyal", "नारियल"],
    "oil": ["oil", "tel", "tael", "तेल"],
    "jasmine": ["jasmine", "chameli", "चमेली"],
    "aloe": ["aloe", "vera", "एलोवेरा"],
    "advansed": ["advansed", "advanced"],
    "gold": ["gold", "गोल्ड"],
    "active": ["active"],
    "oats": ["oats", "oat", "ओट्स"],
    "masala": ["masala", "मसाला"],
    "serum": ["serum", "सीरम"],
    "gel": ["gel", "जेल"],
    "deo": ["deo", "deodorant", "spray", "डियो"],
    "cream": ["cream", "क्रीम"],
    "honey": ["honey", "shahad", "शहद"],
    "peanut": ["peanut", "butter", "पीनट"],
    "naturals": ["naturals", "natural"],
    "bottle": ["bottle", "botal", "बोतल"],
}
SKU_CONCEPTS = {
    "P001": {"coconut", "oil", "bottle"}, "P002": {"coconut", "oil", "bottle"}, "P003": {"coconut", "oil", "bottle"},
    "P004": {"jasmine", "advansed", "oil", "bottle"}, "P005": {"aloe", "advansed", "oil", "bottle"},
    "P006": {"gold", "oil"}, "P007": {"gold", "oil"}, "P008": {"active", "oil"},
    "P009": {"oats"}, "P010": {"oats"}, "P011": {"oats", "masala"},
    "P012": {"serum", "bottle"}, "P013": {"serum", "bottle"}, "P014": {"gel"}, "P015": {"deo"},
    "P016": {"cream"}, "P017": {"coconut", "oil", "naturals", "bottle"}, "P018": {"coconut", "oil", "naturals", "bottle"},
    "P019": {"honey"}, "P020": {"peanut"},
}
# words that don't discriminate between SKUs of a family
WEAK_CONCEPTS = {"oil", "bottle", "coconut"}

SMALL_WORDS = {"small", "chhota", "chota", "chhoti", "choti", "chhote", "chote", "mini", "छोटा", "छोटी", "छोटे"}
LARGE_WORDS = {"big", "bada", "badi", "bade", "large", "family", "बड़ा", "बड़ी", "बड़े", "बडा"}

SIZE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(ml|millilitre|milliliter|ltr|litres?|liters?|lit|l|kg|kilo|gms?|grams?|g)\b"
)


def _norm(text: str) -> str:
    return " " + re.sub(r"\s+", " ", text.lower().replace("-", " ")).strip() + " "


def parse_query(query: str) -> dict:
    q = _norm(query)
    brands = {b for alias, b in BRAND_ALIASES.items() if alias in q}
    concepts = {c for c, words in CONCEPT_WORDS.items() if any(f" {w} " in q or (not w.isascii() and w in q) for w in words)}
    size = None
    m = SIZE_RE.search(q)
    if m:
        amount, unit = float(m.group(1)), m.group(2)
        if unit in {"ml", "millilitre", "milliliter"}:
            size = (amount, "ml")
        elif unit in {"kg", "kilo"}:
            size = (amount * 1000, "g")
        elif unit.startswith(("g", "gm", "gram")):
            size = (amount, "g")
        else:  # litre forms
            size = (amount * 1000, "ml")
    hint = None
    tokens = set(q.split())
    if tokens & SMALL_WORDS or any(w in q for w in SMALL_WORDS if not w.isascii()):
        hint = "small"
    elif tokens & LARGE_WORDS or any(w in q for w in LARGE_WORDS if not w.isascii()):
        hint = "large"
    sku_ids = set(re.findall(r"\bp0\d\d\b", q))
    return {"brands": brands, "concepts": concepts, "size": size, "size_hint": hint, "sku_ids": {s.upper() for s in sku_ids}}


def match_products(store: DataStore, query: str) -> tuple[str, list[Product], dict]:
    """Return (status, products, parsed). status in exact | ambiguous | size_not_available | not_found."""
    parsed = parse_query(query)
    products = list(store.products.values())

    if parsed["sku_ids"]:
        hits = [store.products[s] for s in parsed["sku_ids"] if s in store.products]
        if hits:
            return ("exact" if len(hits) == 1 else "ambiguous"), hits, parsed

    pool = [p for p in products if not parsed["brands"] or p.brand in parsed["brands"]]

    strong = parsed["concepts"] - WEAK_CONCEPTS
    if parsed["concepts"]:
        def score(p: Product) -> tuple[int, int]:
            c = SKU_CONCEPTS.get(p.sku_id, set())
            return (len(c & strong), len(c & parsed["concepts"]))

        scored = [(score(p), p) for p in pool]
        best = max((s for s, _ in scored), default=(0, 0))
        if best > (0, 0):
            pool = [p for s, p in scored if s == best]

    # "coconut oil" with no distinguishing words prefers the plain variant over Advansed/Naturals
    if parsed["concepts"] & {"coconut"} and not strong and parsed["brands"] & {"Parachute"}:
        plain = [p for p in pool if p.name == "Parachute Coconut Oil"]
        if plain:
            pool = plain

    if not parsed["brands"] and not parsed["concepts"]:
        # fuzzy fallback for spelling/transcription noise
        ranked = sorted(products, key=lambda p: fuzz.token_set_ratio(query.lower(), f"{p.brand} {p.label}".lower()), reverse=True)
        top = fuzz.token_set_ratio(query.lower(), f"{ranked[0].brand} {ranked[0].label}".lower())
        if top < 70:
            return "not_found", [], parsed
        pool = [p for p in ranked if fuzz.token_set_ratio(query.lower(), f"{p.brand} {p.label}".lower()) >= top - 5][:5]

    if parsed["size"]:
        amount, unit = parsed["size"]
        sized = [p for p in pool if p.pack_quantity == (amount, unit)]
        if not sized:
            same_kind = [p for p in pool if p.pack_quantity[1] == unit] or pool
            return ("size_not_available" if pool else "not_found"), same_kind, parsed
        pool = sized
    elif parsed["size_hint"] and pool:
        sizes = [p.pack_quantity[0] for p in pool]
        target = min(sizes) if parsed["size_hint"] == "small" else max(sizes)
        pool = [p for p in pool if p.pack_quantity[0] == target]

    if not pool:
        return "not_found", [], parsed
    return ("exact" if len(pool) == 1 else "ambiguous"), pool, parsed


__all__ = ["match_products", "parse_query", "parse_pack_size"]
