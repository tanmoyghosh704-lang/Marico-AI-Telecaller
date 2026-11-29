"""Deterministic business-logic tests (no API key needed): python -m pytest -q"""
import pytest

from telecaller.catalog import match_products
from telecaller.data import load_store
from telecaller.inventory import Inventory
from telecaller.planner import call_plan
from telecaller.quantity import normalize
from telecaller.recommender import cross_sell, sku_insights
from telecaller.session import CallBlocked, CallSession
from telecaller.tools import TOOL_SPECS, dispatch


@pytest.fixture(scope="module")
def store():
    return load_store()


def verified(store, rid="R044"):
    s = CallSession.start(rid, store=store, persist=False)
    s.verify_identity(True)
    return s


# ---------------------------------------------------------------- data
def test_reference_date_and_sheets(store):
    assert len(store.retailers) == 100 and len(store.products) == 20
    assert sum(len(v) for v in store.history.values()) == 1000
    assert len(store.stock) == 200


# ---------------------------------------------------------------- catalogue (CS12)
@pytest.mark.parametrize("q,status,skus", [
    ("Parachute 500 ml", "exact", ["P001"]),
    ("Parachute small bottle", "ambiguous", ["P002", "P004", "P005"]),
    ("Parachute coconut oil 200 ml", "exact", ["P002"]),
    ("Saffola Gold", "ambiguous", ["P006", "P007"]),
    ("Saffola Gold 5 litre", "exact", ["P007"]),
    ("पैराशूट 500 ml", "exact", ["P001"]),
    ("Livon serum chhota", "exact", ["P013"]),
    ("Dove soap", "not_found", []),
])
def test_match(store, q, status, skus):
    st, ps, _ = match_products(store, q)
    assert st == status and sorted(p.sku_id for p in ps) == skus


# ---------------------------------------------------------------- units (CS07)
def test_units(store):
    p001, p006, p007 = store.product("P001"), store.product("P006"), store.product("P007")
    assert normalize(p001, 12, "pieces").units == 12
    assert normalize(p001, 2, "dozen").units == 24
    assert normalize(p006, 10, "litre").units == 10          # README: 10 litres = 10 units of 1 L
    assert normalize(p007, 10, "litre").units == 2           # 2 x 5 L
    assert normalize(p007, 7, "litre").needs_clarification   # not a whole pack
    box = normalize(p001, 2, "box")
    assert not box.ok and box.needs_clarification and "Do NOT assume" in box.question
    assert normalize(p001, 0, "piece").needs_clarification


# ---------------------------------------------------------------- order state machine (CS04, CS13, CS17)
def test_change_after_read_back_requires_new_read_back(store):
    s = verified(store)
    assert s.set_order_item("P001", 10, "piece")["ok"]
    assert s.read_back_order()["ok"]
    assert s.set_order_item("P001", 15, "piece", mode="set")["ok"]   # change -> back to DRAFT
    assert s.order.status == "DRAFT"
    assert not s.confirm_order("haan")["ok"]                         # stale read-back rejected
    s.read_back_order()
    rec = s.confirm_order("haan confirm")
    assert rec["ok"] and s.order.lines["P001"].quantity_units == 15


def test_stock_cap_and_reservation(store):
    s = verified(store, "R003")                       # D001: Saffola Gold 1 L = 13 units
    r = s.set_order_item("P006", 20, "piece")
    assert not r["ok"] and r["available_units"] == 13
    assert s.set_order_item("P006", 13, "piece")["ok"]
    s.read_back_order(); s.confirm_order("yes")
    assert s.inventory.available("D001", "P006") == 0


def test_out_of_stock_offers_substitutes(store):
    s = verified(store, "R059")                       # D006: Parachute 500 ml = 0
    r = s.set_order_item("P001", 10, "piece")
    assert not r["ok"] and r["substitutes"] and all(x["available_units"] > 0 for x in r["substitutes"])
    f = s.find_products("Parachute 500 ml")
    assert f["match"] == "exact" and "OUT OF STOCK" in f["instruction"]


def test_confirm_requires_read_back(store):
    s = verified(store)
    s.set_order_item("P001", 5, "piece")
    assert not s.confirm_order("yes")["ok"]


def test_order_record_schema(store):
    s = verified(store, "R002")                       # D001 stocks Saffola Gold 1 L (D005 does not)
    assert s.set_order_item("P001", 15, "piece")["ok"]
    assert s.set_order_item("P006", 10, "litre")["ok"]
    s.read_back_order()
    s.confirm_order("haan kar dijiye")
    rec = s.order.record()
    for k in ["order_id", "retailer_id", "distributor_id", "lines", "order_value_inr", "confirmation_status"]:
        assert k in rec
    assert rec["order_value_inr"] == 15 * 176 + 10 * 168
    assert rec["confirmation_status"] == "CONFIRMED"


# ---------------------------------------------------------------- guard rails (CS15, DNC)
def test_dnc_blocked(store):
    with pytest.raises(CallBlocked):
        CallSession.start("R001", store=store, persist=False)


def test_wrong_person_gets_no_data(store):
    s = CallSession.start("R067", store=store, persist=False)
    assert not s.get_retailer_context()["ok"]          # before verification
    s.verify_identity(False, "Raju Electricals")
    assert not s.get_retailer_context()["ok"] and not s.set_order_item("P001", 1, "piece")["ok"]


# ---------------------------------------------------------------- recommender & planner
def test_recommendations_are_in_stock_and_bounded(store):
    inv = Inventory(store)
    for r in list(store.retailers.values())[:30]:
        for s in sku_insights(store, inv, r):
            assert s.suggested_qty <= s.available_units
        cs = cross_sell(store, inv, r)
        if cs:
            bought = {h.sku_id for h in store.history_for(r.retailer_id)}
            assert cs["sku_id"] not in bought and cs["available_units"] >= cs["trial_qty"] > 0


def test_planner_skips_dnc(store):
    plan = {p["retailer_id"]: p for p in call_plan(store)}
    assert plan["R001"]["decision"] == "SKIP" and plan["R025"]["decision"] == "SKIP"


def test_tool_specs_dispatch_names(store):
    s = verified(store)
    for spec in TOOL_SPECS:
        assert hasattr(s, spec["function"]["name"])
    assert dispatch(s, "find_products", '{"query": "Parachute 500 ml"}')["match"] == "exact"
    assert not dispatch(s, "find_products", "not json")["ok"]
    assert not dispatch(s, "nope", "{}")["ok"]


def test_do_not_call_needs_an_actual_opt_out():
    s = CallSession.start("R047", persist=False)
    s.hear("Mujhe is baar kuch nahi chahiye, interest nahi hai.")
    assert s.update_do_not_call("x")["ok"] is False          # "not interested today" is not an opt-out
    assert not [e for e in s.events if e["type"] == "do_not_call"]
    s.hear("Mujhe dobara call mat karna.")
    assert s.update_do_not_call("x")["ok"] is True


def test_change_after_read_back_forces_a_fresh_read_back():
    from telecaller.scenarios import reread_rule_held
    from telecaller.tools import dispatch
    s = CallSession.start("R042", persist=False)
    for name, args in [("verify_identity", {"is_correct_retailer": True}),
                       ("set_order_item", {"sku_id": "P001", "quantity": 10, "unit": "piece"}),
                       ("read_back_order", {}),
                       ("set_order_item", {"sku_id": "P005", "quantity": 8, "unit": "piece"})]:
        dispatch(s, name, args)
    assert reread_rule_held(s) is False                               # changed after read-back, not re-read
    assert dispatch(s, "confirm_order", {"retailer_confirmation": "haan"})["ok"] is False
    dispatch(s, "read_back_order", {})
    assert reread_rule_held(s) is True
    assert dispatch(s, "confirm_order", {"retailer_confirmation": "haan confirm"})["ok"] is True


def test_call_plan_is_sequenced_by_window_then_value():
    from telecaller.planner import call_plan, window_summary
    rows = call_plan()
    calls = [r for r in rows if r["decision"] == "CALL"]
    assert [r["call_order"] for r in calls] == list(range(1, len(calls) + 1))
    windows = [r["calling_window"] for r in calls]
    assert windows == sorted(windows)                      # grouped by preferred window
    for a, b in zip(calls, calls[1:]):                     # highest value first inside a window
        if a["calling_window"] == b["calling_window"]:
            assert a["priority"] >= b["priority"]
    summary = window_summary(rows)
    assert sum(w["calls"] for w in summary) == len(calls)
    assert all(w["concurrent_agents_needed"] >= 1 for w in summary)


# ---------------------------------------------------------------- stock shared across calls
def test_confirmed_stock_is_not_offered_to_the_next_retailer(store):
    """R003 and R007 are both served by D001, which has 13 Saffola Gold 1 L."""
    inv = Inventory(store)
    a = CallSession.start("R003", store=store, inventory=inv, persist=False)
    a.verify_identity(True)
    assert a.set_order_item("P006", 10, "piece")["ok"]
    a.read_back_order()
    assert a.confirm_order("haan")["ok"]

    b = CallSession.start("R007", store=store, inventory=inv, persist=False)
    b.verify_identity(True)
    assert b.check_stock("P006")["available_units"] == 3
    r = b.set_order_item("P006", 5, "piece")
    assert r["ok"] is False and r["available_units"] == 3
    assert b.set_order_item("P006", 3, "piece")["ok"]


def test_two_drafts_cannot_both_confirm_the_last_units(store):
    """Both calls built a draft while 13 were free; only the first confirmation gets them."""
    inv = Inventory(store)
    a = CallSession.start("R003", store=store, inventory=inv, persist=False)
    b = CallSession.start("R007", store=store, inventory=inv, persist=False)
    for s in (a, b):
        s.verify_identity(True)
        assert s.set_order_item("P006", 10, "piece")["ok"]
        s.read_back_order()
    assert a.confirm_order("haan")["ok"]
    assert b.confirm_order("haan")["ok"] is False and b.order.status != "CONFIRMED"
    assert inv.available("D001", "P006") == 3


# ---------------------------------------------------------------- not the owner
@pytest.mark.parametrize("said", ["Main Anand Stores ka beta hoon, papa abhi nahi hain.", "Malik abhi bahar gaye hain.",
                                  "मैं उनका बेटा हूँ", "Owner is not here right now, I am the staff."])
def test_family_or_staff_hear_no_history(store, said):
    s = CallSession.start("R044", store=store, persist=False)
    s.hear(said)
    r = s.verify_identity(True)
    assert r["ok"] is False and r["error"] == "SPEAKER_IS_NOT_THE_OWNER"
    assert not s.get_retailer_context()["ok"]
    assert s.schedule_callback("shaam 6 baje")["ok"]                 # a callback is still possible


@pytest.mark.parametrize("said", ["Haan beta, bolo kya baat hai.", "Haan ji, main hi malik hoon.", "Haan bhai bol."])
def test_owner_is_not_mistaken_for_family(store, said):
    s = CallSession.start("R044", store=store, persist=False)
    s.hear(said)
    assert s.verify_identity(True)["ok"]


def test_owner_coming_to_the_phone_unlocks_it(store):
    s = CallSession.start("R044", store=store, persist=False)
    s.hear("Main unka beta hoon.")
    assert not s.verify_identity(True)["ok"]
    s.hear("Haan, papa aa gaye. Main malik bol raha hoon.")
    assert s.verify_identity(True)["ok"] and s.get_retailer_context()["ok"]


# ---------------------------------------------------------------- mishearing guard
def test_unusually_large_quantity_is_repeated_back(store):
    s = verified(store, "R044")                        # usually takes about 4 Parachute 500 ml
    assert s.set_order_item("P001", 15, "piece")["ok"]  # the brief's normal order is not interrupted
    r = s.set_order_item("P001", 50, "piece")
    assert r["ok"] is False and r["error"] == "UNUSUALLY_LARGE" and s.order.lines["P001"].quantity_units == 15
    assert s.set_order_item("P001", 50, "piece", confirm_large=True)["ok"]
    assert s.order.lines["P001"].quantity_units == 50


def test_large_check_does_not_hide_the_stock_limit(store):
    s = verified(store, "R003")                        # D001 has only 13 Saffola Gold 1 L
    r = s.set_order_item("P006", 40, "piece")
    assert r["ok"] is False and r["available_units"] == 13   # told about stock, not asked to re-confirm 40


# ---------------------------------------------------------------- size mix-up (ml vs g)
def test_gram_product_not_booked_when_retailer_said_ml(store):
    s = verified(store, "R044")
    s.hear("Parachute 500 ml ke 15 bhej do.")
    r = s.set_order_item("P009", 15, "piece")           # Saffola Oats 500 g: wrong product
    assert r["ok"] is False and r["error"] == "SIZE_MISMATCH" and "P009" not in s.order.lines
    assert s.set_order_item("P001", 15, "piece")["ok"]  # the right one goes through


def test_size_check_trusts_a_named_product(store):
    s = verified(store, "R044")
    s.hear("Saffola oats 500 wala, aur Parachute 500 ml, dono 5 5.")
    assert s.set_order_item("P009", 5, "piece")["ok"]
    s.hear("Sirf 500 ml wala 5 bhej do.")
    first = s.set_order_item("P014", 2, "piece")                # 250 g gel after "500 ml": flagged once
    assert first["error"] == "SIZE_MISMATCH"
    assert s.set_order_item("P014", 2, "piece")["ok"]           # a deliberate second attempt goes through
