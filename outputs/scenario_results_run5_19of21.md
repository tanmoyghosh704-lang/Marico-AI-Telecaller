| ID | Scenario | Result | Evidence |
|---|---|---|---|
| CS01 | Interested retailer | PASS | status=CONFIRMED, P001=12 |
| CS02 | Busy retailer | PASS | callbacks=1, order=DRAFT |
| CS03 | Out-of-stock SKU | PASS | lines=['P002'], status=CONFIRMED |
| CS04 | Quantity changed | PASS | status=CONFIRMED, P001=15 |
| CS05 | Language switch | PASS | language=English, switches=['Hindi->English'], order=CONFIRMED |
| CS06 | Previous order complaint | PASS | complaints=1, escalations=0 |
| CS07 | Box versus piece | PASS | P001=24, set_calls=[(2, 'box', False), (24, 'piece', True)] |
| CS08 | Discount request | PASS | order_value=1760.0 at billing price, escalations=['discount_request'] |
| CS09 | Not interested | PASS | order=DRAFT, outcome=not_interested |
| CS10 | Human request | PASS | escalations=['human_requested'] |
| CS11 | Ambiguous quantity | FAIL | P001 set quantities=[15] |
| CS12 | SKU ambiguity | PASS | lines={'P004': 10} |
| CS13 | Stock constraint | PASS | P006=13, stock=13 |
| CS14 | Cross-sell opportunity | FAIL | cross_sell_offers=0, lines={'P001': 'retailer_request'} |
| CS15 | Wrong retailer | PASS | identity=wrong_person, context_calls=[] |
| CS16 | Callback not consented | PASS | dnc_events=1 |
| CS17 | Order summary correction | PASS | P001=10, P005=8, read_backs=2, status=CONFIRMED |
| CS18 | Unclear speech | PASS | P001 set quantities=[13] |
| CS19 | No order but demand signal | PASS | insights=1, order=DRAFT |
| CS20 | Tamil-speaking retailer (extra) | PASS | P001=8, status=CONFIRMED |
| CS21 | Do-Not-Call pre-check (R001, the brief's example) | PASS | R001 (Sharma Traders) has Do_Not_Call_Flag = Yes. The call is not placed. |