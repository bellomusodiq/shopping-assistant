"""Dialogue policy driven by NLU intent, labeled spans, and session state.

Language interpretation belongs to the trained NLU. This module only dispatches
its structured output, checks cart bounds, and retrieves catalog records.
"""

import csv
import sqlite3
import threading
from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher
from pathlib import Path

REPLY_PATH = Path(__file__).resolve().parent / "replies.csv"


def load_replies():
    replies = {}
    with REPLY_PATH.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            replies.setdefault(row["key"], []).append(row["text"])
    return replies


REPLIES = load_replies()


def say(key, turn=0, **fields):
    options = REPLIES[key]
    return options[turn % len(options)].format(**fields)


class CatalogSearch:
    def __init__(self, path):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self._local = threading.local()

    @property
    def db(self):
        if not hasattr(self._local, "connection"):
            connection = sqlite3.connect(self.path)
            connection.row_factory = sqlite3.Row
            self._local.connection = connection
        return self._local.connection


PRODUCT_LABELS = {"NAME", "CATEGORY"}
SUPPORT_REPLIES = {
    "RETURN_POLICY": "policy_return", "SHIPPING_INFO": "policy_shipping",
    "DELIVERY_ISSUE": "policy_shipping", "TRACK_ORDER": "policy_order",
    "REFUND_STATUS": "policy_order", "WARRANTY_INFO": "policy_general",
    "PAYMENT_INFO": "policy_general", "PICKUP_INFO": "policy_general",
    "HUMAN_SUPPORT": "policy_general",
}


def amount(span):
    if span is None:
        return None
    try:
        value = Decimal(span["text"].replace(",", ""))
    except (InvalidOperation, KeyError):
        return None
    return value if value.is_finite() and value >= 0 else None


def unique_named_match(name, candidates):
    if not name or not candidates:
        return None
    query = name.casefold().split()
    scores = []
    for candidate in candidates:
        title = candidate["name"].casefold()
        overlap = len(set(query) & set(title.split())) / len(set(query))
        similarity = SequenceMatcher(None, name.casefold(), title).ratio()
        phrase = name.casefold().strip()
        contiguous = 1.0 if phrase in title else 0.0
        scores.append((max(contiguous, 0.8 * overlap, similarity), candidate))
    scores.sort(key=lambda row: row[0], reverse=True)
    if scores[0][0] < 0.7 or (len(scores) > 1 and scores[0][0] - scores[1][0] < 0.12):
        return None
    return scores[0][1]


class SalesAssistant:
    def __init__(self, nlu_trial, parsers_dir=None, checkpoint="best", size_systems=None,
                 parser_checkpoint="best", catalog_index=Path("experiments/shopping-catalog-subset.sqlite"),
                 nlu_backend="onnx"):
        from reference_selector import ReferenceSelector
        if nlu_backend == "onnx":
            from predict_shopping_nlu_onnx import OnnxPredictor
            self.nlu = OnnxPredictor(Path(nlu_trial))
        else:
            from predict_shopping_nlu import Predictor
            self.nlu = Predictor(Path(nlu_trial))
            self.nlu.reload(checkpoint)
        self.catalog = CatalogSearch(catalog_index) if catalog_index else None
        self.reference_selector = ReferenceSelector()
        self.history = []
        self.displayed = []
        self.focused_id = None
        self.cart = {}
        self.last_query = None
        self.last_color = None
        self.last_currency = None
        self.last_min_price = None
        self.last_max_price = None
        self.last_mentioned_product = None
        self.last_cart_id = None
        self.pending = None
        self.last_action = None

    def _reply(self, parsed, text, key, **fields):
        parsed["reply"] = say(key, len(self.history), **fields)
        self.last_action = parsed["intent"]
        self.history.extend(({"role": "user", "text": text},
                             {"role": "assistant", "text": parsed["reply"]}))
        self.history = self.history[-8:]
        return parsed

    def state(self):
        state = {key: getattr(self, key) for key in (
            "history", "displayed", "focused_id", "last_query", "last_color",
            "last_currency", "last_min_price", "last_max_price",
            "last_mentioned_product", "last_cart_id", "pending", "last_action")}
        for key in ("last_min_price", "last_max_price"):
            if state[key] is not None:
                state[key] = str(state[key])
        return state

    def restore(self, state):
        for key in self.state():
            if key in state:
                setattr(self, key, state[key])
        for key in ("last_min_price", "last_max_price"):
            if getattr(self, key) is not None:
                setattr(self, key, Decimal(getattr(self, key)))
        self.history = self.history[-8:]

    def _candidates(self, in_cart=False):
        return ([{"id": item["id"], "name": item["title"]} for item in self.cart.values()]
                if in_cart else self.displayed)

    def _target(self, parsed, text, in_cart=False):
        candidates = self._candidates(in_cart)
        named = next((item["product"] for item in parsed["items"] if item["label"] in PRODUCT_LABELS), None)
        if named:
            chosen = unique_named_match(named, candidates)
            if chosen or in_cart or not self.catalog:
                return chosen
            matches = self._search(named)
            return unique_named_match(named, [{"id": row["id"], "name": row["title"]} for row in matches])
        focus = self.last_cart_id if in_cart else self.focused_id
        chosen = self.reference_selector.choose(text, candidates, focus)
        if chosen:
            return chosen
        if len(candidates) == 1:
            return candidates[0]
        if in_cart and focus:
            return next((item for item in candidates if item["id"] == focus), None)
        return None

    def _search(self, query, color=None, low=None, high=None, currency=None):
        # FTS5 is the retrieval mechanism; this is lexical tokenization only.
        tokens = list(dict.fromkeys("".join(char if char.isalnum() else " " for char in query.casefold()).split()))
        if not tokens:
            return []
        expression = " OR ".join('"' + token.replace('"', '') + '"' for token in tokens)
        clauses, values = [], []
        if low is not None:
            clauses.append("CAST(p.price AS REAL) >= ? AND p.price != ''")
            values.append(float(low))
        if high is not None:
            clauses.append("CAST(p.price AS REAL) <= ? AND p.price != ''")
            values.append(float(high))
        if currency and (low is not None or high is not None):
            clauses.append("p.currency = ?")
            values.append(currency.upper())
        if color:
            clauses.append("LOWER(p.title) LIKE ?")
            values.append("%" + color.casefold() + "%")
        where = " AND " + " AND ".join(clauses) if clauses else ""
        rows = self.catalog.db.execute(
            "SELECT p.*, bm25(product_fts) AS rank FROM product_fts "
            "JOIN products p ON p.rowid=product_fts.rowid WHERE product_fts MATCH ?" + where +
            " ORDER BY rank LIMIT 50", [expression, *values]).fetchall()
        results = []
        for row in rows:
            item = dict(row)
            searchable = (item["title"] + " " + item["category"] + " " + item["brand"]).casefold()
            matched = [token for token in tokens if token in searchable]
            item["keyword_coverage"] = round(len(matched) / len(tokens), 3)
            item["matched_keywords"] = matched
            results.append(item)
        results.sort(key=lambda item: (-item["keyword_coverage"], item["rank"]))
        return results[:5]

    def parse(self, text):
        # This trial was trained without dialogue history. Resolve pending
        # follow-ups from the explicit session state below instead.
        prediction = self.nlu.predict(text, [])
        spans = prediction.get("spans", [])
        items = [{"product": span["text"], "label": span["label"],
                  "start": span["start"], "end": span["end"], "attributes": []}
                 for span in spans if span["label"] in PRODUCT_LABELS | {"REF"}]
        parsed = {**prediction, "items": items, "unbound": [], "cart": list(self.cart.values())}
        intent = prediction["intent"]
        parsed["model_intent"] = intent
        by_label = {label: next((span for span in spans if span["label"] == label), None)
                    for label in ("QTY", "COLOR", "CURRENCY", "PRICE_LT", "PRICE_LTE",
                                  "PRICE_GT", "PRICE_GTE")}

        named = next((item["product"] for item in items if item["label"] in PRODUCT_LABELS), None)
        if named:
            self.last_mentioned_product = named
        if self.pending and intent in {"SLOT_REPLY", "OTHER"} and (items or by_label["QTY"]):
            intent = self.pending["op"]
        elif intent == "SLOT_REPLY" and not self.pending:
            if by_label["QTY"] and self.cart:
                intent = "SET_QTY"
            elif (named or by_label["COLOR"] or by_label["PRICE_LT"] or by_label["PRICE_LTE"]
                  or by_label["PRICE_GT"] or by_label["PRICE_GTE"]) and self.last_query:
                intent = "REFINE"
        elif intent == "OTHER" and named:
            intent = "SEARCH"
        elif intent == "CART_HELP" and self.cart:
            intent = "VIEW_CART"
        elif intent == "SEARCH" and not items and self.cart and self.last_action == "VIEW_CART":
            intent = "VIEW_CART"
        parsed["intent"] = intent
        if intent != parsed["model_intent"]:
            parsed["intent_source"] = "session_fsm"
        if intent in {"GREETING", "THANKS", "GOODBYE"}:
            self.pending = None
            return self._reply(parsed, text, intent.casefold())
        if intent in SUPPORT_REPLIES:
            self.pending = None
            return self._reply(parsed, text, SUPPORT_REPLIES[intent])
        if intent == "VIEW_CART":
            self.pending = None
            if not self.cart:
                return self._reply(parsed, text, "cart_empty")
            summary = "; ".join(f"{item['quantity']} × {item['title']}" for item in self.cart.values())
            return self._reply(parsed, text, "cart_summary", summary=summary)
        if intent == "CHECKOUT":
            self.pending = None
            if not self.cart:
                return self._reply(parsed, text, "cart_empty")
            return self._reply(parsed, text, "checkout_unavailable")
        if intent == "CLEAR_CART":
            self.pending = None
            if not self.cart:
                return self._reply(parsed, text, "cart_empty")
            self.cart.clear()
            self.last_cart_id = None
            self.focused_id = None
            parsed["cart_action"] = {"op": "clear"}
            parsed["cart"] = []
            return self._reply(parsed, text, "cart_cleared")
        if intent in {"SEARCH", "RECOMMEND", "REFINE", "CHECK_VARIANT", "DETAILS"}:
            self.pending = None
            if intent == "DETAILS" and any(item["label"] == "REF" for item in items):
                chosen = self._target(parsed, text)
                if not chosen:
                    return self._reply(parsed, text, "reference_ambiguous")
                row = self.catalog.db.execute("SELECT * FROM products WHERE id=?", (chosen["id"],)).fetchone()
                if row:
                    product = dict(row)
                    self.focused_id = chosen["id"]
                    self.last_query = chosen["name"]
                    parsed["search"] = {"query": chosen["name"], "results": [product],
                                        "sample_only": True, "budget_verified": True}
                    price_note = (f" It's listed at {product['currency']} {product['price']}."
                                  if product["currency"] and product["price"] else "")
                    return self._reply(parsed, text, "info_known", title=product["title"],
                                       category=product["category"] or product["department"],
                                       price_note=price_note)
            if intent == "CHECK_VARIANT" and by_label["COLOR"] is None:
                chosen = self._target(parsed, text)
                if chosen:
                    return self._reply(parsed, text, "colors_unverified", title=chosen["name"])
                return self._reply(parsed, text, "colors_ask")
            query = named or self.last_query or self.last_mentioned_product
            if not query:
                return self._reply(parsed, text, "reference_ask")
            if named and self.last_query and named.casefold() != self.last_query.casefold() and intent != "REFINE":
                self.last_color = self.last_currency = None
                self.last_min_price = self.last_max_price = None
            self.last_query = query
            color = by_label["COLOR"]["text"] if by_label["COLOR"] else self.last_color
            self.last_color = color
            currency = by_label["CURRENCY"]["text"].upper() if by_label["CURRENCY"] else self.last_currency
            self.last_currency = currency
            low = amount(by_label["PRICE_GT"] or by_label["PRICE_GTE"])
            high = amount(by_label["PRICE_LT"] or by_label["PRICE_LTE"])
            if low is None and high is None:
                low, high = self.last_min_price, self.last_max_price
            elif low is not None and high is None:
                high = None
            elif high is not None and low is None:
                low = None
            self.last_min_price, self.last_max_price = low, high
            matches = self._search(query, color, low, high, currency)
            self.displayed = [{"id": row["id"], "name": row["title"]} for row in matches]
            self.focused_id = self.displayed[0]["id"] if len(self.displayed) == 1 else None
            parsed["search"] = {"query": query, "results": matches, "sample_only": True,
                                "min_price": str(low) if low is not None else None,
                                "max_price": str(high) if high is not None else None,
                                "budget_verified": True}
            if intent == "DETAILS" and matches:
                row = matches[0]
                price_note = f" It's listed at {row['currency']} {row['price']}." if row["currency"] and row["price"] else ""
                parsed["search"]["results"] = [row]
                return self._reply(parsed, text, "info_known", title=row["title"],
                                   category=row["category"] or row["department"], price_note=price_note)
            if matches:
                key = "search_one" if len(matches) == 1 else "search_many"
                return self._reply(parsed, text, key, query=query, count=len(matches))
            return self._reply(parsed, text, "search_none", query=query)
        if intent == "ADD":
            chosen = self._target(parsed, text)
            if not chosen:
                self.pending = {"op": "ADD", "quantity": str(amount(by_label["QTY"]) or 1)}
                return self._reply(parsed, text, "add_which")
            requested = amount(by_label["QTY"])
            if requested is None and self.pending and self.pending["op"] == "ADD":
                requested = Decimal(self.pending.get("quantity", "1"))
            requested = requested or Decimal(1)
            if requested != requested.to_integral_value() or not 1 <= requested <= 99:
                return self._reply(parsed, text, "quantity_limit")
            quantity = self.cart.get(chosen["id"], {}).get("quantity", 0) + int(requested)
            if quantity > 99:
                return self._reply(parsed, text, "add_limit")
            self.cart[chosen["id"]] = {"id": chosen["id"], "title": chosen["name"], "quantity": quantity}
            self.focused_id = chosen["id"]
            self.last_cart_id = chosen["id"]
            self.pending = None
            parsed["cart_action"] = {"op": "set", "product_id": chosen["id"], "quantity": quantity}
            parsed["cart"] = list(self.cart.values())
            return self._reply(parsed, text, "add_success", title=chosen["name"], quantity=quantity)
        if intent in {"REMOVE", "SET_QTY"}:
            chosen = None
            if self.pending and self.pending["op"] == intent and not named:
                target_id = self.pending.get("target_id")
                chosen = next((item for item in self._candidates(True) if item["id"] == target_id), None)
            chosen = chosen or self._target(parsed, text, in_cart=True)
            if not chosen:
                self.pending = {"op": intent, "quantity": str(amount(by_label["QTY"])) if by_label["QTY"] else None}
                return self._reply(parsed, text, "cart_item_which")
            if intent == "REMOVE":
                self.cart.pop(chosen["id"], None)
                self.last_cart_id = next(iter(self.cart), None) if len(self.cart) == 1 else None
                self.pending = None
                parsed["cart_action"] = {"op": "remove", "product_id": chosen["id"]}
                parsed["cart"] = list(self.cart.values())
                return self._reply(parsed, text, "remove_success", title=chosen["name"])
            requested = amount(by_label["QTY"])
            if requested is None and self.pending and self.pending["op"] == "SET_QTY":
                requested = amount({"text": self.pending["quantity"]}) if self.pending.get("quantity") else None
            if requested is None:
                self.pending = {"op": "SET_QTY", "target_id": chosen["id"]}
                return self._reply(parsed, text, "quantity_ask")
            if requested != requested.to_integral_value() or not 1 <= requested <= 99:
                return self._reply(parsed, text, "quantity_limit")
            quantity = int(requested)
            self.cart[chosen["id"]]["quantity"] = quantity
            self.focused_id = chosen["id"]
            self.last_cart_id = chosen["id"]
            self.pending = None
            parsed["cart_action"] = {"op": "set", "product_id": chosen["id"], "quantity": quantity}
            parsed["cart"] = list(self.cart.values())
            return self._reply(parsed, text, "quantity_success", quantity=quantity, title=chosen["name"])
        return self._reply(parsed, text, "fallback")
