"""Flask API for the local shopping assistant demo."""
import os
import uuid
import sqlite3
import json
import threading
from contextlib import contextmanager
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

ROOT = Path(__file__).resolve().parent
from model_shopping_assistant import SalesAssistant

INDEX = Path(os.getenv("CATALOG_INDEX", ROOT / "catalog-100k.sqlite"))
TRIAL = Path(os.getenv("NLU_TRIAL", ROOT))
STATE_DB = Path(os.getenv("STATE_DB", ROOT / "state.sqlite"))
STATIC_DIR = ROOT / "static"
app = Flask(__name__)
CORS(app)
shared = None
shared_lock = threading.Lock()
session_locks = {}


def session_lock(session_id):
    with shared_lock:
        return session_locks.setdefault(session_id, threading.RLock())


@contextmanager
def db():
    STATE_DB.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(STATE_DB)
    connection.row_factory = sqlite3.Row
    connection.execute("ATTACH DATABASE ? AS catalog", (str(INDEX),))
    connection.execute("CREATE TABLE IF NOT EXISTS cart (session_id TEXT, product_id TEXT, quantity INTEGER NOT NULL, PRIMARY KEY(session_id, product_id))")
    connection.execute("CREATE TABLE IF NOT EXISTS session_state (session_id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def engine(session_id):
    global shared
    if shared is None:
        with shared_lock:
            if shared is None:
                shared = SalesAssistant(TRIAL, catalog_index=INDEX, nlu_backend=os.getenv("NLU_BACKEND", "onnx"))
    assistant = SalesAssistant.__new__(SalesAssistant)
    assistant.nlu, assistant.catalog = shared.nlu, shared.catalog
    assistant.reference_selector = shared.reference_selector
    assistant.history, assistant.displayed, assistant.cart = [], [], {}
    assistant.focused_id = assistant.last_cart_id = assistant.last_mentioned_product = None
    assistant.last_query = assistant.last_color = assistant.last_currency = None
    assistant.last_min_price = assistant.last_max_price = None
    assistant.pending = None
    assistant.last_action = None
    with db() as connection:
        row = connection.execute("SELECT payload FROM session_state WHERE session_id=?", (session_id,)).fetchone()
    if row:
        assistant.restore(json.loads(row["payload"]))
    return assistant


def write_state(connection, session_id, state):
    connection.execute("INSERT INTO session_state VALUES (?,?) "
                       "ON CONFLICT(session_id) DO UPDATE SET payload=excluded.payload",
                       (session_id, json.dumps(state, ensure_ascii=False)))


def cart_rows(session_id):
    with db() as connection:
        rows = connection.execute("SELECT p.id,p.title,p.price,p.currency,p.image_url,p.url,c.quantity "
                                  "FROM cart c JOIN catalog.products p ON p.id=c.product_id WHERE c.session_id=?", (session_id,)).fetchall()
    return [dict(row) for row in rows]


@app.get("/api/health")
def health():
    return jsonify({"ok": True, "catalog": INDEX.is_file(), "nlu": TRIAL.is_dir(),
                    "nlu_trial": str(TRIAL), "nlu_backend": os.getenv("NLU_BACKEND", "onnx")})


@app.post("/api/chat")
def chat():
    body = request.get_json(silent=True) or {}
    text = str(body.get("message", "")).strip()
    if not text or len(text) > 1000:
        return jsonify({"error": "Message must contain 1–1000 characters."}), 400
    session_id = str(body.get("session_id") or uuid.uuid4().hex)
    if len(session_id) > 100:
        return jsonify({"error": "Invalid session ID."}), 400
    try:
        with session_lock(session_id):
            assistant = engine(session_id)
            assistant.cart = {row["id"]: {"id": row["id"], "title": row["title"], "quantity": row["quantity"]}
                              for row in cart_rows(session_id)}
            parsed = assistant.parse(text)
            action = parsed.get("cart_action")
            with db() as connection:
                if action:
                    if action["op"] == "remove":
                        connection.execute("DELETE FROM cart WHERE session_id=? AND product_id=?", (session_id, action["product_id"]))
                    elif action["op"] == "clear":
                        connection.execute("DELETE FROM cart WHERE session_id=?", (session_id,))
                    else:
                        connection.execute("INSERT INTO cart VALUES (?,?,?) ON CONFLICT(session_id,product_id) DO UPDATE SET quantity=excluded.quantity",
                                           (session_id, action["product_id"], action["quantity"]))
                write_state(connection, session_id, assistant.state())
        return jsonify({"session_id": session_id, "reply": parsed.get("reply", "Could you tell me a little more about what you need?"),
                        "intent": parsed["intent"], "products": parsed.get("search", {}).get("results", []),
                        "search": parsed.get("search"), "cart": cart_rows(session_id), "parse": parsed})
    except (FileNotFoundError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 503


@app.get("/api/cart")
def get_cart():
    return jsonify({"items": cart_rows(request.args.get("session_id", ""))})


@app.post("/api/cart/items")
def add_cart():
    body = request.get_json(silent=True) or {}
    session_id, product_id = str(body.get("session_id", "")), str(body.get("product_id", ""))
    quantity = body.get("quantity", 1)
    if not session_id or not product_id or type(quantity) is not int or not 1 <= quantity <= 99:
        return jsonify({"error": "Provide session_id, product_id, and quantity 1–99."}), 400
    with session_lock(session_id):
        with db() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if not connection.execute("SELECT 1 FROM catalog.products WHERE id=?", (product_id,)).fetchone():
                return jsonify({"error": "Product not in sample catalog."}), 404
            current = connection.execute("SELECT quantity FROM cart WHERE session_id=? AND product_id=?",
                                         (session_id, product_id)).fetchone()
            if current and current["quantity"] + quantity > 99:
                return jsonify({"error": "Cart quantity cannot exceed 99."}), 400
            connection.execute("INSERT INTO cart VALUES (?,?,?) ON CONFLICT(session_id,product_id) DO UPDATE SET quantity=cart.quantity+excluded.quantity",
                               (session_id, product_id, quantity))
            saved = connection.execute("SELECT payload FROM session_state WHERE session_id=?", (session_id,)).fetchone()
            state = json.loads(saved["payload"]) if saved else {}
            state.update(last_cart_id=product_id, focused_id=product_id, pending=None)
            write_state(connection, session_id, state)
    return jsonify({"items": cart_rows(session_id)})


@app.patch("/api/cart/items/<path:product_id>")
def set_cart_quantity(product_id):
    body = request.get_json(silent=True) or {}
    session_id, quantity = str(body.get("session_id", "")), body.get("quantity")
    if not session_id or type(quantity) is not int or not 1 <= quantity <= 99:
        return jsonify({"error": "Provide session_id and quantity 1–99."}), 400
    with session_lock(session_id):
        with db() as connection:
            changed = connection.execute("UPDATE cart SET quantity=? WHERE session_id=? AND product_id=?",
                                         (quantity, session_id, product_id)).rowcount
            if not changed:
                return jsonify({"error": "Item not in cart."}), 404
            saved = connection.execute("SELECT payload FROM session_state WHERE session_id=?", (session_id,)).fetchone()
            state = json.loads(saved["payload"]) if saved else {}
            state.update(last_cart_id=product_id, focused_id=product_id, pending=None)
            write_state(connection, session_id, state)
    return jsonify({"items": cart_rows(session_id)})


@app.delete("/api/cart/items/<path:product_id>")
def remove_cart(product_id):
    session_id = request.args.get("session_id", "")
    with session_lock(session_id):
        with db() as connection:
            connection.execute("DELETE FROM cart WHERE session_id=? AND product_id=?", (session_id, product_id))
            saved = connection.execute("SELECT payload FROM session_state WHERE session_id=?", (session_id,)).fetchone()
            if saved:
                state = json.loads(saved["payload"])
                if state.get("last_cart_id") == product_id:
                    state["last_cart_id"] = None
                if state.get("focused_id") == product_id:
                    state["focused_id"] = None
                if (state.get("pending") or {}).get("target_id") == product_id:
                    state["pending"] = None
                write_state(connection, session_id, state)
    return jsonify({"items": cart_rows(session_id)})


@app.get("/")
def frontend_index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.get("/<path:asset_path>")
def frontend_asset(asset_path):
    if asset_path.startswith("api/"):
        return jsonify({"error": "Not found."}), 404
    if (STATIC_DIR / asset_path).is_file():
        return send_from_directory(STATIC_DIR, asset_path)
    return send_from_directory(STATIC_DIR, "index.html")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")))
