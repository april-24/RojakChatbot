"""Rojak Wardrobe shop: catalogue, verified shop facts, carts, orders and payments.

Carts, orders, payments, support tickets and chat sessions are stored in SQLite
(data/shop.db) so they survive page refreshes and server restarts.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import json
import os
import random
import re
import sqlite3
from contextlib import contextmanager
import threading

ROOT = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get("ROJAK_DATA_DIR", ROOT / "data")) / "shop.db"
FACTS_PATH = ROOT / "data" / "shop_facts.json"
_LOCK = threading.RLock()

SIZES = ["XS", "S", "M", "L", "XL"]
MAX_QUANTITY = 10
SHIPPING_FEE = 8.0
FREE_SHIPPING_FROM = 150.0
COD_LIMIT = 500.0
PAYMENT_METHODS = {
    "cod": {"en": "Cash on delivery (COD)", "ms": "Bayar semasa terima (COD)"},
    "fpx": {"en": "Online banking (FPX)", "ms": "Perbankan dalam talian (FPX)"},
    "ewallet": {"en": "E-wallet", "ms": "E-dompet"},
}
MALAYSIAN_STATES = [
    "Johor", "Kedah", "Kelantan", "Melaka", "Negeri Sembilan", "Pahang", "Perak", "Perlis",
    "Pulau Pinang", "Sabah", "Sarawak", "Selangor", "Terengganu",
    "W.P. Kuala Lumpur", "W.P. Labuan", "W.P. Putrajaya",
]

PRODUCTS = [
    {"id": "BM-101", "name": "Baju Kurung Classic", "colour": "Royal Blue & Gold", "colours": [
        {"name": "Royal Blue & Gold", "hex": "#244c98", "base": ["blue", "gold", "dark"]},
        {"name": "Emerald Green & Gold", "hex": "#245f48", "base": ["green", "gold", "dark"]},
        {"name": "Pearl Beige & Gold", "hex": "#d8c4a3", "base": ["beige", "cream", "gold", "light"]}],
     "price": 89, "tag": "BESTSELLER", "style": "navy", "sizes": SIZES},
    {"id": "BM-102", "name": "Baju Kurung Modern", "colour": "Deep Burgundy", "colours": [
        {"name": "Deep Burgundy", "hex": "#791e3b", "base": ["burgundy", "red", "maroon", "dark"]},
        {"name": "Forest Green", "hex": "#24523e", "base": ["green", "dark"]},
        {"name": "Dusty Rose", "hex": "#be8291", "base": ["pink", "rose", "light"]}],
     "price": 99, "tag": "NEW ARRIVAL", "style": "sage", "sizes": SIZES},
    {"id": "BM-103", "name": "Women's Kurta Essential", "colour": "Crimson Red", "colours": [
        {"name": "Crimson Red", "hex": "#a32135", "base": ["red"]},
        {"name": "Midnight Black", "hex": "#26252a", "base": ["black", "dark"]},
        {"name": "Sapphire Blue", "hex": "#214a8f", "base": ["blue", "dark"]}],
     "price": 79, "tag": "EVERYDAY", "style": "sand", "sizes": SIZES},
]

# Existing orders shown to every visitor (already shipped / delivered).
ORDERS = [
    {"id": "RJ-261120-1042", "tracking": "MYX782641905", "product": "Baju Kurung Classic", "product_id": "BM-101",
     "colour": "Royal Blue & Gold", "size": "M", "variant": "Royal Blue & Gold / M", "date": "07 Dec 2026",
     "status": "In transit", "eta": "12 Dec 2026", "total": 89, "payment_method": "fpx", "payment_status": "Paid",
     "steps": ["Order confirmed", "Packed", "With courier", "In transit"]},
    {"id": "RJ-241102-2078", "tracking": "MYX913578204", "product": "Women's Kurta Essential", "product_id": "BM-103",
     "colour": "Crimson Red", "size": "L", "variant": "Crimson Red / L", "date": "02 Nov 2026",
     "status": "Delivered", "eta": "06 Nov 2026", "total": 79, "payment_method": "ewallet", "payment_status": "Paid",
     "steps": ["Order confirmed", "Packed", "With courier", "Delivered"]},
]

# Order life cycle. Cancellation is allowed only before shipping.
PENDING_PAYMENT, PAID, CONFIRMED_COD = "Pending payment", "Paid", "Confirmed"
CANCELLED, SHIPPED_STATES = "Cancelled", ("Shipped", "In transit", "Delivered")
CANCELLABLE = (PENDING_PAYMENT, PAID, CONFIRMED_COD)


class ShopError(ValueError):
    """A customer-facing rule violation with a stable error code."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


_FACTS_CACHE = {}


def facts():
    stamp = FACTS_PATH.stat().st_mtime
    if _FACTS_CACHE.get("stamp") != stamp:
        _FACTS_CACHE.update(stamp=stamp, value=json.loads(FACTS_PATH.read_text(encoding="utf-8")))
    return _FACTS_CACHE["value"]


def product(product_id):
    return next((p for p in PRODUCTS if p["id"] == product_id), None)


def product_facts(product_id):
    return facts()["products"].get(product_id, {})


def colour_names(product_id):
    item = product(product_id)
    return [c["name"] for c in item["colours"]] if item else []


def _now():
    return datetime.now(timezone.utc)


@contextmanager
def connect():
    """Open the shop database, commit on success and always close the connection."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db():
    with _LOCK, connect() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS cart_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id TEXT NOT NULL,
            product_id TEXT NOT NULL, colour TEXT NOT NULL, size TEXT NOT NULL,
            quantity INTEGER NOT NULL, added_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS orders (
            id TEXT PRIMARY KEY, customer_id TEXT, status TEXT NOT NULL,
            payment_status TEXT NOT NULL, payment_method TEXT,
            customer_name TEXT, phone TEXT, email TEXT, address TEXT,
            subtotal REAL NOT NULL, shipping REAL NOT NULL, total REAL NOT NULL,
            tracking TEXT, eta TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
            is_sample INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE IF NOT EXISTS order_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT, order_id TEXT NOT NULL REFERENCES orders(id),
            product_id TEXT NOT NULL, name TEXT NOT NULL, colour TEXT NOT NULL,
            size TEXT NOT NULL, quantity INTEGER NOT NULL, unit_price REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS order_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT, order_id TEXT NOT NULL REFERENCES orders(id),
            label TEXT NOT NULL, created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS payments (
            id INTEGER PRIMARY KEY AUTOINCREMENT, order_id TEXT NOT NULL REFERENCES orders(id),
            method TEXT, outcome TEXT NOT NULL, created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS support_tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id TEXT, order_id TEXT,
            category TEXT NOT NULL, message TEXT NOT NULL, contact TEXT,
            status TEXT NOT NULL DEFAULT 'open', created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS chat_sessions (
            session_id TEXT PRIMARY KEY, state_json TEXT NOT NULL, updated_at TEXT NOT NULL);
        """)
        for sample in ORDERS:
            if db.execute("SELECT 1 FROM orders WHERE id=?", (sample["id"],)).fetchone():
                continue
            created = datetime.strptime(sample["date"], "%d %b %Y").replace(tzinfo=timezone.utc).isoformat()
            db.execute("""INSERT INTO orders(id,customer_id,status,payment_status,payment_method,customer_name,
                          phone,email,address,subtotal,shipping,total,tracking,eta,created_at,updated_at,is_sample)
                          VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,1)""",
                       (sample["id"], None, sample["status"], sample["payment_status"], sample["payment_method"],
                        None, None, None, None, sample["total"], 0, sample["total"], sample["tracking"],
                        sample["eta"], created, created))
            item = product(sample["product_id"])
            db.execute("""INSERT INTO order_items(order_id,product_id,name,colour,size,quantity,unit_price)
                          VALUES(?,?,?,?,?,1,?)""",
                       (sample["id"], item["id"], item["name"], sample["colour"], sample["size"], item["price"]))
            for step in sample["steps"]:
                db.execute("INSERT INTO order_events(order_id,label,created_at) VALUES(?,?,?)",
                           (sample["id"], step, created))


# ---------------------------------------------------------------- validation

def _validate_variant(product_id, colour, size):
    item = product(product_id)
    if item is None:
        raise ShopError("unknown_product", "That product is not in our catalogue.")
    if colour not in colour_names(product_id):
        raise ShopError("invalid_colour", f"Please choose one of: {', '.join(colour_names(product_id))}.")
    if size not in item["sizes"]:
        raise ShopError("invalid_size", f"Please choose a size: {', '.join(item['sizes'])}.")
    return item


def _validate_quantity(quantity):
    try:
        value = int(quantity)
    except (TypeError, ValueError):
        raise ShopError("invalid_quantity", "Quantity must be a whole number.")
    if not 1 <= value <= MAX_QUANTITY:
        raise ShopError("invalid_quantity", f"Quantity must be between 1 and {MAX_QUANTITY}.")
    return value


def money(value):
    return round(float(value) + 1e-9, 2)


def shipping_for(subtotal):
    return 0.0 if subtotal <= 0 or subtotal >= FREE_SHIPPING_FROM else SHIPPING_FEE


# ---------------------------------------------------------------- cart

def cart(customer_id):
    init_db()
    with connect() as db:
        rows = db.execute("SELECT * FROM cart_items WHERE customer_id=? ORDER BY id", (customer_id,)).fetchall()
    lines = []
    for row in rows:
        item = product(row["product_id"])
        if item is None:
            continue
        lines.append({"id": row["id"], "product_id": item["id"], "name": item["name"], "style": item["style"],
                      "colour": row["colour"], "size": row["size"], "quantity": row["quantity"],
                      "unit_price": money(item["price"]), "line_total": money(item["price"] * row["quantity"]),
                      "colours": colour_names(item["id"]), "sizes": item["sizes"]})
    subtotal = money(sum(line["line_total"] for line in lines))
    shipping = shipping_for(subtotal)
    return {"items": lines, "item_count": sum(line["quantity"] for line in lines), "subtotal": subtotal,
            "shipping": shipping, "total": money(subtotal + shipping),
            "free_shipping_from": FREE_SHIPPING_FROM}


def _merge_duplicate(db, customer_id, keep_id):
    row = db.execute("SELECT * FROM cart_items WHERE id=?", (keep_id,)).fetchone()
    twin = db.execute("""SELECT * FROM cart_items WHERE customer_id=? AND product_id=? AND colour=? AND size=?
                         AND id<>? ORDER BY id LIMIT 1""",
                      (customer_id, row["product_id"], row["colour"], row["size"], keep_id)).fetchone()
    if twin:
        total = min(MAX_QUANTITY, twin["quantity"] + row["quantity"])
        db.execute("UPDATE cart_items SET quantity=? WHERE id=?", (total, twin["id"]))
        db.execute("DELETE FROM cart_items WHERE id=?", (keep_id,))
        return twin["id"]
    return keep_id


def add_to_cart(customer_id, product_id, colour, size, quantity=1):
    _validate_variant(product_id, colour, size)
    quantity = _validate_quantity(quantity)
    init_db()
    with _LOCK, connect() as db:
        existing = db.execute("""SELECT * FROM cart_items WHERE customer_id=? AND product_id=? AND colour=? AND size=?""",
                              (customer_id, product_id, colour, size)).fetchone()
        if existing:
            new_quantity = existing["quantity"] + quantity
            if new_quantity > MAX_QUANTITY:
                raise ShopError("invalid_quantity", f"You can have at most {MAX_QUANTITY} of the same item.")
            db.execute("UPDATE cart_items SET quantity=? WHERE id=?", (new_quantity, existing["id"]))
            line_id = existing["id"]
        else:
            line_id = db.execute("""INSERT INTO cart_items(customer_id,product_id,colour,size,quantity,added_at)
                                    VALUES(?,?,?,?,?,?)""",
                                 (customer_id, product_id, colour, size, quantity, _now().isoformat())).lastrowid
    return {"line_id": line_id, "cart": cart(customer_id)}


def update_cart_item(customer_id, line_id, quantity=None, colour=None, size=None):
    init_db()
    with _LOCK, connect() as db:
        row = db.execute("SELECT * FROM cart_items WHERE id=? AND customer_id=?", (int(line_id), customer_id)).fetchone()
        if row is None:
            raise ShopError("missing_item", "That item is no longer in your cart.")
        new_colour = colour or row["colour"]
        new_size = size or row["size"]
        new_quantity = row["quantity"] if quantity is None else _validate_quantity(quantity)
        _validate_variant(row["product_id"], new_colour, new_size)
        db.execute("UPDATE cart_items SET colour=?,size=?,quantity=? WHERE id=?",
                   (new_colour, new_size, new_quantity, row["id"]))
        _merge_duplicate(db, customer_id, row["id"])
    return cart(customer_id)


def remove_cart_item(customer_id, line_id):
    init_db()
    with _LOCK, connect() as db:
        deleted = db.execute("DELETE FROM cart_items WHERE id=? AND customer_id=?", (int(line_id), customer_id)).rowcount
    if not deleted:
        raise ShopError("missing_item", "That item is no longer in your cart.")
    return cart(customer_id)


# ---------------------------------------------------------------- checkout and orders

PHONE_RE = re.compile(r"^(?:\+?60|0)1\d{8,9}$")
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$")
POSTCODE_RE = re.compile(r"^\d{5}$")


def validate_checkout(details):
    details = details if isinstance(details, dict) else {}
    clean = {key: " ".join(str(details.get(key, "") or "").split()) for key in
             ("name", "phone", "email", "address", "city", "postcode", "state")}
    clean["phone"] = re.sub(r"[\s-]", "", clean["phone"])
    errors = {}
    if len(clean["name"]) < 2:
        errors["name"] = "required"
    if not PHONE_RE.match(clean["phone"]):
        errors["phone"] = "invalid_phone"
    if clean["email"] and not EMAIL_RE.match(clean["email"]):
        errors["email"] = "invalid_email"
    if len(clean["address"]) < 5:
        errors["address"] = "required"
    if len(clean["city"]) < 2:
        errors["city"] = "required"
    if not POSTCODE_RE.match(clean["postcode"]):
        errors["postcode"] = "invalid_postcode"
    if clean["state"] not in MALAYSIAN_STATES:
        errors["state"] = "required"
    return clean, errors


def _new_order_id(db):
    stamp = _now().astimezone(timezone(timedelta(hours=8))).strftime("%y%m%d")
    for _ in range(200):
        candidate = f"RJ-{stamp}-{random.randint(1000, 9999)}"
        if not db.execute("SELECT 1 FROM orders WHERE id=?", (candidate,)).fetchone():
            return candidate
    raise ShopError("order_id", "Could not create an order number. Please try again.")


def _eta(state):
    days = 7 if state in ("Sabah", "Sarawak", "W.P. Labuan") else 4
    eta = _now().astimezone(timezone(timedelta(hours=8))) + timedelta(days=days + 2)
    return eta.strftime("%d %b %Y")


def checkout(customer_id, details):
    current = cart(customer_id)
    if not current["items"]:
        raise ShopError("empty_cart", "Your cart is empty.")
    clean, errors = validate_checkout(details)
    if errors:
        error = ShopError("invalid_details", "Please check the highlighted fields.")
        error.fields = errors
        raise error
    now = _now().isoformat()
    address = f"{clean['address']}, {clean['postcode']} {clean['city']}, {clean['state']}"
    with _LOCK, connect() as db:
        order_id = _new_order_id(db)
        db.execute("""INSERT INTO orders(id,customer_id,status,payment_status,payment_method,customer_name,phone,email,
                      address,subtotal,shipping,total,tracking,eta,created_at,updated_at,is_sample)
                      VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0)""",
                   (order_id, customer_id, PENDING_PAYMENT, "Pending", None, clean["name"], clean["phone"],
                    clean["email"] or None, address, current["subtotal"], current["shipping"], current["total"],
                    None, _eta(clean["state"]), now, now))
        for line in current["items"]:
            db.execute("""INSERT INTO order_items(order_id,product_id,name,colour,size,quantity,unit_price)
                          VALUES(?,?,?,?,?,?,?)""",
                       (order_id, line["product_id"], line["name"], line["colour"], line["size"],
                        line["quantity"], line["unit_price"]))
        db.execute("INSERT INTO order_events(order_id,label,created_at) VALUES(?,?,?)", (order_id, "Order placed", now))
        db.execute("DELETE FROM cart_items WHERE customer_id=?", (customer_id,))
    return get_order(order_id, customer_id)


def _order_dict(db, row):
    items = [dict(r) for r in db.execute("SELECT product_id,name,colour,size,quantity,unit_price FROM order_items WHERE order_id=? ORDER BY id", (row["id"],))]
    events = [dict(r) for r in db.execute("SELECT label,created_at FROM order_events WHERE order_id=? ORDER BY id", (row["id"],))]
    payments = [dict(r) for r in db.execute("SELECT method,outcome,created_at FROM payments WHERE order_id=? ORDER BY id", (row["id"],))]
    first = items[0] if items else {}
    created = datetime.fromisoformat(row["created_at"]).astimezone(timezone(timedelta(hours=8)))
    label = first.get("name", "Order") + (f" + {len(items) - 1} more" if len(items) > 1 else "")
    return {"id": row["id"], "status": row["status"], "payment_status": row["payment_status"],
            "payment_method": row["payment_method"], "customer_name": row["customer_name"], "phone": row["phone"],
            "email": row["email"], "address": row["address"], "subtotal": row["subtotal"], "shipping": row["shipping"],
            "total": row["total"], "tracking": row["tracking"], "eta": row["eta"], "date": created.strftime("%d %b %Y"),
            "created_at": row["created_at"], "items": items, "product": label,
            "variant": f"{first.get('colour', '')} / {first.get('size', '')}", "steps": [e["label"] for e in events],
            "events": events, "payments": payments, "is_sample": bool(row["is_sample"]),
            "payment_cancelled": bool(payments and payments[-1]["outcome"] == "cancelled" and row["status"] == PENDING_PAYMENT),
            "can_cancel": row["status"] in CANCELLABLE, "can_pay": row["status"] == PENDING_PAYMENT}


def _visible(row, customer_id):
    return bool(row["is_sample"]) or (customer_id is not None and row["customer_id"] == customer_id)


def get_order(order_id, customer_id):
    init_db()
    with connect() as db:
        row = db.execute("SELECT * FROM orders WHERE id=?", (str(order_id or "").upper(),)).fetchone()
        if row is None or not _visible(row, customer_id):
            return None
        return _order_dict(db, row)


def orders_for(customer_id):
    init_db()
    with connect() as db:
        rows = db.execute("""SELECT * FROM orders WHERE customer_id=? OR is_sample=1
                             ORDER BY is_sample ASC, created_at DESC""", (customer_id,)).fetchall()
        return [_order_dict(db, row) for row in rows]


def _require(order_id, customer_id):
    order = get_order(order_id, customer_id)
    if order is None:
        raise ShopError("unknown_order", "I couldn't find that order.")
    return order


def _set_status(db, order_id, status, payment_status, event, method=None):
    now = _now().isoformat()
    if method is None:
        db.execute("UPDATE orders SET status=?,payment_status=?,updated_at=? WHERE id=?",
                   (status, payment_status, now, order_id))
    else:
        db.execute("UPDATE orders SET status=?,payment_status=?,payment_method=?,updated_at=? WHERE id=?",
                   (status, payment_status, method, now, order_id))
    db.execute("INSERT INTO order_events(order_id,label,created_at) VALUES(?,?,?)", (order_id, event, now))


def pay(order_id, customer_id, method):
    order = _require(order_id, customer_id)
    if method not in PAYMENT_METHODS:
        raise ShopError("invalid_method", "Please choose cash on delivery, online banking or e-wallet.")
    if order["status"] != PENDING_PAYMENT:
        raise ShopError("not_payable", f"This order is {order['status'].lower()}, so it cannot be paid now.")
    if method == "cod" and order["total"] > COD_LIMIT:
        raise ShopError("cod_limit", f"Cash on delivery is available for orders up to RM{COD_LIMIT:.2f}.")
    with _LOCK, connect() as db:
        db.execute("INSERT INTO payments(order_id,method,outcome,created_at) VALUES(?,?,?,?)",
                   (order["id"], method, "success", _now().isoformat()))
        if method == "cod":
            _set_status(db, order["id"], CONFIRMED_COD, "Pay on delivery", "Order confirmed · cash on delivery", method)
        else:
            _set_status(db, order["id"], PAID, "Paid", "Payment received", method)
    return get_order(order["id"], customer_id)


def cancel_payment(order_id, customer_id, method=None):
    order = _require(order_id, customer_id)
    if order["status"] != PENDING_PAYMENT:
        raise ShopError("not_payable", f"This order is {order['status'].lower()}, so there is no payment to cancel.")
    with _LOCK, connect() as db:
        now = _now().isoformat()
        db.execute("INSERT INTO payments(order_id,method,outcome,created_at) VALUES(?,?,?,?)",
                   (order["id"], method if method in PAYMENT_METHODS else None, "cancelled", now))
        db.execute("UPDATE orders SET payment_status=?,updated_at=? WHERE id=?", ("Payment cancelled", now, order["id"]))
    return get_order(order["id"], customer_id)


def cancel_order(order_id, customer_id):
    order = _require(order_id, customer_id)
    if order["status"] == CANCELLED:
        raise ShopError("already_cancelled", "This order is already cancelled.")
    if order["status"] not in CANCELLABLE:
        raise ShopError("not_cancellable", f"This order is {order['status'].lower()}, so it can no longer be cancelled.")
    refund = "Refund pending" if order["status"] == PAID else "Not charged"
    with _LOCK, connect() as db:
        _set_status(db, order["id"], CANCELLED, refund, "Order cancelled")
    return get_order(order["id"], customer_id)


def create_ticket(customer_id, category, message, order_id=None, contact=None):
    message = " ".join(str(message or "").split())[:2000]
    if len(message) < 3:
        raise ShopError("invalid_ticket", "Please describe the issue.")
    category = category if category in ("missing_item", "damaged", "refund", "delivery", "other") else "other"
    init_db()
    with _LOCK, connect() as db:
        ticket = db.execute("""INSERT INTO support_tickets(customer_id,order_id,category,message,contact,created_at)
                               VALUES(?,?,?,?,?,?)""",
                            (customer_id, (order_id or None), category, message, (contact or None),
                             _now().isoformat())).lastrowid
    return {"id": ticket, "status": "open"}


def tickets(limit=50):
    init_db()
    with connect() as db:
        return [dict(r) for r in db.execute("SELECT * FROM support_tickets ORDER BY id DESC LIMIT ?", (int(limit),))]


# ---------------------------------------------------------------- chat session memory

def load_session(session_id):
    if not session_id:
        return {}
    init_db()
    with connect() as db:
        row = db.execute("SELECT state_json FROM chat_sessions WHERE session_id=?", (str(session_id)[:80],)).fetchone()
    try:
        return json.loads(row["state_json"]) if row else {}
    except ValueError:
        return {}


def save_session(session_id, state):
    if not session_id:
        return
    init_db()
    with _LOCK, connect() as db:
        db.execute("""INSERT INTO chat_sessions(session_id,state_json,updated_at) VALUES(?,?,?)
                      ON CONFLICT(session_id) DO UPDATE SET state_json=excluded.state_json, updated_at=excluded.updated_at""",
                   (str(session_id)[:80], json.dumps(state, ensure_ascii=False), _now().isoformat()))


def clear_session(session_id):
    if not session_id:
        return False
    init_db()
    with _LOCK, connect() as db:
        return db.execute("DELETE FROM chat_sessions WHERE session_id=?", (str(session_id)[:80],)).rowcount > 0
