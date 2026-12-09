import pytest

import learning
import shop


@pytest.fixture(autouse=True)
def isolated_databases(tmp_path, monkeypatch):
    """Every test gets fresh carts, orders, chat sessions and learning data."""
    monkeypatch.setattr(shop, "DB_PATH", tmp_path / "shop.db")
    monkeypatch.setattr(learning, "DB_PATH", tmp_path / "learning.db")
    learning._VOCAB_CACHE.update({"path": None, "value": None})
    yield tmp_path
    learning._VOCAB_CACHE.update({"path": None, "value": None})


CUSTOMER = "customer-test-0000000001"
OTHER_CUSTOMER = "customer-test-0000000002"
DETAILS = {"name": "Nur Aina", "phone": "012-345 6789", "email": "aina@example.com",
           "address": "12 Jalan Mawar 3", "city": "Kajang", "postcode": "43000", "state": "Selangor"}


@pytest.fixture
def placed_order():
    shop.add_to_cart(CUSTOMER, "BM-102", "Dusty Rose", "S", 1)
    return shop.checkout(CUSTOMER, DETAILS)
