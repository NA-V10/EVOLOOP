import pytest

from inventory import Inventory, OutOfStockError


def test_add_and_count():
    inv = Inventory()
    inv.add("apple", 3)
    assert inv.count("apple") == 3


def test_remove_reduces_stock():
    inv = Inventory()
    inv.add("apple", 3)
    inv.remove("apple", 2)
    assert inv.count("apple") == 1


def test_remove_too_much_raises_out_of_stock():
    inv = Inventory()
    inv.add("apple", 1)
    with pytest.raises(OutOfStockError):
        inv.remove("apple", 2)
