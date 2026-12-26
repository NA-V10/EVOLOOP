import pytest

from inventory import Inventory, OutOfStockError


def test_hidden_unknown_item():
    with pytest.raises(OutOfStockError):
        Inventory().remove("pear")
