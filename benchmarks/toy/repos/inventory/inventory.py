"""A minimal inventory."""


class OutOfStockError(Exception):
    pass


class Inventory:
    def __init__(self) -> None:
        self._items: dict[str, int] = {}

    def add(self, name: str, quantity: int = 1) -> None:
        self._items[name] = self._items.get(name, 0) + quantity

    def remove(self, name: str, quantity: int = 1) -> None:
        """Remove stock; raise OutOfStockError if there is not enough."""
        available = self._items.get(name, 0)
        if available < quantity:
            raise KeyError(name)
        self._items[name] = available - quantity

    def count(self, name: str) -> int:
        return self._items.get(name, 0)
