"""Tiny in-memory TTL cache for repeated queries."""

from collections import OrderedDict
from time import time
from typing import Any


class TTLCache:
    """Bounded TTL cache."""

    def __init__(self, max_size: int = 128, ttl_seconds: int = 300) -> None:
        """Initialize cache bounds."""

        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._items: OrderedDict[str, tuple[float, Any]] = OrderedDict()

    def get(self, key: str) -> Any | None:
        """Return cached value when present and fresh."""

        item = self._items.get(key)
        if item is None:
            return None
        created_at, value = item
        if time() - created_at > self.ttl_seconds:
            self._items.pop(key, None)
            return None
        self._items.move_to_end(key)
        return value

    def set(self, key: str, value: Any) -> None:
        """Cache a value."""

        self._items[key] = (time(), value)
        self._items.move_to_end(key)
        while len(self._items) > self.max_size:
            self._items.popitem(last=False)
