"""Shared in-memory cache between FastAPI and the Dash app.

Both live in the same Python process, so a module-level dict
acts as a simple shared store with zero serialisation overhead.

Each visitor has their own entries, keyed by the random id their browser sends,
so nobody sees somebody else's plan. Only the latest visitors are kept.

Usage:
    from dashboards.cache import store, fetch

    store("meal_plan", list_of_records, visitor)
    data = fetch("meal_plan", visitor)  # returns [] if nothing stored yet
"""
from __future__ import annotations
from collections import OrderedDict
from typing import Any

_MAX_VISITORS = 100
_data: OrderedDict[str, dict[str, Any]] = OrderedDict()


def store(key: str, value: Any, visitor: str = "") -> None:
    """Store a value for one visitor. Overwrites any previous value."""
    _data.setdefault(visitor, {})[key] = value
    _data.move_to_end(visitor)
    while len(_data) > _MAX_VISITORS:
        _data.popitem(last=False)


def fetch(key: str, visitor: str = "") -> Any:
    """Fetch this visitor's value, or an empty list."""
    return _data.get(visitor, {}).get(key, [])
