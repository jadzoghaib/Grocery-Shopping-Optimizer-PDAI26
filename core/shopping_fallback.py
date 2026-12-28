"""Deterministic rule-based fallbacks for Pass 1 and Pass 3.

Activated per-item whenever the LLM output fails schema validation or any
guard, and run exclusively for the pure-baseline path in ``eval/baselines.py``.
The numbers here intentionally mirror the unit table in the Pass-1 LLM
prompt (see ``core/shopping.py``) so the two code paths stay comparable.
"""
from __future__ import annotations

import math
import re
from fractions import Fraction
from typing import List, Tuple

from core.shopping_caps import cap_packs

# ── Unit dictionary (mirrors Pass-1 prompt conversions) ──────────────────────
# value = (grams_or_ml, unit)
#   unit="g"  → solid/powder/spice
#   unit="ml" → liquid
#   unit="unit" → naturally-counted item
_CUP_MAP = {
    "flour": 125, "sugar": 200, "rice": 185,
    "chopped": 150, "diced": 150, "sliced": 150,
    "default_solid": 150, "default_liquid": 240,
}

_UNITS = {
    "tbsp": 15, "tablespoon": 15, "tablespoons": 15,
    "tsp": 5, "teaspoon": 5, "teaspoons": 5,
    "lb": 454, "lbs": 454, "pound": 454, "pounds": 454,
    "oz": 28, "ounce": 28, "ounces": 28,
    "kg": 1000, "g": 1, "gram": 1, "grams": 1,
    "l": 1000, "ml": 1, "millilitre": 1, "millilitres": 1,
    "liter": 1000, "liters": 1000, "litre": 1000, "litres": 1000,
    "can": 400, "cans": 400, "pinch": 1, "spray": 1,
}

# Items that are "naturally counted"
_COUNT_ITEMS = {
    "egg", "eggs", "onion", "onions", "carrot", "carrots",
    "tomato", "tomatoes", "potato", "potatoes", "apple", "apples",
    "clove", "cloves", "lemon", "lemons", "lime", "limes",
    "banana", "bananas", "pepper", "peppers", "bell pepper",
    "garlic clove", "slice", "slices",
}

_LIQUID_HINTS = {"oil", "milk", "water", "juice", "stock", "broth", "vinegar", "sauce", "wine", "cream", "yogurt"}

# Per-unit weights for naturally-counted items (used when a user writes
# "2 onions" with no weight unit).
_UNIT_WEIGHTS = {
    "onion": 150, "carrot": 80, "clove": 5, "egg": 50, "tomato": 120,
    "potato": 200, "apple": 180, "lemon": 100, "lime": 70, "banana": 120,
    "pepper": 160, "bell pepper": 160, "garlic clove": 5, "slice": 30,
    "garlic": 50,
}


def _unit_weight(name: str) -> float:
    """Grams of one piece, from the longest matching name. 100 g when unknown."""
    hits = [k for k in _UNIT_WEIGHTS if re.search(rf"\b{k}(?:s|es)?\b", name)]
    return _UNIT_WEIGHTS[max(hits, key=len)] if hits else 100


def _to_unit(value: float, unit: str, target: str, name: str) -> float:
    """Convert between pieces and weight. Grams and millilitres count 1:1, as in the LLM prompt."""
    if unit == target or not unit or not target:
        return value
    if unit == "unit":
        return value * _unit_weight(name)
    if target == "unit":
        return value / _unit_weight(name)
    return value

# Pantry items below these thresholds get dropped (pantry-staple heuristic).
_NEGLIGIBLE = [("salt", 5, "g"), ("pepper", 2, "g"), ("vanilla", 5, "ml")]

_QTY_RE = re.compile(r"^\s*([\d./\s-]+)?\s*([a-zA-Z]+)?\s*(.*)$")
_FRAC_RE = re.compile(r"(?:(\d+)\s+)?(\d+)\s*/\s*([1-9]\d*)")


def _parse_qty(num_str: str) -> float:
    """Parse ``"1/2"``, ``"1 1/2"``, ``"2"`` etc → float. A range (``"1 -2"``) counts as its upper end."""
    s = ([p for p in (num_str or "").split("-") if p.strip()] or [""])[-1].strip()
    if not s:
        return 0.0
    m = _FRAC_RE.match(s)
    if m:
        whole = int(m.group(1)) if m.group(1) else 0
        return float(whole) + int(m.group(2)) / int(m.group(3))
    try:
        return float(Fraction(s))
    except Exception:
        try:
            return float(s)
        except Exception:
            return 0.0


def raw_line(item: dict) -> str:
    """One line for Pass 1, with the amount scaled to a single serving.

    Recipes list amounts for all their servings, while the plan gives each
    person one. ``Servings`` is optional; without it the amount stays as is.
    """
    text = " ".join(str(item.get(k) or "").strip() for k in ("Quantity", "Ingredient")).strip()
    try:
        servings = max(1.0, float(item.get("Servings") or 1))
    except (TypeError, ValueError):
        servings = 1.0
    m = _QTY_RE.match(text)
    amount = _parse_qty(m.group(1) or "") if m else 0.0
    if servings > 1 and amount:
        text = f"{round(amount / servings, 3):g} {text[m.end(1):].strip()}"
    return f"- {text}" if text else ""


def _singular(s: str) -> str:
    if s.endswith(("ss", "us", "is", "molasses")):
        return s
    if s.endswith("ies") and len(s) > 4:
        return s[:-3] + "y"
    if s.endswith(("oes", "shes", "ches", "xes", "sses")):
        return s[:-2]
    return s[:-1] if s.endswith("s") else s


def _canonical_name(raw: str) -> str:
    """Drop adjectives and normalise to lowercase singular-ish form."""
    s = raw.strip().lower()
    for adj in ("fresh", "chopped", "diced", "sliced", "minced",
                "boneless", "skinless", "raw", "cooked", "frozen",
                "ripe", "large", "small", "medium", "whole", "ground"):
        s = re.sub(rf"\b{adj}\b", "", s)
    # Drop parentheticals, extra whitespace.
    s = re.sub(r"\([^)]*\)", "", s)
    s = re.sub(r"\s+", " ", s).strip(" ,.-")
    return _singular(s)


def _classify_unit(name: str, explicit_unit: str) -> str:
    """Decide the target unit (g | ml | unit) for a canonical ingredient."""
    if explicit_unit in {"g", "grams", "gram", "kg", "lb", "lbs", "oz", "pound", "pounds", "ounce", "ounces"}:
        return "g"
    if explicit_unit in {"ml", "l", "liter", "liters", "litre", "litres", "millilitre", "millilitres"}:
        return "ml"
    words = set(re.findall(r"[a-z]+", name))
    if words & _LIQUID_HINTS:              # before the count items: "lemon juice" is poured
        return "ml"
    if words & {"black", "white", "cayenne", "powder"} and words & {"pepper", "garlic", "onion", "powder"}:
        return "g"                         # spices, not vegetables
    if any(re.search(rf"\b{n}\b", name) for n in _COUNT_ITEMS):
        return "unit"
    return "g"


def _convert_one(qty: float, qty_unit: str, name: str) -> Tuple[float, str]:
    """Return (value_in_target_unit, target_unit) for a single raw line."""
    target = _classify_unit(name, qty_unit)

    # No explicit qty → assume 1 standard serving.
    if qty == 0:
        if target == "unit":
            return 1.0, "unit"
        if target == "ml":
            return 240.0, "ml"  # 1 cup default
        # Spice heuristic: bare ingredient → 1 tsp
        return 5.0, "g"

    unit_lc = (qty_unit or "").strip().lower()

    # Cup — context sensitive.
    if unit_lc in {"cup", "cups", "c"}:
        if target == "ml":
            return qty * _CUP_MAP["default_liquid"], "ml"
        # Solid
        for key, grams in _CUP_MAP.items():
            if key in name:
                return qty * grams, "g"
        return qty * _CUP_MAP["default_solid"], "g"

    # Known mass/volume units.
    if unit_lc in _UNITS:
        base = qty * _UNITS[unit_lc]
        # If the unit is volume but the ingredient is solid-by-default,
        # keep it ml → g via 1:1 (the LLM prompt does the same heuristic).
        if unit_lc in {"ml", "l", "liter", "liters", "litre", "litres"}:
            return base, "ml"
        return base, "g"

    # Count items.
    if target == "unit":
        return qty, "unit"

    # Unknown unit — assume "unit".
    return qty, "unit"


def rule_based_consolidate(raw_lines: List[str]) -> List[dict]:
    """Pure-Python consolidation of a batch of raw ingredient lines.

    Mirrors Pass-1 LLM behaviour: groups variants by canonical name,
    sums into the same target unit, drops negligible pantry staples.
    Returns a list of ``{"name": str, "total": float, "unit": str}``.
    """
    buckets: dict[str, Tuple[float, str]] = {}
    for line in raw_lines or []:
        s = (line or "").lstrip("-• ").strip()
        if not s:
            continue
        m = _QTY_RE.match(s)
        if not m:
            continue
        qty_s, maybe_unit, rest = m.group(1), m.group(2), m.group(3)
        # If the second token isn't a known unit word, it's actually part of the name.
        if maybe_unit and maybe_unit.lower() not in _UNITS and maybe_unit.lower() not in {"cup", "cups", "c"}:
            rest = f"{maybe_unit} {rest}".strip()
            maybe_unit = ""
        qty = _parse_qty(qty_s or "")
        name = _canonical_name(rest or (maybe_unit or ""))
        if not name:
            continue

        value, target_unit = _convert_one(qty, maybe_unit or "", name)

        if name in buckets:
            prev_val, prev_unit = buckets[name]
            if prev_unit == "unit" and target_unit != "unit":
                # "2 onions" + "500 g onions": weigh the pieces and add up in grams.
                prev_val, prev_unit = _to_unit(prev_val, "unit", target_unit, name), target_unit
            buckets[name] = (prev_val + _to_unit(value, target_unit, prev_unit, name), prev_unit)
        else:
            buckets[name] = (value, target_unit)

    out: list[dict] = []
    for name, (val, unit) in buckets.items():
        # Drop pantry-staple negligibles.
        negligible = False
        for kw, lim, u in _NEGLIGIBLE:
            if kw in name and unit == u and val < lim:
                negligible = True
                break
        if negligible:
            continue
        # Keep decimals: a serving can need a quarter of an egg. Packs are rounded up later.
        val = round(val, 2)
        out.append({"name": name, "total": float(val), "unit": unit})
    return out


# ── Pass 3 fallback ──────────────────────────────────────────────────────────

_CAND_SIZE_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(g|kg|ml|l|ud|unit)\b", re.IGNORECASE)


def _extract_pack_size(candidate_name: str, ref_unit: str, pack: str = "") -> Tuple[float, str]:
    """Pack size as Mercadona states it, else from the name, else from ``ref_unit``."""
    m = _CAND_SIZE_RE.search(str(pack or "")) or _CAND_SIZE_RE.search(candidate_name or "")
    if m:
        val = float(m.group(1).replace(",", "."))
        u = m.group(2).lower()
        if u == "kg":
            return val * 1000.0, "g"
        if u == "l":
            return val * 1000.0, "ml"
        if u in ("ud", "unit"):
            return val, "unit"
        return val, u
    ru = (ref_unit or "").lower().strip()
    if ru in ("100 g", "100 ml"):
        return 100.0, ru.split()[1]
    if ru == "kg":
        return 1000.0, "g"
    if ru == "l":
        return 1000.0, "ml"
    return 1.0, "unit"


def _amount(needed: float, unit: str) -> str:
    """Text for the "Qty Needed" column. Pieces round up, weights to the nearest gram."""
    return f"{math.ceil(round(needed, 3)) if unit == 'unit' else max(1, round(needed))} {unit}"


def rule_based_select(
    candidates: List[dict], ingredient: dict, people: int = 1
) -> dict:
    """Pick TF-IDF top-1, extract pack size, compute packs + total price.

    Returns the same dict shape as the LLM's Pass-3 output, plus
    ``match_quality`` (derived deterministically from the top-1 TF-IDF
    score if present in the candidate dict as ``_score``) and a
    ``match_reason`` for alternatives / missing items.
    """
    name = str(ingredient.get("name", ""))
    total = float(ingredient.get("total", 0) or 0)
    total_unit = str(ingredient.get("unit", ""))
    needed = total * max(1, int(people or 1))

    if not candidates:
        return {
            "ingredient": name,
            "total_needed": _amount(needed, total_unit),
            "product_name": "Not found",
            "pack_size": "",
            "packs_needed": 0,
            "unit_price": 0.0,
            "total_price": 0.0,
            "url": "",
            "match_quality": "none",
            "match_reason": "No Mercadona match found in catalog",
        }

    def size_up(cand: dict) -> Tuple[int, float, str]:
        """(packs needed, pack size, pack unit) if we buy this product."""
        size, unit = _extract_pack_size(str(cand.get("name", "")), str(cand.get("unit", "")), cand.get("pack", ""))
        size = size if size > 0 else 1.0
        return max(1, math.ceil(round(_to_unit(needed, total_unit, unit, name) / size, 3))), size, unit

    # Mercadona sells the same product in several sizes. Among equally good matches,
    # take the one that costs least for the amount needed.
    top_score = float(candidates[0].get("_score", 0.0) or 0.0)
    same = [c for c in candidates if abs(float(c.get("_score", 0.0) or 0.0) - top_score) < 1e-6]
    top = min(same, key=lambda c: size_up(c)[0] * float(c.get("price", 0) or 0))
    packs, pack_val, pack_unit = size_up(top)
    packs, cap_note = cap_packs(name, packs, people)
    unit_price = float(top.get("price", 0) or 0)
    total_price = round(packs * unit_price, 2)

    # Match-quality classification (same threshold logic used for LLM check).
    from core.shopping_guards import classify_match_quality
    mq = classify_match_quality(name, str(top.get("name", "")), top_score)
    reason = ""
    if mq == "alternative":
        reason = f"Closest Mercadona match for '{name}' — not an exact stock item."
    elif mq == "none":
        reason = f"No suitable Mercadona match for '{name}'."
    reason = f"{reason} {cap_note}".strip()

    return {
        "ingredient": name,
        "total_needed": _amount(needed, total_unit),
        "product_name": str(top.get("name", "")),
        "pack_size": f"{pack_val:g} {pack_unit}",
        "packs_needed": int(packs),
        "unit_price": float(unit_price),
        "total_price": float(total_price),
        "url": str(top.get("url", "") or ""),
        "match_quality": mq,
        "match_reason": reason,
    }
