import html
import os
import re
import json
import random as _random
import time as _time
from datetime import datetime
from functools import lru_cache
from itertools import zip_longest

import numpy as np
import pandas as pd
import requests
from core.cache import cache_data

try:
    from core.ingredient_translations import ENGLISH_TO_SPANISH
except ImportError:
    ENGLISH_TO_SPANISH = {}

from core.config import ALLOWED_RECIPE_TERMS, BLOCKED_RECIPE_TERMS


# ── Mercadona API constants ───────────────────────────────────────────────────

_MERC_API      = "https://tienda.mercadona.es/api/categories/"
_MERC_HEADS    = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json",
}
_DATA_DIR      = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
_CACHE_FILE    = "mercadona_cache.csv"   # persistent weekly cache
_CACHE_MAX_AGE = 365                      # days. A live fetch takes a few minutes, so refresh on purpose: python -m core.data

# Mercadona size format → (unit used by the shopping list, how many of them)
_PACK_UNITS = {"kg": ("g", 1000), "g": ("g", 1), "l": ("ml", 1000), "cl": ("ml", 10),
               "ml": ("ml", 1), "ud": ("unit", 1), "dz": ("unit", 12)}


def _cache_path():
    return os.path.join(_DATA_DIR, _CACHE_FILE)


def _cache_is_stale():
    p = _cache_path()
    if not os.path.exists(p):
        return True
    age = datetime.now() - datetime.fromtimestamp(os.path.getmtime(p))
    return age.days >= _CACHE_MAX_AGE


def _pack(price_instructions):
    """What one pack holds, e.g. "500 g", "1000 ml" or "12 unit". Empty when Mercadona does not say."""
    unit, factor = _PACK_UNITS.get(str(price_instructions.get("size_format") or "").lower(), ("", 0))
    size = float(price_instructions.get("unit_size") or 0) * factor
    return f"{round(size, 1):g} {unit}" if size else ""


def _extract_products(cat_data, cat_name=""):
    rows = []
    for sub in cat_data.get("categories", []):
        rows.extend(_extract_products(sub, sub.get("name", cat_name)))
    for p in cat_data.get("products", []):
        try:
            pi = p.get("price_instructions", {})
            price = pi.get("unit_price") or pi.get("bulk_price") or 0
            rows.append({
                "id":       p.get("id"),
                "name":     p.get("display_name", ""),
                "price":    float(price),
                "unit":     pi.get("reference_format", "unit"),
                "pack":     _pack(pi),
                "category": cat_name,
                "url":      p.get("share_url", f"https://tienda.mercadona.es/product/{p.get('id')}/"),
            })
        except Exception:
            continue
    return rows


@cache_data(ttl=604800)
def load_mercadona_db():
    """
    Returns the full Mercadona catalogue in English.
    Strategy:
      1. Load the catalogue saved in data/ (fast) unless it is over a year old.
      2. Otherwise fetch it live from the Mercadona API and save it.
      3. If the API fails, fall back to whatever cache/CSV exists.
    """
    if not _cache_is_stale():
        try:
            return pd.read_csv(_cache_path(), keep_default_na=False, na_values={"price": [""]})
        except Exception:
            pass
    return refresh_mercadona_db()


def refresh_mercadona_db(lang="en", wh="bcn1"):
    """Fetch the catalogue live and save it. Falls back to the saved copy."""
    # 2. Fetch live
    params = {"lang": lang, "wh": wh}
    try:
        resp = requests.get(_MERC_API, params=params, headers=_MERC_HEADS, timeout=10)
        resp.raise_for_status()
        top_cats = resp.json().get("results", [])

        all_rows = []
        for cat in top_cats:
            subcats = cat.get("categories") or [cat]
            for sub in subcats:
                sub_id = sub.get("id")
                if not sub_id:
                    continue
                try:
                    r = requests.get(
                        f"{_MERC_API}{sub_id}/", params=params,
                        headers=_MERC_HEADS, timeout=8,
                    )
                    r.raise_for_status()
                    all_rows.extend(_extract_products(r.json(), sub.get("name", "")))
                    _time.sleep(0.15)
                except Exception:
                    continue

        if all_rows:
            df = pd.DataFrame(all_rows).drop_duplicates("id")
            df.to_csv(_cache_path(), index=False)   # used until the next refresh
            return df

    except Exception as exc:
        print(f"[Mercadona] Live fetch failed ({exc}), using cached data.")

    # 3. Fallback: stale cache → old CSV → empty
    for fallback in [_cache_path(),
                     os.path.join(_DATA_DIR, "mercadona_prices.csv")]:
        try:
            if os.path.exists(fallback):
                return pd.read_csv(fallback)
        except Exception:
            continue
    return pd.DataFrame(columns=["id", "name", "price", "unit", "category", "url"])


_R_ITEM = re.compile(r'"((?:[^"\\]|\\.)*)"|\bNA\b')


def _parse_r_vector(s):
    """Parse the dataset's R lists: c("1/2", NA, "2") → ["1/2", "", "2"]."""
    if not isinstance(s, str) or not s.strip() or s.strip() == "character(0)":
        return []
    items = [m.group(1) or "" for m in _R_ITEM.finditer(s)]
    return items or [s.strip()]


def _ingredient_pairs(parts, quantities, recipe_name=""):
    """Pair each ingredient with its own amount, then drop the entries that are not ingredients."""
    pairs = zip_longest(_parse_r_vector(parts), _parse_r_vector(quantities), fillvalue="")
    skip = ("", "nan", str(recipe_name).lower().strip())
    return [(q.strip(), p.strip()) for p, q in pairs if p.strip().lower() not in skip]


def _plain(snippet):
    """Turn Mercadona's HTML snippets into text, without its internal codes ("x99", "gb")."""
    text = re.sub(r"((Puede c|C)ont(iene|ener) )?<strong>\w{1,3}</strong>\.?\s*", "", snippet or "")
    return html.unescape(re.sub(r"<[^>]+>", "", text)).replace("Ingredientes:", "", 1).strip()


@lru_cache(maxsize=2000)
def load_product_details(product_id):
    """Barcode, ingredients and allergens of one Mercadona product. Text is in Spanish."""
    r = requests.get(f"https://tienda.mercadona.es/api/products/{product_id}/",
                     params={"lang": "en", "wh": "bcn1"}, headers=_MERC_HEADS, timeout=10)
    r.raise_for_status()
    product = r.json()
    info = product.get("nutrition_information") or {}
    return {
        "ean":         product.get("ean") or "",
        "ingredients": _plain(info.get("ingredients")),
        "allergens":   _plain(info.get("allergens")),
    }


@cache_data
def load_recipe_data():
    # Prefer the unit-enriched version; fall back to the original
    enriched_csv = os.path.join(_DATA_DIR, "recipes_enriched.csv")
    local_csv    = os.path.join(_DATA_DIR, "recipes.csv")
    csv_path = enriched_csv if os.path.exists(enriched_csv) else local_csv
    prices_path = os.path.join(_DATA_DIR, "ingredient_prices_synthetic.csv")

    price_map = {}

    try:
        try:
            m_df = load_mercadona_db()
            m_df = m_df[m_df['price'] > 0]
            # Products are now in English (lang=en) — match directly on English ingredient names
            for eng_key in ENGLISH_TO_SPANISH.keys():
                matches = m_df[m_df['name'].str.contains(eng_key, case=False, na=False)]
                if not matches.empty:
                    avg_p = matches['price'].mean()
                    if any(x in eng_key for x in ['chicken', 'beef', 'pork', 'rice', 'pasta', 'beans', 'lentils', 'flour', 'sugar']):
                        avg_p = avg_p / 4.0
                    elif 'egg' in eng_key:
                        avg_p = avg_p / 12.0
                    elif 'milk' in eng_key:
                        avg_p = avg_p / 4.0
                    price_map[eng_key] = avg_p
        except Exception as e:
            print(f"Error processing Mercadona prices: {e}")

        if not price_map and os.path.exists(prices_path):
            try:
                p_df = pd.read_csv(prices_path)
                for _, row in p_df.iterrows():
                    p = row['price']
                    if p <= 0:
                        p = 0.05
                    price_map[row['ingredient'].lower().strip()] = p
            except Exception:
                pass

        df = pd.read_csv(csv_path, nrows=20000)

        allowed_set = set(t.lower() for t in ALLOWED_RECIPE_TERMS)
        blocked_set = set(t.lower() for t in BLOCKED_RECIPE_TERMS)

        # Vectorized filter — 10-50× faster than df.apply(row_fn, axis=1)
        cat_col  = df.get('RecipeCategory', pd.Series('', index=df.index)).fillna('').str.lower()
        kw_col   = df.get('Keywords',       pd.Series('', index=df.index)).fillna('').str.lower()
        combined = cat_col + ' ' + kw_col   # single string to search once per term

        blocked_pat = '|'.join(re.escape(b) for b in blocked_set) if blocked_set else None
        allowed_pat = '|'.join(re.escape(a) for a in allowed_set) if allowed_set else None

        not_blocked = ~combined.str.contains(blocked_pat, regex=True, na=False) if blocked_pat else pd.Series(True, index=df.index)
        is_allowed_vec = combined.str.contains(allowed_pat, regex=True, na=False) if allowed_pat else pd.Series(True, index=df.index)

        mask = not_blocked & is_allowed_vec
        df = df[mask].reset_index(drop=True)
        if df.empty:
            df = pd.read_csv(csv_path, nrows=500)

        df.rename(columns={
            'Name': 'name',
            'Calories': 'calories',
            'ProteinContent': 'protein',
            'CarbohydrateContent': 'carbs',
            'FatContent': 'fat',
        }, inplace=True)

        # The dataset stores text as HTML ("Salt &amp; Pepper")
        for col in ('name', 'Keywords', 'RecipeCategory', 'RecipeIngredientParts'):
            if col in df.columns:
                df[col] = df[col].map(html.unescape, na_action='ignore')

        if 'AggregatedRating' not in df.columns:
            df['AggregatedRating'] = 0.0
        else:
            df['AggregatedRating'] = df['AggregatedRating'].fillna(0.0)

        def parse_iso_duration(duration_str):
            if pd.isna(duration_str) or not isinstance(duration_str, str):
                return 30
            try:
                hours = 0
                minutes = 0
                h_match = re.search(r'(\d+)H', duration_str)
                if h_match:
                    hours = int(h_match.group(1))
                m_match = re.search(r'(\d+)M', duration_str)
                if m_match:
                    minutes = int(m_match.group(1))
                return (hours * 60) + minutes or 30   # the dataset uses 0 for "not given"
            except Exception:
                return 30

        if 'TotalTime' in df.columns:
            df['prep_time'] = df['TotalTime'].apply(parse_iso_duration)
        elif 'PrepTime' in df.columns:
            df['prep_time'] = df['PrepTime'].apply(parse_iso_duration)
        else:
            df['prep_time'] = 30

        def process_ingredients_and_cost(row):
            pairs = _ingredient_pairs(row.get('RecipeIngredientParts'),
                                      row.get('RecipeIngredientQuantities'), row.get('name', ''))
            combined_list, detailed_items = [], []
            total_cost = 0.0
            for q_val, p_name in pairs:
                combined_list.append(f"{q_val} {p_name}".strip())
                detailed_items.append({"q": q_val, "i": p_name})
                p_lower = p_name.lower().strip()
                item_price = price_map.get(p_lower, 0.20)
                if item_price == 0.20:
                    for key in price_map:
                        if key in p_lower:
                            item_price = price_map[key]
                            break
                total_cost += item_price

            if total_cost < 2.50:
                total_cost = 2.50 + (len(pairs) * 0.15)

            ingredients_display = ", ".join(combined_list) if combined_list else "Assorted Ingredients"
            return pd.Series([ingredients_display, json.dumps(detailed_items), total_cost])

        result_df = df.apply(process_ingredients_and_cost, axis=1, result_type='expand')
        df['ingredients'] = result_df[0]
        df['ingredients_json'] = result_df[1]
        df['cost'] = result_df[2]

        for col, default in [('calories', 500), ('protein', 20), ('carbs', 50), ('fat', 20), ('cost', 8.0)]:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(default).astype(float)

        # The dataset's nutrition values are already per serving. The cost is for the whole
        # recipe, so bring it to one serving as well (4 when the dataset leaves it empty).
        servings = pd.to_numeric(df.get('RecipeServings', pd.Series(4.0, index=df.index)), errors='coerce')
        df['cost'] = df['cost'] / servings.fillna(4).clip(lower=1)

        # Drop rows with clearly implausible per-serving macro values (bad data in source CSV)
        if 'protein' in df.columns:
            df = df[df['protein'] <= 200]   # cap at 200g — keeps high-protein recipes valid
        if 'calories' in df.columns:
            df = df[df['calories'] <= 2000] # cap at 2000 kcal per serving
        df = df.reset_index(drop=True)

        return df

    except FileNotFoundError:
        print(f"Food.com dataset not found. Using mock data.")
    except Exception as e:
        print(f"Error loading dataset: {e}. Using mock data.")

    # Mock data fallback
    np.random.seed(42)
    recipe_names = [
        "Chicken Salad", "Beef Stir Fry", "Vegetable Curry", "Salmon with Asparagus",
        "Quinoa Bowl", "Turkey Meatballs", "Lentil Soup", "Shrimp Tacos",
        "Tofu Scramble", "Pork Chops", "Eggplant Parmesan", "Chicken Fajitas",
        "Beef Stew", "Mushroom Risotto", "Tuna Salad", "Chickpea Salad",
        "Chicken Parmesan", "Beef Tacos", "Vegetable Stir Fry", "Salmon Salad",
    ]
    ingredients_pool = [
        "Chicken", "Beef", "Pork", "Salmon", "Tuna", "Shrimp", "Turkey", "Tofu",
        "Lentils", "Chickpeas", "Quinoa", "Rice", "Pasta", "Potatoes", "Sweet Potatoes",
        "Broccoli", "Asparagus", "Spinach", "Kale", "Carrots", "Bell Peppers", "Onions",
        "Garlic", "Tomatoes", "Mushrooms", "Zucchini", "Eggplant", "Avocado", "Cheese",
        "Milk", "Eggs", "Butter", "Olive Oil", "Soy Sauce", "Salt", "Pepper",
    ]
    recipes = []
    for i in range(100):
        protein = np.random.randint(15, 60)
        carbs = np.random.randint(20, 80)
        fat = np.random.randint(10, 40)
        recipes.append({
            "id": i,
            "name": _random.choice(recipe_names) + f" {i}",
            "calories": float((protein * 4) + (carbs * 4) + (fat * 9)),
            "protein": float(protein),
            "carbs": float(carbs),
            "fat": float(fat),
            "prep_time": np.random.randint(10, 60),
            "cost": round(np.random.uniform(3.0, 15.0), 2),
            "ingredients": ", ".join(_random.sample(ingredients_pool, np.random.randint(4, 10))),
            "AggregatedRating": 0.0,
        })
    return pd.DataFrame(recipes)


if __name__ == "__main__":
    print(f"Saved {len(refresh_mercadona_db())} products to {_cache_path()}")
