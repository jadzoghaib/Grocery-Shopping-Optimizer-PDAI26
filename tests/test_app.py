"""Run with: pytest tests   (no Groq key or network needed)"""
import os
import re
import sys

os.environ["DISABLE_DASH"] = os.environ["DISABLE_NEWS_SCHEDULER"] = "1"
os.environ["GROQ_API_KEY"] = "gsk_test_key_that_must_stay_on_the_server"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import server
from core import shopping
from core.data import _ingredient_pairs, _pack, load_mercadona_db, load_recipe_data
from core.optimizer import _dislike_terms, optimize_meal_plan
from core.shopping_caps import get_pack_cap
from core.shopping_fallback import _parse_qty, raw_line, rule_based_consolidate, rule_based_select
from core.shopping_guards import _parse_size
from services import body, recipe_import
from services.retrieval import _detect_macro_sort

client = TestClient(server.app)
A, B = {"X-Visitor": "visitor-a"}, {"X-Visitor": "visitor-b"}


@pytest.fixture
def recipes_file(monkeypatch):
    """Keep submitted recipes in memory instead of in data/."""
    store = {"user_recipes.json": [{"name": "Sample"}]}
    monkeypatch.setattr(server, "_load_json", lambda name: store.get(name, {} if "rating" in name else []))
    monkeypatch.setattr(server, "_save_json", lambda name, data: store.update({name: data}))
    return store


# ── Server ───────────────────────────────────────────────────────────────────

def test_config_never_contains_the_key():
    r = client.get("/api/config")
    assert "gsk_" not in r.text and "groq_key" not in r.json()
    assert r.json()["server_keys_total"] >= 1


def test_recipe_search_accepts_symbols():
    assert client.get("/api/recipes/search", params={"q": "("}).json()["ok"]


def test_only_the_submitter_can_change_a_recipe(recipes_file):
    assert client.post("/api/recipes/submit", json={"name": "Mine"}, headers=A).json()["ok"]
    listed = client.get("/api/recipes/user", headers=A).json()["recipes"]
    assert [r["mine"] for r in listed] == [False, True] and "owner" not in str(listed)
    url = f"/api/recipes/user/{listed[1]['id']}"
    assert not client.delete(url, headers=B).json()["ok"]
    assert not client.delete(url).json()["ok"]
    assert client.put(url, json={"name": "New"}, headers=A).json()["ok"]
    assert client.delete(url, headers=A).json()["ok"]
    assert [r["name"] for r in recipes_file["user_recipes.json"]] == ["Sample"]


def test_calendar_export():
    plan = [{"Day": "Day 2", "Meal": "Dinner", "name": "Rice, beans; and " + "x" * 200, "calories": 512.4}] * 28
    text = client.post("/api/calendar/export", json={"meal_plan": plan}).text
    assert len(set(re.findall(r"UID:\S+", text))) == 28 and text.count("DTSTAMP:") == 28
    assert r"Rice\, beans\; and" in text and max(map(len, text.split("\r\n"))) <= 75


def test_no_plan_of_another_visitor():
    server.dash_cache.store("meal_plan", [{"Day": "Day 1", "ingredients": "salmon"}], "visitor-a")
    assert server.dash_cache.fetch("meal_plan", "visitor-b") == []
    r = client.post("/api/body/analyze", json={"meal_plan": [], "measurements": {}}, headers=B).json()
    assert r["nutrient_data"]["matched_foods"] == []


@pytest.mark.parametrize("url", ["http://127.0.0.1/", "http://localhost:8000/", "http://169.254.169.254/latest",
                                 "http://[::ffff:10.0.0.1]/", "file:///etc/passwd"])
def test_import_refuses_private_addresses(url):
    with pytest.raises(ValueError):
        recipe_import.import_from_url(url)


# ── Recipes and meal plans ───────────────────────────────────────────────────

def test_amounts_stay_with_their_ingredient():
    pairs = _ingredient_pairs('c("Soup", "water", "salt", "rice")', 'c("9", "2 cup", NA, "1 cup")', "Soup")
    assert pairs == [("2 cup", "water"), ("", "salt"), ("1 cup", "rice")]


def test_nutrition_is_the_dataset_value():
    raw = pd.read_csv(os.path.join(server._DATA_DIR, "recipes_enriched.csv"))
    raw = raw.drop_duplicates("RecipeId").set_index("RecipeId")["Calories"]
    raw = pd.to_numeric(raw, errors="coerce")
    df = load_recipe_data().drop_duplicates("RecipeId")
    assert (df["calories"] - df["RecipeId"].map(raw)).abs().max() < 0.01
    assert (df["prep_time"] > 0).all()


def plan(people=1, budget=50.0, days=1, slots=("Breakfast", "Lunch", "Snack", "Dinner"), **kw):
    r = client.post("/api/meal-plan/generate", json={
        "people": people, "budget": budget, "days": days, "slots": list(slots), **kw}, headers=A).json()
    assert r["ok"], r.get("error")
    return pd.DataFrame(r["meal_plan"]), r["nutrition"]


@pytest.mark.parametrize("people", [1, 4])
def test_plan_hits_the_daily_targets_per_person(people):
    df, nutrition = plan(people=people)
    assert 1200 <= df["calories"].sum() <= 2800
    assert nutrition["calories"] == pytest.approx(df["calories"].sum())


def test_budget_is_per_day_and_shared():
    df, _ = plan(people=2, budget=40, days=2)
    assert (df.groupby("Day")["cost"].sum() * 2 <= 40.01).all()


def test_plan_does_not_repeat_recipes():
    df, _ = plan(days=5)
    assert df["name"].is_unique


def test_dessert_works_with_a_cuisine():
    slots = ("Breakfast", "Lunch", "Snack", "Dinner", "Dessert", "Beverage")
    df, _ = plan(slots=slots, cuisines=["Italian", "Mediterranean"])
    assert tuple(df["Meal"]) == slots


def test_small_budget_is_kept():
    df, _ = plan(budget=10)
    assert df["cost"].sum() <= 10.01


def test_dislikes():
    assert _dislike_terms("eggs, ,") == {"eggs", "egg"}
    assert {"anchovies", "anchovy"} <= _dislike_terms("anchovies") and "peach" in _dislike_terms("peaches")
    df = load_recipe_data()
    result, _ = optimize_meal_plan(df, 2000, 100, 250, 65, None, 60, "eggs, peanuts,", 1,
                                   ["Lunch", "Dinner"], None)
    text = " ".join(result["ingredients"] + result["name"]).lower()
    assert "egg" not in text and "peanut" not in text


# ── Shopping list ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text,value", [("15/16", 15 / 16), ("10/3", 10 / 3), ("1 1/2", 1.5), ("2", 2), ("1 -2", 2)])
def test_quantities(text, value):
    assert _parse_qty(text) == pytest.approx(value)


@pytest.mark.parametrize("text,value", [("1,5 L", (1500, "ml")), ("1.5 kg", (1500, "g")), ("1,500 g", (1500, "g")),
                                        ("0,750 L", (750, "ml")), ("12 ud", (12, "unit"))])
def test_pack_sizes(text, value):
    assert _parse_size(text) == value


def test_consolidation():
    out = {r["name"]: r for r in rule_based_consolidate(
        ["- 2 onions", "- 500 g onions", "- 3 limes", "- 1 cup lemon juice", "- 2 apples"])}
    assert (out["onion"]["total"], out["onion"]["unit"]) == (800, "g")
    assert {"lime", "apple"} <= set(out) and out["lemon juice"]["unit"] == "ml"


def test_amounts_are_per_serving():
    assert raw_line({"Quantity": "2 cup", "Ingredient": "rice", "Servings": 8}) == "- 0.25 cup rice"
    assert raw_line({"Quantity": "", "Ingredient": "salt", "Servings": 8}) == "- salt"


def test_real_pack_size_is_used():
    assert _pack({"unit_size": 0.5, "size_format": "kg"}) == "500 g"
    rice = {"name": "Round rice", "price": 1.0, "unit": "kg", "pack": "500 g", "_score": 0.9}
    row = rule_based_select([rice], {"name": "rice", "total": 900, "unit": "g"})
    assert (row["packs_needed"], row["total_price"], row["pack_size"]) == (2, 2.0, "500 g")
    garlic = {"name": "Garlic", "price": 1.0, "unit": "unit", "pack": "1 unit", "_score": 0.9}
    assert rule_based_select([garlic], {"name": "garlic", "total": 20, "unit": "g"})["packs_needed"] == 1
    assert (load_mercadona_db()["pack"] != "").mean() > 0.95


def test_cheapest_size_is_chosen():
    oils = [{"name": "Olive oil", "price": 16.25, "pack": "5000 ml", "_score": 0.9},
            {"name": "Olive oil", "price": 3.70, "pack": "1000 ml", "_score": 0.9}]
    assert rule_based_select(oils, {"name": "olive oil", "total": 30, "unit": "ml"})["total_price"] == 3.70
    assert rule_based_select(oils, {"name": "olive oil", "total": 5000, "unit": "ml"})["packs_needed"] == 1


def test_pack_caps():
    assert get_pack_cap("sausage") == 4 and get_pack_cap("butternut squash") == 5 and get_pack_cap("sage") == 2
    assert get_pack_cap("chicken breast", people=4) == 16


def test_count_and_total_agree():
    row = shopping._make_row({"ingredient": "sage", "product_name": "Sage", "packs_needed": 10,
                              "unit_price": 3.0, "total_price": 30.0, "match_quality": "exact"}, people=1)
    assert (row["Count"], row["Total Price"]) == (2, 6.0) and "Limited to 2" in row["match_reason"]
    missing = shopping._make_row({"ingredient": "x", "product_name": "Not found", "match_quality": "none"}, 1)
    assert (missing["Count"], missing["Total Price"]) == (0, 0)


# ── Nutrition and chat ───────────────────────────────────────────────────────

@pytest.mark.parametrize("text,expected", [
    ("1 egg", ("egg", 50)), ("3 eggs", ("eggs", 150)), ("2 chicken breasts", ("chicken breasts", 240)),
    ("⅜ cup rice", ("rice", 90)), ("1½ cups milk", ("milk", 360)), ("2 cups rice", ("rice", 480)),
    ("100 g spinach", ("spinach", 100)), ("salmon", ("salmon", 120)), ("black pepper", ("black pepper", 1)),
    ("bell pepper", ("bell pepper", 80)), ("eggplant", ("eggplant", 100))])
def test_ingredient_portions(text, expected):
    name, grams = body._parse_ingredient(text)
    assert (name, round(grams, 1)) == expected


def test_usda_units(monkeypatch):
    class Reply:
        status_code = 200
        def json(self):
            return {"foods": [{"foodNutrients": [{"nutrientId": 1098, "unitName": "MG", "value": 0.5},
                                                 {"nutrientId": 1101, "unitName": "MG", "value": 2.0}]}]}
    monkeypatch.setattr(body.requests, "get", lambda *a, **k: Reply())
    assert body._usda_lookup("test food") == {"copper_mcg": 500, "manganese_mg": 2}


@pytest.mark.parametrize("query,expected", [
    ("low fat dinner", ("fat", True)), ("low-carb lunch", ("carbs", True)), ("high protein", ("protein", False)),
    ("recipes low in calories", ("calories", True)), ("high protein low fat", ("fat", True)), ("lasagna", None)])
def test_macro_search(query, expected):
    assert _detect_macro_sort(query) == expected
