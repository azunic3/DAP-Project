"""
Scoring module — Task 4 support.

Task 4: Python eliminates impossible candidates (hard filter) before Llama scores them.
        Also computes deterministic hard_score and soft_score per property.
        Also computes market context (median price, budget fit, alternative cities).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from .models import ParsedQuery

# ── Title-based inference for missing rooms/area in the dataset ────────────────
_TITLE_ROOMS_RE = re.compile(
    r'\b(jednosoban|jednosobni|dvosoban|dvosobni|trosoban|trosobni|'
    r'četverosoban|četverosobni|petosoban|studio)\b|'
    r'\b(\d+[\.,]?\d*)\s*[-–]?\s*sob',
    re.IGNORECASE
)
_TITLE_ROOMS_MAP = {
    'jednosoban': 1, 'jednosobni': 1,
    'dvosoban': 2,   'dvosobni': 2,
    'trosoban': 3,   'trosobni': 3,
    'četverosoban': 4, 'četverosobni': 4,
    'petosoban': 5,
    'studio': 1,
}
_TITLE_AREA_RE = re.compile(r'\b(\d+)\s*m[²2]', re.IGNORECASE)

def _rooms_from_title(title: str) -> Optional[float]:
    m = _TITLE_ROOMS_RE.search(title)
    if not m:
        return None
    word = (m.group(1) or "").lower()
    if word in _TITLE_ROOMS_MAP:
        return float(_TITLE_ROOMS_MAP[word])
    try:
        return float((m.group(2) or "").replace(',', '.'))
    except ValueError:
        return None

def _area_from_title(title: str) -> Optional[float]:
    m = _TITLE_AREA_RE.search(title)
    return float(m.group(1)) if m else None

PROPERTY_TYPE_MAP: dict[str, list[str]] = {
    "stan":      ["Stan / apartman"],
    "kuca":      ["Kuća"],
    "zemljiste": ["Zemljište", "Građevinsko zemljište", "Poljoprivredno zemljište"],
    "poslovni":  ["Poslovni prostor"],
}

MAX_CANDIDATES = 35
PRICE_BUFFER   = 0.15


# ── Task 4: Hard filter ────────────────────────────────────────────────────────
def hard_filter(df: pd.DataFrame, q: ParsedQuery) -> pd.DataFrame:
    """
    Task 4 — pre-filtering pipeline:
      1. Property type — strict
      2. City — strict when specified
      3. Price with ±15% buffer — keeps near-misses for worth_considering
      4. Area / rooms — soft exclusion (allow unknowns, small buffer)
      5. If still > MAX_CANDIDATES → take closest to budget
    """
    result = df.copy()

    if q.property_type:
        allowed = PROPERTY_TYPE_MAP.get(q.property_type, [])
        result = result[result["property_type_clean"].isin(allowed)]

    cities_to_check = q.cities if q.cities else ([q.city] if q.city else [])
    if cities_to_check:
        combined_mask = pd.Series(False, index=result.index)
        for c in cities_to_check:
            cl = c.lower()
            combined_mask |= (
                result["city_or_municipality"].str.lower().str.contains(cl, na=False) |
                result["neighborhood"].str.lower().str.contains(cl, na=False) |
                result["full_location"].str.lower().str.contains(cl, na=False)
            )
        city_result = result[combined_mask]
        if len(city_result) >= 9:
            result = city_result

    if q.max_price is not None:
        ceiling = q.max_price * (1 + PRICE_BUFFER)
        floor   = q.max_price * 0.10  # drop listings at <10% of budget (likely price/m², not total)
        has_price = result["price_amount_clean"].notna()
        within_buffer = result["price_amount_clean"] <= ceiling
        above_floor   = result["price_amount_clean"] >= floor
        result = result[has_price & within_buffer & above_floor]

    if q.min_area_m2 is not None:
        def _area_ok(row):
            v = row["area_m2"]
            if pd.notna(v):
                return v >= q.min_area_m2 * 0.85
            inferred = _area_from_title(str(row.get("title", "")))
            if inferred is not None:
                return inferred >= q.min_area_m2 * 0.85
            return True  # unknown and not in title — let through
        result = result[result.apply(_area_ok, axis=1)]

    if q.min_rooms is not None:
        def _rooms_ok(row):
            v = row["rooms_clean"]
            if pd.notna(v):
                return v >= q.min_rooms
            inferred = _rooms_from_title(str(row.get("title", "")))
            if inferred is not None:
                return inferred >= q.min_rooms
            return True  # unknown and not in title — let through
        result = result[result.apply(_rooms_ok, axis=1)]

    if len(result) > MAX_CANDIDATES:
        if q.max_price:
            result = result.copy()
            result["_dist"] = (result["price_amount_clean"] - q.max_price).abs()
            result = result.nsmallest(MAX_CANDIDATES, "_dist").drop(columns=["_dist"])
        else:
            result = result.head(MAX_CANDIDATES)

    return result.reset_index(drop=True)


# ── Task 4: Market context — budget fit analysis ───────────────────────────────
@dataclass
class MarketContext:
    city: Optional[str] = None
    property_type: Optional[str] = None
    user_budget: Optional[float] = None

    city_listing_count: int = 0
    city_median_price: Optional[float] = None
    city_p25_price: Optional[float] = None
    city_min_price: Optional[float] = None

    budget_too_low: bool = False
    budget_very_low: bool = False

    affordable_cities: list[tuple[str, float, int]] = field(default_factory=list)


def analyze_budget_fit(df: pd.DataFrame, q: ParsedQuery) -> MarketContext:
    ctx = MarketContext(city=q.city, property_type=q.property_type, user_budget=q.max_price)

    if not q.max_price:
        return ctx

    pool = df[df["price_amount_clean"].notna()].copy()
    if q.property_type:
        allowed = PROPERTY_TYPE_MAP.get(q.property_type, [])
        pool = pool[pool["property_type_clean"].isin(allowed)]

    if pool.empty:
        return ctx

    if q.city:
        city_mask = (
            pool["city_or_municipality"].str.lower().str.contains(q.city.lower(), na=False) |
            pool["neighborhood"].str.lower().str.contains(q.city.lower(), na=False) |
            pool["full_location"].str.lower().str.contains(q.city.lower(), na=False)
        )
        city_pool = pool[city_mask]

        if not city_pool.empty:
            prices = city_pool["price_amount_clean"]
            ctx.city_listing_count = len(city_pool)
            ctx.city_median_price  = float(prices.median())
            ctx.city_p25_price     = float(prices.quantile(0.25))
            ctx.city_min_price     = float(prices.min())
            ctx.budget_very_low    = q.max_price < ctx.city_min_price
            ctx.budget_too_low     = (not ctx.budget_very_low) and (q.max_price < ctx.city_p25_price)

    if ctx.budget_too_low or ctx.budget_very_low or ctx.city_listing_count == 0:
        p25_by_city = pool.groupby("city_or_municipality")["price_amount_clean"].quantile(0.25)
        city_stats  = pool.groupby("city_or_municipality")["price_amount_clean"].agg(median="median", count="count").query("count >= 5")
        affordable  = p25_by_city[p25_by_city <= q.max_price]
        suggestions = []
        for city_name in affordable.index:
            if q.city and q.city.lower() in city_name.lower():
                continue
            if city_name in city_stats.index:
                row = city_stats.loc[city_name]
                suggestions.append((city_name, float(row["median"]), int(row["count"])))
        ctx.affordable_cities = sorted(suggestions, key=lambda x: x[1])[:3]

    return ctx


# ── Task 4: Deterministic scoring ─────────────────────────────────────────────
_TAG_WEIGHTS: dict[str, float] = {
    "priroda":    1.0,
    "mirno":      1.0,
    "porodicno":  1.0,
    "more":       1.0,
    "investicija": 0.7,
    "luksuz":     0.7,
    "centar":     0.8,
    "nocni_zivot": 0.6,
    "parking":    0.6,
}


def compute_hard_score(prop: dict, q: ParsedQuery) -> float:
    """
    Deterministic hard score (0–100): price 40 | city 30 | rooms 15 | area 15.
    All components use gradients — no binary pass/fail except city.
    """
    score = 0.0

    if q.max_price and prop.get("price"):
        ratio = prop["price"] / q.max_price
        if ratio <= 1.0:
            score += 40.0
        else:
            score += max(0.0, 40.0 * (1.0 - (ratio - 1.0) / 0.15))

    cities_to_check = q.cities if q.cities else ([q.city] if q.city else [])
    if cities_to_check:
        prop_city = (prop.get("city") or "").lower()
        prop_loc  = (prop.get("full_location") or "").lower()
        if any(c.lower() in prop_city or c.lower() in prop_loc for c in cities_to_check):
            score += 30.0

    _rooms = prop.get("rooms")
    if q.min_rooms:
        if _rooms is None or _rooms != _rooms:
            score += 5.0  # unknown rooms when user asked for specific — partial credit only
        elif q.max_rooms and _rooms > q.max_rooms:
            score += max(0.0, 15.0 - (_rooms - q.max_rooms) * 3.0)
        elif _rooms >= q.min_rooms:
            score += 15.0
        else:
            deficit_ratio = (q.min_rooms - _rooms) / q.min_rooms
            score += max(0.0, 15.0 * (1.0 - deficit_ratio))

    _area = prop.get("area")
    if q.min_area_m2:
        if _area is None or _area != _area:
            score += 5.0  # unknown area when user asked for specific — partial credit only
        elif _area >= q.min_area_m2:
            score += 15.0
        else:
            deficit_ratio = (q.min_area_m2 - _area) / q.min_area_m2
            score += max(0.0, 15.0 * (1.0 - deficit_ratio))

    return round(score, 1)


def compute_soft_score(prop: dict, q: ParsedQuery) -> float:
    """
    Deterministic soft score (0–100): weighted tag overlap between
    user's soft_keywords and property's soft_tags.
    Returns 50.0 (neutral) when user specified no soft preferences.
    """
    if not q.soft_keywords:
        return 50.0

    wanted = q.soft_keywords
    have   = set(prop.get("soft_tags", []))
    total_weight   = sum(_TAG_WEIGHTS.get(t, 1.0) for t in wanted)
    matched_weight = sum(_TAG_WEIGHTS.get(t, 1.0) for t in wanted if t in have)

    if total_weight == 0:
        return 50.0
    return round((matched_weight / total_weight) * 100.0, 1)


def build_fallback_chat_response(
    q: ParsedQuery,
    n_results: int,
    market: MarketContext,
) -> str:
    """Plain-text chat response used when Llama is unavailable."""
    advisory = ""
    if market.budget_very_low and market.city and market.city_min_price:
        advisory = (
            f"Upozorenje: u {market.city} nema nekretnina ispod "
            f"{int(market.city_min_price):,} EUR. ".replace(",", ".")
        )
    elif market.budget_too_low and market.city and market.city_median_price:
        advisory = (
            f"Napomena: budžet od {int(market.user_budget):,} EUR je ispod prosjeka za {market.city} "
            f"(medijana: {int(market.city_median_price):,} EUR). ".replace(",", ".")
        )
    if market.affordable_cities:
        alts = ", ".join(f"{c} (~{int(p):,} EUR)".replace(",", ".") for c, p, _ in market.affordable_cities)
        advisory += f"Više opcija za taj budžet u: {alts}. "

    if n_results == 0:
        return (advisory + "Nažalost, nisam pronašla odgovarajuće nekretnine. Pokušajte promijeniti kriterije.").strip()

    type_labels = {"stan": "stan", "kuca": "kuću", "zemljiste": "zemljište", "poslovni": "poslovni prostor"}
    parts = []
    if q.city:
        parts.append(f"u {q.city}")
    if q.max_price:
        parts.append(f"do {int(q.max_price):,} EUR".replace(",", "."))
    if q.property_type:
        parts.append(type_labels.get(q.property_type, q.property_type))

    criteria = " ".join(parts) or "vaše kriterije"
    main = f"Pronašla sam {n_results} nekretnina {criteria}."
    return (advisory + main).strip()
