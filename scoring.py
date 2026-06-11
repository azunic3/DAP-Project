"""
Task 4 — Hard filter + deterministic scoring.

Python eliminates impossible candidates before Llama scores them.
Also computes market context (median price, budget fit, alternative cities)
which is passed to Llama as context for its chat_response.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from .models import ParsedQuery

PROPERTY_TYPE_MAP: dict[str, list[str]] = {
    "stan":      ["Stan / apartman"],
    "kuca":      ["Kuća"],
    "zemljiste": ["Zemljište", "Građevinsko zemljište", "Poljoprivredno zemljište"],
    "poslovni":  ["Poslovni prostor"],
}

MAX_CANDIDATES = 35    # max rows sent to Llama; pre-sorted by price if exceeded


PRICE_BUFFER = 0.15   # ±15% buffer so Llama also sees slightly-over-budget options

def hard_filter(df: pd.DataFrame, q: ParsedQuery) -> pd.DataFrame:
    """
    Task 4 — pre-filtering pipeline (in order):
      1. Property type — strict (wrong type is never relevant)
      2. Price with ±15% buffer — keeps near-misses for Llama's worth_considering group
      3. Area / rooms — soft exclusion (allow unknowns through, small buffer)
      4. If still > MAX_CANDIDATES → apply city filter
      5. If still > MAX_CANDIDATES → take closest to budget
    """
    result = df.copy()

    #  property type 
    if q.property_type:
        allowed = PROPERTY_TYPE_MAP.get(q.property_type, [])
        result = result[result["property_type_clean"].isin(allowed)]

    # price with ±15% buffer
    if q.max_price is not None:
        ceiling = q.max_price * (1 + PRICE_BUFFER)
        has_price = result["price_amount_clean"].notna()
        within_buffer = result["price_amount_clean"] <= ceiling
        result = result[has_price & within_buffer]

    # area / rooms (soft: allow unknowns, small buffer)
    if q.min_area_m2 is not None:
        area_ok = result["area_m2"].isna() | (result["area_m2"] >= q.min_area_m2 * 0.8)
        result = result[area_ok]
    if q.min_rooms is not None:
        rooms_ok = result["rooms_clean"].isna() | (result["rooms_clean"] >= q.min_rooms - 0.5)
        result = result[rooms_ok]

    # city filter only if still too many candidates
    if q.city and len(result) > MAX_CANDIDATES:
        city_lower = q.city.lower()
        city_mask = (
            result["city_or_municipality"].str.lower().str.contains(city_lower, na=False) |
            result["neighborhood"].str.lower().str.contains(city_lower, na=False) |
            result["full_location"].str.lower().str.contains(city_lower, na=False)
        )
        city_result = result[city_mask]
        if len(city_result) >= 9:
            result = city_result

    # still too many: take closest to but within budget
    if len(result) > MAX_CANDIDATES:
        if q.max_price:
            result = result.copy()
            result["_dist"] = (result["price_amount_clean"] - q.max_price).abs()
            result = result.nsmallest(MAX_CANDIDATES, "_dist").drop(columns=["_dist"])
        else:
            result = result.head(MAX_CANDIDATES)

    return result.reset_index(drop=True)


# tssk 4: Deterministic hard score (0-100) 
def compute_hard_score(row: dict, q: ParsedQuery) -> float:
    """
    Task 4: Computes a deterministic hard score (0-100) based on:
      - Price fit: how close price is to budget (within budget = max score)
      - City match: exact/partial city match
      - Area fit: meets minimum area requirement
      - Rooms fit: meets minimum rooms requirement

    Returns float 0-100. Used as a fallback/verification alongside Llama scoring.
    """
    score = 100.0
    deductions = 0.0

    # price fit (up to -40 points)
    if q.max_price and row.get("price"):
        price = row["price"]
        if price <= q.max_price:
            # Within budget: score by how close to budget (closer = better value signal)
            ratio = price / q.max_price
            if ratio < 0.3:
                deductions += 20  # too cheap — bad data probably
            # else: full points for being within budget
        else:
            # Over budget: penalize proportionally
            over_pct = (price - q.max_price) / q.max_price
            deductions += min(40, over_pct * 200)

    # City match (up to -30 points)
    if q.city and row.get("city"):
        city_match = q.city.lower() in row["city"].lower() or row["city"].lower() in q.city.lower()
        if not city_match:
            deductions += 30

    # Area fit (up to -15 points)
    if q.min_area_m2 and row.get("area"):
        if row["area"] < q.min_area_m2:
            deficit_pct = (q.min_area_m2 - row["area"]) / q.min_area_m2
            deductions += min(15, deficit_pct * 50)

    # Rooms fit (up to -15 points)
    if q.min_rooms and row.get("rooms"):
        if row["rooms"] < q.min_rooms:
            deductions += min(15, (q.min_rooms - row["rooms"]) * 10)

    return max(0.0, score - deductions)


# task 4: Deterministic soft score (0-100) 
def compute_soft_score(row: dict, q: ParsedQuery) -> float:
    """
    Task 4: Computes a deterministic soft score (0-100) based on
    overlap between the user's requested soft_keywords and property's soft_tags.

    Returns float 0-100.
    """
    if not q.soft_keywords:
        return 50.0  # neutral when no soft preferences specified

    prop_tags = set(row.get("soft_tags", []))
    user_tags = set(q.soft_keywords)

    if not user_tags:
        return 50.0

    matches = len(prop_tags & user_tags)
    return round(100.0 * matches / len(user_tags), 1)


# task 4: Market context 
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
