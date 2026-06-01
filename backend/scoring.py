"""
Scoring module — Task 4 support.

Task 4: Python eliminates impossible candidates (hard filter) before Llama scores them.
        Also computes market context (median price, budget fit, alternative cities)
        which is passed to Llama as context for its chat_response.
Llama (nlp.py) handles the actual scoring and ranking — see rank_and_explain().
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

MAX_CANDIDATES = 35    # max rows sent to Llama; pre-sorted by price proximity if exceeded


# ── Task 4: Hard filter — eliminate impossible candidates before Llama scoring ──
# Python only removes properties that cannot possibly be relevant.
# Llama does all ranking, scoring, and final selection (see nlp.py).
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

    # Step 1 — property type (strict)
    if q.property_type:
        allowed = PROPERTY_TYPE_MAP.get(q.property_type, [])
        result = result[result["property_type_clean"].isin(allowed)]

    # Step 2 — price with ±15% buffer
    if q.max_price is not None:
        ceiling = q.max_price * (1 + PRICE_BUFFER)
        has_price = result["price_amount_clean"].notna()
        within_buffer = result["price_amount_clean"] <= ceiling
        result = result[has_price & within_buffer]

    # Step 3 — area / rooms (soft: allow unknowns, small buffer)
    if q.min_area_m2 is not None:
        area_ok = result["area_m2"].isna() | (result["area_m2"] >= q.min_area_m2 * 0.8)
        result = result[area_ok]
    if q.min_rooms is not None:
        rooms_ok = result["rooms_clean"].isna() | (result["rooms_clean"] >= q.min_rooms - 0.5)
        result = result[rooms_ok]

    # Step 4 — city filter only if still too many candidates
    if q.city and len(result) > MAX_CANDIDATES:
        city_lower = q.city.lower()
        city_mask = (
            result["city_or_municipality"].str.lower().str.contains(city_lower, na=False) |
            result["neighborhood"].str.lower().str.contains(city_lower, na=False) |
            result["full_location"].str.lower().str.contains(city_lower, na=False)
        )
        city_result = result[city_mask]
        # Only apply city filter if it doesn't leave us with too few options
        if len(city_result) >= 9:
            result = city_result

    # Step 5 — still too many: take closest to (but within) budget
    if len(result) > MAX_CANDIDATES:
        if q.max_price:
            result = result.copy()
            result["_dist"] = (result["price_amount_clean"] - q.max_price).abs()
            result = result.nsmallest(MAX_CANDIDATES, "_dist").drop(columns=["_dist"])
        else:
            result = result.head(MAX_CANDIDATES)

    return result.reset_index(drop=True)


# ── Task 4 & Task 5: Market context — budget fit analysis ──────────────────────
# Computes city-level price statistics and budget warnings passed to Llama
# so it can include relevant market advice in its chat_response.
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
