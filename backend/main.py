"""
FastAPI backend — MM Real Estate NLP recommendation system.

Request pipeline (/query endpoint):
  Task 1 & 2: parse_query()      — Llama extracts hard + soft conditions from user text
  Task 3:     detect_language()  — bilingual support, enforces response language
  Task 4:     hard_filter()      — Python eliminates impossible candidates
              analyze_budget_fit() — market context for Llama's chat_response
  Task 5:     rank_and_explain() — Llama scores, groups, and explains 9 properties

Run: uvicorn backend.main:app --reload --port 8000
"""
from __future__ import annotations

import ast
import os
import re
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from .models import (
    HealthResponse,
    PropertiesResponse,
    PropertyCard,
    QueryRequest,
    QueryResponse,
)
from .nlp import (
    check_ollama_available,
    generate_market_advice,
    parse_query,
    rank_and_explain,
)
from .scoring import (
    MarketContext,
    analyze_budget_fit,
    build_fallback_chat_response,
    hard_filter,
)

BASE_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENRICHED_CSV = os.path.join(BASE_DIR, "enriched_properties.csv")
FALLBACK_CSV = os.path.join(BASE_DIR, "cleaned_properties_full.csv")

_df: pd.DataFrame | None = None
_llama_ok: bool = False


def _load_dataset() -> pd.DataFrame:
    path  = ENRICHED_CSV if os.path.exists(ENRICHED_CSV) else FALLBACK_CSV
    label = "enriched" if path == ENRICHED_CSV else "fallback"
    print(f"Loading {label} dataset: {path}")
    df = pd.read_csv(path)
    if "soft_tags" not in df.columns:
        df["soft_tags"] = "[]"
    # Pre-parse soft_tags from string repr to list once at load time
    df["soft_tags"] = df["soft_tags"].apply(_parse_tags)
    print(f"Loaded {len(df)} properties.")
    return df


def _parse_tags(raw) -> list:
    if isinstance(raw, list):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return []
    try:
        result = ast.literal_eval(raw)
        return result if isinstance(result, list) else []
    except Exception:
        return []


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _df, _llama_ok
    _df = _load_dataset()
    _llama_ok = check_ollama_available()
    print(f"Llama available: {_llama_ok}")
    yield


app = FastAPI(title="MM Real Estate NLP API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── POST /query ────────────────────────────────────────────────────────────────
@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    if _df is None:
        raise HTTPException(status_code=503, detail="Dataset not loaded.")

    # Task 1 & 2: extract hard conditions + soft tags from natural language
    parsed = await parse_query(req.message)

    # Task 4: eliminate impossible candidates; compute market context
    candidates_df = hard_filter(_df, parsed)
    market        = analyze_budget_fit(_df, parsed)

    if candidates_df.empty:
        # No candidates at all — give market advice
        advice = ""
        if _llama_ok and (market.budget_too_low or market.budget_very_low or market.city_listing_count == 0):
            advice = await generate_market_advice(req.message, _market_facts_str(market))
        chat = advice or build_fallback_chat_response(parsed, 0, market)
        return QueryResponse(chat_response=chat, top_picks=[], strong_contenders=[], worth_considering=[])

    # Task 5: build candidate dicts for Llama prompt
    candidates = _df_to_candidate_list(candidates_df)

    market_facts = _market_facts_str(market) if (market.budget_too_low or market.budget_very_low) else ""

    # Task 4 & 5: Llama scores each property and groups the best 9 — single call
    result = {}
    if _llama_ok:
        result = await rank_and_explain(req.message, candidates, market_facts, max_price=parsed.max_price)

    # Task 5 fallback: simple Python price-sort when Llama is unavailable
    if not result or "top_picks" not in result:
        return _fallback_response(parsed, candidates, market)

    # 6. Map Llama's id references back to full property data
    id_to_prop = {c["id"]: c for c in candidates}
    top    = _resolve_group(result.get("top_picks", []),          id_to_prop)
    strong = _resolve_group(result.get("strong_contenders", []),  id_to_prop)
    worth  = _resolve_group(result.get("worth_considering", []),  id_to_prop)

    chat_response = result.get("chat_response", build_fallback_chat_response(parsed, len(top + strong + worth), market))

    return QueryResponse(
        chat_response=chat_response,
        top_picks=[_to_card(p) for p in top],
        strong_contenders=[_to_card(p) for p in strong],
        worth_considering=[_to_card(p) for p in worth],
    )


# ── GET /properties ────────────────────────────────────────────────────────────
@app.get("/properties", response_model=PropertiesResponse)
def get_properties(
    page: int = Query(1, ge=1),
    per_page: int = Query(20, ge=1, le=100),
    city: str = Query(None),
    property_type: str = Query(None),
    min_price: float = Query(None),
    max_price: float = Query(None),
):
    if _df is None:
        raise HTTPException(status_code=503, detail="Dataset not loaded.")

    from .scoring import PROPERTY_TYPE_MAP
    filtered = _df.copy()

    if city:
        mask = (
            filtered["city_or_municipality"].str.contains(city, case=False, na=False) |
            filtered["neighborhood"].str.contains(city, case=False, na=False)
        )
        filtered = filtered[mask]
    if property_type:
        filtered = filtered[filtered["property_type_clean"].isin(PROPERTY_TYPE_MAP.get(property_type, [property_type]))]
    if min_price is not None:
        filtered = filtered[filtered["price_amount_clean"] >= min_price]
    if max_price is not None:
        filtered = filtered[filtered["price_amount_clean"] <= max_price]

    total    = len(filtered)
    start    = (page - 1) * per_page
    page_df  = filtered.iloc[start : start + per_page]

    items = page_df[[
        "id", "title", "price_amount_clean", "area_m2", "rooms_clean",
        "city_or_municipality", "thumbnail_url", "listing_url", "property_type_clean",
    ]].rename(columns={
        "price_amount_clean":   "price",
        "area_m2":              "area",
        "rooms_clean":          "rooms",
        "city_or_municipality": "city",
        "property_type_clean":  "property_type",
    }).to_dict("records")

    return PropertiesResponse(total=total, page=page, per_page=per_page, items=items)


# ── GET /health ────────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse)
def health():
    from .nlp import LLAMA_MODEL
    return HealthResponse(
        status="ok",
        dataset_loaded=_df is not None,
        dataset_size=len(_df) if _df is not None else 0,
        llama_model=LLAMA_MODEL,
        llama_available=_llama_ok,
    )


# ── Helpers ────────────────────────────────────────────────────────────────────
def _df_to_candidate_list(df: pd.DataFrame) -> list[dict]:
    rows = []
    for _, row in df.iterrows():
        rows.append({
            "id":          int(row["id"]) if pd.notna(row.get("id")) else 0,
            "title":       str(row.get("title", "N/A")),
            "city":        str(row.get("city_or_municipality", "")),
            "price":       float(row["price_amount_clean"]) if pd.notna(row.get("price_amount_clean")) else None,
            "area":        float(row["area_m2"])            if pd.notna(row.get("area_m2"))            else None,
            "rooms":       float(row["rooms_clean"])        if pd.notna(row.get("rooms_clean"))        else None,
            "property_type": str(row.get("property_type_clean", "")),
            "soft_tags":   row.get("soft_tags", []),
            "thumbnail_url": str(row["thumbnail_url"]) if pd.notna(row.get("thumbnail_url")) else None,
            "listing_url": str(row["listing_url"])     if pd.notna(row.get("listing_url"))   else None,
            "explanation": "",
        })
    return rows


_BUDGET_MARKER = re.compile(r'\[(?:OVER BUDGET|PREKO BUDGETA|OVER_BUDGET)\]\s*', re.IGNORECASE)

def _resolve_group(group: list[dict], id_to_prop: dict[int, dict]) -> list[dict]:
    """Match Llama's {id, hard_score, soft_score, explanation} list back to full property dicts."""
    result = []
    for item in group:
        prop_id = item.get("id")
        if prop_id in id_to_prop:
            prop = dict(id_to_prop[prop_id])
            explanation = _BUDGET_MARKER.sub("", item.get("explanation", "")).strip()
            prop["explanation"] = explanation
            hard = item.get("hard_score")
            soft = item.get("soft_score")
            prop["hard_match"]  = hard / 100.0 if isinstance(hard, (int, float)) else 0.0
            prop["soft_match"]  = soft / 100.0 if isinstance(soft, (int, float)) else 0.0
            prop["total_score"] = round(0.6 * prop["hard_match"] + 0.4 * prop["soft_match"], 3)
            result.append(prop)
    return result


def _to_card(p: dict) -> PropertyCard:
    return PropertyCard(
        id=p["id"],
        title=p["title"],
        price=p.get("price"),
        area=p.get("area"),
        rooms=p.get("rooms"),
        city=p["city"],
        thumbnail_url=p.get("thumbnail_url"),
        listing_url=p.get("listing_url"),
        hard_match=p.get("hard_match") or 0.0,
        soft_match=p.get("soft_match") or 0.0,
        total_score=p.get("total_score") or 0.0,
        soft_tags=p.get("soft_tags", []),
        explanation=p.get("explanation", ""),
    )


def _fallback_response(parsed, candidates: list[dict], market: MarketContext) -> QueryResponse:
    """Simple Python ranking used when Llama is unavailable."""
    by_price = sorted([c for c in candidates if c.get("price")], key=lambda x: x["price"])
    top    = by_price[:3]
    strong = by_price[3:6]
    worth  = by_price[6:9]
    for p in top + strong + worth:
        p["explanation"] = f"{p['city']} — {int(p['price']):,} EUR, {int(p['area'] or 0)}m²".replace(",", ".")
    chat = build_fallback_chat_response(parsed, len(top + strong + worth), market)
    return QueryResponse(
        chat_response=chat,
        top_picks=[_to_card(p) for p in top],
        strong_contenders=[_to_card(p) for p in strong],
        worth_considering=[_to_card(p) for p in worth],
    )


def _market_facts_str(market: MarketContext) -> str:
    parts = []
    if market.city and market.city_listing_count > 0:
        parts.append(f"City: {market.city} ({market.city_listing_count} listings)")
    if market.city_median_price:
        parts.append(f"Median price: {int(market.city_median_price):,} EUR".replace(",", "."))
    if market.city_p25_price:
        parts.append(f"Cheapest 25%%: {int(market.city_p25_price):,} EUR".replace(",", "."))
    if market.user_budget:
        parts.append(f"User budget: {int(market.user_budget):,} EUR".replace(",", "."))
    if market.budget_very_low:
        parts.append("Budget is below ALL listings in this city.")
    elif market.budget_too_low:
        parts.append("Budget is below the cheapest 25%% of listings.")
    if market.affordable_cities:
        alts = ", ".join(f"{c} (median {int(p):,} EUR)".replace(",", ".") for c, p, _ in market.affordable_cities)
        parts.append(f"Affordable alternatives: {alts}")
    return " | ".join(parts)
