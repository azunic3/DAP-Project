"""
FastAPI backend — MM Real Estate NLP recommendation system.

Request pipeline (/query endpoint):
  Task 1 & 2: parse_query()      — Llama extracts hard + soft conditions from user text
  Task 3:     detect_language()  — bilingual support, enforces response language
  Task 4:     hard_filter()      — Python eliminates impossible candidates
              analyze_budget_fit() — market context for Llama's chat_response
  Task 5:     rank_and_explain() — Llama scores, groups, and explains 9 properties
  Task 6:     generate_summaries() — Llama writes short description per property
  Task 7:     is_refinement() / refine_query() — follow-up query support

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
    extractive_summary,
    generate_market_advice,
    generate_summaries,
    is_refinement,
    parse_query,
    rank_and_explain,
    refine_query,
)
from .scoring import (
    MarketContext,
    analyze_budget_fit,
    build_fallback_chat_response,
    compute_hard_score,
    compute_soft_score,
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

    # Task 7: detect if this is a follow-up refinement or a new query
    print(f"[query] message={req.message!r} previous_parsed={req.previous_parsed} is_refinement={is_refinement(req.message)}")
    if req.previous_parsed and is_refinement(req.message):
        parsed = refine_query(req.message, req.previous_parsed)
        print(f"[refine_query] result={parsed}")
    else:
        parsed = await parse_query(req.message)
        print(f"[parse_query] result={parsed}")

    # Task 4: eliminate impossible candidates; compute market context
    candidates_df, relaxed = _filter_with_fallback(_df, parsed)
    market                 = analyze_budget_fit(_df, parsed)

    if candidates_df.empty:
        advice = ""
        if _llama_ok and (market.budget_too_low or market.budget_very_low or market.city_listing_count == 0):
            advice = await generate_market_advice(req.message, _market_facts_str(market))
        chat = advice or build_fallback_chat_response(parsed, 0, market)
        return QueryResponse(chat_response=chat, top_picks=[], strong_contenders=[], worth_considering=[], parsed_query=parsed.model_dump())

    # Task 5: build candidate dicts for Llama prompt
    candidates = _df_to_candidate_list(candidates_df)

    # Task 4: compute deterministic scores for every candidate before sending to Llama
    for c in candidates:
        c["hard_match"]  = compute_hard_score(c, parsed) / 100.0
        c["soft_match"]  = compute_soft_score(c, parsed) / 100.0
        c["total_score"] = round(0.6 * c["hard_match"] + 0.4 * c["soft_match"], 3)

    relaxed_note = ""
    if relaxed:
        labels = {"min_rooms": "broj soba", "min_area_m2": "kvadratura"}
        dropped = " i ".join(labels[f] for f in relaxed if f in labels)
        relaxed_note = f" | Napomena: nema rezultata s traženim kriterijima — prikazujem bez uvjeta: {dropped}."

    market_facts = _market_facts_str(market) if (market.budget_too_low or market.budget_very_low) else ""
    if relaxed_note:
        market_facts = (market_facts + relaxed_note).strip(" |")

    result = {}
    if _llama_ok:
        result = await rank_and_explain(req.message, candidates, market_facts, max_price=parsed.max_price, parsed_query=parsed)

    if not result or "top_picks" not in result:
        # Bug fix: always return parsed_query so frontend can send it back for refinement
        return _fallback_response(parsed, candidates, market)

    id_to_prop = {c["id"]: c for c in candidates}
    top    = _resolve_group(result.get("top_picks", []),          id_to_prop)
    used   = {p["id"] for p in top}
    strong = _resolve_group(result.get("strong_contenders", []),  id_to_prop, exclude=used)
    used  |= {p["id"] for p in strong}
    worth  = _resolve_group(result.get("worth_considering", []),  id_to_prop, exclude=used)

    chat_response = result.get("chat_response", build_fallback_chat_response(parsed, len(top + strong + worth), market))

    # Task 6: generate summaries for all 9 selected properties
    all_nine = top + strong + worth
    llama_summaries = await generate_summaries(all_nine, user_query=req.message) if _llama_ok else {}
    for p in all_nine:
        llama_s = llama_summaries.get(str(p["id"]), "")
        p["summary"] = llama_s or extractive_summary(p.get("description", ""))

    return QueryResponse(
        chat_response=chat_response,
        top_picks=[_to_card(p) for p in top],
        strong_contenders=[_to_card(p) for p in strong],
        worth_considering=[_to_card(p) for p in worth],
        parsed_query=parsed.model_dump(),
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
    from .nlp import LLAMA_MODEL, GROQ_MODEL, LLM_BACKEND
    model = GROQ_MODEL if LLM_BACKEND == "groq" else LLAMA_MODEL
    return HealthResponse(
        status="ok",
        dataset_loaded=_df is not None,
        dataset_size=len(_df) if _df is not None else 0,
        llama_model=f"{LLM_BACKEND}:{model}",
        llama_available=_llama_ok,
    )


# ── Title-based fallback parsers for missing rooms/area ───────────────────────
def _filter_with_fallback(df: pd.DataFrame, parsed) -> tuple[pd.DataFrame, list[str]]:
    """
    Try hard_filter with full criteria. If empty, progressively relax:
      1. drop min_rooms
      2. drop min_area_m2
    Returns (candidates_df, list of relaxed fields) so caller can inform user.
    """
    result = hard_filter(df, parsed)
    if not result.empty:
        return result, []

    # Relax rooms
    relaxed_parsed = parsed.model_copy(update={"min_rooms": None})
    result = hard_filter(df, relaxed_parsed)
    if not result.empty:
        return result, ["min_rooms"]

    # Relax rooms + area
    relaxed_parsed = parsed.model_copy(update={"min_rooms": None, "min_area_m2": None})
    result = hard_filter(df, relaxed_parsed)
    if not result.empty:
        return result, ["min_rooms", "min_area_m2"]

    return result, []


_TITLE_ROOMS_RE = re.compile(
    r'\b(jedan|jedno|jednosoban|jednosobni|dvosoban|dvosobni|trosoban|trosobni|'
    r'četverosoban|četverosobni|petosoban|studio)\b|'
    r'\b(\d+[\.,]?\d*)\s*[-–]?\s*sob',
    re.IGNORECASE
)
_TITLE_ROOMS_MAP = {
    'jedan': 1, 'jedno': 1, 'jednosoban': 1, 'jednosobni': 1,
    'dvosoban': 2, 'dvosobni': 2,
    'trosoban': 3, 'trosobni': 3,
    'četverosoban': 4, 'četverosobni': 4,
    'petosoban': 5,
    'studio': 1,
}
_TITLE_AREA_RE = re.compile(r'\b(\d+)\s*m[²2]', re.IGNORECASE)

def _infer_rooms_from_title(title: str) -> float | None:
    m = _TITLE_ROOMS_RE.search(title)
    if not m:
        return None
    word = (m.group(1) or "").lower()
    if word in _TITLE_ROOMS_MAP:
        return float(_TITLE_ROOMS_MAP[word])
    num = m.group(2)
    if num:
        try:
            return float(num.replace(',', '.'))
        except ValueError:
            pass
    return None

def _infer_area_from_title(title: str) -> float | None:
    m = _TITLE_AREA_RE.search(title)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass
    return None


# ── Helpers ────────────────────────────────────────────────────────────────────
def _df_to_candidate_list(df: pd.DataFrame) -> list[dict]:
    rows = []
    for _, row in df.iterrows():
        title = str(row.get("title", "N/A"))
        area  = float(row["area_m2"])   if pd.notna(row.get("area_m2"))   else _infer_area_from_title(title)
        rooms = float(row["rooms_clean"]) if pd.notna(row.get("rooms_clean")) else _infer_rooms_from_title(title)
        rows.append({
            "id":          int(row["id"]) if pd.notna(row.get("id")) else 0,
            "title":       title,
            "city":        str(row.get("city_or_municipality", "")),
            "full_location": str(row.get("full_location", "")),
            "price":       float(row["price_amount_clean"]) if pd.notna(row.get("price_amount_clean")) else None,
            "area":        area,
            "rooms":       rooms,
            "property_type": str(row.get("property_type_clean", "")),
            "soft_tags":   row.get("soft_tags", []),
            "thumbnail_url": str(row["thumbnail_url"]) if pd.notna(row.get("thumbnail_url")) else None,
            "listing_url": str(row["listing_url"])     if pd.notna(row.get("listing_url"))   else None,
            "description": str(row["description_clean"]) if pd.notna(row.get("description_clean")) else "",
            "explanation": "",
            "summary": "",
        })
    return rows


_BUDGET_MARKER = re.compile(r'\[(?:OVER BUDGET|PREKO BUDGETA|OVER_BUDGET)\]\s*', re.IGNORECASE)

def _resolve_group(group: list[dict], id_to_prop: dict[int, dict], exclude: set = None) -> list[dict]:
    result = []
    seen = set(exclude or [])
    for item in group:
        if not isinstance(item, dict):
            continue
        prop_id = item.get("id")
        if prop_id in id_to_prop and prop_id not in seen:
            seen.add(prop_id)
            prop = dict(id_to_prop[prop_id])
            prop["explanation"] = _BUDGET_MARKER.sub("", item.get("explanation", "")).strip()
            llama_summary = item.get("summary", "").strip()
            prop["summary"] = llama_summary or extractive_summary(prop.get("description", ""))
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
        summary=p.get("summary") or None,
    )


def _fallback_response(parsed, candidates: list[dict], market: MarketContext) -> QueryResponse:
    """Simple Python ranking used when Llama is unavailable."""
    by_price = sorted([c for c in candidates if c.get("price")], key=lambda x: x["price"])
    top    = by_price[:3]
    strong = by_price[3:6]
    worth  = by_price[6:9]
    for p in top + strong + worth:
        p["explanation"] = f"{p['city']} — {int(p['price']):,} EUR, {int(p['area'] or 0)}m²".replace(",", ".")
        p["summary"] = extractive_summary(p.get("description", ""))
    chat = build_fallback_chat_response(parsed, len(top + strong + worth), market)
    return QueryResponse(
        chat_response=chat,
        top_picks=[_to_card(p) for p in top],
        strong_contenders=[_to_card(p) for p in strong],
        worth_considering=[_to_card(p) for p in worth],
        parsed_query=parsed.model_dump(),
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
