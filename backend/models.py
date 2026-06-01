from __future__ import annotations

from pydantic import BaseModel
from typing import Optional

# ── Incoming request ───────────────────────────────────────────────────────────
class QueryRequest(BaseModel):
    message: str

# ── Llama-extracted conditions ─────────────────────────────────────────────────
class ParsedQuery(BaseModel):
    city: Optional[str] = None
    property_type: Optional[str] = None   # "stan" | "kuca" | "zemljiste" | "poslovni"
    max_price: Optional[float] = None
    min_area_m2: Optional[float] = None
    max_area_m2: Optional[float] = None
    min_rooms: Optional[float] = None
    max_rooms: Optional[float] = None
    is_new_construction: Optional[bool] = None
    soft_keywords: list[str] = []

# ── Single property card returned to frontend ─────────────────────────────────
class PropertyCard(BaseModel):
    id: int
    title: str
    price: Optional[float]
    area: Optional[float]
    rooms: Optional[float]
    city: str
    thumbnail_url: Optional[str]
    listing_url: Optional[str]
    hard_match: float    # 0.0 – 1.0
    soft_match: float    # 0.0 – 1.0
    total_score: float   # 0.0 – 1.0
    soft_tags: list[str]
    explanation: str

# ── /query response ────────────────────────────────────────────────────────────
class QueryResponse(BaseModel):
    chat_response: str
    top_picks: list[PropertyCard]           # highest total_score
    strong_contenders: list[PropertyCard]   # highest hard_match
    worth_considering: list[PropertyCard]   # highest soft_match

# ── /properties response ───────────────────────────────────────────────────────
class PropertiesResponse(BaseModel):
    total: int
    page: int
    per_page: int
    items: list[dict]

# ── /health response ───────────────────────────────────────────────────────────
class HealthResponse(BaseModel):
    status: str
    dataset_loaded: bool
    dataset_size: int
    llama_model: str
    llama_available: bool
