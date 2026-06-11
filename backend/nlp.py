"""
Task 1 — Hard condition extraction from natural language.

Extracts: city, property_type, price, area, rooms from a user query
using regex (fast, no Llama needed) and optionally via Llama for complex queries.
"""
from __future__ import annotations

import json
import re

import aiohttp

from .models import ParsedQuery

OLLAMA_BASE_URL = "http://localhost:11434"
LLAMA_MODEL     = "llama3.1:8b"


# ── Task 1: System prompt for hard condition extraction ────────────────────────
# Extracts only hard fields: city, property_type, price, area, rooms
PARSE_SYSTEM = """You are a real estate query parser for the Bosnian/regional market.
The user may write in Bosnian/Croatian/Serbian or English — parse both correctly.
Return ONLY valid JSON — no explanation, no markdown, no language output (JSON only).

Schema:
{
  "city": string or null,
  "property_type": "stan" | "kuca" | "zemljiste" | "poslovni" | null,
  "max_price": number or null,
  "min_area_m2": number or null,
  "max_area_m2": number or null,
  "min_rooms": number or null,
  "max_rooms": number or null,
  "is_new_construction": boolean or null,
  "soft_keywords": []
}
"""


# ── Task 1: Regex-based fast extractor (no Llama) ─────────────────────────────
_CITY_PATTERNS = [
    r'\bu\s+(Sarajevu|Sarajevo|Banjoj\s+Luci|Banja\s+Luka|Mostaru|Mostar|Tuzli|Tuzla|'
    r'Zenici|Zenica|Bihaću|Bihać|Bihacu|Bihac|Trebinju|Trebinje|Foči|Foča|Goraždu|Goražde)\b',
    r'\b(Sarajevo|Banja\s*Luka|Mostar|Tuzla|Zenica|Bihać|Bihac|Trebinje|Foča|Goražde)\b',
]
_TYPE_MAP = {
    r'\b(stan|apartman|stanovi)\b': 'stan',
    r'\b(kuća|kuca|kuće|kuce|house)\b': 'kuca',
    r'\b(zemljište|zemljiste|parcela|plot|land)\b': 'zemljiste',
    r'\b(poslovni\s+prostor|office|poslovni)\b': 'poslovni',
}
_PRICE_RE = re.compile(
    r'(?:do|max(?:imalno)?|najviše|najvise|ispod|under|budget|budžet)\s*[:\-]?\s*'
    r'(\d[\d\s\.,]*)\s*(?:eur|€|eura|evra|km|maraka|km)?',
    re.IGNORECASE
)
_AREA_RE = re.compile(
    r'(\d+)\s*(?:-\s*(\d+))?\s*(?:m2|m²|kvadrata|kvadratnih|sqm)',
    re.IGNORECASE
)
_ROOMS_RE = re.compile(
    r'(\d+(?:[.,]\d+)?)\s*(?:-\s*(\d+(?:[.,]\d+)?))?\s*(?:sob[ae]|room[s]?|sobe)',
    re.IGNORECASE
)
_NEW_RE = re.compile(r'\b(nova?\s+gradnja|novogradnja|new\s+build|new\s+construction)\b', re.IGNORECASE)


def regex_parse_query(text: str) -> dict:
    """
    Task 1: Fast regex extraction of hard conditions.
    Returns a dict with the same keys as ParsedQuery.
    No Llama call — purely deterministic.
    """
    result: dict = {
        "city": None,
        "property_type": None,
        "max_price": None,
        "min_area_m2": None,
        "max_area_m2": None,
        "min_rooms": None,
        "max_rooms": None,
        "is_new_construction": None,
        "soft_keywords": [],
    }

    # City
    for pattern in _CITY_PATTERNS:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            result["city"] = m.group(1).strip()
            break

    # Property type
    for pattern, ptype in _TYPE_MAP.items():
        if re.search(pattern, text, re.IGNORECASE):
            result["property_type"] = ptype
            break

    # Max price
    m = _PRICE_RE.search(text)
    if m:
        raw = m.group(1).replace(" ", "").replace(".", "").replace(",", "")
        try:
            result["max_price"] = float(raw)
        except ValueError:
            pass

    # Area
    m = _AREA_RE.search(text)
    if m:
        result["min_area_m2"] = float(m.group(1))
        if m.group(2):
            result["max_area_m2"] = float(m.group(2))

    # Rooms
    m = _ROOMS_RE.search(text)
    if m:
        result["min_rooms"] = float(m.group(1).replace(",", "."))
        if m.group(2):
            result["max_rooms"] = float(m.group(2).replace(",", "."))

    # New construction
    if _NEW_RE.search(text):
        result["is_new_construction"] = True

    return result


# ── Ollama HTTP helper ─────────────────────────────────────────────────────────
async def _chat(
    session: aiohttp.ClientSession,
    system: str,
    user: str,
    timeout: int = 120,
    force_json: bool = False,
) -> str:
    payload = {
        "model": LLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        "stream": False,
        "options": {"num_ctx": 8192},
    }
    if force_json:
        payload["format"] = "json"
    async with session.post(
        f"{OLLAMA_BASE_URL}/api/chat",
        json=payload,
        timeout=aiohttp.ClientTimeout(total=timeout),
    ) as resp:
        data = await resp.json(content_type=None)
        return data["message"]["content"].strip()


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    return text.strip()

def _extract_json(text: str) -> str:
    start = text.find("{")
    end   = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


# ── Task 1: Parse query via Llama (fallback if regex insufficient) ─────────────
async def parse_query(user_message: str) -> ParsedQuery:
    """
    Task 1: Tries regex first; falls back to Llama for complex queries.
    Only extracts hard conditions — soft_keywords is always empty list.
    """
    # Try regex first
    regex_result = regex_parse_query(user_message)
    has_hard_fields = any([
        regex_result["city"],
        regex_result["property_type"],
        regex_result["max_price"],
    ])
    if has_hard_fields:
        return ParsedQuery(**regex_result)

    # Fall back to Llama
    connector = aiohttp.TCPConnector()
    async with aiohttp.ClientSession(connector=connector) as session:
        try:
            raw = await _chat(session, PARSE_SYSTEM, user_message, timeout=60, force_json=True)
            data = json.loads(_extract_json(_strip_fences(raw)))
            data["soft_keywords"] = []  # Task 1 only, thereore — no soft tags
            return ParsedQuery(**data)
        except Exception:
            return ParsedQuery()


if __name__ == "__main__":
    # Demo: Task 1 — extract hard conditions from sample queries
    samples = [
        "Tražim stan u Sarajevu do 120000 eura, minimum 60m2, 2 sobe",
        "Looking for a house in Mostar, max price 200000 EUR, at least 100 sqm",
        "Kuća u Banja Luci do 150000 eura, 3 sobe",
        "stan 50-80m2 u Tuzli",
    ]
    print("Task 1 — Hard condition extraction (regex)\n")
    for q in samples:
        result = regex_parse_query(q)
        print(f"Query:  {q}")
        print(f"Result: city={result['city']}, type={result['property_type']}, "
              f"max_price={result['max_price']}, min_area={result['min_area_m2']}, "
              f"min_rooms={result['min_rooms']}")
        print()
