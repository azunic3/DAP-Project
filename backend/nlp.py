"""
Task 7 — Follow-up query refinement.

Detects if a user message is a refinement of a previous query (e.g. "od tih, neka
ima i 2 sobe") and applies the detected changes to the previous ParsedQuery,
producing an updated ParsedQuery that combines old + new constraints.
"""
from __future__ import annotations

import json
import re

import aiohttp

from .models import ParsedQuery

OLLAMA_BASE_URL = "http://localhost:11434"
LLAMA_MODEL     = "llama3.1:8b"


# ── Task 7: Refinement detection regex ────────────────────────────────────────
# These patterns indicate the user is narrowing/modifying a previous search
# rather than starting a fresh query.
_REFINEMENT_RE = re.compile(
    r'\b('
    r'od tih|od njih|od toga|između tih|iz tih|'
    r'ali\s+(neka|sa|bez|ima)|'
    r'neka\s+(ima|bude|je)|'
    r'samo\s+(ona|oni|te|ta)|'
    r'još\s+(sa|i|neka)|'
    r'ali\s+(?:max\s+)?(?:cijena|budžet|budget)|'
    r'samo\s+(?:mirno|tiho|blizu|ona|oni|te|ta)|'
    r'jeftinije|skuplje|veće|manje|manji|veći|'
    r'with|but\s+(with|without|only|also)|'
    r'also|narrow|filter|refine|instead'
    r')\b',
    re.IGNORECASE
)


def is_refinement(message: str, has_previous: bool = True) -> bool:
    """
    Task 7: Returns True if the message is a follow-up refinement of a previous query.

    Heuristics:
      1. Regex detects BCS/English refinement phrases
      2. Very short messages (<= 6 words) with a previous context are likely refinements
      3. Messages starting with "od tih" / "a" / "ali" alone
    """
    if not has_previous:
        return False

    # Short messages referencing prior results
    words = message.strip().split()
    if len(words) <= 6 and has_previous:
        # Short follow-ups like "2 sobe" or "max 100000" after a previous query
        if _REFINEMENT_RE.search(message):
            return True
        # Very short (≤3 words) messages are almost always refinements in context
        if len(words) <= 3:
            return True

    return bool(_REFINEMENT_RE.search(message))


# ── Task 7: System prompt for Llama-based refinement ─────────────────────────
REFINE_SYSTEM = """You are a real estate query parser applying a DELTA update to an existing parsed query.

The user's previous query has already been parsed into a JSON object (the "previous" state).
The user's follow-up message contains ONLY the changes they want to make — not a full new query.

Your job: Return a new JSON object that is the previous query with ONLY the mentioned fields updated.
Fields NOT mentioned in the follow-up should be COPIED EXACTLY from the previous query.

Schema of the output (same as input):
{
  "city": string or null,
  "property_type": "stan" | "kuca" | "zemljiste" | "poslovni" | null,
  "max_price": number or null,
  "min_area_m2": number or null,
  "max_area_m2": number or null,
  "min_rooms": number or null,
  "max_rooms": number or null,
  "is_new_construction": boolean or null,
  "soft_keywords": [list of tags]
}

Return ONLY valid JSON. No explanation, no markdown."""


# ── Task 1 (needed for delta extraction): Regex parser ────────────────────────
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

def regex_parse_query(text: str) -> dict:
    """
    Task 1 (reused in Task 7): Fast regex extraction of hard conditions.
    Used to detect delta changes in a refinement message.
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

    m = _PRICE_RE.search(text)
    if m:
        raw = m.group(1).replace(" ", "").replace(".", "").replace(",", "")
        try:
            result["max_price"] = float(raw)
        except ValueError:
            pass

    m = _AREA_RE.search(text)
    if m:
        result["min_area_m2"] = float(m.group(1))
        if m.group(2):
            result["max_area_m2"] = float(m.group(2))

    m = _ROOMS_RE.search(text)
    if m:
        result["min_rooms"] = float(m.group(1).replace(",", "."))
        if m.group(2):
            result["max_rooms"] = float(m.group(2).replace(",", "."))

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


# ── Task 7: Apply refinement delta to previous ParsedQuery ────────────────────
async def refine_query(
    refinement_message: str,
    previous_parsed: dict,
) -> ParsedQuery:
    """
    Task 7: Takes a refinement message and the previous ParsedQuery dict,
    returns an updated ParsedQuery with changes applied.

    Strategy:
      1. Try regex to extract any numeric delta (price, area, rooms) directly
      2. If Llama available, use it for complex refinements
      3. Merge: previous_parsed fields + detected delta
    """
    # Step 1: try regex delta extraction
    delta = regex_parse_query(refinement_message)

    # Also check for soft tag hints in refinement
    soft_tag_hints = {
        "mirno": ["mirno", "tiho", "tišina", "quiet"],
        "priroda": ["priroda", "šuma", "park", "nature", "green"],
        "centar": ["centar", "centralno", "downtown"],
        "parking": ["parking", "garaža", "garage"],
        "porodicno": ["porodicno", "djeca", "family", "kids"],
        "luksuz": ["luksuz", "premium", "luxury"],
        "investicija": ["investicija", "najam", "investment"],
        "nocni_zivot": ["nocni", "kafić", "restoran", "nightlife"],
        "more": ["more", "plaža", "sea", "coast"],
    }
    text_lower = refinement_message.lower()
    new_tags = list(previous_parsed.get("soft_keywords", []))
    for tag, keywords in soft_tag_hints.items():
        if any(kw in text_lower for kw in keywords) and tag not in new_tags:
            new_tags.append(tag)

    # Build merged result: start from previous, apply delta
    merged = dict(previous_parsed)
    for key, val in delta.items():
        if val is not None and key != "soft_keywords":
            merged[key] = val
    if new_tags != list(previous_parsed.get("soft_keywords", [])):
        merged["soft_keywords"] = new_tags

    # Step 2: If regex alone wasn't enough for complex refinement, try Llama
    has_simple_delta = any(delta[k] is not None for k in ["max_price", "min_area_m2", "min_rooms"])
    if not has_simple_delta:
        connector = aiohttp.TCPConnector()
        async with aiohttp.ClientSession(connector=connector) as session:
            try:
                user_msg = (
                    f"Previous query: {json.dumps(previous_parsed, ensure_ascii=False)}\n"
                    f"Follow-up refinement: '{refinement_message}'"
                )
                raw = await _chat(session, REFINE_SYSTEM, user_msg, timeout=60, force_json=True)
                data = json.loads(_extract_json(_strip_fences(raw)))
                return ParsedQuery(**data)
            except Exception:
                pass  # Fall through to regex-merged result

    return ParsedQuery(**merged)
