"""
Llama 3.1 interface.

Call 1 — parse_query: natural language → structured conditions       [Task 1, Task 2, Task 3]
Call 2 — rank_and_explain: candidate properties → top 9 grouped     [Task 4, Task 5]
"""
from __future__ import annotations

import json
import re

import aiohttp

from .models import ParsedQuery

OLLAMA_BASE_URL = "http://localhost:11434"
LLAMA_MODEL     = "llama3.1:8b"


# ── Task 1 & Task 2: System prompt for hard + soft condition extraction ────────
# Task 1: extracts hard conditions (city, type, price, area, rooms)
# Task 2: maps natural language expressions to canonical soft tags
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
  "soft_keywords": [list of canonical tags from: priroda, mirno, centar, nocni_zivot, porodicno, investicija, luksuz, parking, more]
}

Map natural language to canonical soft tags:
- "blizu prirode / park / šuma / planina / zeleno" → "priroda"
- "mirno / tiho / tišina / spokojno" → "mirno"
- "centar / stari grad / centralno" → "centar"
- "noćni život / kafići / restorani" → "nocni_zivot"
- "porodično / djeca / škola / vrtić" → "porodicno"
- "investicija / prinos / najam / iznajmljivanje" → "investicija"
- "luksuz / premium / penthouse / ekskluzivno" → "luksuz"
- "parking / garaža" → "parking"
- "more / plaža / obala" → "more"
"""

# ── Task 4 & Task 5: System prompt for scoring and recommendation grouping ─────
# Task 4: assigns hard_score and soft_score per property (0-100 each)
# Task 5: groups properties into 3 recommendation categories with explanations
RANK_SYSTEM = """LANGUAGE RULE: Detect the language of the user's query and write ALL output — chat_response and every explanation — in that SAME language. If the query is in Bosnian/Croatian/Serbian, respond in Bosnian. If the query is in English, respond in English. Never switch languages.

You are an expert real estate advisor for the Bosnian/regional market.
You will receive a user's search query and a list of pre-filtered candidate properties.

Your job: select EXACTLY 9 properties — exactly 3 per group. No exceptions. If a group is hard to fill, relax criteria progressively until you have 3.

GROUPS — read carefully, the logic is different for each:

1. "top_picks" (3 properties) — BEST OVERALL: balance of hard AND soft criteria.
   - Hard criteria (price, city, area, rooms) MUST be respected. Do NOT exceed the user's budget.
   - Soft criteria (nature, quiet, family, investment, etc.) are used for final ranking.
   - If not enough properties meet all soft criteria, relax soft criteria one by one to fill all 3 slots.

2. "strong_contenders" (3 properties) — HARD CRITERIA ONLY: rational, numbers-based picks.
   - Pick the 3 properties whose price is CLOSEST to the user's budget (from below), correct city, area, rooms.
   - A property at 1% of the user's budget is NOT a strong match — it means the price data is likely wrong or irrelevant.
   - Completely IGNORE soft tags and lifestyle fit for this group.
   - These are the most "safe" choices a rational buyer would make.

3. "worth_considering" (3 properties) — SOFT/LIFESTYLE CRITERIA: dream picks.
   - Pick the 3 properties with the best match for the user's lifestyle preferences (soft tags).
   - [OVER BUDGET] properties are ALLOWED here (max +15% over budget) — but prefer in-budget ones if lifestyle fit is equal.
   - These are properties that match the desired feel and lifestyle even if hard criteria are weaker.

Rules:
- Each property appears in EXACTLY ONE group.
- You MUST return EXACTLY 3 properties per group. Always. Relax criteria if needed — never return fewer than 3 per group unless the entire candidate list has fewer than 9 properties.
- For EACH property assign two separate scores:
  - hard_score (0-100): how well it matches hard criteria — price fit, correct city, area, rooms
  - soft_score (0-100): how well it matches soft/lifestyle criteria — tags, environment, feel

Return ONLY valid JSON in exactly this format — no explanation, no markdown, no text outside the JSON:
{
  "chat_response": "2-3 sentence summary of what you found and any useful market advice",
  "top_picks": [
    {"id": <number>, "hard_score": <0-100>, "soft_score": <0-100>, "explanation": "<one sentence>"},
    {"id": <number>, "hard_score": <0-100>, "soft_score": <0-100>, "explanation": "<one sentence>"},
    {"id": <number>, "hard_score": <0-100>, "soft_score": <0-100>, "explanation": "<one sentence>"}
  ],
  "strong_contenders": [
    {"id": <number>, "hard_score": <0-100>, "soft_score": <0-100>, "explanation": "<one sentence>"},
    {"id": <number>, "hard_score": <0-100>, "soft_score": <0-100>, "explanation": "<one sentence>"},
    {"id": <number>, "hard_score": <0-100>, "soft_score": <0-100>, "explanation": "<one sentence>"}
  ],
  "worth_considering": [
    {"id": <number>, "hard_score": <0-100>, "soft_score": <0-100>, "explanation": "<one sentence>"},
    {"id": <number>, "hard_score": <0-100>, "soft_score": <0-100>, "explanation": "<one sentence>"},
    {"id": <number>, "hard_score": <0-100>, "soft_score": <0-100>, "explanation": "<one sentence>"}
  ]
}

If the user's budget seems low for the requested city, mention it in chat_response and suggest alternatives."""


# ── Task 3: Language detection — bilingual support (Bosnian / English) ─────────
# Detects query language to enforce correct response language in Llama output.
_BS_MARKERS = re.compile(
    r'\b(tražim|stan|kuća|kuca|sobe|eura|blizu|prodajem|grad|mirno|novo|imam|nije|ali|ili|'
    r'barem|kvadrata|priroda|centar|želim|zeleno|dijete|radim)\b',
    re.IGNORECASE
)

def detect_language(text: str) -> str:
    """Task 3: Returns 'bs' for Bosnian/Croatian/Serbian, 'en' for English."""
    bosnian_chars = bool(re.search(r'[čćšžđČĆŠŽĐ]', text))
    bosnian_words = bool(_BS_MARKERS.search(text))
    return 'bs' if (bosnian_chars or bosnian_words) else 'en'


# ── Task 3: Fallback market advice prompt (bilingual) ─────────────────────────
MARKET_ADVICE_SYSTEM = """LANGUAGE RULE: Write your response in the SAME language as the user's query. Bosnian query = Bosnian response. English query = English response.

You are a friendly real estate advisor for the Bosnian/regional market.
The user's search has a budget or location mismatch. Write 2-3 sentences of honest, helpful advice.
Mention the actual market price, suggest a realistic budget, and name alternative cities if provided.
Be warm, not alarming."""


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
        "options": {"num_ctx": 8192},  # expanded context window to fit all candidates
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
    """Last-resort: find outermost { ... } block in case Llama adds prose around JSON."""
    start = text.find("{")
    end   = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


# ── Task 1 & Task 2: Parse natural language query → structured conditions ──────
async def parse_query(user_message: str) -> ParsedQuery:
    """
    Task 1: extracts hard conditions (city, property type, price, area, rooms).
    Task 2: extracts soft lifestyle tags (priroda, mirno, centar, etc.).
    Task 3: works on both Bosnian and English input without translation.
    """
    connector = aiohttp.TCPConnector()
    async with aiohttp.ClientSession(connector=connector) as session:
        try:
            raw = await _chat(session, PARSE_SYSTEM, user_message, timeout=60, force_json=True)
            data = json.loads(_extract_json(_strip_fences(raw)))
            return ParsedQuery(**data)
        except Exception:
            return ParsedQuery()


# ── Task 4 & Task 5: Rank candidates and generate grouped recommendations ──────
async def rank_and_explain(
    user_query: str,
    candidates: list[dict],
    market_facts: str = "",
    max_price: float | None = None,
) -> dict:
    """
    Task 4: Llama assigns hard_score and soft_score (0-100) per property.
            total_score = 0.6 * hard_score + 0.4 * soft_score (computed in main.py).
    Task 5: Llama groups the best 9 into top_picks / strong_contenders / worth_considering
            and writes a one-sentence explanation for each property.
    Task 3: detect_language() ensures the response is in the user's query language.

    Returns parsed JSON dict, or {} on failure (caller falls back to Python ranking).
    """
    # Build candidate list string for the prompt — Task 4 scoring input
    lines = []
    for c in candidates:
        tags  = ", ".join(c.get("soft_tags", [])) or "none"
        price = f"{int(c['price']):,} EUR".replace(",", ".") if c.get("price") else "cijena N/A"
        area  = f"{int(c['area'])}m²" if c.get("area") else "N/A"
        rooms = f"{c['rooms']} sobe" if c.get("rooms") else "N/A"
        # Mark over-budget properties so Llama enforces budget rules per group
        over  = " [OVER BUDGET]" if (max_price and c.get("price") and c["price"] > max_price) else ""
        lines.append(
            f"ID:{c['id']}{over} | {c.get('title','N/A')} | {c.get('city','')} | "
            f"{price} | {area} | {rooms} | tags:[{tags}]"
        )

    # Task 3: explicit language instruction prepended to every prompt
    lang = detect_language(user_query)
    lang_instruction = (
        "RESPOND IN BOSNIAN. All text (chat_response and explanations) must be in Bosnian."
        if lang == 'bs' else
        "RESPOND IN ENGLISH. All text (chat_response and explanations) must be in English."
    )

    # Budget enforcement rule passed explicitly alongside candidate list
    budget_rule = (
        f"\nUser budget: {int(max_price):,} EUR".replace(",", ".") +
        "\nRULE: Properties marked [OVER BUDGET] may ONLY appear in worth_considering. "
        "top_picks and strong_contenders MUST contain ONLY properties within budget."
    ) if max_price else ""

    market_note = f"\nMarket context: {market_facts}" if market_facts else ""
    user_msg = (
        f"{lang_instruction}\n"
        f"User query: '{user_query}'{budget_rule}{market_note}\n\n"
        f"Candidates ({len(candidates)} properties):\n" +
        "\n".join(lines)
    )

    connector = aiohttp.TCPConnector()
    async with aiohttp.ClientSession(connector=connector) as session:
        try:
            raw = await _chat(session, RANK_SYSTEM, user_msg, timeout=300, force_json=True)
            print(f"[rank_and_explain] raw (first 300): {raw[:300]}")
            cleaned = _extract_json(_strip_fences(raw))
            parsed = json.loads(cleaned)
            return parsed
        except Exception as e:
            print(f"[rank_and_explain] failed ({type(e).__name__}): {e}")
            return {}


# ── Task 3 & Task 5: Standalone market advice when no candidates found ─────────
async def generate_market_advice(user_query: str, market_facts: str) -> str:
    """Used when hard filter returns 0 results — gives budget/location advice in user's language."""
    connector = aiohttp.TCPConnector()
    async with aiohttp.ClientSession(connector=connector) as session:
        try:
            user_msg = f"User query: '{user_query}'\nMarket data: {market_facts}"
            return await _chat(session, MARKET_ADVICE_SYSTEM, user_msg, timeout=60)
        except Exception:
            return market_facts


def check_ollama_available() -> bool:
    import requests as req
    try:
        r = req.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
        models = [m["name"] for m in r.json().get("models", [])]
        return any(LLAMA_MODEL.split(":")[0] in m for m in models)
    except Exception:
        return False
