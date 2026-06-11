"""
LLM interface — supports Ollama (local) and Groq (cloud).

Switch via environment variable:
  LLM_BACKEND=ollama  (default) — uses local Ollama on localhost:11434
  LLM_BACKEND=groq    — uses Groq API (requires GROQ_API_KEY env var)

Call 1 — parse_query: natural language → structured conditions       [Task 1, Task 2, Task 3]
Call 2 — rank_and_explain: candidate properties → top 9 grouped     [Task 4, Task 5]
Call 3 — generate_summaries: 9 selected properties → short summaries [Task 6]
"""
from __future__ import annotations

import json
import os
import re

import aiohttp

from .models import ParsedQuery

# ── Backend config — switch via LLM_BACKEND env var ───────────────────────────
_backend_raw = os.getenv("LLM_BACKEND", "").strip().lower()
LLM_BACKEND  = _backend_raw if _backend_raw in ("ollama", "groq") else "ollama"  # default: ollama
print(f"[nlp] LLM_BACKEND={LLM_BACKEND} (raw={_backend_raw!r})")

OLLAMA_BASE_URL = "http://localhost:11434"
LLAMA_MODEL     = "llama3.1:8b"

GROQ_API_URL    = "https://api.groq.com/openai/v1/chat/completions"
GROQ_API_KEY    = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL      = "llama-3.1-8b-instant"  # fast Groq-hosted Llama 3.1


# ── Task 1 & Task 2: System prompt for hard + soft condition extraction ────────
PARSE_SYSTEM = """You are a real estate query parser for the Bosnian/regional market.
The user may write in Bosnian/Croatian/Serbian or English — parse both correctly.
Return ONLY valid JSON — no explanation, no markdown, no language output (JSON only).

Schema:
{
  "city": string or null,
  "cities": [list of city strings if user mentions multiple cities, otherwise []],
  "property_type": "stan" | "kuca" | "zemljiste" | "poslovni" | null,
  "max_price": number or null,
  "min_area_m2": number or null,
  "max_area_m2": number or null,
  "min_rooms": number or null,
  "max_rooms": number or null,
  "is_new_construction": boolean or null,
  "soft_keywords": [list of canonical tags from: priroda, mirno, centar, nocni_zivot, porodicno, investicija, luksuz, parking, more]
}

If user mentions multiple cities (e.g. "Sarajevo ili Mostar"), set city to the first one and cities to all of them: ["Sarajevo", "Mostar"].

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
    {"id": <number>, "explanation": "<why recommended>"},
    {"id": <number>, "explanation": "<why recommended>"},
    {"id": <number>, "explanation": "<why recommended>"}
  ],
  "strong_contenders": [
    {"id": <number>, "explanation": "<why recommended>"},
    {"id": <number>, "explanation": "<why recommended>"},
    {"id": <number>, "explanation": "<why recommended>"}
  ],
  "worth_considering": [
    {"id": <number>, "explanation": "<why recommended>"},
    {"id": <number>, "explanation": "<why recommended>"},
    {"id": <number>, "explanation": "<why recommended>"}
  ]
}

ONLY mention budget concerns in chat_response if "market_facts" below explicitly states the budget is too low. If market_facts is empty or not provided, do NOT comment on the budget at all — just summarize what you found."""


# ── Task 3: Language detection — bilingual support (Bosnian / English) ─────────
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


# ── LLM HTTP helper — routes to Ollama or Groq based on LLM_BACKEND ──────────
async def _chat(
    session: aiohttp.ClientSession,
    system: str,
    user: str,
    timeout: int = 120,
    force_json: bool = False,
) -> str:
    if LLM_BACKEND == "groq":
        return await _chat_groq(session, system, user, timeout, force_json)
    return await _chat_ollama(session, system, user, timeout, force_json)


async def _chat_ollama(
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


async def _chat_groq(
    session: aiohttp.ClientSession,
    system: str,
    user: str,
    timeout: int = 120,
    force_json: bool = False,
) -> str:
    payload = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        "temperature": 0.2,
    }
    if force_json:
        payload["response_format"] = {"type": "json_object"}
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    async with session.post(
        GROQ_API_URL,
        json=payload,
        headers=headers,
        timeout=aiohttp.ClientTimeout(total=timeout),
    ) as resp:
        data = await resp.json(content_type=None)
        return data["choices"][0]["message"]["content"].strip()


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


# ── Task 6: Summarization, Form 1 — extractive summary (word-frequency) ───────
def extractive_summary(text: str, n_sentences: int = 2) -> str:
    if not text or len(text) < 40:
        return text
    sentences = [s.strip() for s in re.split(r'[.!?]+', text) if len(s.strip()) > 20]
    if not sentences:
        return text[:200]
    if len(sentences) <= n_sentences:
        return ' '.join(sentences)

    stop_words = {
        'i', 'je', 'se', 'u', 'na', 'za', 'sa', 'od', 'do', 'a', 'ili', 'te',
        'the', 'and', 'is', 'in', 'to', 'of', 'with', 'an', 'at', 'by', 'are',
        'has', 'have', 'this', 'that', 'it', 'its',
    }
    words = re.findall(r'\w+', text.lower())
    freq: dict = {}
    for w in words:
        if w not in stop_words and len(w) > 2:
            freq[w] = freq.get(w, 0) + 1

    scored = []
    for sent in sentences:
        score = sum(freq.get(w, 0) for w in re.findall(r'\w+', sent.lower()))
        scored.append((score, sent))

    top = sorted(scored, reverse=True)[:n_sentences]
    top_sents = [s for _, s in top]
    return ' '.join(top_sents)


# ── Task 7: Refinement, Form 1 — keyword-based refinement detection ────────────
_REFINEMENT_RE = re.compile(
    r'\b('
    r'od ovih|od toga|od navedenih|od tih|'
    r'neka ima|neka budu?|dodaj|dodajte|'
    r'previše|preskupo|preskupa|jeftinije|skuplje|'
    r'veće|manje|više soba|manje soba|s parkiranjem|bez parkinga|'
    r'barem \d|minimum \d|najmanje \d|'
    r'samo|filter|bez|'
    r'from these|too expensive|cheaper|more expensive|'
    r'larger|smaller|only|without|with parking|'
    r'narrow down|show only|refine|at least \d|add'
    r')',
    re.IGNORECASE
)

def is_refinement(text: str) -> bool:
    """Task 7: True if message is a follow-up filter on previous results."""
    return bool(_REFINEMENT_RE.search(text)) and len(text.split()) <= 12


# ── Task 7: Refinement, Form 2 — deterministic regex patch ────────────────────
REFINE_SYSTEM = """LANGUAGE RULE: Respond in the same language as the user's refinement message.

You are a real estate search assistant. The user wants to REFINE (narrow down) their previous search — not start a new one.

CRITICAL RULES:
1. Copy ALL fields from the previous search parameters EXACTLY as they are.
2. ONLY change the specific field the user mentions. Nothing else.
3. NEVER change city, property_type, max_price, or any other field unless the user explicitly asks to change it.
4. For soft_keywords: ADD new tags to the existing list, do NOT replace the list.

Example: previous={city:"Sarajevo", property_type:"kuca", max_price:130000, soft_keywords:["priroda"]}
User refinement: "neka ima i 2 sobe"
Correct output: {city:"Sarajevo", property_type:"kuca", max_price:130000, min_rooms:2, soft_keywords:["priroda"]}
Wrong output:   {city:"Sarajevo", property_type:"stan", ...}  <- NEVER change property_type unless user says so

Return ONLY valid JSON with exactly the same schema — no explanation, no markdown.

Schema:
{
  "city": string or null,
  "cities": [list of city strings, or []],
  "property_type": "stan" | "kuca" | "zemljiste" | "poslovni" | null,
  "max_price": number or null,
  "min_area_m2": number or null,
  "max_area_m2": number or null,
  "min_rooms": number or null,
  "max_rooms": number or null,
  "is_new_construction": boolean or null,
  "soft_keywords": [list of tags: priroda, mirno, centar, nocni_zivot, porodicno, investicija, luksuz, parking, more]
}"""


def refine_query(user_message: str, previous_parsed: dict) -> ParsedQuery:
    """
    Task 7 — deterministic regex patch on previous ParsedQuery.
    Copies all previous parameters, then overlays only the fields the user
    explicitly mentioned in the refinement message.
    """
    data = dict(previous_parsed)
    delta = regex_parse_query(user_message)

    for field in ("max_price", "min_area_m2", "max_area_m2", "min_rooms", "max_rooms", "is_new_construction"):
        if field in delta:
            data[field] = delta[field]

    # Anchor fields: never lose city/cities/property_type/max_price from previous search
    for anchor in ("city", "property_type", "max_price"):
        if previous_parsed.get(anchor) is not None and not data.get(anchor):
            data[anchor] = previous_parsed[anchor]
    if previous_parsed.get("cities") and not data.get("cities"):
        data["cities"] = previous_parsed["cities"]

    return ParsedQuery(**data)


# ── Task 1, Form 1: Rule-based regex parser ────────────────────────────────────
_CITIES = [
    "Sarajevo", "Banja Luka", "Tuzla", "Zenica", "Mostar", "Bijeljina", "Bihać",
    "Doboj", "Brčko", "Trebinje", "Prijedor", "Cazin", "Lukavac", "Živinice",
    "Visoko", "Travnik", "Bugojno", "Goražde", "Gradačac", "Konjic", "Ilidža",
    "Novi Grad", "Novo Sarajevo", "Centar", "Ilijaš", "Vogošća",
]

_TYPE_PATTERNS = [
    (re.compile(r'\b(stan|apartman|apartment)\b', re.IGNORECASE), "stan"),
    (re.compile(r'\b(ku[ćc]a?|house|villa)\b', re.IGNORECASE),   "kuca"),
    (re.compile(r'\b(zemlji[sš]te?|plac|plot|land)\b', re.IGNORECASE), "zemljiste"),
    (re.compile(r'\b(poslovni?\s*prostor|lokal|office)\b', re.IGNORECASE), "poslovni"),
]

_PRICE_RE = re.compile(
    r'(?:do|max(?:imalno)?|budget|up\s*to|ispod|oko|around)\s*'
    r'([\d][\d\s\.,]*)'
    r'\s*(milijard[ae]?|billion|milion[ae]?|million|'
    r'hiljade?u?|hiljada|thousand|stotinu?|hundred|k\b)?'
    r'\s*(?:eura?|eur|€|euro|km|KM|maraka?|BAM)?',
    re.IGNORECASE
)

_MULTIPLIERS = {
    'milijarda': 1_000_000_000, 'milijarde': 1_000_000_000, 'billion': 1_000_000_000,
    'milion':    1_000_000,     'miliona':   1_000_000,     'milione': 1_000_000,     'million': 1_000_000,
    'hiljada':   1_000,         'hiljade':   1_000,         'hiljadu': 1_000,          'thousand': 1_000,
    'stotina':   100,           'stotinu':   100,            'hundred': 100,
    'k':         1_000,
}
_AREA_RE   = re.compile(
    r'(?:barem|najmanje|min(?:imum)?|at\s*least|over|vi[sš]e\s*od)?\s*'
    r'([\d]+)\s*(?:m²|m2|kvadrat(?:a|nih)?|sqm)',
    re.IGNORECASE
)
_ROOMS_RE  = re.compile(
    r'(?:barem|najmanje|min(?:imum)?|at\s*least)?\s*'
    r'([\d]+)\s*(?:sob[ae]?|bedroom|room)',
    re.IGNORECASE
)
_NEW_RE    = re.compile(
    r'\b(nova?\s*gradnja|novogradnja|new\s*construction|newly\s*built)\b',
    re.IGNORECASE
)


def regex_parse_query(text: str) -> dict:
    """Task 1 — Form 1: rule-based extraction of hard conditions."""
    result: dict = {}

    for city in _CITIES:
        if re.search(rf'\b{re.escape(city)}\b', text, re.IGNORECASE):
            result["city"] = city
            break

    for pattern, ptype in _TYPE_PATTERNS:
        if pattern.search(text):
            result["property_type"] = ptype
            break

    m = _PRICE_RE.search(text)
    if m:
        raw = re.sub(r'[\s]', '', m.group(1)).replace(',', '.')
        try:
            val      = float(raw)
            word     = (m.group(2) or '').lower()
            mult     = _MULTIPLIERS.get(word, 0)
            if mult:
                val *= mult
            elif val < 1000:
                val *= 1000
            result["max_price"] = val
        except ValueError:
            pass

    m = _AREA_RE.search(text)
    if m:
        try:
            result["min_area_m2"] = float(m.group(1))
        except ValueError:
            pass

    m = _ROOMS_RE.search(text)
    if m:
        try:
            result["min_rooms"] = float(m.group(1))
        except ValueError:
            pass

    if _NEW_RE.search(text):
        result["is_new_construction"] = True

    return result


# ── Task 1 & 2: Parse natural language query → structured conditions ───────────
async def parse_query(user_message: str) -> ParsedQuery:
    """
    Task 1 — two forms:
      Form 1 (shallow):        regex_parse_query() — rule-based pattern matching
      Form 2 (contextual):     Llama 3.1 — understands full sentence context
    Task 2: soft lifestyle tags extracted by Llama via PARSE_SYSTEM soft_keywords.
    Task 3: works on both Bosnian and English input without translation.
    Llama result is primary; regex fills any fields Llama left as null.
    """
    regex_result = regex_parse_query(user_message)

    connector = aiohttp.TCPConnector()
    async with aiohttp.ClientSession(connector=connector) as session:
        try:
            raw = await _chat(session, PARSE_SYSTEM, user_message, timeout=60, force_json=True)
            data = json.loads(_extract_json(_strip_fences(raw)))
            llama_result = ParsedQuery(**data)
        except Exception:
            llama_result = ParsedQuery()

    if llama_result.city is None and "city" in regex_result:
        llama_result.city = regex_result["city"]
    if llama_result.property_type is None and "property_type" in regex_result:
        llama_result.property_type = regex_result["property_type"]
    if llama_result.max_price is None and "max_price" in regex_result:
        llama_result.max_price = regex_result["max_price"]
    if llama_result.min_area_m2 is None and "min_area_m2" in regex_result:
        llama_result.min_area_m2 = regex_result["min_area_m2"]
    if llama_result.min_rooms is None and "min_rooms" in regex_result:
        llama_result.min_rooms = regex_result["min_rooms"]
    if llama_result.is_new_construction is None and "is_new_construction" in regex_result:
        llama_result.is_new_construction = regex_result["is_new_construction"]

    return llama_result


# ── Task 4 & 5: Rank candidates and generate grouped recommendations ───────────
async def rank_and_explain(
    user_query: str,
    candidates: list[dict],
    market_facts: str = "",
    max_price: float | None = None,
    parsed_query=None,
) -> dict:
    """
    Task 4: scores pre-computed (hard_match, soft_match) sent to Llama as context.
    Task 5: Llama groups best 9 into top_picks / strong_contenders / worth_considering
            and writes a one-sentence explanation for each property.
    Task 3: detect_language() ensures response is in the user's query language.
    """
    lines = []
    for c in candidates:
        tags  = ", ".join(c.get("soft_tags", [])) or "none"
        price = f"{int(c['price']):,} EUR".replace(",", ".") if c.get("price") else "cijena N/A"
        area  = f"{int(c['area'])}m²" if c.get("area") else "N/A"
        rooms = f"{c['rooms']} sobe" if c.get("rooms") else "N/A"
        over   = " [OVER BUDGET]" if (max_price and c.get("price") and c["price"] > max_price) else ""
        hscore = f" | score:{int(c['hard_match']*100)}h/{int(c['soft_match']*100)}s" if c.get("hard_match") is not None else ""
        lines.append(
            f"ID:{c['id']}{over} | {c.get('title','N/A')} | {c.get('city','')} | "
            f"{price} | {area} | {rooms} | tags:[{tags}]{hscore}"
        )

    lang = detect_language(user_query)
    lang_instruction = (
        "RESPOND IN BOSNIAN. All text (chat_response and explanations) must be in Bosnian."
        if lang == 'bs' else
        "RESPOND IN ENGLISH. All text (chat_response and explanations) must be in English."
    )

    budget_rule = (
        f"\nUser budget: {int(max_price):,} EUR".replace(",", ".") +
        "\nRULE: Properties marked [OVER BUDGET] may ONLY appear in worth_considering. "
        "top_picks and strong_contenders MUST contain ONLY properties within budget."
    ) if max_price else ""

    market_note = f"\nMarket context: {market_facts}" if market_facts else ""
    parsed_summary = ""
    if parsed_query:
        parts = []
        if parsed_query.cities:          parts.append(f"cities={parsed_query.cities}")
        elif parsed_query.city:          parts.append(f"city={parsed_query.city}")
        if parsed_query.property_type:  parts.append(f"type={parsed_query.property_type}")
        if parsed_query.max_price:      parts.append(f"max_price={int(parsed_query.max_price)} EUR")
        if parsed_query.min_area_m2:    parts.append(f"min_area={parsed_query.min_area_m2}m²")
        if parsed_query.min_rooms:      parts.append(f"min_rooms={parsed_query.min_rooms}")
        if parsed_query.soft_keywords:  parts.append(f"lifestyle={parsed_query.soft_keywords}")
        if parts:
            parsed_summary = f"\nSearch parameters: {', '.join(parts)}"

    user_msg = (
        f"{lang_instruction}\n"
        f"User query: '{user_query}'{parsed_summary}{budget_rule}{market_note}\n\n"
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


# ── Task 6: Summarization, Form 2 — Llama abstractive summary ─────────────────
SUMMARY_SYSTEM = """LANGUAGE RULE: Write ALL summaries in the same language as the user's original query. Bosnian query = Bosnian summaries. English query = English summaries. Never switch languages.

You are a real estate description writer.
For each property given, write ONE short sentence describing what it IS — location, size, condition.
Do NOT explain why it's recommended. Do NOT mention price.
Return ONLY valid JSON: {"summaries": {"<id>": "<one sentence>", ...}}"""

async def generate_summaries(properties: list[dict], user_query: str = "") -> dict[str, str]:
    """
    Task 6 — Form 2 (Llama abstractive).
    Receives the 9 ranked properties with descriptions, returns {id: summary} dict.
    Falls back to empty dict on failure (caller uses extractive summary instead).
    """
    lines = []
    for p in properties:
        desc = (p.get("description", "") or "")[:150].replace("\n", " ")
        lines.append(f"ID:{p['id']} | {p.get('title','N/A')} | {p.get('city','')} | desc:\"{desc}\"")

    lang = detect_language(user_query) if user_query else 'bs'
    lang_instruction = (
        "RESPOND IN BOSNIAN. All summaries must be in Bosnian."
        if lang == 'bs' else
        "RESPOND IN ENGLISH. All summaries must be in English."
    )
    user_msg = f"{lang_instruction}\n\nProperties:\n" + "\n".join(lines)
    connector = aiohttp.TCPConnector()
    async with aiohttp.ClientSession(connector=connector) as session:
        try:
            raw = await _chat(session, SUMMARY_SYSTEM, user_msg, timeout=120, force_json=True)
            data = json.loads(_extract_json(_strip_fences(raw)))
            return {str(k): v for k, v in data.get("summaries", {}).items()}
        except Exception as e:
            print(f"[generate_summaries] failed ({type(e).__name__}): {e}")
            return {}


# ── Task 3 & 5: Standalone market advice when no candidates found ──────────────
async def generate_market_advice(user_query: str, market_facts: str) -> str:
    """Used when hard filter returns 0 results — gives budget/location advice."""
    connector = aiohttp.TCPConnector()
    async with aiohttp.ClientSession(connector=connector) as session:
        try:
            user_msg = f"User query: '{user_query}'\nMarket data: {market_facts}"
            return await _chat(session, MARKET_ADVICE_SYSTEM, user_msg, timeout=60)
        except Exception:
            return market_facts


def check_ollama_available() -> bool:
    """Returns True if the configured LLM backend is reachable."""
    if LLM_BACKEND == "groq":
        return bool(GROQ_API_KEY)
    import requests as req
    try:
        r = req.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
        models = [m["name"] for m in r.json().get("models", [])]
        return any(LLAMA_MODEL.split(":")[0] in m for m in models)
    except Exception:
        return False
