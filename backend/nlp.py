"""
Task 3 — Bilingual language detection (Bosnian/English).

Detects query language and enforces response language in all Llama prompts.
Supports Bosnian/Croatian/Serbian and English inputs transparently.
"""
from __future__ import annotations

import re

import aiohttp

from .models import ParsedQuery

OLLAMA_BASE_URL = "http://localhost:11434"
LLAMA_MODEL     = "llama3.1:8b"


# ── Task 3: Language detection markers ────────────────────────────────────────
_BS_MARKERS = re.compile(
    r'\b(tražim|stan|kuća|kuca|sobe|eura|blizu|prodajem|grad|mirno|novo|imam|nije|ali|ili|'
    r'barem|kvadrata|priroda|centar|želim|zeleno|dijete|radim)\b',
    re.IGNORECASE
)

def detect_language(text: str) -> str:
    """
    Task 3: Returns 'bs' for Bosnian/Croatian/Serbian, 'en' for English.
    Detection uses two signals:
      1. Presence of Bosnian diacritics (č, ć, š, ž, đ)
      2. Presence of common Bosnian/BCS words
    Either signal alone is sufficient for 'bs' detection.
    """
    bosnian_chars = bool(re.search(r'[čćšžđČĆŠŽĐ]', text))
    bosnian_words = bool(_BS_MARKERS.search(text))
    return 'bs' if (bosnian_chars or bosnian_words) else 'en'


# ── Task 3: Market advice system prompt (bilingual) ───────────────────────────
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


# ── Task 3: Generate market advice in user's language ─────────────────────────
async def generate_market_advice(user_query: str, market_facts: str) -> str:
    """
    Task 3: Used when hard filter returns 0 results.
    Calls Llama with an explicit language instruction to match the user's language.
    """
    connector = aiohttp.TCPConnector()
    async with aiohttp.ClientSession(connector=connector) as session:
        try:
            user_msg = f"User query: '{user_query}'\nMarket data: {market_facts}"
            return await _chat(session, MARKET_ADVICE_SYSTEM, user_msg, timeout=60)
        except Exception:
            return market_facts


if __name__ == "__main__":
    # Demo: Task 3 — detect language of sample queries
    samples = [
        ("Tražim stan u Sarajevu do 120000 eura", "bs"),
        ("Kuća blizu prirode, mirno mjesto", "bs"),
        ("I want a house near the sea, max 200000 EUR", "en"),
        ("Looking for apartment in Sarajevo", "en"),
        ("Trebam stan sa parkingom, 3 sobe", "bs"),
        ("What is the average price in Mostar?", "en"),
    ]
    print("Task 3 — Bilingual language detection\n")
    all_correct = True
    for text, expected in samples:
        detected = detect_language(text)
        status = "OK" if detected == expected else "FAIL"
        if detected != expected:
            all_correct = False
        print(f"[{status}] '{text}'")
        print(f"       detected={detected}, expected={expected}\n")
    print("All correct!" if all_correct else "Some detections failed.")
