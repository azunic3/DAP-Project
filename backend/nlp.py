"""
Task 6 — Property summarization.

Extractive summarization (word-frequency based, no Llama needed) +
Llama abstractive summarization for concise, human-readable property summaries.

Both methods produce a short summary from a property description text.
"""
from __future__ import annotations

import re
import string
from collections import Counter

import aiohttp

from .models import ParsedQuery

OLLAMA_BASE_URL = "http://localhost:11434"
LLAMA_MODEL     = "llama3.1:8b"

# Bosnian + English stopwords (common words that add no info to a summary)
_STOPWORDS = {
    # Bosnian/BCS
    "i", "u", "je", "se", "na", "za", "sa", "od", "do", "su", "ima",
    "ovaj", "ova", "ovo", "koji", "koja", "koje", "ili", "te", "da",
    "ali", "ako", "što", "kao", "po", "iz", "sve", "ovim", "već",
    "biti", "može", "više", "ova", "koji", "s", "a", "nije",
    # English
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "at",
    "to", "of", "and", "or", "for", "with", "this", "that", "it",
    "has", "have", "be", "been", "from", "by", "as", "not", "but",
}


# ── Task 6: Extractive summarization (word-frequency, no Llama) ───────────────
def extractive_summary(text: str, num_sentences: int = 2) -> str:
    """
    Task 6: Extractive summarization using word-frequency scoring.

    Algorithm:
      1. Tokenize text into sentences
      2. Count word frequencies (excluding stopwords)
      3. Score each sentence by sum of word frequencies
      4. Return top-N sentences in original order

    Fully deterministic — no Llama call needed.
    """
    if not text or not text.strip():
        return ""

    # Split into sentences on . ? ! or newline
    sentences = re.split(r'(?<=[.!?])\s+|\n+', text.strip())
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]

    if not sentences:
        return text.strip()[:300]

    if len(sentences) <= num_sentences:
        return " ".join(sentences)

    # Word frequency (lowercase, no punctuation, no stopwords)
    translator = str.maketrans("", "", string.punctuation)
    all_words = text.lower().translate(translator).split()
    freq = Counter(w for w in all_words if w not in _STOPWORDS and len(w) > 2)

    if not freq:
        return " ".join(sentences[:num_sentences])

    # Score sentences
    scores = []
    for sent in sentences:
        words = sent.lower().translate(translator).split()
        score = sum(freq.get(w, 0) for w in words if w not in _STOPWORDS)
        # Normalize by sentence length to avoid bias toward long sentences
        score = score / max(len(words), 1)
        scores.append(score)

    # Pick top-N by score, preserve original order
    top_indices = sorted(
        sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:num_sentences]
    )
    return " ".join(sentences[i] for i in top_indices)


# ── Task 6: Llama abstractive summarization system prompt ─────────────────────
SUMMARY_SYSTEM = """LANGUAGE RULE: Write your summary in the SAME language as the property description. Bosnian/Croatian/Serbian description = Bosnian summary. English description = English summary.

You are a real estate copywriter. Summarize the property description in 1-2 concise sentences.
Focus on: location highlights, key features (size, rooms, condition), and unique selling points.
Be factual and neutral. Do NOT invent details not in the description.
Return ONLY the summary text — no labels, no markdown, no explanation."""


# ── Task 3 (needed): Language detection ───────────────────────────────────────
_BS_MARKERS = re.compile(
    r'\b(tražim|stan|kuća|kuca|sobe|eura|blizu|prodajem|grad|mirno|novo|imam|nije|ali|ili|'
    r'barem|kvadrata|priroda|centar|želim|zeleno|dijete|radim)\b',
    re.IGNORECASE
)

def detect_language(text: str) -> str:
    """Returns 'bs' for Bosnian/Croatian/Serbian, 'en' for English."""
    bosnian_chars = bool(re.search(r'[čćšžđČĆŠŽĐ]', text))
    bosnian_words = bool(_BS_MARKERS.search(text))
    return 'bs' if (bosnian_chars or bosnian_words) else 'en'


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


# ── Task 6: Llama abstractive summarization ───────────────────────────────────
async def generate_summaries(properties: list[dict]) -> list[dict]:
    """
    Task 6: Generates Llama abstractive summaries for a list of property dicts.
    Each dict should have a 'description' key with the property description text.
    Returns the same list with a 'summary' key added to each dict.

    Falls back to extractive_summary if Llama is unavailable.
    """
    connector = aiohttp.TCPConnector()
    async with aiohttp.ClientSession(connector=connector) as session:
        for prop in properties:
            description = prop.get("description", "") or prop.get("title", "")
            if not description:
                prop["summary"] = ""
                continue
            try:
                summary = await _chat(
                    session, SUMMARY_SYSTEM, description, timeout=60
                )
                prop["summary"] = summary
            except Exception:
                # Fallback: extractive summary
                prop["summary"] = extractive_summary(description)
    return properties
