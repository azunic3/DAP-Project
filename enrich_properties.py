#!/usr/bin/env python3

#This file is kept for compiling purposes and for easier future work and upgrades, since the model processes both hard and soft conditions
"""
Soft enrichment script — adds soft_tags to each property.

Sources:
  A — keyword matching on description_clean / summary_text_clean
  B — structured columns (price_per_m2, parking, area_m2, is_new_construction, coastal city)
  C — OSM Nominatim geocoding  +  Overpass API POI checks  +  Llama 3.1 location inference

Output: enriched_properties.csv
Cache files (safe to delete to re-run from scratch):
  geocache.json        — lat/lon per full_location string
  overpass_cache.json  — OSM POI results per (lat, lon) pair
  llama_cache.json     — Llama tag results per location key

Run: python enrich_properties.py
Requires: pip install pandas requests aiohttp tqdm ollama
Ollama must be running locally with llama3.1:8b pulled.
"""

import asyncio
import json
import os
import time
from collections import Counter
from pathlib import Path

import aiohttp
import pandas as pd
import requests
from tqdm import tqdm

# ── CONFIG ─────────────────────────────────────────────────────────────────────
INPUT_CSV       = "cleaned_properties_full.csv"
OUTPUT_CSV      = "enriched_properties.csv"
GEOCACHE_FILE   = "geocache.json"
OVERPASS_CACHE  = "overpass_cache.json"
LLAMA_CACHE     = "llama_cache.json"

OLLAMA_BASE_URL = "http://localhost:11434"
LLAMA_MODEL     = "llama3.1:8b"

NOMINATIM_URL   = "https://nominatim.openstreetmap.org/search"
OVERPASS_URL    = "https://overpass-api.de/api/interpreter"
NOMINATIM_DELAY = 1.1   # seconds between geocoding requests (OSM rate limit: 1/sec)
OVERPASS_BATCH  = 15    # concurrent Overpass requests per batch
LLAMA_BATCH     = 4     # concurrent Llama requests (adjust based on your RAM/GPU)
POI_RADIUS      = 1500  # meters for most POI checks

# ── SOURCE A — KEYWORD MAP ─────────────────────────────────────────────────────
KEYWORD_MAP: dict[str, list[str]] = {
    "priroda": [
        "park", "šuma", "suma", "šumarak", "rijeka", "planina", "more",
        "zeleno", "priroda", "bašta", "basta", "vrt", "jezero", "zelena",
        "zelenilo", "pejzaž", "pejzaz", "livada", "polje", "brdo",
    ],
    "mirno": [
        "mirno", "tiho", "tišina", "tisina", "miran", "spokojan",
        "spokojno", "spokojnost", " mir ", "tihom", "mirnoj",
    ],
    "centar": [
        "centar", "centralno", "centra grada", "downtown",
        "stari grad", "starom gradu", "u centru",
    ],
    "nocni_zivot": [
        "kafić", "kafic", "kafića", "restoran", "noćni život", "nocni zivot",
        "noćni sadržaj", "bar ", "klub", "kafiće",
    ],
    "porodicno": [
        "porodično", "porodicno", "djeca", "obitelj", "porodica",
        "vrtić", "vrtic", "škola", "skola", "porodičan", "dječje", "djecje",
        "za porodicu", "porodičnog",
    ],
    "investicija": [
        "investicija", "prinos", "najam", "iznajmljivanje", "roi",
        "rentabilno", "isplativo", "investicijski", "povrat", "izdavanje",
        "za izdavanje", "najamnina",
    ],
    "luksuz": [
        "luksuz", "luksuzno", "luksuzni", "premium", "penthouse",
        "ekskluzivno", "visokog standarda", " lux ", "lux apartman",
        "ekskluzivan", "visoki standard",
    ],
    "parking": [
        "parking", "garaža", "garaza", "garažno", "garazno",
        "parking mjesto", "parking prostor", "garažu",
    ],
    "more": [
        "more", "plaža", "plaza", "obala", "primorje", "morska",
        "morski", "priobalno", "jadran", "mediteran",
    ],
}

COASTAL_CITIES = {
    "neum", "split", "budva", "tivat", "kotor", "herceg novi",
    "bar", "ulcinj", "dubrovnik", "makarska", "omiš",
}

# Overpass tag groups — each list is checked with OR logic
OVERPASS_CHECKS: dict[str, list[str]] = {
    "priroda": [
        "leisure=park", "natural=wood", "natural=forest",
        "waterway=river", "natural=water", "leisure=nature_reserve",
        "natural=heath", "landuse=forest",
    ],
    "nocni_zivot": [
        "amenity=bar", "amenity=pub", "amenity=nightclub",
    ],
    "porodicno": [
        "amenity=school", "amenity=kindergarten", "leisure=playground",
    ],
    "centar": [
        "place=city_centre", "highway=pedestrian",
    ],
    "noisy": [   # presence = NOT mirno
        "highway=primary", "highway=motorway", "highway=trunk",
        "landuse=industrial",
    ],
}

LLAMA_SYSTEM_PROMPT = """You are a Bosnian/Balkan real estate location analyst.
Given a property location, return a JSON array of applicable soft tags.
Available tags: ["priroda","mirno","centar","nocni_zivot","porodicno","investicija","luksuz","parking","more"]

Guidelines:
- "priroda": near mountains, forests, rivers, parks (e.g. Jahorina, Bjelasnica, Trebinje surroundings, Tara, Sutjeska)
- "mirno": suburban, rural, or quiet residential areas away from city noise
- "centar": city centre areas (Stari Grad Sarajevo, Centar Banja Luka, downtown areas)
- "nocni_zivot": known nightlife/restaurant-dense areas
- "porodicno": family-friendly suburbs with schools, parks, safe streets
- "more": coastal areas (Neum, Herceg Novi, Kotor, Budva, Bar, Tivat, Split, Dubrovnik, Makarska)
- "investicija": areas with strong rental demand or growth potential
- "luksuz": known upscale/exclusive areas

Return ONLY a valid JSON array of strings. No explanation, no markdown."""


# ── CACHE HELPERS ──────────────────────────────────────────────────────────────
def load_json(path: str) -> dict:
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}

def save_json(data: dict, path: str):
    with open(path, "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ── SOURCE B — STRUCTURAL TAGS ─────────────────────────────────────────────────
def get_structural_tags(row: pd.Series, p10: float, p90: float) -> set[str]:
    tags: set[str] = set()

    if pd.notna(row["parking_spots_clean"]) and row["parking_spots_clean"] > 0:
        tags.add("parking")

    if bool(row["is_new_construction_clean"]):
        tags.add("investicija")
    if pd.notna(row["price_per_m2"]) and row["price_per_m2"] <= p10:
        tags.add("investicija")

    if pd.notna(row["price_per_m2"]) and row["price_per_m2"] >= p90:
        tags.add("luksuz")

    if pd.notna(row["area_m2"]) and row["area_m2"] > 60:
        tags.add("porodicno")

    city = str(row["city_or_municipality"]).lower()
    if any(c in city for c in COASTAL_CITIES):
        tags.add("more")

    return tags


# ── SOURCE A — KEYWORD TAGS ────────────────────────────────────────────────────
def get_keyword_tags(row: pd.Series) -> set[str]:
    text = " ".join([
        str(row["description_clean"])  if pd.notna(row["description_clean"])  else "",
        str(row.get("summary_text_clean", "")) if pd.notna(row.get("summary_text_clean")) else "",
    ]).lower()

    tags: set[str] = set()
    for tag, keywords in KEYWORD_MAP.items():
        if any(kw in text for kw in keywords):
            tags.add(tag)
    return tags


# ── SOURCE C-1 — OSM NOMINATIM GEOCODING ──────────────────────────────────────
def geocode_all(locations: list[str], cache: dict) -> dict:
    to_fetch = [loc for loc in locations if loc not in cache]
    if not to_fetch:
        print(f"Geocoding: all {len(locations)} locations already cached.")
        return cache

    print(f"Geocoding {len(to_fetch)} new locations ({len(locations) - len(to_fetch)} cached)...")
    for loc in tqdm(to_fetch, desc="Nominatim geocoding"):
        try:
            r = requests.get(
                NOMINATIM_URL,
                params={"q": loc, "format": "json", "limit": 1, "countrycodes": "ba,hr,me,rs"},
                headers={"User-Agent": "DAP-RealEstate/1.0 aherak2@etf.unsa.ba"},
                timeout=10,
            )
            data = r.json()
            cache[loc] = {"lat": float(data[0]["lat"]), "lon": float(data[0]["lon"])} if data else None
        except Exception:
            cache[loc] = None
        time.sleep(NOMINATIM_DELAY)

    save_json(cache, GEOCACHE_FILE)
    return cache


# ── SOURCE C-2 — OVERPASS POI CHECKS ──────────────────────────────────────────
async def overpass_count(session: aiohttp.ClientSession, lat: float, lon: float, osm_tag: str, radius: int) -> int:
    query = f"[out:json][timeout:15];node[{osm_tag}](around:{radius},{lat},{lon});out count;"
    try:
        async with session.post(OVERPASS_URL, data=query, timeout=aiohttp.ClientTimeout(total=20)) as resp:
            data = await resp.json(content_type=None)
            return int(data["elements"][0]["tags"]["total"])
    except Exception:
        return 0

async def get_osm_tags_for_coord(session: aiohttp.ClientSession, lat: float, lon: float) -> set[str]:
    tags: set[str] = set()

    # priroda — any natural feature nearby
    for osm_tag in OVERPASS_CHECKS["priroda"]:
        if await overpass_count(session, lat, lon, osm_tag, POI_RADIUS) > 0:
            tags.add("priroda")
            break

    # noćni život — at least 2 venues within 800m
    nightlife_hits = 0
    for osm_tag in OVERPASS_CHECKS["nocni_zivot"]:
        if await overpass_count(session, lat, lon, osm_tag, 800) > 0:
            nightlife_hits += 1
    if nightlife_hits >= 2:
        tags.add("nocni_zivot")

    # porodično — any school/kindergarten/playground nearby
    for osm_tag in OVERPASS_CHECKS["porodicno"]:
        if await overpass_count(session, lat, lon, osm_tag, POI_RADIUS) > 0:
            tags.add("porodicno")
            break

    # centar — pedestrian zone or marked city centre node
    for osm_tag in OVERPASS_CHECKS["centar"]:
        if await overpass_count(session, lat, lon, osm_tag, 500) > 0:
            tags.add("centar")
            break

    # mirno — no major roads/industrial within 500m
    is_noisy = False
    for osm_tag in OVERPASS_CHECKS["noisy"]:
        if await overpass_count(session, lat, lon, osm_tag, 500) > 0:
            is_noisy = True
            break
    if not is_noisy:
        tags.add("mirno")

    return tags

async def run_overpass_for_all(df: pd.DataFrame, geocache: dict, overpass_cache: dict) -> list[set[str]]:
    results: list[set[str]] = [set() for _ in range(len(df))]
    indices_with_coords = [
        (i, geocache[row["full_location"]])
        for i, row in df.iterrows()
        if geocache.get(row["full_location"])
    ]
    uncached = [(i, c) for i, c in indices_with_coords if f"{c['lat']},{c['lon']}" not in overpass_cache]
    cached   = [(i, c) for i, c in indices_with_coords if f"{c['lat']},{c['lon']}" in overpass_cache]

    # Apply cached results first
    for i, coord in cached:
        key = f"{coord['lat']},{coord['lon']}"
        results[i] = set(overpass_cache[key])

    if not uncached:
        print(f"Overpass: all {len(indices_with_coords)} geocoded properties already cached.")
        return results

    print(f"Running Overpass POI checks for {len(uncached)} properties ({len(cached)} cached)...")
    connector = aiohttp.TCPConnector(limit=OVERPASS_BATCH)
    async with aiohttp.ClientSession(connector=connector) as session:
        for b in tqdm(range(0, len(uncached), OVERPASS_BATCH), desc="Overpass batches"):
            batch = uncached[b : b + OVERPASS_BATCH]
            tasks = [get_osm_tags_for_coord(session, c["lat"], c["lon"]) for _, c in batch]
            batch_results = await asyncio.gather(*tasks, return_exceptions=True)

            for (i, coord), result in zip(batch, batch_results):
                tag_set = result if isinstance(result, set) else set()
                results[i] = tag_set
                key = f"{coord['lat']},{coord['lon']}"
                overpass_cache[key] = sorted(tag_set)

            save_json(overpass_cache, OVERPASS_CACHE)
            await asyncio.sleep(2)  # polite pause between batches

    return results


# ── SOURCE C-3 — LLAMA LOCATION INFERENCE ─────────────────────────────────────
def llama_cache_key(row: pd.Series) -> str:
    return f"{row['full_location']}|{row['neighborhood']}|{row['city_or_municipality']}"

async def get_llama_tags(session: aiohttp.ClientSession, full_location: str, neighborhood: str, city: str) -> set[str]:
    user_msg = f"Location: {full_location}\nNeighborhood: {neighborhood}\nCity/Municipality: {city}"
    payload = {
        "model": LLAMA_MODEL,
        "messages": [
            {"role": "system", "content": LLAMA_SYSTEM_PROMPT},
            {"role": "user",   "content": user_msg},
        ],
        "stream": False,
    }
    try:
        async with session.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=payload,
            timeout=aiohttp.ClientTimeout(total=60),
        ) as resp:
            data = await resp.json(content_type=None)
            content = data["message"]["content"].strip()
            # strip markdown code fences if present
            if content.startswith("```"):
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
            parsed = json.loads(content)
            if isinstance(parsed, list):
                valid = {
                    "priroda","mirno","centar","nocni_zivot",
                    "porodicno","investicija","luksuz","parking","more"
                }
                return {t for t in parsed if t in valid}
    except Exception:
        pass
    return set()

async def run_llama_for_all(df: pd.DataFrame, llama_cache: dict) -> list[set[str]]:
    results: list[set[str]] = [set() for _ in range(len(df))]

    uncached_rows = [
        (i, row) for i, row in df.iterrows()
        if llama_cache_key(row) not in llama_cache
    ]
    cached_rows = [
        (i, row) for i, row in df.iterrows()
        if llama_cache_key(row) in llama_cache
    ]

    for i, row in cached_rows:
        results[i] = set(llama_cache[llama_cache_key(row)])

    if not uncached_rows:
        print(f"Llama: all {len(df)} properties already cached.")
        return results

    print(f"Running Llama location inference for {len(uncached_rows)} properties ({len(cached_rows)} cached)...")

    connector = aiohttp.TCPConnector(limit=LLAMA_BATCH)
    async with aiohttp.ClientSession(connector=connector) as session:
        for b in tqdm(range(0, len(uncached_rows), LLAMA_BATCH), desc="Llama inference"):
            batch = uncached_rows[b : b + LLAMA_BATCH]
            tasks = [
                get_llama_tags(session, str(row["full_location"]), str(row["neighborhood"]), str(row["city_or_municipality"]))
                for _, row in batch
            ]
            batch_results = await asyncio.gather(*tasks, return_exceptions=True)

            for (i, row), result in zip(batch, batch_results):
                tag_set = result if isinstance(result, set) else set()
                results[i] = tag_set
                llama_cache[llama_cache_key(row)] = sorted(tag_set)

            save_json(llama_cache, LLAMA_CACHE)

    return results


# ── MAIN ───────────────────────────────────────────────────────────────────────
async def main_async():
    print("Loading dataset...")
    df = pd.read_csv(INPUT_CSV)
    df = df.reset_index(drop=True)
    print(f"Loaded {len(df)} properties.\n")

    p10 = df["price_per_m2"].quantile(0.10)
    p90 = df["price_per_m2"].quantile(0.90)
    print(f"Price thresholds — investicija ≤ {p10:.0f} €/m²  |  luksuz ≥ {p90:.0f} €/m²\n")

    # ── Source B ────────────────────────────────────────────────────────────────
    print("── Source B: structural tags...")
    source_b = df.apply(lambda r: get_structural_tags(r, p10, p90), axis=1)
    print(f"   Done.\n")

    # ── Source A ────────────────────────────────────────────────────────────────
    print("── Source A: keyword tags...")
    source_a = df.apply(get_keyword_tags, axis=1)
    print(f"   Done.\n")

    # ── Source C-1: geocoding ───────────────────────────────────────────────────
    print("── Source C-1: OSM Nominatim geocoding...")
    geocache = load_json(GEOCACHE_FILE)
    geocache = geocode_all(df["full_location"].tolist(), geocache)
    geocoded_count = sum(1 for v in geocache.values() if v)
    print(f"   Geocoded: {geocoded_count}/{len(df)} properties.\n")

    # ── Source C-2: Overpass ────────────────────────────────────────────────────
    print("── Source C-2: Overpass API POI checks...")
    overpass_cache = load_json(OVERPASS_CACHE)
    source_c_osm = await run_overpass_for_all(df, geocache, overpass_cache)
    print()

    # ── Source C-3: Llama ───────────────────────────────────────────────────────
    print("── Source C-3: Llama location inference...")
    llama_cache = load_json(LLAMA_CACHE)
    source_c_llama = await run_llama_for_all(df, llama_cache)
    print()

    # ── Merge all sources ───────────────────────────────────────────────────────
    print("── Merging all sources...")
    df["soft_tags"] = [
        sorted(source_b.iloc[i] | source_a.iloc[i] | source_c_osm[i] | source_c_llama[i])
        for i in range(len(df))
    ]

    # ── Save ────────────────────────────────────────────────────────────────────
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved enriched dataset → {OUTPUT_CSV}")

    # ── Stats ───────────────────────────────────────────────────────────────────
    print("\nTag distribution:")
    all_tags = [tag for tags in df["soft_tags"] for tag in tags]
    for tag, count in Counter(all_tags).most_common():
        print(f"  {tag:15s} {count:5d}  ({count / len(df) * 100:.1f}%)")

    no_tags = df["soft_tags"].apply(len) == 0
    print(f"\nProperties with no tags: {no_tags.sum()} ({no_tags.sum() / len(df) * 100:.1f}%)")

def main():
    asyncio.run(main_async())

if __name__ == "__main__":
    main()
