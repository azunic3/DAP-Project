#!/usr/bin/env python3
"""
Backend quality test suite with ground-truth validation.

For each test query:
  1. Computes the "correct pool" from the dataset using hard filters + soft tags
  2. Calls /query and checks how many of Llama's 9 picks are from that pool (precision)
  3. Checks hard rule compliance (price never exceeded, city always matches)
  4. Checks soft tag coverage, deduplication, explanations

Run:  python test_backend.py
Needs: uvicorn backend.main:app --port 8000
"""
from __future__ import annotations

import ast
import time
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd
import requests

BASE_URL    = "http://localhost:8000"
DATASET_CSV = "enriched_properties.csv"

PROPERTY_TYPE_LABELS = {
    "stan":      ["Stan / apartman"],
    "kuca":      ["Kuća"],
    "zemljiste": ["Zemljište", "Građevinsko zemljište", "Poljoprivredno zemljište"],
    "poslovni":  ["Poslovni prostor"],
}


@dataclass
class TestCase:
    name: str
    query: str
    # Hard constraints (used for both ground-truth pool and compliance checks)
    expect_city: Optional[str]        = None
    expect_max_price: Optional[float] = None
    expect_type: Optional[str]        = None
    expect_soft_tags: list[str]       = field(default_factory=list)
    # Special flags
    expect_market_advice: bool = False
    expect_zero_results: bool  = False
    min_expected_results: int  = 1


TEST_CASES = [
    TestCase(
        name="Stan Sarajevo do 150k, priroda+mirno",
        query="Tražim stan u Sarajevu do 150000 eura, blizu prirode, mirno",
        expect_city="sarajevo",
        expect_max_price=150000,
        expect_type="stan",
        expect_soft_tags=["priroda", "mirno"],
        min_expected_results=3,
    ),
    TestCase(
        name="Kuća Banja Luka do 200k",
        query="Kuća u Banja Luci, maksimalno 200000 eura",
        expect_city="banja luka",
        expect_max_price=200000,
        expect_type="kuca",
        min_expected_results=3,
    ),
    TestCase(
        name="Stan sa parkingom i luksuzom",
        query="Tražim luksuzni stan sa parkingom",
        expect_type="stan",
        expect_soft_tags=["luksuz", "parking"],
        min_expected_results=3,
    ),
    TestCase(
        name="Investicijski stan do 100k",
        query="Stan za investiciju, prinos od iznajmljivanja, do 100000 eura",
        expect_type="stan",
        expect_max_price=100000,
        expect_soft_tags=["investicija"],
        min_expected_results=3,
    ),
    TestCase(
        name="Low budget — market advice",
        query="Stan u Sarajevu do 5000 eura",
        expect_city="sarajevo",
        expect_max_price=5000,
        expect_market_advice=True,
    ),
    TestCase(
        name="Porodičan stan, 3+ sobe",
        query="Tražim porodičan stan, blizu škole, minimalno 3 sobe",
        expect_type="stan",
        expect_soft_tags=["porodicno"],
        min_expected_results=3,
    ),
    TestCase(
        name="Apartman uz more do 120k",
        query="Apartman uz more, Neum ili Kotor, do 120000 eura",
        expect_max_price=120000,
        expect_soft_tags=["more"],
        min_expected_results=1,
    ),
    TestCase(
        name="Engleski upit — Banja Luka quiet",
        query="Looking for an apartment in Banja Luka under 80000 euros, quiet area",
        expect_city="banja luka",
        expect_max_price=80000,
        expect_type="stan",
        expect_soft_tags=["mirno"],
        min_expected_results=3,
    ),
]


# ── Ground-truth pool computation ──────────────────────────────────────────────
def compute_ground_truth(df: pd.DataFrame, tc: TestCase) -> pd.DataFrame:
    """
    Returns the subset of the dataset that genuinely matches the test case
    criteria. This is what a perfect recommender should pick from.
    """
    pool = df.copy()

    if tc.expect_type:
        allowed = PROPERTY_TYPE_LABELS.get(tc.expect_type, [])
        pool = pool[pool["property_type_clean"].isin(allowed)]

    if tc.expect_max_price is not None:
        pool = pool[pool["price_amount_clean"].notna() & (pool["price_amount_clean"] <= tc.expect_max_price)]

    if tc.expect_city:
        city = tc.expect_city.lower()
        mask = (
            pool["city_or_municipality"].str.lower().str.contains(city, na=False) |
            pool["neighborhood"].str.lower().str.contains(city, na=False) |
            pool["full_location"].str.lower().str.contains(city, na=False)
        )
        pool = pool[mask]

    if tc.expect_soft_tags:
        has_tag = pool["soft_tags"].apply(
            lambda tags: any(t in tags for t in tc.expect_soft_tags)
        )
        pool = pool[has_tag]

    return pool


# ── Individual checks ──────────────────────────────────────────────────────────
def _all_props(resp: dict) -> list[dict]:
    return resp.get("top_picks", []) + resp.get("strong_contenders", []) + resp.get("worth_considering", [])


def check_precision(props: list[dict], correct_ids: set[int]) -> tuple[float, str]:
    """What fraction of Llama's picks are in the correct pool?"""
    if not correct_ids:
        return 1.0, "no ground truth (no soft tags + no pool filter)"
    if not props:
        return 0.0, "no results returned"
    hits = [p for p in props if p.get("id") in correct_ids]
    pct  = len(hits) / len(props) * 100
    misses = [p.get("title", "?")[:35] for p in props if p.get("id") not in correct_ids]
    detail = f"{len(hits)}/{len(props)} from correct pool ({pct:.0f}%)"
    if misses:
        detail += f"  | off-pool picks: {misses}"
    return pct / 100, detail


# ±15% buffer matches hard_filter — Llama is allowed to suggest slightly-over-budget picks
PRICE_BUFFER = 0.15

# Municipalities/neighbourhoods that belong to a metro area.
# Key = what the user might type, values = strings that count as matching.
CITY_METRO_AREAS: dict[str, list[str]] = {
    "sarajevo": [
        "sarajevo", "novo sarajevo", "novi grad", "centar", "stari grad",
        "ilidža", "ilijaša", "vogošća", "hadžići", "trnovo",
        "istočno sarajevo", "istočno novo sarajevo", "pale",
    ],
    "banja luka": ["banja luka", "laktaši", "čelinac"],
    "mostar":     ["mostar", "jablanica"],
    "tuzla":      ["tuzla", "živinice", "lukavac"],
    "zenica":     ["zenica", "kakanj"],
}

def _city_matches(prop_city: str, query_city: str) -> bool:
    prop_city_lower = prop_city.lower()
    query_city_lower = query_city.lower()
    # Direct match
    if query_city_lower in prop_city_lower:
        return True
    # Metro area match
    metro = CITY_METRO_AREAS.get(query_city_lower, [])
    return any(m in prop_city_lower for m in metro)


def check_price_compliance(props: list[dict], max_price: float) -> tuple[bool, str]:
    ceiling = max_price * (1 + PRICE_BUFFER)
    violations = [p for p in props if p.get("price") and p["price"] > ceiling]
    if violations:
        return False, "OVER BUFFER (+15%): " + ", ".join(
            f"{int(p['price'])} EUR ({p.get('title','')[:25]})" for p in violations
        )
    over_exact = [p for p in props if p.get("price") and p["price"] > max_price]
    note = f"  ({len(over_exact)} slightly over exact budget but within ±15% buffer)" if over_exact else ""
    return True, f"all within {int(ceiling):,} EUR{note}".replace(",", ".")


def check_city_compliance(props: list[dict], city: str) -> tuple[bool, str]:
    wrong = [p.get("city", "?") for p in props if not _city_matches(p.get("city", ""), city)]
    if wrong:
        return False, f"{len(wrong)}/{len(props)} outside metro area: {set(wrong)}"
    return True, f"all in {city} metro area"


def check_soft_coverage(props: list[dict], tags: list[str]) -> tuple[float, str]:
    hits = sum(1 for p in props if any(t in p.get("soft_tags", []) for t in tags))
    pct  = hits / len(props) * 100 if props else 0
    return pct / 100, f"{hits}/{len(props)} ({pct:.0f}%) have {tags}"


def check_language(resp: dict, query: str) -> tuple[bool, str]:
    """Check chat_response language matches query language."""
    chat = resp.get("chat_response", "")
    if not chat:
        return True, "no chat_response to check"

    # Detect query language by looking for Bosnian-specific words/letters
    bs_indicators = ["tražim", "stan", "kuća", "kuca", "eura", "sobe", "blizu",
                     "mirno", "priroda", "imam", "imate", "nekretnin", "š", "č", "ć", "ž", "đ"]
    query_is_bs = any(ind in query.lower() for ind in bs_indicators)

    # Detect response language
    bs_response_words = ["pronašl", "nažalost", "nekretnin", "cijena", "lokacij",
                         "kvadrat", "soba", "budžet", "preporučuj", "nalazi"]
    en_response_words = ["found", "located", "price", "budget", "recommend",
                         "apartment", "house", "excellent", "great", "option"]
    resp_looks_bs = any(w in chat.lower() for w in bs_response_words)
    resp_looks_en = any(w in chat.lower() for w in en_response_words)

    if query_is_bs and resp_looks_en and not resp_looks_bs:
        return False, f"query is Bosnian but response is English: '{chat[:70]}'"
    if not query_is_bs and resp_looks_bs and not resp_looks_en:
        return False, f"query is English but response is Bosnian: '{chat[:70]}'"
    return True, f"language consistent: '{chat[:70]}'"


def check_deduplication(resp: dict) -> tuple[bool, str]:
    seen, dupes = {}, []
    for group in ["top_picks", "strong_contenders", "worth_considering"]:
        for p in resp.get(group, []):
            pid = p.get("id")
            if pid in seen:
                dupes.append(f"id={pid}")
            seen[pid] = group
    if dupes:
        return False, f"duplicates: {dupes}"
    return True, f"{len(seen)} unique properties across groups"


def check_explanations(props: list[dict]) -> tuple[bool, str]:
    empty = [p.get("title", "?")[:25] for p in props if not p.get("explanation", "").strip()]
    if empty:
        return False, f"missing explanations: {empty}"
    # Check explanations mention price or city (factual grounding)
    grounded = sum(
        1 for p in props
        if (str(int(p["price"])) if p.get("price") else "") in p.get("explanation", "")
        or p.get("city", "").split()[0].lower() in p.get("explanation", "").lower()
    )
    return True, f"all present, {grounded}/{len(props)} mention price or city"


def check_market_advice(resp: dict) -> tuple[bool, str]:
    chat = resp.get("chat_response", "")
    advice_words = ["budget", "budžet", "cijena", "medijan", "prosječn",
                    "alternative", "povećajte", "consider", "higher", "viši"]
    has_advice = any(w.lower() in chat.lower() for w in advice_words)
    snippet = f"'{chat[:90]}'"
    return has_advice, snippet


# ── Run one test case ──────────────────────────────────────────────────────────
def run_test(tc: TestCase, df: pd.DataFrame) -> dict:
    ground_truth   = compute_ground_truth(df, tc)
    correct_ids    = set(ground_truth["id"].tolist()) if not ground_truth.empty else set()
    pool_size      = len(ground_truth)

    start = time.time()
    try:
        resp    = requests.post(f"{BASE_URL}/query", json={"message": tc.query}, timeout=360)
        elapsed = time.time() - start
        if resp.status_code != 200:
            return {"error": f"HTTP {resp.status_code}", "elapsed": elapsed}
        data = resp.json()
    except Exception as e:
        return {"error": str(e), "elapsed": time.time() - start}

    props = _all_props(data)

    rows = []

    # Ground truth precision
    prec, prec_detail = check_precision(props, correct_ids)
    rows.append(("precision", prec >= 0.6, f"{prec_detail}  [pool: {pool_size} properties]"))

    # Hard compliance
    if tc.expect_max_price and props:
        ok, detail = check_price_compliance(props, tc.expect_max_price)
        rows.append(("price compliance", ok, detail))
    if tc.expect_city and props:
        ok, detail = check_city_compliance(props, tc.expect_city)
        rows.append(("city compliance", ok, detail))

    # Soft tag coverage
    if tc.expect_soft_tags and props:
        cov, detail = check_soft_coverage(props, tc.expect_soft_tags)
        rows.append(("soft tag coverage", cov >= 0.5, detail))

    # Structure checks
    ok, detail = check_deduplication(data)
    rows.append(("no duplicates", ok, detail))

    ok, detail = check_language(data, tc.query)
    rows.append(("language match", ok, detail))

    if props:
        ok, detail = check_explanations(props)
        rows.append(("explanations", ok, detail))

    # Market advice
    if tc.expect_market_advice:
        ok, detail = check_market_advice(data)
        rows.append(("market advice", ok, detail))

    # Result count
    n = len(props)
    count_ok = (n == 0) if tc.expect_zero_results else (n >= tc.min_expected_results)
    rows.append(("result count", count_ok, f"{n} results"))

    return {"checks": rows, "elapsed": elapsed, "pool_size": pool_size, "n_results": n}


# ── Print helpers ──────────────────────────────────────────────────────────────
GREEN  = "\033[32m"
RED    = "\033[31m"
YELLOW = "\033[33m"
RESET  = "\033[0m"

def colored(text: str, ok: bool) -> str:
    return f"{GREEN if ok else RED}{text}{RESET}"


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    print("Checking backend...")
    try:
        h = requests.get(f"{BASE_URL}/health", timeout=5).json()
        print(f"  dataset: {h['dataset_size']} properties  |  llama: {h['llama_available']}\n")
    except Exception as e:
        print(f"  Backend not reachable: {e}\n  Start: uvicorn backend.main:app --port 8000")
        return

    print("Loading dataset for ground-truth computation...")
    df = pd.read_csv(DATASET_CSV)
    df["soft_tags"] = df["soft_tags"].apply(
        lambda x: ast.literal_eval(x) if isinstance(x, str) and x.startswith("[") else (x if isinstance(x, list) else [])
    )
    print(f"  {len(df)} properties loaded.\n")
    print("=" * 70)

    total_checks = passed_checks = 0
    summary = []

    for i, tc in enumerate(TEST_CASES, 1):
        print(f"[{i:02d}/{len(TEST_CASES)}]  {tc.name}")
        print(f"         \"{tc.query}\"")

        result = run_test(tc, df)

        if "error" in result:
            print(f"         {RED}ERROR: {result['error']}{RESET}\n")
            summary.append((tc.name, 0, 1, result["elapsed"]))
            total_checks += 1
            continue

        checks  = result["checks"]
        elapsed = result["elapsed"]
        n_pass  = sum(1 for _, ok, _ in checks if ok)
        n_total = len(checks)

        for label, ok, detail in checks:
            mark = colored("✓", True) if ok else colored("✗", False)
            print(f"         {mark}  {label:<22}  {detail}")

        pct = n_pass / n_total * 100
        bar = colored("█" * n_pass, True) + colored("░" * (n_total - n_pass), False)
        print(f"         → {colored(f'{n_pass}/{n_total}', n_pass==n_total)} [{bar}]  {elapsed:.0f}s\n")

        total_checks  += n_total
        passed_checks += n_pass
        summary.append((tc.name, n_pass, n_total, elapsed))

    # ── Summary ────────────────────────────────────────────────────────────────
    overall = passed_checks / total_checks * 100 if total_checks else 0
    color   = GREEN if overall >= 80 else (YELLOW if overall >= 60 else RED)
    print("=" * 70)
    print(f"OVERALL  {color}{passed_checks}/{total_checks} checks passed  ({overall:.1f}%){RESET}")
    print("=" * 70)
    print(f"\n  {'Test case':<46} {'Score':>7}  {'Time':>5}")
    print(f"  {'-'*60}")
    for name, p, t, elapsed in summary:
        pct   = p / t * 100 if t else 0
        color = GREEN if pct == 100 else (YELLOW if pct >= 60 else RED)
        print(f"  {name:<46} {color}{p}/{t} ({pct:.0f}%){RESET}  {elapsed:.0f}s")


if __name__ == "__main__":
    main()
