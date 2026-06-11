"""
Task 4 Demo — Hard filter + deterministic scoring.

Loads cleaned_properties_full.csv, creates a sample ParsedQuery,
runs hard_filter and prints how many candidates remain + top 3 by price.
"""
import os
import sys

import pandas as pd

# Allow running from root: python demo.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.models import ParsedQuery
from backend.scoring import hard_filter, compute_hard_score, compute_soft_score, analyze_budget_fit

CSV_PATH = os.path.join(os.path.dirname(__file__), "cleaned_properties_full.csv")


def main():
    print("Task 4 — Hard filter + deterministic scoring\n")

    if not os.path.exists(CSV_PATH):
        print(f"ERROR: Dataset not found at {CSV_PATH}")
        print("Please place cleaned_properties_full.csv in the project root.")
        return

    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {len(df)} properties from dataset.\n")

    # Sample query: stan u Sarajevu do 120.000 EUR, min 60m2, 2 sobe
    q = ParsedQuery(
        city="Sarajevo",
        property_type="stan",
        max_price=120_000,
        min_area_m2=60.0,
        min_rooms=2.0,
        soft_keywords=["mirno", "priroda"],
    )
    print(f"Query: city={q.city}, type={q.property_type}, max_price={q.max_price} EUR, "
          f"min_area={q.min_area_m2}m2, min_rooms={q.min_rooms}")
    print()

    # Run hard filter
    candidates = hard_filter(df, q)
    print(f"After hard_filter: {len(candidates)} candidates remain (from {len(df)} total).\n")

    if candidates.empty:
        print("No candidates found — try relaxing criteria.")
        return

    # Build candidate dicts for scoring
    cand_dicts = []
    for _, row in candidates.iterrows():
        d = {
            "id":       int(row["id"]) if pd.notna(row.get("id")) else 0,
            "title":    str(row.get("title", "N/A")),
            "city":     str(row.get("city_or_municipality", "")),
            "price":    float(row["price_amount_clean"]) if pd.notna(row.get("price_amount_clean")) else None,
            "area":     float(row["area_m2"])            if pd.notna(row.get("area_m2"))            else None,
            "rooms":    float(row["rooms_clean"])        if pd.notna(row.get("rooms_clean"))        else None,
            "soft_tags": [],
        }
        d["hard_score"] = compute_hard_score(d, q)
        d["soft_score"] = compute_soft_score(d, q)
        d["total_score"] = round(0.6 * d["hard_score"] + 0.4 * d["soft_score"], 1)
        cand_dicts.append(d)

    # Sort by price (ascending) and show top 3
    by_price = sorted([c for c in cand_dicts if c.get("price")], key=lambda x: x["price"])
    top3 = by_price[:3]

    print("Top 3 candidates by price (lowest first):")
    for i, c in enumerate(top3, 1):
        print(f"  {i}. ID={c['id']} | {c['city']} | {int(c['price']):,} EUR | "
              f"{int(c['area'] or 0)}m2 | {c.get('rooms', '?')} sobe | "
              f"hard={c['hard_score']:.0f} soft={c['soft_score']:.0f} total={c['total_score']:.0f}".replace(",", "."))

    # Market context
    market = analyze_budget_fit(df, q)
    print(f"\nMarket context for {q.city}:")
    print(f"  Listings:      {market.city_listing_count}")
    if market.city_median_price:
        print(f"  Median price:  {int(market.city_median_price):,} EUR".replace(",", "."))
    if market.city_p25_price:
        print(f"  25th pct:      {int(market.city_p25_price):,} EUR".replace(",", "."))
    print(f"  Budget too low: {market.budget_too_low}")
    print(f"  Budget very low: {market.budget_very_low}")
    if market.affordable_cities:
        print(f"  Affordable alternatives: {[c for c, _, _ in market.affordable_cities]}")


if __name__ == "__main__":
    main()
