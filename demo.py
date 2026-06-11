"""
Task 7 Demo — Follow-up query refinement.

Shows: a previous parsed query + a refinement message → updated ParsedQuery.

Example:
  previous:    {city: "Sarajevo", property_type: "kuca", max_price: 130000}
  refinement:  "od tih, neka ima i 2 sobe"
  result:      same as previous but with min_rooms=2 added
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.nlp import is_refinement, refine_query, _REFINEMENT_RE

# The previous query result (as if returned from parse_query in a prior turn)
PREVIOUS_PARSED = {
    "city": "Sarajevo",
    "property_type": "kuca",
    "max_price": 130000,
    "min_area_m2": None,
    "max_area_m2": None,
    "min_rooms": None,
    "max_rooms": None,
    "is_new_construction": None,
    "soft_keywords": [],
}

# Test refinement messages
REFINEMENTS = [
    ("od tih, neka ima i 2 sobe", True),
    ("ali neka ima parking", True),
    ("max 110000 eura", True),
    ("samo mirno i blizu prirode", True),
    # Non-refinements (fresh queries):
    ("Tražim stan u Mostaru do 80000 eura", False),
    ("House near the sea", False),
]


async def main():
    print("Task 7 — Follow-up query refinement\n")
    print("Previous parsed query:")
    for k, v in PREVIOUS_PARSED.items():
        if v is not None and v != [] and v != "":
            print(f"  {k}: {v}")
    print()

    # Test is_refinement detection
    print("Refinement detection (is_refinement):")
    for msg, expected in REFINEMENTS:
        detected = is_refinement(msg, has_previous=True)
        status = "OK" if detected == expected else "FAIL"
        print(f"  [{status}] '{msg}' → detected={detected}, expected={expected}")
    print()

    # Run the main demo: refine with "od tih, neka ima i 2 sobe"
    refinement = "od tih, neka ima i 2 sobe"
    print(f"Refinement: '{refinement}'")
    print("Running refine_query (may call Llama if available)...\n")

    updated = await refine_query(refinement, PREVIOUS_PARSED)

    print("Updated ParsedQuery:")
    for field, value in updated.model_dump().items():
        prev_val = PREVIOUS_PARSED.get(field)
        changed = " <-- CHANGED" if value != prev_val else ""
        print(f"  {field}: {value}{changed}")

    print()

    # Second example: add a price change
    refinement2 = "ali max 110000 eura"
    print(f"Refinement: '{refinement2}'")
    updated2 = await refine_query(refinement2, PREVIOUS_PARSED)
    print("Updated ParsedQuery:")
    for field, value in updated2.model_dump().items():
        prev_val = PREVIOUS_PARSED.get(field)
        changed = " <-- CHANGED" if value != prev_val else ""
        if value is not None or prev_val is not None:
            print(f"  {field}: {value}{changed}")


if __name__ == "__main__":
    asyncio.run(main())
