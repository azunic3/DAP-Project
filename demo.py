"""
Task 6 Demo — Property summarization (extractive).

Calls extractive_summary on sample property descriptions and prints results.
No Llama required for the extractive approach.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.nlp import extractive_summary, detect_language

SAMPLE_DESCRIPTIONS = [
    (
        "Bosanski",
        """Prodaje se lijep stan u centru Sarajeva, u ulici Titova. Stan se nalazi na 3. spratu
        zgrade iz 1980. godine. Ima 65 kvadratnih metara stambenog prostora, 2 spavaće sobe,
        dnevni boravak sa kuhinjom i kupatilo. Stan je potpuno renoviran — nova stolarija,
        novi parket, nova kupaonica. Centralno grijanje, lift u zgradi. Blizina pijace,
        prodavnica i javnog prijevoza. Idealan za porodicu ili kao investicija za iznajmljivanje.
        Cijena: 115.000 EUR. Kontakt: 061 123 456."""
    ),
    (
        "English",
        """Spacious family house for sale in the quiet residential area of Ilidža, Sarajevo.
        The property offers 180 sqm of living space spread across two floors.
        Ground floor: large living room, modern kitchen, guest bathroom.
        First floor: 3 bedrooms, master bathroom with bathtub and shower.
        The house has a garden of approximately 400 sqm, garage for 2 cars, and a basement.
        Built in 2015, excellent condition, energy-efficient heating system.
        5 minutes drive to Ilidža spa and thermal springs. Schools and kindergartens nearby.
        Price: 220,000 EUR. Contact: +387 61 999 888."""
    ),
    (
        "Kratak opis",
        "Stan 55m2, 2 sobe, parking, Grbavica, Sarajevo. Odlična lokacija, blizina centra."
    ),
]


def main():
    print("Task 6 — Extractive property summarization\n")
    print("Algorithm: word-frequency scoring, top-2 sentences, no Llama required.\n")
    print("=" * 70)

    for label, description in SAMPLE_DESCRIPTIONS:
        lang = detect_language(description)
        summary = extractive_summary(description, num_sentences=2)
        print(f"\n[{label}] (language: {lang})")
        print(f"Original ({len(description)} chars):")
        preview = description.strip().replace("\n", " ")[:150]
        print(f"  {preview}...")
        print(f"\nExtractive summary:")
        print(f"  {summary}")
        print("-" * 70)

    print("\nDone. For Llama abstractive summaries, run generate_summaries() with Ollama running.")


if __name__ == "__main__":
    main()
