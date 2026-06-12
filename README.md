# NLP sistem za pametnu preporuku nekretnina

Inteligentni chatbot koji prima upit na prirodnom jeziku (bosanski ili engleski) i vraća 9 rangiranih preporuka nekretnina s objašnjenjima iz baze od ~3.400 oglasa sa Realitica.com.

## Struktura projekta

```
backend/
  main.py       — FastAPI endpoint, orchestracija
  nlp.py        — LLM funkcije (parse, rank, summarize, refine)
  scoring.py    — hard filter, scoring, market analysis
  models.py     — Pydantic modeli

enrich_properties.py  — preprocessing: dodaje soft tagove u CSV
scrape_realitica.py   — web scraper (Beautiful Soup)
enriched_properties.csv — baza nekretnina s tagovima
```

## Instalacija

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Pokretanje

### Sa lokalnim Llama modelom (Ollama)

```bash
ollama pull llama3.1:8b
ollama serve
uvicorn backend.main:app --reload --port 8000
```

### Sa Groq API (brže, ne treba lokalni GPU)

```bash
export LLM_BACKEND=groq
export GROQ_API_KEY=your_key_here
uvicorn backend.main:app --reload --port 8000
```

## NLP taskovi

| Branch | Task | Autorica |
|--------|------|----------|
| `task-1-hard-uslovi-amina` | Ekstrakcija hard uslova (regex + Llama) | Amina Hromić |
| `task-2-soft-uslovi-nerma` | Ekstrakcija soft tagova (keyword + Llama) | Nerma Kadrić |
| `task-3-language-detection` | Dvojezična obrada BHS/EN | Adna Herak |
| `task-4-scoring-azra` | Hard filter + deterministic scoring | Azra Žunić |
| `task-5-recommender-adna` | Recommender sistem s objašnjenjima | Adna Herak |
| `task-6-summarization-nadina` | Sumarizacija opisa nekretnina | Nadina Miralem |
| `task-7-refinement-nadina` | Refinement (follow-up) upiti | Nadina Miralem |

## Scraper

```bash
python3 scrape_realitica.py --db realitica.db
python3 db_export.py
python3 enrich_properties.py
```

## Čišćenje i preprocessing podataka

Notebook s detaljnim preprocessing koracima dostupan na:
https://drive.google.com/drive/folders/1KqZykSFZ5G2q1r1OBJqLOCQd8pHe4SuT

## Frontend

Dostupan na: https://github.com/aherak2/dap_ui
