# Realitica Scraper

This repository contains a Python scraper for Realitica listings in Bosna i Hercegovina.

## Files

- `scrape_realitica.py` - scrapes search pages and detail pages using `parsel`, then saves listings to a local SQLite database.
- `requirements.txt` - Python dependencies.

## Install

```bash
python3 -m pip install -r requirements.txt
```

## Run

```bash
python3 scrape_realitica.py --db realitica.db
```

Additional options:

- `--start-page 0` - start from first search page (default)
- `--max-pages N` - stop after `N` search pages
- `--delay 1.0` - wait between page fetches
- `--workers x` - number of worker threads for detail page scraping, would keep to 1 so not blocked
- `--resume` - skip listings that already exist in the database
- `--verbose` - enable debug logging

## Output

The script stores scraped data in `realitica.db` with two tables:

- `properties`
- `property_images`

It saves listing metadata, description, parsed fields, and image URLs for each scraped property.

To see it 

```bash

sqlite3 realitica.db
.tables
SELECT COUNT(*) FROM properties;
SELECT * FROM properties LIMIT x;
```
To export to csv:
```bash
sqlite3 -header -csv realitica.db \
  "SELECT * FROM properties;" \
  > properties.csv

  sqlite3 -header -csv realitica.db \
  "SELECT * ORDER BY listing_id, position;" \
  > property_images.csv

```

