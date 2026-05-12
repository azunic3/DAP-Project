#!/usr/bin/env python3
import argparse
import html as html_lib
import json
import logging
import random
import re
import sqlite3
import time
from datetime import datetime, timezone
from math import ceil
from urllib.parse import urljoin
import concurrent.futures

import requests
from requests.adapters import HTTPAdapter
from parsel import Selector

BASE_URL = 'https://www.realitica.com'
SEARCH_URL = ('https://www.realitica.com/index.php?for=Prodaja&'
              'pState=Bosna+i+Hercegovina&type%5B%5D=&price-min=&price-max=&'
              'since-day=p-anytime&qob=p-default&qry=&lng=hr&cur_page={page}')

USER_AGENTS = [
    'Mozilla/5.0 (Macintosh; Intel Mac OS X 13_6) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/16.6 Safari/605.1.15',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:125.0) Gecko/20100101 Firefox/125.0',
    'Mozilla/5.0 (Macintosh; Intel Mac OS X 14_4_1) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36',
    'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Macintosh; Intel Mac OS X 14.4; rv:124.0) Gecko/20100101 Firefox/124.0',
]

BASE_HEADERS = {
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
    'Accept-Encoding': 'gzip, deflate, br',
    'Accept-Language': 'hr-HR,hr;q=0.9,en-US;q=0.8,en;q=0.7',
    'Connection': 'keep-alive',
    'Upgrade-Insecure-Requests': '1',
    'Sec-Fetch-Site': 'same-origin',
    'Sec-Fetch-Mode': 'navigate',
    'Sec-Fetch-User': '?1',
    'Sec-Fetch-Dest': 'document',
}

PAGE_SIZE = 25


def init_db(db_path):
    conn = sqlite3.connect(db_path)
    conn.execute('PRAGMA foreign_keys = ON')
    conn.execute(
        '''
        CREATE TABLE IF NOT EXISTS properties (
            id INTEGER PRIMARY KEY,
            listing_id TEXT UNIQUE,
            listing_url TEXT,
            title TEXT,
            seller_info TEXT,
            price TEXT,
            price_amount REAL,
            price_currency TEXT,
            location TEXT,
            region TEXT,
            address TEXT,
            property_type TEXT,
            energy_class TEXT,
            build_year TEXT,
            area TEXT,
            rooms TEXT,
            bedrooms TEXT,
            bathrooms TEXT,
            parking_spots TEXT,
            is_new_construction INTEGER,
            description TEXT,
            summary_text TEXT,
            details_json TEXT,
            thumbnail_url TEXT,
            scraped_at TEXT
        )'''
    )
    for col, typedef in [
        ('bedrooms', 'TEXT'),
        ('bathrooms', 'TEXT'),
        ('parking_spots', 'TEXT'),
        ('is_new_construction', 'INTEGER'),
    ]:
        try:
            conn.execute(f'ALTER TABLE properties ADD COLUMN {col} {typedef}')
        except sqlite3.OperationalError:
            pass
    conn.execute(
        '''
        CREATE TABLE IF NOT EXISTS property_images (
            id INTEGER PRIMARY KEY,
            listing_id TEXT,
            image_url TEXT,
            position INTEGER,
            FOREIGN KEY(listing_id) REFERENCES properties(listing_id)
        )'''
    )
    conn.commit()
    return conn


def get_session():
    session = requests.Session()
    session.headers.update(BASE_HEADERS)
    adapter = HTTPAdapter(pool_connections=8, pool_maxsize=8)
    session.mount('https://', adapter)
    session.mount('http://', adapter)
    # Warm up: visit homepage to acquire cookies like a real browser
    try:
        session.headers['User-Agent'] = random.choice(USER_AGENTS)
        session.headers['Referer'] = BASE_URL
        session.get(BASE_URL, timeout=25)
        time.sleep(random.uniform(1.5, 3.5))
    except Exception:
        pass
    return session


def get_html(session, url, retries=5, delay=1.5, referer=None):
    for attempt in range(1, retries + 1):
        # Per-request headers avoid mutating shared session state across threads
        req_headers = {'User-Agent': random.choice(USER_AGENTS)}
        if referer:
            req_headers['Referer'] = referer
        try:
            response = session.get(url, timeout=25, allow_redirects=True, headers=req_headers)
            if response.status_code == 200:
                return response.text
            logging.warning('HTTP %s for %s', response.status_code, url)
            if response.status_code in (429, 503):
                time.sleep(random.uniform(15, 30) * attempt)
                continue
        except requests.RequestException as exc:
            logging.warning('Request failed (%s): %s', attempt, exc)
        if attempt < retries:
            time.sleep(random.uniform(delay, delay * 2.5) * attempt)
    raise RuntimeError(f'Unable to download page after {retries} attempts: {url}')


def clean_text(fragment):
    if fragment is None:
        return ''
    text = re.sub(r'<br\s*/?>', '\n', fragment, flags=re.IGNORECASE)
    text = re.sub(r'<[^>]+>', '', text)
    text = html_lib.unescape(text)
    text = text.replace('\r', ' ')
    text = re.sub(r'\n[ \t\n]+', '\n', text)
    text = re.sub(r'[ \t]{2,}', ' ', text)
    return text.strip()


def extract_listing_id(url):
    match = re.search(r'/listing/(\d+)', url)
    return match.group(1) if match else None


def find_listing_links(html):
    selector = Selector(text=html)
    listings = []
    seen = set()
    for thumb_link in selector.css('div.thumb_div a[href*="/listing/"]'):
        href = thumb_link.attrib.get('href')
        if not href:
            continue
        url = href if href.startswith('http') else urljoin(BASE_URL, href)
        listing_id = extract_listing_id(url)
        if not listing_id or listing_id in seen:
            continue
        seen.add(listing_id)
        thumbnail_url = thumb_link.css('img::attr(src)').get()
        summary_text = ' '.join(
            thumb_link.xpath('../following-sibling::div[1]//text()').getall()
        ).strip()
        listings.append({
            'listing_id': listing_id,
            'listing_url': url,
            'thumbnail_url': thumbnail_url,
            'summary_text': summary_text,
        })
    return listings


def parse_detail_fields(html):
    fields = {}
    for match in re.finditer(
        r'<strong>\s*([^<:]+?)\s*</strong>\s*:?(.*?)(?=<strong>|<div\s+id="aboutAuthor"|<div\s+style=|<script|$)',
        html,
        re.S | re.I,
    ):
        label = clean_text(match.group(1)).rstrip(':')
        if not label or label.lower() == 'opis':
            continue
        value = clean_text(match.group(2))
        if label and (value or label not in fields):
            fields[label] = value
    return fields


def parse_description(html):
    match = re.search(
        r'<strong>\s*Opis\s*</strong>\s*:?\s*(.*?)(?:<div\s+id="aboutAuthor"|<div\s+style=|<script|$)',
        html,
        re.S | re.I,
    )
    if not match:
        return ''
    return clean_text(match.group(1))


def parse_listing_detail(html, summary_text=''):
    selector = Selector(text=html)
    title = selector.css('h2::text').get(default='').strip()
    listing_body_html = selector.css('#listing_body').get() or html
    fields = parse_detail_fields(listing_body_html)
    description = parse_description(listing_body_html)
    if not description:
        description = fields.pop('Opis', '') if 'Opis' in fields else ''

    images = []
    for href in selector.css('#rea_blueimp a.fancybox::attr(href)').getall():
        if href:
            images.append(href if href.startswith('http') else urljoin(BASE_URL, href))
    if not images:
        og_image = selector.css('meta[property="og:image"]::attr(content)').get()
        if og_image:
            images.append(og_image)

    # 'Sobe' = total rooms, 'Spavaćih Soba' = bedrooms — site uses both depending on listing type
    rooms = fields.get('Sobe', '') or fields.get('Spavaćih Soba', '')
    bedrooms = fields.get('Spavaćih Soba', '') or fields.get('Sobe', '')
    price_text = fields.get('Cijena', '') or fields.get('Cena', '')
    price_amount, price_currency = parse_price(price_text)
    return {
        'title': title,
        'fields': fields,
        'description': description,
        'images': images,
        'price': price_text,
        'price_amount': price_amount,
        'price_currency': price_currency,
        'location': fields.get('Lokacija', ''),
        'region': fields.get('Područje', ''),
        'address': fields.get('Adresa', ''),
        'property_type': fields.get('Vrsta', ''),
        'energy_class': fields.get('Energetski Razred', ''),
        'build_year': fields.get('Godina Gradnje', ''),
        'area': fields.get('Stambena Površina', ''),
        'rooms': rooms,
        'bedrooms': bedrooms,
        'bathrooms': fields.get('Kupatila', ''),
        'parking_spots': fields.get('Parking Mjesta', ''),
        'is_new_construction': int('Novogradnja' in fields),
    }


def parse_price(price_text):
    if not price_text:
        return None, ''
    cleaned = price_text.replace('\xa0', ' ').strip()
    match = re.search(r'([\d.]+(?:[\d.,]*)?)', cleaned)
    currency_match = re.search(r'([€$A-Z]{1,5})', cleaned)
    amount = None
    if match:
        amount_str = match.group(1).replace('.', '').replace(',', '.')
        try:
            amount = float(amount_str)
        except ValueError:
            amount = None
    currency = currency_match.group(1) if currency_match else ''
    return amount, currency


def fetch_listing_detail(session, item, search_url=None):
    detail_html = get_html(session, item['listing_url'], referer=search_url or BASE_URL)
    parsed = parse_listing_detail(detail_html, summary_text=item['summary_text'])
    return {
        'listing_id': item['listing_id'],
        'listing_url': item['listing_url'],
        'thumbnail_url': item.get('thumbnail_url'),
        'summary_text': item.get('summary_text', ''),
        'title': parsed['title'],
        'price': parsed['price'],
        'price_amount': parsed['price_amount'],
        'price_currency': parsed['price_currency'],
        'location': parsed['location'],
        'region': parsed['region'],
        'address': parsed['address'],
        'property_type': parsed['property_type'],
        'energy_class': parsed['energy_class'],
        'build_year': parsed['build_year'],
        'area': parsed['area'],
        'rooms': parsed['rooms'],
        'bedrooms': parsed['bedrooms'],
        'bathrooms': parsed['bathrooms'],
        'parking_spots': parsed['parking_spots'],
        'is_new_construction': parsed['is_new_construction'],
        'description': parsed['description'],
        'fields': parsed['fields'],
        'images': parsed['images'],
    }


def save_property(conn, listing):
    existing = conn.execute(
        'SELECT id FROM properties WHERE listing_id = ?', (listing['listing_id'],)
    ).fetchone()
    scraped_at = datetime.now(timezone.utc).isoformat()
    if existing:
        conn.execute(
            '''
            UPDATE properties SET
                listing_url = ?, title = ?, seller_info = ?, price = ?,
                price_amount = ?, price_currency = ?, location = ?, region = ?,
                address = ?, property_type = ?, energy_class = ?, build_year = ?,
                area = ?, rooms = ?, bedrooms = ?, bathrooms = ?, parking_spots = ?,
                is_new_construction = ?, description = ?, summary_text = ?,
                details_json = ?, thumbnail_url = ?, scraped_at = ?
            WHERE listing_id = ?
            ''',
            (
                listing['listing_url'],
                listing['title'],
                listing.get('seller_info', ''),
                listing['price'],
                listing['price_amount'],
                listing['price_currency'],
                listing['location'],
                listing['region'],
                listing['address'],
                listing['property_type'],
                listing['energy_class'],
                listing['build_year'],
                listing['area'],
                listing['rooms'],
                listing.get('bedrooms', ''),
                listing.get('bathrooms', ''),
                listing.get('parking_spots', ''),
                listing.get('is_new_construction', 0),
                listing['description'],
                listing.get('summary_text', ''),
                json.dumps(listing['fields'], ensure_ascii=False),
                listing.get('thumbnail_url', ''),
                scraped_at,
                listing['listing_id'],
            ),
        )
    else:
        conn.execute(
            '''
            INSERT INTO properties (
                listing_id, listing_url, title, seller_info, price,
                price_amount, price_currency, location, region, address,
                property_type, energy_class, build_year, area, rooms,
                bedrooms, bathrooms, parking_spots, is_new_construction,
                description, summary_text, details_json, thumbnail_url,
                scraped_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''',
            (
                listing['listing_id'],
                listing['listing_url'],
                listing['title'],
                listing.get('seller_info', ''),
                listing['price'],
                listing['price_amount'],
                listing['price_currency'],
                listing['location'],
                listing['region'],
                listing['address'],
                listing['property_type'],
                listing['energy_class'],
                listing['build_year'],
                listing['area'],
                listing['rooms'],
                listing.get('bedrooms', ''),
                listing.get('bathrooms', ''),
                listing.get('parking_spots', ''),
                listing.get('is_new_construction', 0),
                listing['description'],
                listing.get('summary_text', ''),
                json.dumps(listing['fields'], ensure_ascii=False),
                listing.get('thumbnail_url', ''),
                scraped_at,
            ),
        )
    conn.commit()
    conn.execute('DELETE FROM property_images WHERE listing_id = ?', (listing['listing_id'],))
    for position, image_url in enumerate(listing['images'], start=1):
        conn.execute(
            'INSERT INTO property_images (listing_id, image_url, position) VALUES (?, ?, ?)',
            (listing['listing_id'], image_url, position),
        )
    conn.commit()


def page_total_count(html):
    match = re.search(r'od ukupno[^<]*<strong>([\d\.]+)</strong>', html)
    if match:
        return int(match.group(1).replace('.', '').strip())
    return None


def parse_rooms_from_summary(summary_text):
    if not summary_text:
        return ''
    match = re.search(r'(\d+)\s*sobe?', summary_text, re.I)
    if match:
        return match.group(1)
    return ''


def scrape_pages(conn, session, start_page=0, max_pages=None, delay=1.0, resume=False, max_workers=4):
    page = start_page
    total_pages = None
    while True:
        url = SEARCH_URL.format(page=page)
        logging.info('Fetching search page %s', url)
        html = get_html(session, url)
        if total_pages is None:
            total_count = page_total_count(html)
            if total_count is not None:
                total_pages = max(ceil(total_count / PAGE_SIZE) - 1, 0)
                logging.info('Detected total count %s, total pages %s', total_count, total_pages + 1)
        listings = find_listing_links(html)
        if not listings:
            logging.info('No listings found on page %s, stopping.', page)
            break
        logging.info('Found %s listing links on page %s', len(listings), page)

        tasks = []
        for item in listings:
            listing_id = item['listing_id']
            if resume:
                existing = conn.execute('SELECT 1 FROM properties WHERE listing_id = ?', (listing_id,)).fetchone()
                if existing:
                    logging.info('Skipping already scraped listing %s', listing_id)
                    continue
            tasks.append(item)

        if tasks:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_item = {}
                for item in tasks:
                    time.sleep(random.uniform(0.3, 1.2))
                    future_to_item[executor.submit(fetch_listing_detail, session, item, url)] = item
                for future in concurrent.futures.as_completed(future_to_item):
                    item = future_to_item[future]
                    try:
                        listing_data = future.result()
                        if listing_data:
                            listing_data['rooms'] = listing_data['rooms'] or parse_rooms_from_summary(item.get('summary_text', ''))
                            save_property(conn, listing_data)
                            logging.info('Saved listing %s', listing_data['listing_id'])
                    except Exception as exc:
                        logging.exception('Failed to scrape detail for listing %s: %s', item['listing_id'], exc)
        else:
            logging.info('No new listings to scrape on page %s', page)

        page += 1
        if max_pages is not None and page > start_page + max_pages - 1:
            logging.info('Reached max pages limit: %s', max_pages)
            break
        if total_pages is not None and page > total_pages:
            logging.info('Reached last page %s', total_pages)
            break
        if page > 1000:
            logging.warning('Stopping after 1000 pages as a safety limit.')
            break
        time.sleep(random.uniform(delay, delay * 2.0))


def main():
    parser = argparse.ArgumentParser(description='Scrape Realitica Bosna i Hercegovina listings.')
    parser.add_argument('--db', default='realitica.db', help='SQLite database file path')
    parser.add_argument('--start-page', type=int, default=0, help='First page index to scrape')
    parser.add_argument('--max-pages', type=int, default=None, help='Maximum number of search pages to scrape')
    parser.add_argument('--delay', type=float, default=1.0, help='Delay in seconds between page fetches')
    parser.add_argument('--workers', type=int, default=4, help='Number of worker threads for detail page scraping')
    parser.add_argument('--resume', action='store_true', help='Skip listings that are already in the database')
    parser.add_argument('--verbose', action='store_true', help='Enable debug logging')
    args = parser.parse_args()

    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(format='%(asctime)s %(levelname)s %(message)s', level=log_level)

    conn = init_db(args.db)
    session = get_session()
    scrape_pages(
        conn,
        session,
        start_page=args.start_page,
        max_pages=args.max_pages,
        delay=args.delay,
        resume=args.resume,
        max_workers=args.workers,
    )
    conn.close()


if __name__ == '__main__':
    main()
