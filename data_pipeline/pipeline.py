import re
import sqlite3
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE_URL = "https://books.toscrape.com/"
# Fixed project-defined baseline rate (1 GBP = 105.50 INR)
GBP_TO_INR_RATE = 105.50
DB_PATH = Path(__file__).resolve().parent / "catalog.db"

RATING_MAP = {
    "One": 1,
    "Two": 2,
    "Three": 3,
    "Four": 4,
    "Five": 5,
}

# Target categories with enough books so total rows >= 60 across >= 3 categories
TARGET_CATEGORIES = ["Default", "Nonfiction", "Sequential Art"]


def get_soup(url: str, session: requests.Session) -> BeautifulSoup:
    response = session.get(url, timeout=15)
    response.raise_for_status()
    response.encoding = "utf-8"
    return BeautifulSoup(response.text, "html.parser")


def discover_category_urls(session: requests.Session) -> dict[str, str]:
    soup = get_soup(BASE_URL, session)
    categories: dict[str, str] = {}
    for link in soup.select("div.side_categories ul li ul li a"):
        name = link.get_text(strip=True)
        href = link.get("href")
        if name and href:
            categories[name] = urljoin(BASE_URL, href)
    return categories


def scrape_category(category_name: str, start_url: str, session: requests.Session) -> list[dict]:
    rows: list[dict] = []
    next_url: str | None = start_url

    while next_url:
        soup = get_soup(next_url, session)
        for article in soup.select("article.product_pod"):
            title_el = article.select_one("h3 a")
            price_el = article.select_one("p.price_color")
            rating_el = article.select_one("p.star-rating")
            avail_el = article.select_one("p.instock.availability")

            title = title_el.get("title", "").strip() if title_el else ""
            raw_price = price_el.get_text(strip=True) if price_el else ""
            rating_classes = rating_el.get("class", []) if rating_el else []
            raw_rating = next(
                (c for c in rating_classes if c != "star-rating"), "")
            raw_availability = avail_el.get_text(
                " ", strip=True) if avail_el else ""

            rows.append(
                {
                    "title": title,
                    "raw_price": raw_price,
                    "star_rating": raw_rating,
                    "raw_availability": raw_availability,
                    "category": category_name,
                }
            )

        next_link = soup.select_one("li.next a")
        if next_link and next_link.get("href"):
            next_url = urljoin(next_url, next_link["href"])
        else:
            next_url = None

    return rows


def parse_price_gbp(raw_price: str) -> float | None:
    if not raw_price:
        return None
    cleaned = re.sub(r"[^\d.]", "", raw_price)
    if not cleaned or cleaned.count(".") > 1:
        return None
    try:
        val = float(cleaned)
        return val if val >= 0 else None
    except ValueError:
        return None


def parse_rating(raw_rating: str) -> int | None:
    if not raw_rating:
        return None
    return RATING_MAP.get(raw_rating.strip().capitalize())


def parse_in_stock(raw_availability: str) -> bool | None:
    if not raw_availability:
        return None
    text = raw_availability.strip().lower()
    if "in stock" in text:
        return True
    if "out of stock" in text:
        return False
    return None


def clean_records(raw_rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(raw_rows)
    if df.empty:
        raise RuntimeError(
            "No books scraped; check network access to books.toscrape.com.")

    df["title"] = df["title"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip()
    df["price_gbp"] = df["raw_price"].apply(parse_price_gbp)
    df["rating"] = df["star_rating"].apply(parse_rating)
    df["in_stock"] = df["raw_availability"].apply(parse_in_stock)

    # Drop rows with missing titles or unparseable availability/category
    before_drop = len(df)
    df = df[df["title"] != ""].copy()
    df = df.dropna(subset=["category", "in_stock"]).copy()

    # Median-impute unparseable numeric fields (price_gbp, rating)
    if df["price_gbp"].isna().any():
        median_price = df["price_gbp"].median()
        df["price_gbp"] = df["price_gbp"].fillna(median_price)

    if df["rating"].isna().any():
        median_rating = int(round(df["rating"].median()))
        df["rating"] = df["rating"].fillna(median_rating)

    df["price_gbp"] = df["price_gbp"].astype(float).round(2)
    df["rating"] = df["rating"].astype(int)
    df["in_stock"] = df["in_stock"].astype(bool)

    # Fixed baseline conversion: 1 GBP = 105.50 INR
    df["price_inr"] = (df["price_gbp"] * GBP_TO_INR_RATE).round(2)

    print(
        f"Cleaned rows: {len(df)} (dropped {before_drop - len(df)} invalid/incomplete rows)")
    return df[["title", "price_gbp", "price_inr", "rating", "in_stock", "category"]]


def init_and_load_sqlite(df: pd.DataFrame, db_path: Path = DB_PATH) -> None:
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        cur = conn.cursor()

        cur.execute(
            """
            CREATE TABLE categories (
                category_id INTEGER PRIMARY KEY,
                category_name TEXT UNIQUE NOT NULL
            );
            """
        )

        cur.execute(
            """
            CREATE TABLE books (
                book_id INTEGER PRIMARY KEY,
                title TEXT NOT NULL,
                price_gbp REAL NOT NULL,
                price_inr REAL NOT NULL,
                rating INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
                in_stock INTEGER NOT NULL CHECK (in_stock IN (0, 1)),
                category_id INTEGER NOT NULL REFERENCES categories(category_id)
            );
            """
        )

        unique_categories = sorted(df["category"].unique())
        cur.executemany(
            "INSERT INTO categories (category_name) VALUES (?);",
            [(c,) for c in unique_categories],
        )

        cur.execute("SELECT category_id, category_name FROM categories;")
        cat_to_id = {name: cid for cid, name in cur.fetchall()}

        book_tuples = [
            (
                row.title,
                float(row.price_gbp),
                float(row.price_inr),
                int(row.rating),
                1 if row.in_stock else 0,
                cat_to_id[row.category],
            )
            for row in df.itertuples(index=False)
        ]

        cur.executemany(
            """
            INSERT INTO books (title, price_gbp, price_inr, rating, in_stock, category_id)
            VALUES (?, ?, ?, ?, ?, ?);
            """,
            book_tuples,
        )

        conn.commit()
        print(
            f"Loaded {len(book_tuples)} books across {len(unique_categories)} categories into {db_path}")
    finally:
        conn.close()


def main() -> None:
    with requests.Session() as session:
        session.headers.update({"User-Agent": "ZeptoDataPipelineModule1/1.0"})
        all_categories = discover_category_urls(session)

        selected = {name: all_categories[name]
                    for name in TARGET_CATEGORIES if name in all_categories}
        if len(selected) < 3:
            for name, url in all_categories.items():
                if name not in selected:
                    selected[name] = url
                if len(selected) >= 4:
                    break

        raw_rows: list[dict] = []
        for cat_name, cat_url in selected.items():
            cat_rows = scrape_category(cat_name, cat_url, session)
            print(f"Scraped {len(cat_rows)} books from '{cat_name}'")
            raw_rows.extend(cat_rows)

    cleaned_df = clean_records(raw_rows)
    if len(cleaned_df) < 60 or cleaned_df["category"].nunique() < 3:
        raise RuntimeError(
            f"Acceptance threshold not met: rows={len(cleaned_df)}, categories={cleaned_df['category'].nunique()}"
        )

    init_and_load_sqlite(cleaned_df, DB_PATH)


if __name__ == "__main__":
    main()
