import sqlite3
from pathlib import Path
import pandas as pd

DB_PATH = Path(__file__).resolve().parent / "catalog.db"


def run_sql_queries(conn: sqlite3.Connection) -> dict[str, str]:
    queries = {
        "Q1 (SELECT + WHERE + ORDER BY + LIMIT)": """
            SELECT book_id, title, price_gbp, price_inr, rating
            FROM books
            WHERE in_stock = 1 AND rating >= 4
            ORDER BY price_inr ASC
            LIMIT 5;
        """,
        "Q2 (DISTINCT)": """
            SELECT DISTINCT rating
            FROM books
            ORDER BY rating DESC;
        """,
        "Q3 (BETWEEN on price_inr)": """
            SELECT title, category_id, price_gbp, price_inr
            FROM books
            WHERE price_inr BETWEEN 2000.0 AND 3500.0
            ORDER BY price_inr DESC
            LIMIT 5;
        """,
        "Q4 (IN on rating + WHERE)": """
            SELECT title, rating, price_inr
            FROM books
            WHERE rating IN (1, 5) AND in_stock = 1
            ORDER BY rating DESC, price_inr ASC
            LIMIT 5;
        """,
        "Q5 (JOIN - Top 10 highest-rated books per category)": """
            WITH ranked_books AS (
                SELECT
                    c.category_name,
                    b.book_id,
                    b.title,
                    b.rating,
                    b.price_gbp,
                    b.price_inr,
                    b.in_stock,
                    ROW_NUMBER() OVER (
                        PARTITION BY c.category_id
                        ORDER BY b.rating DESC, b.price_inr ASC, b.book_id ASC
                    ) AS rn
                FROM books b
                JOIN categories c ON b.category_id = c.category_id
            )
            SELECT category_name, book_id, title, rating, price_gbp, price_inr, in_stock
            FROM ranked_books
            WHERE rn <= 10
            ORDER BY category_name ASC, rn ASC;
        """,
        "Q6 (JOIN + GROUP BY summary per category)": """
            SELECT
                c.category_name,
                COUNT(b.book_id) AS book_count,
                ROUND(AVG(b.price_inr), 2) AS avg_price_inr,
                ROUND(AVG(b.rating), 2) AS avg_rating
            FROM categories c
            JOIN books b ON c.category_id = b.category_id
            GROUP BY c.category_id, c.category_name
            ORDER BY book_count DESC;
        """,
    }

    outputs: dict[str, str] = {}
    for label, sql in queries.items():
        res_df = pd.read_sql(sql, conn)
        formatted = f"--- {label} ---\nSQL:\n{sql.strip()}\n\nOutput:\n{res_df.to_string(index=False)}\n"
        print(formatted)
        outputs[label] = formatted
    return outputs


def compare_read_sql_vs_merge(conn: sqlite3.Connection) -> None:
    sql_join_query = """
        SELECT
            b.book_id,
            b.title,
            b.price_gbp,
            b.price_inr,
            b.rating,
            b.in_stock,
            c.category_name
        FROM books b
        JOIN categories c ON b.category_id = c.category_id
        ORDER BY b.book_id ASC;
    """
    df_from_sql = pd.read_sql(sql_join_query, conn)

    books_df = pd.read_sql("SELECT * FROM books;", conn)
    categories_df = pd.read_sql("SELECT * FROM categories;", conn)

    df_from_merge = (
        pd.merge(
            books_df,
            categories_df,
            on="category_id",
            how="inner",
        )[["book_id", "title", "price_gbp", "price_inr", "rating", "in_stock", "category_name"]]
        .sort_values("book_id")
        .reset_index(drop=True)
    )

    df_from_sql = df_from_sql.sort_values("book_id").reset_index(drop=True)

    print("=== SIDE-BY-SIDE COMPARISON: pd.read_sql JOIN vs. pd.merge ===")
    print("\npd.read_sql JOIN (first 5 rows):")
    print(df_from_sql.head(5).to_string(index=False))

    print("\npd.merge on DataFrames (first 5 rows):")
    print(df_from_merge.head(5).to_string(index=False))

    are_equal = df_from_sql.equals(df_from_merge)
    print(
        f"\nExact DataFrame equality (df_from_sql.equals(df_from_merge)): {are_equal}")
    if not are_equal:
        pd.testing.assert_frame_equal(
            df_from_sql, df_from_merge, check_dtype=False)


def main() -> None:
    conn = sqlite3.connect(DB_PATH)
    try:
        run_sql_queries(conn)
        compare_read_sql_vs_merge(conn)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
