#!/usr/bin/env python3
"""
Initialize PostgreSQL + pgvector schema for DW Code RAG.
Checks connectivity, extensions (vector, pg_trgm), and runs sql/init_schema.sql.
"""

from __future__ import annotations

import os
from pathlib import Path

import psycopg

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_SQL = ROOT / "sql" / "init_schema.sql"


def main() -> None:
    dsn = os.environ.get("PG_DSN", "").strip()
    if not dsn:
        raise SystemExit("PG_DSN environment variable is required.")

    with psycopg.connect(dsn, connect_timeout=10, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT version();")
            print("PG_VERSION:", cur.fetchone()[0])
            cur.execute("SELECT current_user, current_database(), current_schema();")
            print("CONTEXT:", cur.fetchone())
            cur.execute(
                "SELECT extname, extversion FROM pg_extension WHERE extname IN ('vector', 'pg_trgm');"
            )
            print("INSTALLED_EXT_BEFORE:", cur.fetchall())
            cur.execute(
                "SELECT name, default_version FROM pg_available_extensions WHERE name IN ('vector', 'pg_trgm');"
            )
            print("AVAILABLE_EXT:", cur.fetchall())

            sql_text = SCHEMA_SQL.read_text(encoding="utf-8")
            cur.execute(sql_text)
            print("INIT_SCHEMA: OK")

            cur.execute(
                "SELECT extname, extversion FROM pg_extension WHERE extname IN ('vector', 'pg_trgm');"
            )
            print("INSTALLED_EXT_AFTER:", cur.fetchall())
            cur.execute(
                """
                SELECT tablename FROM pg_tables
                WHERE schemaname = current_schema()
                  AND tablename LIKE 'rag_%'
                ORDER BY tablename;
                """
            )
            print("RAG_TABLES:", [r[0] for r in cur.fetchall()])


if __name__ == "__main__":
    main()
