#!/usr/bin/env python3
"""
Resumable BGE-M3 Embedding Backfill Tool for PostgreSQL + pgvector.
Backfills NULL vectors in rag_jobs (summary_embedding) and rag_code_chunks (embedding)
in small CPU-safe batches with per-batch commits.
"""

from __future__ import annotations

import argparse
import os
import time
from typing import Any

import psycopg
import requests


def embed_batch(texts: list[str], api_url: str, api_key: str, model: str, timeout: int = 120, retries: int = 2) -> list[list[float]]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = requests.post(
                api_url,
                headers=headers,
                json={"model": model, "input": texts},
                timeout=timeout,
            )
            resp.raise_for_status()
            data = resp.json()["data"]
            data.sort(key=lambda x: x["index"])
            return [item["embedding"] for item in data]
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(3 * (attempt + 1))
    assert last_err is not None
    raise last_err


def vec_str(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


def backfill_jobs(dsn: str, api_url: str, api_key: str, model: str, batch_size: int, limit: int) -> int:
    done = 0
    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            sql = "SELECT job_id, repo_name, dag_description, business_summary FROM rag_jobs WHERE summary_embedding IS NULL ORDER BY job_id"
            if limit > 0:
                sql += f" LIMIT {limit}"
            cur.execute(sql)
            rows = cur.fetchall()
            total = len(rows)
            for i in range(0, total, batch_size):
                batch = rows[i : i + batch_size]
                texts = [f"{r[0]} {r[1]} {r[2] or ''} {r[3] or ''}"[:500] for r in batch]
                vecs = embed_batch(texts, api_url, api_key, model)
                for (jid, *_), v in zip(batch, vecs):
                    cur.execute(
                        "UPDATE rag_jobs SET summary_embedding = %s::vector WHERE job_id = %s",
                        (vec_str(v), jid),
                    )
                conn.commit()
                done += len(batch)
                if done % 50 == 0 or done == total:
                    print(f"[backfill_chunks] progress {done}/{total}", flush=True)
    return done


def backfill_chunks(
    dsn: str,
    api_url: str,
    api_key: str,
    model: str,
    batch_size: int,
    max_chars: int,
    limit: int,
    chunk_types: list[str],
) -> int:
    done = 0
    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            where_type = "AND chunk_type = ANY(%s)" if chunk_types else ""
            sql = f"""
                SELECT chunk_id, symbol, business_summary, code_text
                FROM rag_code_chunks
                WHERE embedding IS NULL {where_type}
                ORDER BY chunk_id
            """
            if limit > 0:
                sql += f" LIMIT {limit}"
            cur.execute(sql, (chunk_types,) if chunk_types else ())
            rows = cur.fetchall()
            total = len(rows)
            for i in range(0, total, batch_size):
                batch = rows[i : i + batch_size]
                texts = [
                    f"{r[1]}\n{r[2] or ''}\n{(r[3] or '')[:max_chars]}"
                    for r in batch
                ]
                vecs = embed_batch(texts, api_url, api_key, model)
                for (cid, *_), v in zip(batch, vecs):
                    cur.execute(
                        "UPDATE rag_code_chunks SET embedding = %s::vector WHERE chunk_id = %s",
                        (vec_str(v), cid),
                    )
                conn.commit()
                done += len(batch)
                if done % 50 == 0 or done == total:
                    print(f"[backfill_chunks] progress {done}/{total}", flush=True)
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill BGE-M3 embeddings into PostgreSQL + pgvector")
    parser.add_argument("--dsn", default=os.getenv("PG_DSN", ""))
    parser.add_argument("--embedding-url", default=os.getenv("EMBEDDING_API_URL", "http://localhost:11434/v1/embeddings"))
    parser.add_argument("--embedding-key", default=os.getenv("EMBEDDING_API_KEY", "local-bge-m3"))
    parser.add_argument("--embedding-model", default=os.getenv("EMBEDDING_MODEL", "bge-m3"))
    parser.add_argument("--target", choices=["jobs", "chunks", "both"], default="both")
    parser.add_argument("--job-batch", type=int, default=8)
    parser.add_argument("--chunk-batch", type=int, default=2)
    parser.add_argument("--max-chars", type=int, default=600)
    parser.add_argument("--limit-jobs", type=int, default=0)
    parser.add_argument("--limit-chunks", type=int, default=0)
    parser.add_argument("--chunk-types", default="", help="Optional comma-separated chunk_type filter")
    args = parser.parse_args()

    t0 = time.time()
    j_done = 0
    c_done = 0
    if args.target in ("jobs", "both"):
        j_done = backfill_jobs(args.dsn, args.embedding_url, args.embedding_key, args.embedding_model, args.job_batch, args.limit_jobs)
    if args.target in ("chunks", "both"):
        c_types = [x.strip() for x in args.chunk_types.split(",") if x.strip()]
        c_done = backfill_chunks(args.dsn, args.embedding_url, args.embedding_key, args.embedding_model, args.chunk_batch, args.max_chars, args.limit_chunks, c_types)

    print(f"[backfill_embeddings] jobs_embedded={j_done}, chunks_embedded={c_done}, elapsed={round(time.time()-t0, 1)}s")


if __name__ == "__main__":
    main()
