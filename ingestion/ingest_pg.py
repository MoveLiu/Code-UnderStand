#!/usr/bin/env python3
"""
Ingest unified Job Artifact JSONs into PostgreSQL + pgvector.
Supports optional OpenAI-compatible Embedding API (e.g., vLLM / Xinference BGE-M3).
If EMBEDDING_API_URL is not set, ingests jobs, lineage edges, and full-text tsvector chunks immediately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import requests


def content_fingerprint(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8", errors="ignore")).hexdigest()[:16]


def fetch_embeddings(texts: list[str], api_url: str, api_key: str, model: str) -> list[list[float]]:
    if not texts:
        return []
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    resp = requests.post(
        api_url,
        headers=headers,
        json={"model": model, "input": texts},
        timeout=180,
    )
    resp.raise_for_status()
    data = resp.json()["data"]
    data.sort(key=lambda x: x["index"])
    return [item["embedding"] for item in data]


def vector_literal(vec: list[float] | None) -> str | None:
    if not vec:
        return None
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


def ingest_artifacts(
    artifacts: list[dict[str, Any]],
    dsn: str,
    embedding_url: str = "",
    embedding_key: str = "",
    embedding_model: str = "bge-m3",
    batch_size: int = 2,
    max_embed_chars: int = 800,
    skip_existing_embeddings: bool = True,
) -> dict[str, int]:
    import psycopg

    stats = {
        "jobs": 0,
        "edges": 0,
        "chunks": 0,
        "embedded_chunks": 0,
        "reused_embeddings": 0,
        "skipped_embeddings": 0,
    }

    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            existing_job_hash: dict[str, tuple[str, bool]] = {}
            existing_chunk_hash: dict[str, tuple[str, bool]] = {}
            if skip_existing_embeddings:
                cur.execute(
                    "SELECT job_id, COALESCE(metadata->>'content_hash', ''), summary_embedding IS NOT NULL FROM rag_jobs"
                )
                for jid, chash, has_vec in cur.fetchall():
                    existing_job_hash[jid] = (chash, bool(has_vec))
                cur.execute(
                    "SELECT chunk_id, COALESCE(metadata->>'content_hash', ''), embedding IS NOT NULL FROM rag_code_chunks"
                )
                for cid, chash, has_vec in cur.fetchall():
                    existing_chunk_hash[cid] = (chash, bool(has_vec))

            for art in artifacts:
                job_id = art["job_id"]
                summary = art.get("business_summary", "")
                lineage = art.get("lineage", {})
                sources = lineage.get("sources", [])
                sinks = lineage.get("sinks", [])
                job_meta = dict(art.get("metadata") or {})
                j_hash = content_fingerprint(f"{job_id}|{summary}")
                job_meta["content_hash"] = j_hash

                old_j_hash, old_j_has_vec = existing_job_hash.get(job_id, ("", False))
                job_vec_unchanged = bool(old_j_has_vec and old_j_hash and old_j_hash == j_hash)

                sum_vec = None
                if embedding_url and summary and not job_vec_unchanged:
                    sum_vec = vector_literal(
                        fetch_embeddings([summary[:max_embed_chars]], embedding_url, embedding_key, embedding_model)[0]
                    )
                elif job_vec_unchanged:
                    stats["reused_embeddings"] += 1

                cur.execute(
                    """
                    INSERT INTO rag_jobs (
                        job_id, job_type, repo_name, entry_file, commit_sha,
                        dag_description, business_summary, stream_features,
                        sources, sinks, metadata, summary_embedding, updated_at
                    ) VALUES (
                        %s, %s, %s, %s, %s,
                        %s, %s, %s::jsonb,
                        %s::jsonb, %s::jsonb, %s::jsonb, %s::vector, NOW()
                    )
                    ON CONFLICT (job_id) DO UPDATE SET
                        job_type = EXCLUDED.job_type,
                        repo_name = EXCLUDED.repo_name,
                        entry_file = EXCLUDED.entry_file,
                        commit_sha = EXCLUDED.commit_sha,
                        dag_description = EXCLUDED.dag_description,
                        business_summary = EXCLUDED.business_summary,
                        stream_features = EXCLUDED.stream_features,
                        sources = EXCLUDED.sources,
                        sinks = EXCLUDED.sinks,
                        metadata = EXCLUDED.metadata,
                        summary_embedding = CASE
                            WHEN EXCLUDED.summary_embedding IS NOT NULL THEN EXCLUDED.summary_embedding
                            WHEN rag_jobs.metadata->>'content_hash' = EXCLUDED.metadata->>'content_hash' THEN rag_jobs.summary_embedding
                            ELSE NULL
                        END,
                        updated_at = NOW()
                    """,
                    (
                        job_id,
                        art["job_type"],
                        art["repo_name"],
                        art["entry_file"],
                        art.get("commit_sha", ""),
                        art.get("dag_description", ""),
                        summary,
                        json.dumps(art.get("stream_features", {}), ensure_ascii=False),
                        json.dumps(sources, ensure_ascii=False),
                        json.dumps(sinks, ensure_ascii=False),
                        json.dumps(job_meta, ensure_ascii=False),
                        sum_vec,
                    ),
                )
                stats["jobs"] += 1

                # Refresh lineage edges for this job
                cur.execute("DELETE FROM rag_lineage_edges WHERE job_id = %s", (job_id,))
                edge_rows: list[tuple[Any, ...]] = []
                for s in sources:
                    edge_rows.append(
                        (
                            "data_lineage",
                            s["type"],
                            s["name"],
                            "job",
                            job_id,
                            job_id,
                            s.get("confidence", "explicit"),
                            json.dumps({"config_key": s.get("config_key", "")}, ensure_ascii=False),
                        )
                    )
                for t in sinks:
                    edge_rows.append(
                        (
                            "data_lineage",
                            "job",
                            job_id,
                            t["type"],
                            t["name"],
                            job_id,
                            t.get("confidence", "explicit"),
                            json.dumps({"config_key": t.get("config_key", "")}, ensure_ascii=False),
                        )
                    )
                for ie in lineage.get("internal_edges", []):
                    if ie["src_name"].lower() == ie["dst_name"].lower():
                        continue
                    edge_rows.append(
                        (
                            "data_lineage",
                            ie.get("src_type", "table"),
                            ie["src_name"],
                            ie.get("dst_type", "table"),
                            ie["dst_name"],
                            job_id,
                            "explicit",
                            json.dumps({"task_name": ie.get("task_name", "")}, ensure_ascii=False),
                        )
                    )

                chunks = art.get("chunks", [])
                for ch in chunks:
                    for called in ch.get("calls", []):
                        edge_rows.append(
                            (
                                "code_call",
                                "symbol",
                                ch["symbol"],
                                "symbol",
                                called,
                                job_id,
                                "explicit",
                                "{}",
                            )
                        )

                for row in edge_rows:
                    cur.execute(
                        """
                        INSERT INTO rag_lineage_edges (
                            edge_type, src_type, src_name, dst_type, dst_name,
                            job_id, confidence, extra, updated_at
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, NOW())
                        ON CONFLICT (edge_type, src_type, src_name, dst_type, dst_name, job_id)
                        DO NOTHING
                        """,
                        row,
                    )
                    stats["edges"] += 1

                # Upsert chunks with SHA-256 content fingerprint deduplication (reuse unchanged embeddings!)
                embeddings: list[list[float] | None] = [None] * len(chunks)
                chunk_hashes: list[str] = []
                todo_indices: list[int] = []
                todo_texts: list[str] = []

                for i, ch in enumerate(chunks):
                    embed_input = f"{ch['symbol']}\n{ch.get('business_summary', '')}\n{ch['code_text'][:max_embed_chars]}"
                    c_hash = content_fingerprint(embed_input)
                    chunk_hashes.append(c_hash)
                    old_hash, old_has_vec = existing_chunk_hash.get(ch["chunk_id"], ("", False))
                    if skip_existing_embeddings and old_has_vec and (old_hash == c_hash or old_hash == ""):
                        stats["skipped_embeddings"] += 1
                        stats["reused_embeddings"] += 1
                        continue
                    if embedding_url:
                        todo_indices.append(i)
                        todo_texts.append(embed_input)

                if embedding_url and todo_texts:
                    for start in range(0, len(todo_texts), batch_size):
                        batch = todo_texts[start : start + batch_size]
                        vecs = fetch_embeddings(batch, embedding_url, embedding_key, embedding_model)
                        for offset, vec in enumerate(vecs):
                            embeddings[todo_indices[start + offset]] = vec
                            stats["embedded_chunks"] += 1

                for ch, vec, c_hash in zip(chunks, embeddings, chunk_hashes):
                    ch_meta = dict(ch.get("metadata") or {})
                    ch_meta["content_hash"] = c_hash
                    cur.execute(
                        """
                        INSERT INTO rag_code_chunks (
                            chunk_id, job_id, repo_name, chunk_type, file_path, symbol,
                            start_line, end_line, calls, business_summary, code_text,
                            metadata, embedding, updated_at
                        ) VALUES (
                            %s, %s, %s, %s, %s, %s,
                            %s, %s, %s::jsonb, %s, %s,
                            %s::jsonb, %s::vector, NOW()
                        )
                        ON CONFLICT (chunk_id) DO UPDATE SET
                            job_id = EXCLUDED.job_id,
                            chunk_type = EXCLUDED.chunk_type,
                            file_path = EXCLUDED.file_path,
                            symbol = EXCLUDED.symbol,
                            start_line = EXCLUDED.start_line,
                            end_line = EXCLUDED.end_line,
                            calls = EXCLUDED.calls,
                            business_summary = EXCLUDED.business_summary,
                            code_text = EXCLUDED.code_text,
                            metadata = EXCLUDED.metadata,
                            embedding = CASE
                                WHEN EXCLUDED.embedding IS NOT NULL THEN EXCLUDED.embedding
                                WHEN COALESCE(rag_code_chunks.metadata->>'content_hash', '') IN ('', EXCLUDED.metadata->>'content_hash')
                                    THEN rag_code_chunks.embedding
                                ELSE NULL
                            END,
                            updated_at = NOW()
                        """,
                        (
                            ch["chunk_id"],
                            job_id,
                            art["repo_name"],
                            ch["chunk_type"],
                            ch["file_path"],
                            ch["symbol"],
                            ch.get("start_line", 1),
                            ch.get("end_line", 1),
                            json.dumps(ch.get("calls", []), ensure_ascii=False),
                            ch.get("business_summary", ""),
                            ch["code_text"],
                            json.dumps(ch_meta, ensure_ascii=False),
                            vector_literal(vec),
                        ),
                    )
                    stats["chunks"] += 1

                # Remove stale chunks under this job that no longer exist in latest code
                valid_cids = [ch["chunk_id"] for ch in chunks]
                if valid_cids:
                    cur.execute(
                        "DELETE FROM rag_code_chunks WHERE job_id = %s AND NOT (chunk_id = ANY(%s))",
                        (job_id, valid_cids),
                    )
                else:
                    cur.execute("DELETE FROM rag_code_chunks WHERE job_id = %s", (job_id,))

                # Persist auto-extracted SQL metrics (preserves manual catalog entries)
                if art.get("job_type") == "offline_sql_dag":
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS rag_metrics (
                            metric_id   TEXT PRIMARY KEY,
                            metric_name TEXT NOT NULL,
                            metric_code TEXT DEFAULT '',
                            asset_name  TEXT NOT NULL,
                            column_name TEXT DEFAULT '',
                            expression  TEXT DEFAULT '',
                            description TEXT DEFAULT '',
                            domain      TEXT DEFAULT '',
                            source_type TEXT NOT NULL DEFAULT 'sql_auto',
                            repo_name   TEXT DEFAULT '',
                            job_id      TEXT DEFAULT '',
                            updated_at  TIMESTAMPTZ DEFAULT NOW()
                        )
                        """
                    )
                    cur.execute(
                        "DELETE FROM rag_metrics WHERE job_id = %s AND source_type = 'sql_auto'",
                        (job_id,),
                    )
                    for ch in chunks:
                        mdefs = (ch.get("metadata") or {}).get("metric_defs") or []
                        for md in mdefs:
                            asset_n = str(md.get("asset_name", "")).strip().lower()
                            col_n = str(md.get("column_name", "")).strip().lower()
                            if not asset_n or not col_n:
                                continue
                            cur.execute(
                                """
                                INSERT INTO rag_metrics (
                                    metric_id, metric_name, metric_code, asset_name, column_name,
                                    expression, description, source_type, repo_name, job_id, updated_at
                                ) VALUES (%s, %s, %s, %s, %s, %s, %s, 'sql_auto', %s, %s, NOW())
                                ON CONFLICT (metric_id) DO UPDATE SET
                                    metric_name = EXCLUDED.metric_name,
                                    expression = EXCLUDED.expression,
                                    description = EXCLUDED.description,
                                    repo_name = EXCLUDED.repo_name,
                                    job_id = EXCLUDED.job_id,
                                    updated_at = NOW()
                                """,
                                (
                                    f"sql::{asset_n}::{col_n}",
                                    str(md.get("metric_name", col_n))[:200],
                                    col_n,
                                    asset_n,
                                    col_n,
                                    str(md.get("expression", ""))[:500],
                                    str(md.get("description", ""))[:500],
                                    art["repo_name"],
                                    job_id,
                                ),
                            )

                # Commit per job so progress is persisted incrementally
                conn.commit()
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest unified artifacts JSON into PostgreSQL + pgvector")
    parser.add_argument("--artifacts", required=True, help="Path to artifacts JSON file")
    parser.add_argument(
        "--dsn",
        default=os.getenv("PG_DSN", "postgresql://rag_user:rag_password_change_me@localhost:5432/dw_code_rag"),
        help="PostgreSQL DSN",
    )
    parser.add_argument("--embedding-url", default=os.getenv("EMBEDDING_API_URL", ""))
    parser.add_argument("--embedding-key", default=os.getenv("EMBEDDING_API_KEY", ""))
    parser.add_argument("--embedding-model", default=os.getenv("EMBEDDING_MODEL", "bge-m3"))
    parser.add_argument("--batch-size", type=int, default=2, help="Embedding batch size (default 2 for CPU-friendly latency)")
    parser.add_argument("--max-embed-chars", type=int, default=800, help="Max code characters per chunk for embedding")
    parser.add_argument("--only-jobs", default="", help="Optional comma-separated job_id substring filter")
    args = parser.parse_args()

    artifacts = json.loads(Path(args.artifacts).read_text(encoding="utf-8"))
    if args.only_jobs:
        filters = [x.strip().lower() for x in args.only_jobs.split(",") if x.strip()]
        artifacts = [a for a in artifacts if any(f in a["job_id"].lower() for f in filters)]

    stats = ingest_artifacts(
        artifacts,
        dsn=args.dsn,
        embedding_url=args.embedding_url,
        embedding_key=args.embedding_key,
        embedding_model=args.embedding_model,
        batch_size=args.batch_size,
        max_embed_chars=args.max_embed_chars,
    )
    print(f"[ingest_pg] Done: {json.dumps(stats, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
