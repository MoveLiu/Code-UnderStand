#!/usr/bin/env python3
"""
Hybrid Search + Rerank + 1-Hop Code Expansion Retrieval Engine.
Supports:
  1. Live PostgreSQL + pgvector mode (when PG_DSN is provided):
     - Recursive CTE multi-hop lineage
     - Full-text (tsvector) + pgvector cosine similarity fused via RRF
     - Optional Reranker API (BGE-Reranker-v2-m3 / Qwen3-Reranker)
     - 1-Hop POJO/Config code expansion
  2. Offline JSON fallback mode (when PG_DSN is empty):
     - In-memory multi-hop lineage + CamelCase/Chinese-aware BM25 + 1-Hop expansion
     - Seamless zero-config local verification before PostgreSQL is provisioned.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

import requests

TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]")
CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")

# Lightweight bilingual domain synonym expansion for Chinese <-> Java/SQL code retrieval
BILINGUAL_SYNONYMS: dict[str, list[str]] = {
    "休眠": ["dormancy", "sleep", "sunrise", "sunset"],
    "逆变器": ["inverter", "inventer"],
    "降频": ["downconversion", "distinct"],
    "故障": ["fault", "alarm", "error"],
    "停机": ["shutdown", "stop"],
    "离线": ["offline"],
    "发电": ["pv_e", "generate"],
    "充电": ["charge", "sc_ep"],
    "放电": ["discharge", "sdc_e"],
    "上网": ["up_grid", "grid"],
    "负荷": ["load"],
    "电表": ["meter"],
    "电站": ["station"],
    "场站": ["station"],
    "储能": ["storage", "battery"],
    "并网": ["grid"],
    "窗口": ["window"],
    "水印": ["watermark"],
}


def expand_bilingual_keywords(query: str) -> list[str]:
    """Extract informative keywords plus domain English aliases for Chinese terms."""
    raw_toks = tokenize(query)
    keywords: list[str] = []
    seen: set[str] = set()
    for t in raw_toks:
        if len(t) >= 2 and t not in seen:
            seen.add(t)
            keywords.append(t)
    for zh, en_list in BILINGUAL_SYNONYMS.items():
        if zh in query:
            for en in en_list:
                if en not in seen:
                    seen.add(en)
                    keywords.append(en)
    return keywords[:24]


def tokenize(text: str) -> list[str]:
    """Tokenize mixed Chinese + Java CamelCase + SQL snake_case identifiers."""
    if not text:
        return []
    raw_tokens = TOKEN_RE.findall(text)
    out: list[str] = []
    for tok in raw_tokens:
        low = tok.lower()
        out.append(low)
        # Split snake_case and CamelCase into sub-tokens while keeping original token
        if "_" in tok:
            for part in tok.split("_"):
                if part:
                    out.append(part.lower())
        camel_parts = CAMEL_SPLIT_RE.split(tok)
        if len(camel_parts) > 1:
            for part in camel_parts:
                if part:
                    out.append(part.lower())
    # Add Chinese 2-grams for better Chinese phrase matching without jieba
    cjk_runs = re.findall(r"[\u4e00-\u9fff]{2,}", text)
    for run in cjk_runs:
        for i in range(len(run) - 1):
            out.append(run[i : i + 2])
    return out


def call_embedding_api(text: str, api_url: str, api_key: str, model: str, timeout: int = 8) -> list[float] | None:
    if not api_url:
        return None
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    resp = requests.post(
        api_url,
        headers=headers,
        json={"model": model, "input": [text]},
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()["data"][0]["embedding"]


def call_rerank_api(
    query: str,
    candidates: list[dict[str, Any]],
    api_url: str,
    api_key: str,
    model: str,
    top_n: int,
) -> list[dict[str, Any]]:
    """Call OpenAI/Cohere/Xinference/vLLM compatible /v1/rerank endpoint."""
    if not api_url or not candidates:
        return candidates[:top_n]
    docs = [
        f"{c.get('symbol', '')} | {c.get('business_summary', '')}\n{c.get('code_text', '')[:2500]}"
        for c in candidates
    ]
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    resp = requests.post(
        api_url,
        headers=headers,
        json={
            "model": model,
            "query": query,
            "documents": docs,
            "top_n": min(top_n, len(docs)),
        },
        timeout=45,
    )
    resp.raise_for_status()
    results = resp.json().get("results", [])
    reranked: list[dict[str, Any]] = []
    for item in results:
        idx = item["index"]
        if 0 <= idx < len(candidates):
            c = dict(candidates[idx])
            c["rerank_score"] = round(float(item.get("relevance_score", 0.0)), 4)
            reranked.append(c)
    return reranked


def build_gitlab_link(repo_name: str, file_path: str, start_line: int, end_line: int) -> str:
    base = os.getenv("GITLAB_BASE_URL", "").rstrip("/")
    group = os.getenv("GITLAB_GROUP", "").strip("/")
    branch = os.getenv("GITLAB_DEFAULT_BRANCH", "develop")
    if not base:
        return f"{repo_name}/{file_path}#L{start_line}-L{end_line}"
    prefix = f"{base}/{group}/{repo_name}" if group else f"{base}/{repo_name}"
    return f"{prefix}/-/blob/{branch}/{file_path}#L{start_line}-{end_line}"


class CodeRagEngine:
    def __init__(
        self,
        pg_dsn: str = "",
        artifacts_path: str = "",
        embedding_url: str = "",
        embedding_key: str = "",
        embedding_model: str = "BAAI/bge-m3",
        rerank_url: str = "",
        rerank_key: str = "",
        rerank_model: str = "BAAI/bge-reranker-v2-m3",
    ) -> None:
        self.pg_dsn = pg_dsn or os.getenv("PG_DSN", "")
        self.embedding_url = embedding_url or os.getenv("EMBEDDING_API_URL", "")
        self.embedding_key = embedding_key or os.getenv("EMBEDDING_API_KEY", "")
        self.embedding_model = embedding_model or os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
        self.rerank_url = rerank_url or os.getenv("RERANK_API_URL", "")
        self.rerank_key = rerank_key or os.getenv("RERANK_API_KEY", "")
        self.rerank_model = rerank_model or os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")

        default_art = Path(__file__).resolve().parents[1] / "output" / "sample_artifacts.json"
        self.artifacts_path = Path(artifacts_path or os.getenv("ARTIFACTS_PATH", str(default_art)))
        self.mode = "postgres" if self.pg_dsn else "json_fallback"

        # Offline JSON in-memory index
        self._artifacts: list[dict[str, Any]] = []
        self._jobs_by_id: dict[str, dict[str, Any]] = {}
        self._chunks: list[dict[str, Any]] = []
        self._chunks_by_job: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._upstream_adj: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._downstream_adj: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._chunk_tf: list[Counter[str]] = []
        self._df: Counter[str] = Counter()
        self._avg_dl: float = 1.0

        if self.mode == "json_fallback":
            self._load_json_index()

    def _load_json_index(self) -> None:
        if not self.artifacts_path.is_file():
            return
        self._artifacts = json.loads(self.artifacts_path.read_text(encoding="utf-8"))
        total_len = 0
        for art in self._artifacts:
            jid = art["job_id"]
            self._jobs_by_id[jid] = art
            lin = art.get("lineage", {})
            for s in lin.get("sources", []):
                edge = {
                    "src_type": s["type"],
                    "src_name": s["name"],
                    "dst_type": "job",
                    "dst_name": jid,
                    "job_id": jid,
                    "confidence": s.get("confidence", "explicit"),
                }
                self._downstream_adj[s["name"].lower()].append(edge)
                self._upstream_adj[jid.lower()].append(edge)
            for t in lin.get("sinks", []):
                edge = {
                    "src_type": "job",
                    "src_name": jid,
                    "dst_type": t["type"],
                    "dst_name": t["name"],
                    "job_id": jid,
                    "confidence": t.get("confidence", "explicit"),
                }
                self._downstream_adj[jid.lower()].append(edge)
                self._upstream_adj[t["name"].lower()].append(edge)

            for ch in art.get("chunks", []):
                rec = dict(ch)
                rec["job_id"] = jid
                rec["repo_name"] = art["repo_name"]
                rec["job_type"] = art["job_type"]
                self._chunks.append(rec)
                self._chunks_by_job[jid].append(rec)

                # Weight symbol & summary higher by repeating
                index_text = (
                    f"{rec.get('symbol', '')} {rec.get('symbol', '')} "
                    f"{rec.get('business_summary', '')} {rec.get('business_summary', '')} "
                    f"{rec.get('file_path', '')} {rec.get('code_text', '')}"
                )
                toks = tokenize(index_text)
                tf = Counter(toks)
                self._chunk_tf.append(tf)
                total_len += len(toks)
                for term in tf.keys():
                    self._df[term] += 1

        if self._chunks:
            self._avg_dl = max(1.0, total_len / len(self._chunks))

    # ------------------------------------------------------------------
    # 1. Multi-hop Lineage Query
    # ------------------------------------------------------------------
    def query_lineage(
        self, target: str, direction: str = "upstream", max_hops: int = 4
    ) -> dict[str, Any]:
        if self.mode == "postgres":
            return self._query_lineage_pg(target, direction, max_hops)
        return self._query_lineage_json(target, direction, max_hops)

    def _query_lineage_json(
        self, target: str, direction: str, max_hops: int
    ) -> dict[str, Any]:
        adj = self._upstream_adj if direction == "upstream" else self._downstream_adj
        q = deque([(target.lower(), 0)])
        visited = {target.lower()}
        edges_out: list[dict[str, Any]] = []
        related_jobs: set[str] = set()

        while q:
            curr, depth = q.popleft()
            if depth >= max_hops:
                continue
            for edge in adj.get(curr, []):
                nxt = edge["src_name"] if direction == "upstream" else edge["dst_name"]
                edges_out.append({**edge, "hop": depth + 1})
                if edge.get("job_id"):
                    related_jobs.add(edge["job_id"])
                if nxt.lower() not in visited:
                    visited.add(nxt.lower())
                    q.append((nxt.lower(), depth + 1))

        return {
            "mode": self.mode,
            "target": target,
            "direction": direction,
            "max_hops": max_hops,
            "edge_count": len(edges_out),
            "related_jobs": sorted(related_jobs),
            "edges": edges_out,
        }

    def _query_lineage_pg(
        self, target: str, direction: str, max_hops: int
    ) -> dict[str, Any]:
        import psycopg

        if direction == "upstream":
            sql = """
            WITH RECURSIVE trace AS (
                SELECT src_type, src_name, dst_type, dst_name, job_id, confidence, 1 AS hop
                FROM rag_lineage_edges
                WHERE edge_type = 'data_lineage' AND lower(dst_name) = lower(%s)
                UNION ALL
                SELECT e.src_type, e.src_name, e.dst_type, e.dst_name, e.job_id, e.confidence, t.hop + 1
                FROM rag_lineage_edges e
                JOIN trace t ON lower(e.dst_name) = lower(t.src_name)
                WHERE e.edge_type = 'data_lineage' AND t.hop < %s
            )
            SELECT DISTINCT hop, src_type, src_name, dst_type, dst_name, job_id, confidence
            FROM trace ORDER BY hop, src_name;
            """
        else:
            sql = """
            WITH RECURSIVE trace AS (
                SELECT src_type, src_name, dst_type, dst_name, job_id, confidence, 1 AS hop
                FROM rag_lineage_edges
                WHERE edge_type = 'data_lineage' AND lower(src_name) = lower(%s)
                UNION ALL
                SELECT e.src_type, e.src_name, e.dst_type, e.dst_name, e.job_id, e.confidence, t.hop + 1
                FROM rag_lineage_edges e
                JOIN trace t ON lower(e.src_name) = lower(t.dst_name)
                WHERE e.edge_type = 'data_lineage' AND t.hop < %s
            )
            SELECT DISTINCT hop, src_type, src_name, dst_type, dst_name, job_id, confidence
            FROM trace ORDER BY hop, dst_name;
            """

        edges_out: list[dict[str, Any]] = []
        related_jobs: set[str] = set()
        with psycopg.connect(self.pg_dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (target, max_hops))
                for hop, st, sn, dt, dn, jid, conf in cur.fetchall():
                    edges_out.append(
                        {
                            "hop": hop,
                            "src_type": st,
                            "src_name": sn,
                            "dst_type": dt,
                            "dst_name": dn,
                            "job_id": jid,
                            "confidence": conf,
                        }
                    )
                    if jid:
                        related_jobs.add(jid)

        return {
            "mode": self.mode,
            "target": target,
            "direction": direction,
            "max_hops": max_hops,
            "edge_count": len(edges_out),
            "related_jobs": sorted(related_jobs),
            "edges": edges_out,
        }

    # ------------------------------------------------------------------
    # 2. Job Card Query
    # ------------------------------------------------------------------
    def get_job_card(self, job_query: str) -> dict[str, Any]:
        if self.mode == "postgres":
            import psycopg

            with psycopg.connect(self.pg_dsn) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT job_id, job_type, repo_name, entry_file, dag_description,
                               business_summary, stream_features, sources, sinks, metadata
                        FROM rag_jobs
                        WHERE lower(job_id) = lower(%s)
                           OR lower(repo_name) = lower(%s)
                           OR lower(job_id) LIKE lower(%s)
                        LIMIT 5
                        """,
                        (job_query, job_query, f"%{job_query}%"),
                    )
                    rows = cur.fetchall()
            cards = [
                {
                    "job_id": r[0],
                    "job_type": r[1],
                    "repo_name": r[2],
                    "entry_file": r[3],
                    "dag_description": r[4],
                    "business_summary": r[5],
                    "stream_features": r[6],
                    "sources": r[7],
                    "sinks": r[8],
                    "metadata": r[9],
                }
                for r in rows
            ]
            return {"mode": self.mode, "query": job_query, "count": len(cards), "jobs": cards}

        q_low = job_query.lower()
        matches = []
        for art in self._artifacts:
            if (
                q_low == art["job_id"].lower()
                or q_low == art["repo_name"].lower()
                or q_low in art["job_id"].lower()
            ):
                matches.append(
                    {
                        "job_id": art["job_id"],
                        "job_type": art["job_type"],
                        "repo_name": art["repo_name"],
                        "entry_file": art["entry_file"],
                        "dag_description": art.get("dag_description", ""),
                        "business_summary": art.get("business_summary", ""),
                        "stream_features": art.get("stream_features", {}),
                        "sources": art.get("lineage", {}).get("sources", []),
                        "sinks": art.get("lineage", {}).get("sinks", []),
                        "metadata": art.get("metadata", {}),
                    }
                )
        return {"mode": self.mode, "query": job_query, "count": len(matches), "jobs": matches[:5]}

    # ------------------------------------------------------------------
    # 3. Hybrid Search + Rerank + 1-Hop Code Expansion
    # ------------------------------------------------------------------
    def search_code_and_logic(
        self,
        query: str,
        target_asset: str = "",
        job_id: str = "",
        top_k: int = 8,
        expand_1hop: bool = True,
    ) -> dict[str, Any]:
        # Step A: Narrow candidate jobs via lineage if target_asset is provided
        scoped_jobs: list[str] = []
        if job_id:
            scoped_jobs = [job_id]
        elif target_asset:
            up = self.query_lineage(target_asset, direction="upstream", max_hops=3)
            down = self.query_lineage(target_asset, direction="downstream", max_hops=2)
            scoped_jobs = sorted(set(up["related_jobs"]) | set(down["related_jobs"]))

        # Step B: Coarse retrieval (Hybrid RRF in PG, or BM25 in JSON mode)
        if self.mode == "postgres":
            candidates = self._coarse_search_pg(query, scoped_jobs, limit=40)
        else:
            candidates = self._coarse_search_json(query, scoped_jobs, limit=40)

        # Step C: Optional Reranker (BGE-Reranker-v2-m3 / Qwen3-Reranker)
        reranked_used = bool(self.rerank_url and candidates)
        if reranked_used:
            final_chunks = call_rerank_api(
                query=query,
                candidates=candidates,
                api_url=self.rerank_url,
                api_key=self.rerank_key,
                model=self.rerank_model,
                top_n=top_k,
            )
        else:
            final_chunks = candidates[:top_k]

        # Attach clickable GitLab source links
        for ch in final_chunks:
            ch["source_link"] = build_gitlab_link(
                ch["repo_name"], ch["file_path"], ch.get("start_line", 1), ch.get("end_line", 1)
            )

        # Step D: 1-Hop Code Expansion (POJO / DTO / Config referenced by top operator chunks)
        expanded_1hop: list[dict[str, Any]] = []
        if expand_1hop and final_chunks:
            expanded_1hop = self._expand_1hop(final_chunks[:3], max_extra=3)
            for ch in expanded_1hop:
                ch["source_link"] = build_gitlab_link(
                    ch["repo_name"], ch["file_path"], ch.get("start_line", 1), ch.get("end_line", 1)
                )

        return {
            "mode": self.mode,
            "query": query,
            "scoped_jobs": scoped_jobs,
            "reranker_used": reranked_used,
            "result_count": len(final_chunks),
            "results": final_chunks,
            "related_1hop_chunks": expanded_1hop,
        }

    def _coarse_search_json(
        self, query: str, scoped_jobs: list[str], limit: int
    ) -> list[dict[str, Any]]:
        q_tokens = tokenize(query)
        n_docs = max(1, len(self._chunks))
        k1, b = 1.5, 0.75
        scoped_set = {j.lower() for j in scoped_jobs}

        scored: list[tuple[float, dict[str, Any]]] = []
        for idx, ch in enumerate(self._chunks):
            if scoped_set and ch["job_id"].lower() not in scoped_set:
                continue
            tf = self._chunk_tf[idx]
            dl = sum(tf.values()) or 1
            score = 0.0
            for qt in q_tokens:
                freq = tf.get(qt, 0)
                if freq <= 0:
                    continue
                df = self._df.get(qt, 1)
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                score += idf * (freq * (k1 + 1)) / (freq + k1 * (1 - b + b * dl / self._avg_dl))
            if score > 0 or scoped_set:
                item = dict(ch)
                item["score"] = round(score, 4)
                scored.append((score, item))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:limit]]

    def _coarse_search_pg(
        self, query: str, scoped_jobs: list[str], limit: int
    ) -> list[dict[str, Any]]:
        import psycopg

        where_job = "AND job_id = ANY(%s)" if scoped_jobs else ""
        q_vec = None
        if self.embedding_url:
            try:
                vec = call_embedding_api(
                    query, self.embedding_url, self.embedding_key, self.embedding_model, timeout=8
                )
                if vec:
                    q_vec = "[" + ",".join(f"{x:.6f}" for x in vec) + "]"
            except Exception:
                # Graceful degradation: if BGE-M3 is busy/timed out, continue with PG keyword search
                q_vec = None

        fts_ranks: dict[str, int] = {}
        vec_ranks: dict[str, int] = {}
        rows_by_id: dict[str, dict[str, Any]] = {}

        # Extract meaningful search keywords (English/code identifiers + Chinese 2-grams + bilingual aliases)
        keywords = expand_bilingual_keywords(query)
        if not keywords and query.strip():
            keywords = [query.strip().lower()]

        # Core high-signal terms (exclude generic filler words like 逻辑/怎么/实现/是什么)
        stop_words = {"逻辑", "怎么", "实现", "什么", "哪些", "如何", "是否", "代码", "计算", "分析", "处理"}
        core_keywords = [k for k in keywords if k not in stop_words] or keywords

        with psycopg.connect(self.pg_dsn) as conn:
            with conn.cursor() as cur:
                # 1) Full-text multi-keyword coverage + occurrence frequency + symbol/type boost (no 6k truncation!)
                patterns = [f"%{kw}%" for kw in core_keywords]
                kw_sql = f"""
                WITH kw AS (SELECT unnest(%s::text[]) AS pat, unnest(%s::text[]) AS raw_kw)
                SELECT c.chunk_id, c.job_id, c.repo_name, c.chunk_type, c.file_path, c.symbol,
                       c.start_line, c.end_line, c.calls, c.business_summary, c.code_text, c.metadata,
                       (
                           -- Distinct keyword coverage across full code_text
                           2.0 * (
                               SELECT count(*)::float FROM kw
                               WHERE (c.symbol || ' ' || c.business_summary || ' ' || c.code_text) ILIKE kw.pat
                           )
                           -- Higher weight when keyword appears in symbol / summary
                           + 3.0 * (
                               SELECT count(*)::float FROM kw
                               WHERE (c.symbol || ' ' || c.business_summary) ILIKE kw.pat
                           )
                           -- Term frequency boost (log-scaled occurrence count in full text, capped per term)
                           + (
                               SELECT COALESCE(SUM(
                                   LEAST(
                                       (length(lower(c.code_text)) - length(replace(lower(c.code_text), kw.raw_kw, '')))
                                       / GREATEST(length(kw.raw_kw), 1),
                                       20
                                   )
                               ), 0)::float * 0.25
                               FROM kw
                               WHERE c.code_text ILIKE kw.pat
                           )
                           -- Prefer executable logic & runtime config over passive DTO/DDL
                           + CASE
                               WHEN c.chunk_type IN ('flink_operator', 'flink_main', 'flink_config', 'sql_task') THEN 1.5
                               ELSE 0.0
                             END
                       ) AS kw_score
                FROM rag_code_chunks c
                WHERE EXISTS (
                    SELECT 1 FROM kw
                    WHERE (c.symbol || ' ' || c.business_summary || ' ' || c.code_text) ILIKE kw.pat
                )
                {where_job}
                ORDER BY kw_score DESC
                LIMIT %s
                """
                params: list[Any] = [patterns, core_keywords]
                if scoped_jobs:
                    params.append(scoped_jobs)
                params.append(limit)
                cur.execute(kw_sql, params)
                for rank_idx, r in enumerate(cur.fetchall(), start=1):
                    cid = r[0]
                    fts_ranks[cid] = rank_idx
                    ch = self._row_to_chunk(r)
                    ch["kw_score"] = round(float(r[12] or 0.0), 4)
                    rows_by_id[cid] = ch

                # 2) Vector cosine similarity (filter out low-similarity noise < 0.48)
                if q_vec:
                    vec_sql = f"""
                    SELECT chunk_id, job_id, repo_name, chunk_type, file_path, symbol,
                           start_line, end_line, calls, business_summary, code_text, metadata,
                           1 - (embedding <=> %s::vector) AS vec_score
                    FROM rag_code_chunks
                    WHERE embedding IS NOT NULL
                      AND (1 - (embedding <=> %s::vector)) >= 0.48
                    {where_job}
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """
                    v_params: list[Any] = [q_vec, q_vec]
                    if scoped_jobs:
                        v_params.append(scoped_jobs)
                    v_params.extend([q_vec, limit])
                    cur.execute(vec_sql, v_params)
                    for rank_idx, r in enumerate(cur.fetchall(), start=1):
                        cid = r[0]
                        vec_ranks[cid] = rank_idx
                        rows_by_id.setdefault(cid, self._row_to_chunk(r))

        # Weighted RRF Fusion (k = 60) + normalized keyword strength tie-breaker
        k = 60
        fused: list[tuple[float, dict[str, Any]]] = []
        for cid, ch in rows_by_id.items():
            rrf = 0.0
            if cid in fts_ranks:
                rrf += 1.6 / (k + fts_ranks[cid])
                rrf += 0.0005 * min(float(ch.get("kw_score", 0.0)), 40.0)
            if cid in vec_ranks:
                rrf += 0.8 / (k + vec_ranks[cid])
            ch["score"] = round(rrf, 6)
            fused.append((rrf, ch))

        fused.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in fused[:limit]]

    def _expand_1hop(
        self, top_chunks: list[dict[str, Any]], max_extra: int = 3
    ) -> list[dict[str, Any]]:
        seen_ids = {c["chunk_id"] for c in top_chunks}
        extra: list[dict[str, Any]] = []

        if self.mode == "json_fallback":
            for ch in top_chunks:
                jid = ch["job_id"]
                calls = set(ch.get("calls", []))
                if not calls:
                    continue
                for sibling in self._chunks_by_job.get(jid, []):
                    if sibling["chunk_id"] in seen_ids:
                        continue
                    sname = sibling.get("metadata", {}).get("simple_name", "")
                    if sname in calls or sibling["symbol"] in calls:
                        seen_ids.add(sibling["chunk_id"])
                        item = dict(sibling)
                        item["expanded_from"] = ch["symbol"]
                        extra.append(item)
                        if len(extra) >= max_extra:
                            return extra
            return extra

        import psycopg

        with psycopg.connect(self.pg_dsn) as conn:
            with conn.cursor() as cur:
                for ch in top_chunks:
                    calls = ch.get("calls", [])
                    if not calls:
                        continue
                    cur.execute(
                        """
                        SELECT chunk_id, job_id, repo_name, chunk_type, file_path, symbol,
                               start_line, end_line, calls, business_summary, code_text, metadata, 0.0
                        FROM rag_code_chunks
                        WHERE job_id = %s
                          AND (metadata->>'simple_name' = ANY(%s) OR symbol = ANY(%s))
                        LIMIT %s
                        """,
                        (ch["job_id"], calls, calls, max_extra),
                    )
                    for r in cur.fetchall():
                        item = self._row_to_chunk(r)
                        if item["chunk_id"] not in seen_ids:
                            seen_ids.add(item["chunk_id"])
                            item["expanded_from"] = ch["symbol"]
                            extra.append(item)
                            if len(extra) >= max_extra:
                                return extra
        return extra

    # ------------------------------------------------------------------
    # 4. Lineage-Guided Multi-Hop Context Chaining (Upstream -> Core -> Downstream)
    # ------------------------------------------------------------------
    def build_lineage_chain(
        self,
        query: str,
        initial_results: list[dict[str, Any]],
        target_asset: str = "",
        max_chain_jobs: int = 5,
    ) -> dict[str, Any]:
        """Build an ordered upstream -> core -> downstream job chain with targeted code & Nacos chunks per hop."""
        seed = target_asset.strip()
        seed_is_job = False
        if not seed and initial_results:
            seed = initial_results[0].get("job_id", "")
            seed_is_job = True
        if not seed:
            return {"enabled": False, "seed": "", "chain_edges": [], "stages": []}

        up = self.query_lineage(target=seed, direction="upstream", max_hops=2)
        down = self.query_lineage(target=seed, direction="downstream", max_hops=2)

        # Merge unique lineage edges around seed
        seen_e: set[tuple[str, str, str, str]] = set()
        chain_edges: list[dict[str, Any]] = []
        for e in up.get("edges", []) + down.get("edges", []):
            key = (e["src_type"], e["src_name"], e["dst_type"], e["dst_name"])
            if key not in seen_e:
                seen_e.add(key)
                chain_edges.append(e)

        # Prioritize jobs that also appeared in initial retrieval hits
        hit_rank: dict[str, int] = {}
        for idx, ch in enumerate(initial_results):
            jid = ch.get("job_id", "")
            if jid and jid not in hit_rank:
                hit_rank[jid] = idx

        up_jobs = [j for j in up.get("related_jobs", []) if j != seed]
        down_jobs = [j for j in down.get("related_jobs", []) if j != seed and j not in up_jobs]
        core_jobs = [seed] if seed_is_job else []
        if not core_jobs and initial_results:
            top_jid = initial_results[0].get("job_id", "")
            if top_jid:
                core_jobs = [top_jid]
                up_jobs = [j for j in up_jobs if j != top_jid]
                down_jobs = [j for j in down_jobs if j != top_jid]

        up_jobs.sort(key=lambda j: (0 if j in hit_rank else 1, hit_rank.get(j, 999), j))
        down_jobs.sort(key=lambda j: (0 if j in hit_rank else 1, hit_rank.get(j, 999), j))

        # Assemble ordered chain (cap total jobs to keep LLM context focused)
        ordered: list[tuple[str, str]] = []
        for j in up_jobs[:2]:
            ordered.append(("upstream", j))
        for j in core_jobs[:1]:
            ordered.append(("core", j))
        remaining = max(0, max_chain_jobs - len(ordered))
        for j in down_jobs[:remaining]:
            ordered.append(("downstream", j))

        # Fetch Job Card + targeted chunks (top relevant + Nacos config) for each job in chain
        stages: list[dict[str, Any]] = []
        for stage_role, jid in ordered:
            card_res = self.get_job_card(jid)
            jcard = (card_res.get("jobs") or [None])[0]
            scoped = self.search_code_and_logic(
                query=query, job_id=jid, top_k=2, expand_1hop=False
            )
            hop_chunks = list(scoped.get("results", []))

            # Ensure sanitized Nacos config chunk is included if present for this job
            if not any(c.get("chunk_id", "").endswith("::nacos_config") for c in hop_chunks):
                nacos_scoped = self.search_code_and_logic(
                    query="nacos.properties", job_id=jid, top_k=1, expand_1hop=False
                )
                for nc in nacos_scoped.get("results", []):
                    if nc.get("chunk_id", "").endswith("::nacos_config"):
                        hop_chunks.append(nc)
                        break

            stages.append(
                {
                    "stage": stage_role,
                    "job_id": jid,
                    "job_card": jcard,
                    "chunks": hop_chunks,
                }
            )

        return {
            "enabled": len(stages) >= 2,
            "seed": seed,
            "chain_edges": chain_edges[:25],
            "stages": stages,
        }

    @staticmethod
    def _row_to_chunk(r: tuple[Any, ...]) -> dict[str, Any]:
        return {
            "chunk_id": r[0],
            "job_id": r[1],
            "repo_name": r[2],
            "chunk_type": r[3],
            "file_path": r[4],
            "symbol": r[5],
            "start_line": r[6],
            "end_line": r[7],
            "calls": r[8] or [],
            "business_summary": r[9] or "",
            "code_text": r[10] or "",
            "metadata": r[11] or {},
        }

    def analyze_impact(self, target: str, max_hops: int = 5) -> dict[str, Any]:
        """Calculate downstream Blast Radius (risk level, direct/indirect jobs, tables, topics)."""
        down = self.query_lineage(target=target, direction="downstream", max_hops=max_hops)
        edges = down.get("edges", [])
        direct_jobs: set[str] = set()
        indirect_jobs: set[str] = set()
        affected_tables: set[str] = set()
        affected_topics: set[str] = set()
        for e in edges:
            hop = int(e.get("hop", 1))
            if e.get("dst_type") == "job":
                if hop == 1:
                    direct_jobs.add(e["dst_name"])
                else:
                    indirect_jobs.add(e["dst_name"])
            elif e.get("dst_type") == "table":
                affected_tables.add(e["dst_name"])
            elif e.get("dst_type") == "kafka_topic":
                affected_topics.add(e["dst_name"])

        indirect_only = sorted(indirect_jobs - direct_jobs)
        all_jobs = sorted(direct_jobs | indirect_jobs)
        total_impact = len(all_jobs) + len(affected_tables)
        risk_level = "HIGH" if total_impact >= 8 else ("MEDIUM" if total_impact >= 3 else "LOW")

        return {
            "mode": down.get("mode", self.mode),
            "target": target,
            "max_hops": max_hops,
            "risk_level": risk_level,
            "total_downstream_jobs": len(all_jobs),
            "direct_jobs": sorted(direct_jobs),
            "indirect_jobs": indirect_only,
            "affected_tables": sorted(affected_tables),
            "affected_topics": sorted(affected_topics),
            "total_edges": len(edges),
            "edges": edges[:120],
        }

    # ------------------------------------------------------------------
    # Lightweight Metric Catalog & Business-Table -> Impacted Metrics
    # ------------------------------------------------------------------
    def _pg_conn(self) -> Any:
        import psycopg

        return psycopg.connect(self.pg_dsn)

    def _ensure_metrics_table(self, conn: Any) -> None:
        with conn.cursor() as cur:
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
                );
                CREATE INDEX IF NOT EXISTS idx_rag_metrics_asset ON rag_metrics (lower(asset_name));
                CREATE INDEX IF NOT EXISTS idx_rag_metrics_repo ON rag_metrics (repo_name);
                CREATE INDEX IF NOT EXISTS idx_rag_metrics_source ON rag_metrics (source_type);
                """
            )

    def query_metric_impact(self, target: str, max_hops: int = 5) -> dict[str, Any]:
        """Given a business table, Kafka topic, or job, deterministically list all impacted downstream metrics."""
        impact = self.analyze_impact(target=target, max_hops=max_hops)
        # Track minimum hop for every affected asset (target itself is hop 0)
        asset_hops: dict[str, int] = {}
        t_low = target.strip().lower()
        if t_low:
            asset_hops[t_low] = 0
            asset_hops[t_low.split(".")[-1]] = 0

        for e in impact.get("edges", []):
            hop = int(e.get("hop", 1))
            for key_t, key_n in (("dst_type", "dst_name"), ("src_type", "src_name")):
                ntype = e.get(key_t, "")
                nname = str(e.get(key_n, "")).strip().lower()
                if not nname or ntype not in ("table", "kafka_topic", "pg_cdc"):
                    continue
                if key_t == "src_type" and hop > 1:
                    continue
                h_val = 0 if (key_t == "src_type" and nname == t_low) else hop
                if nname not in asset_hops or h_val < asset_hops[nname]:
                    asset_hops[nname] = h_val
                leaf = nname.split(".")[-1]
                if leaf not in asset_hops or h_val < asset_hops[leaf]:
                    asset_hops[leaf] = h_val

        matched_metrics: list[dict[str, Any]] = []
        if self.mode == "postgres" and asset_hops:
            keys = sorted(asset_hops.keys())
            with self._pg_conn() as conn:
                self._ensure_metrics_table(conn)
                conn.commit()
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT metric_id, metric_name, metric_code, asset_name, column_name,
                               expression, description, domain, source_type, repo_name, job_id
                        FROM rag_metrics
                        WHERE lower(asset_name) = ANY(%s)
                           OR lower(split_part(asset_name, '.', array_length(string_to_array(asset_name, '.'), 1))) = ANY(%s)
                        ORDER BY (source_type = 'manual') DESC, asset_name, column_name
                        LIMIT 400
                        """,
                        (keys, keys),
                    )
                    for r in cur.fetchall():
                        a_low = (r[3] or "").lower()
                        a_leaf = a_low.split(".")[-1]
                        hop = asset_hops.get(a_low, asset_hops.get(a_leaf, 1))
                        matched_metrics.append(
                            {
                                "metric_id": r[0],
                                "metric_name": r[1],
                                "metric_code": r[2] or "",
                                "asset_name": r[3],
                                "column_name": r[4] or "",
                                "expression": r[5] or "",
                                "description": r[6] or "",
                                "domain": r[7] or "",
                                "source_type": r[8] or "sql_auto",
                                "repo_name": r[9] or "",
                                "job_id": r[10] or "",
                                "hop": hop,
                            }
                        )

        matched_metrics.sort(key=lambda m: (m["hop"], 0 if m["source_type"] == "manual" else 1, m["asset_name"], m["column_name"]))
        impacted_assets_with_metrics = sorted({m["asset_name"] for m in matched_metrics})
        return {
            "mode": self.mode,
            "target": target,
            "max_hops": max_hops,
            "risk_level": impact["risk_level"],
            "affected_metrics_count": len(matched_metrics),
            "affected_metric_assets_count": len(impacted_assets_with_metrics),
            "total_downstream_jobs": impact["total_downstream_jobs"],
            "direct_jobs": impact["direct_jobs"],
            "indirect_jobs": impact["indirect_jobs"],
            "affected_tables": impact["affected_tables"],
            "affected_topics": impact["affected_topics"],
            "total_edges": impact["total_edges"],
            "metrics": matched_metrics,
        }

    def list_metrics(
        self, keyword: str = "", asset: str = "", source_type: str = "", limit: int = 200
    ) -> dict[str, Any]:
        if self.mode != "postgres":
            return {"mode": self.mode, "summary": {"total": 0, "sql_auto": 0, "manual": 0, "assets": 0}, "metrics": []}

        with self._pg_conn() as conn:
            self._ensure_metrics_table(conn)
            conn.commit()
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT COUNT(*),
                           COUNT(*) FILTER (WHERE source_type = 'sql_auto'),
                           COUNT(*) FILTER (WHERE source_type = 'manual'),
                           COUNT(DISTINCT lower(asset_name))
                    FROM rag_metrics
                    """
                )
                s_row = cur.fetchone() or (0, 0, 0, 0)

                conds: list[str] = []
                params: list[Any] = []
                if keyword.strip():
                    kw = f"%{keyword.strip()}%"
                    conds.append("(metric_name ILIKE %s OR metric_code ILIKE %s OR asset_name ILIKE %s OR column_name ILIKE %s OR description ILIKE %s)")
                    params.extend([kw, kw, kw, kw, kw])
                if asset.strip():
                    conds.append("asset_name ILIKE %s")
                    params.append(f"%{asset.strip()}%")
                if source_type.strip() in ("sql_auto", "manual"):
                    conds.append("source_type = %s")
                    params.append(source_type.strip())

                where_sql = ("WHERE " + " AND ".join(conds)) if conds else ""
                params.append(max(1, min(limit, 500)))
                cur.execute(
                    f"""
                    SELECT metric_id, metric_name, metric_code, asset_name, column_name,
                           expression, description, domain, source_type, repo_name, job_id,
                           to_char(updated_at, 'YYYY-MM-DD HH24:MI:SS')
                    FROM rag_metrics
                    {where_sql}
                    ORDER BY (source_type = 'manual') DESC, updated_at DESC, asset_name, column_name
                    LIMIT %s
                    """,
                    params,
                )
                rows = [
                    {
                        "metric_id": r[0],
                        "metric_name": r[1],
                        "metric_code": r[2] or "",
                        "asset_name": r[3],
                        "column_name": r[4] or "",
                        "expression": r[5] or "",
                        "description": r[6] or "",
                        "domain": r[7] or "",
                        "source_type": r[8] or "sql_auto",
                        "repo_name": r[9] or "",
                        "job_id": r[10] or "",
                        "updated_at": r[11] or "",
                    }
                    for r in cur.fetchall()
                ]
        return {
            "mode": self.mode,
            "summary": {
                "total": int(s_row[0] or 0),
                "sql_auto": int(s_row[1] or 0),
                "manual": int(s_row[2] or 0),
                "assets": int(s_row[3] or 0),
            },
            "metrics": rows,
        }

    def upsert_metrics(self, items: list[dict[str, Any]], default_source_type: str = "manual") -> dict[str, Any]:
        if self.mode != "postgres":
            raise RuntimeError("Metric catalog requires PostgreSQL mode")
        saved = 0
        with self._pg_conn() as conn:
            self._ensure_metrics_table(conn)
            with conn.cursor() as cur:
                for it in items:
                    if not isinstance(it, dict):
                        continue
                    asset_name = str(it.get("asset_name", "")).strip().lower()
                    metric_name = str(it.get("metric_name", "")).strip()
                    column_name = str(it.get("column_name", "")).strip().lower()
                    if not asset_name or not (metric_name or column_name):
                        continue
                    if not metric_name:
                        metric_name = column_name
                    source_type = str(it.get("source_type", default_source_type)).strip() or default_source_type
                    if source_type not in ("sql_auto", "manual"):
                        source_type = "manual"
                    metric_code = str(it.get("metric_code", column_name)).strip()
                    metric_id = str(it.get("metric_id", "")).strip()
                    if not metric_id:
                        prefix = "manual" if source_type == "manual" else "sql"
                        slug = column_name or metric_code or metric_name
                        metric_id = f"{prefix}::{asset_name}::{slug}"
                    cur.execute(
                        """
                        INSERT INTO rag_metrics (
                            metric_id, metric_name, metric_code, asset_name, column_name,
                            expression, description, domain, source_type, repo_name, job_id, updated_at
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW())
                        ON CONFLICT (metric_id) DO UPDATE SET
                            metric_name = EXCLUDED.metric_name,
                            metric_code = EXCLUDED.metric_code,
                            asset_name = EXCLUDED.asset_name,
                            column_name = EXCLUDED.column_name,
                            expression = EXCLUDED.expression,
                            description = EXCLUDED.description,
                            domain = EXCLUDED.domain,
                            source_type = EXCLUDED.source_type,
                            repo_name = EXCLUDED.repo_name,
                            job_id = EXCLUDED.job_id,
                            updated_at = NOW()
                        """,
                        (
                            metric_id,
                            metric_name,
                            metric_code,
                            asset_name,
                            column_name,
                            str(it.get("expression", "")).strip()[:500],
                            str(it.get("description", "")).strip()[:500],
                            str(it.get("domain", "")).strip()[:80],
                            source_type,
                            str(it.get("repo_name", "")).strip(),
                            str(it.get("job_id", "")).strip(),
                        ),
                    )
                    saved += 1
            conn.commit()
        return {"saved": saved}

    def delete_metric(self, metric_id: str) -> dict[str, Any]:
        if self.mode != "postgres":
            raise RuntimeError("Metric catalog requires PostgreSQL mode")
        with self._pg_conn() as conn:
            self._ensure_metrics_table(conn)
            with conn.cursor() as cur:
                cur.execute("DELETE FROM rag_metrics WHERE metric_id = %s", (metric_id,))
                deleted = cur.rowcount or 0
            conn.commit()
        return {"metric_id": metric_id, "deleted": deleted}

    def extract_metrics_from_stored_sql(self) -> dict[str, Any]:
        """Fast static backfill: extract metric definitions from all already-synced SQL chunks in PG (zero LLM)."""
        if self.mode != "postgres":
            raise RuntimeError("Metric extraction requires PostgreSQL mode")
        from parsers.sql_parser import extract_metric_definitions

        extracted_rows: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        chunks_scanned = 0

        with self._pg_conn() as conn:
            self._ensure_metrics_table(conn)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT c.job_id, c.repo_name, c.code_text, c.metadata, j.sinks
                    FROM rag_code_chunks c
                    JOIN rag_jobs j ON j.job_id = c.job_id
                    WHERE c.chunk_type = 'sql_task'
                    ORDER BY c.job_id, c.chunk_id
                    """
                )
                sql_rows = cur.fetchall()

            for job_id, repo_name, code_text, meta, sinks in sql_rows:
                chunks_scanned += 1
                meta_d = meta if isinstance(meta, dict) else {}
                dialect = str(meta_d.get("dialect", "postgres") or "postgres")
                fb_targets = list(meta_d.get("targets") or [])
                if not fb_targets and isinstance(sinks, list):
                    fb_targets = [s.get("name", "") for s in sinks if isinstance(s, dict) and s.get("name")]
                mdefs = extract_metric_definitions(
                    sql_text=code_text or "",
                    dialect=dialect,
                    fallback_targets=fb_targets,
                )
                for md in mdefs:
                    mid = f"sql::{md['asset_name']}::{md['column_name']}"
                    if mid in seen_ids:
                        continue
                    seen_ids.add(mid)
                    extracted_rows.append(
                        {
                            "metric_id": mid,
                            "metric_name": md["metric_name"],
                            "metric_code": md["metric_code"],
                            "asset_name": md["asset_name"],
                            "column_name": md["column_name"],
                            "expression": md["expression"],
                            "description": md["description"],
                            "source_type": "sql_auto",
                            "repo_name": repo_name or "",
                            "job_id": job_id or "",
                        }
                    )

            with conn.cursor() as cur:
                cur.execute("DELETE FROM rag_metrics WHERE source_type = 'sql_auto'")
            conn.commit()

        upsert_res = self.upsert_metrics(extracted_rows, default_source_type="sql_auto")
        assets_covered = len({r["asset_name"] for r in extracted_rows})
        return {
            "chunks_scanned": chunks_scanned,
            "metrics_extracted": upsert_res["saved"],
            "assets_covered": assets_covered,
        }
