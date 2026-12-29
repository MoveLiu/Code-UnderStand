#!/usr/bin/env python3
"""
Stage 1 Lineage & Artifact Verification Tool.
Supports both offline JSON verification (no PG required) and live PostgreSQL recursive CTE verification.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any


def verify_from_json(artifacts_path: Path, target: str, direction: str, max_hops: int) -> None:
    artifacts: list[dict[str, Any]] = json.loads(artifacts_path.read_text(encoding="utf-8"))

    upstream_adj: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    downstream_adj: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    jobs_by_id: dict[str, dict[str, Any]] = {}

    for art in artifacts:
        jid = art["job_id"]
        jobs_by_id[jid] = art
        lineage = art.get("lineage", {})
        for s in lineage.get("sources", []):
            src_key = s["name"].lower()
            downstream_adj[src_key].append((jid, "job", s.get("confidence", "explicit")))
            upstream_adj[jid.lower()].append((s["name"], s["type"], s.get("confidence", "explicit")))
        for t in lineage.get("sinks", []):
            dst_key = t["name"].lower()
            downstream_adj[jid.lower()].append((t["name"], t["type"], t.get("confidence", "explicit")))
            upstream_adj[dst_key].append((jid, "job", t.get("confidence", "explicit")))

    print(f"=== Loaded {len(artifacts)} Jobs | Total Chunks: {sum(len(a.get('chunks', [])) for a in artifacts)} ===")
    for art in artifacts[:10]:
        lin = art.get("lineage", {})
        sf = art.get("stream_features", {})
        print(
            f"  - [{art['job_type']}] {art['job_id']} | "
            f"sources={len(lin.get('sources', []))} sinks={len(lin.get('sinks', []))} "
            f"chunks={len(art.get('chunks', []))}"
        )
        if sf:
            print(
                f"      stream: ops={len(sf.get('operators', []))} "
                f"win={len(sf.get('windows', []))} wm={len(sf.get('watermarks', []))} "
                f"ttl={len(sf.get('state_ttls', []))} sideOut={len(sf.get('side_outputs', []))} "
                f"bcast={len(sf.get('broadcast_states', []))}"
            )

    if not target:
        return

    adj = upstream_adj if direction == "upstream" else downstream_adj
    print(f"\n=== Lineage Trace ({direction}, max_hops={max_hops}) for: {target} ===")
    q = deque([(target.lower(), 0)])
    visited = {target.lower()}
    found_any = False

    while q:
        curr, depth = q.popleft()
        if depth >= max_hops:
            continue
        for nxt, ntype, conf in adj.get(curr, []):
            found_any = True
            indent = "  " * (depth + 1)
            arrow = "<-" if direction == "upstream" else "->"
            print(f"{indent}[hop {depth + 1}] {arrow} ({ntype}, {conf}) {nxt}")
            if nxt.lower() not in visited:
                visited.add(nxt.lower())
                q.append((nxt.lower(), depth + 1))

    if not found_any:
        print("  (No direct lineage edges matched. Check exact table/topic/job_id name.)")


def verify_from_pg(dsn: str, target: str, direction: str, max_hops: int) -> None:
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
        SELECT DISTINCT hop, src_type, src_name, dst_type, dst_name, confidence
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
        SELECT DISTINCT hop, src_type, src_name, dst_type, dst_name, confidence
        FROM trace ORDER BY hop, dst_name;
        """

    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (target, max_hops))
            rows = cur.fetchall()
            print(f"=== PG Recursive CTE ({direction}) for: {target} ({len(rows)} edges) ===")
            for hop, st, sn, dt, dn, conf in rows:
                print(f"  [hop {hop}] ({st}) {sn} --> ({dt}) {dn} [{conf}]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Stage 1 lineage & job artifacts")
    parser.add_argument("--artifacts", default="", help="Offline JSON artifacts path")
    parser.add_argument("--pg-dsn", default="", help="Live PostgreSQL DSN (if provided, queries PG)")
    parser.add_argument("--target", default="", help="Table, Kafka topic, or job_id to trace")
    parser.add_argument("--direction", choices=["upstream", "downstream"], default="upstream")
    parser.add_argument("--max-hops", type=int, default=4)
    args = parser.parse_args()

    if args.pg_dsn:
        verify_from_pg(args.pg_dsn, args.target, args.direction, args.max_hops)
    elif args.artifacts:
        verify_from_json(Path(args.artifacts), args.target, args.direction, args.max_hops)
    else:
        raise SystemExit("Provide either --artifacts <json> or --pg-dsn <dsn>")


if __name__ == "__main__":
    main()
