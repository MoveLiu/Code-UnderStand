#!/usr/bin/env python3
"""
Standard MCP Server for DW Code RAG (Flink Java DataStream + Offline SQL).
Exposes 4 tools for AI IDEs (Cursor / Antigravity / Claude) and Dify MCP:
  1. query_lineage          - Multi-hop upstream/downstream lineage for tables, Kafka topics, or jobs
  2. search_code_and_logic  - Hybrid search (BM25 + pgvector) + Rerank + 1-Hop POJO/Config expansion
  3. get_job_card           - Full Job Topology Card (sources, sinks, Window/Watermark/TTL/SideOutput)
  4. get_recent_mr_diff     - Recent GitLab commits & merged MRs for regression troubleshooting
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as _MCPServer

from retrieval.engine import CodeRagEngine
from retrieval.gitlab_diff import get_recent_mr_diff as _get_recent_mr_diff

mcp = _MCPServer("Code-UnderStand")
_engine: CodeRagEngine | None = None


def _get_engine() -> CodeRagEngine:
    global _engine
    if _engine is None:
        _engine = CodeRagEngine()
    return _engine


@mcp.tool()
def query_lineage(
    target: str, direction: str = "upstream", max_hops: int = 4
) -> str:
    """Query multi-hop upstream or downstream data lineage for a table, Kafka topic, or job_id.

    Args:
        target: Table name (e.g. 'dws.order_day_data'), Kafka topic (e.g. 'ods-order-status'), or job_id.
        direction: 'upstream' or 'downstream'.
        max_hops: Maximum graph traversal depth (default 4).
    """
    res = _get_engine().query_lineage(target=target, direction=direction, max_hops=max_hops)
    return json.dumps(res, ensure_ascii=False, indent=2)


@mcp.tool()
def search_code_and_logic(
    query: str,
    target_asset: str = "",
    job_id: str = "",
    top_k: int = 6,
    expand_1hop: bool = True,
) -> str:
    """Search Flink Java DataStream operators, POJOs, and offline SQL logic using Hybrid Search + Rerank + 1-Hop expansion.

    Args:
        query: Natural language question or code symbol / metric name.
        target_asset: Optional table or Kafka topic name to narrow scope via lineage first.
        job_id: Optional exact job_id filter.
        top_k: Number of top chunks to return (default 6).
        expand_1hop: Whether to attach 1-hop referenced POJO/Config classes (default True).
    """
    res = _get_engine().search_code_and_logic(
        query=query,
        target_asset=target_asset,
        job_id=job_id,
        top_k=top_k,
        expand_1hop=expand_1hop,
    )
    # Trim code_text slightly to avoid overflowing LLM context window
    for bucket in ("results", "related_1hop_chunks"):
        for ch in res.get(bucket, []):
            code = ch.get("code_text", "")
            if len(code) > 4000:
                ch["code_text"] = code[:4000] + "\n... [truncated]"
    return json.dumps(res, ensure_ascii=False, indent=2)


@mcp.tool()
def get_job_card(job_query: str) -> str:
    """Get structured Job Topology Card (sources, sinks, operators, Window/Watermark/StateTTL/SideOutput).

    Args:
        job_query: Repo name (e.g. 'order-status-exec-flink') or full/partial job_id.
    """
    res = _get_engine().get_job_card(job_query=job_query)
    return json.dumps(res, ensure_ascii=False, indent=2)


@mcp.tool()
def analyze_impact(target: str, max_hops: int = 5) -> str:
    """Calculate downstream Blast Radius (risk level, affected jobs, depth distribution) for a table, topic, or job.

    Args:
        target: Table name, Kafka topic, or job_id.
        max_hops: Maximum downstream traversal depth (default 5).
    """
    res = _get_engine().analyze_impact(target=target, max_hops=max_hops)
    return json.dumps(res, ensure_ascii=False, indent=2)


@mcp.tool()
def query_metric_impact(target: str, max_hops: int = 5) -> str:
    """Deterministically list all downstream business metrics impacted by a table, Kafka topic, or job.

    Args:
        target: Upstream business table name, Kafka topic, or job_id.
        max_hops: Maximum downstream traversal depth (default 5).
    """
    res = _get_engine().query_metric_impact(target=target, max_hops=max_hops)
    return json.dumps(res, ensure_ascii=False, indent=2)


@mcp.tool()
def trace_lineage_chain(
    query: str,
    target_asset: str = "",
    top_k: int = 5,
    max_chain_jobs: int = 5,
) -> str:
    """Trace an end-to-end upstream -> core -> downstream job chain with ordered code chunks and Nacos configs.

    Args:
        query: Business question or logic to trace across multiple jobs.
        target_asset: Optional starting table, Kafka topic, or job_id.
        top_k: Initial retrieval hits used to locate the core job (default 5).
        max_chain_jobs: Maximum number of chained jobs (default 5).
    """
    eng = _get_engine()
    search_res = eng.search_code_and_logic(
        query=query, target_asset=target_asset, top_k=top_k, expand_1hop=False
    )
    chain = eng.build_lineage_chain(
        query=query,
        initial_results=search_res.get("results", []),
        target_asset=target_asset,
        max_chain_jobs=max_chain_jobs,
    )
    for st in chain.get("stages", []):
        for ch in st.get("chunks", []):
            code = ch.get("code_text", "")
            if len(code) > 2400:
                ch["code_text"] = code[:2400] + "\n... [truncated]"
    return json.dumps(chain, ensure_ascii=False, indent=2)


@mcp.tool()
def get_recent_mr_diff(repo_name: str, days: int = 7, max_commits: int = 5) -> str:
    """Query recent GitLab commits and merged MRs for a repository to check recent code changes.

    Args:
        repo_name: GitLab repository name (e.g. 'order-status-exec-flink').
        days: Lookback window in days (default 7).
        max_commits: Maximum commits to inspect (default 5).
    """
    res = _get_recent_mr_diff(repo_name=repo_name, days=days, max_commits=max_commits)
    return json.dumps(res, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    transport = "stdio"
    if len(sys.argv) > 1 and sys.argv[1] in ("stdio", "sse", "streamable-http"):
        transport = sys.argv[1]
    mcp.run(transport=transport)
