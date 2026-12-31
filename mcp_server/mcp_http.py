#!/usr/bin/env python3
"""
MCP Streamable HTTP (JSON-RPC 2.0) protocol handler & shared 6-tool registry for Code-UnderStand.
Mounts directly on the existing HTTP server at `/mcp` (zero extra port or container required).
Compatible with Cursor, Antigravity, Claude Desktop/Code, Windsurf, Dify, and standard MCP clients.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

from retrieval.engine import CodeRagEngine
from retrieval.gitlab_diff import get_recent_mr_diff

MCP_SERVER_NAME = "Code-UnderStand"
MCP_SERVER_VERSION = "1.2.0"
SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION = "2025-03-26"

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "query_lineage",
        "title": "多跳上下游血缘查询",
        "description": (
            "Query multi-hop upstream, downstream, or bidirectional data lineage for a table, "
            "Kafka topic, or Flink/SQL job_id."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Table name (e.g. 'dws.order_day_data'), Kafka topic, or job_id.",
                },
                "direction": {
                    "type": "string",
                    "enum": ["upstream", "downstream", "both"],
                    "default": "upstream",
                    "description": "Lineage traversal direction.",
                },
                "max_hops": {
                    "type": "integer",
                    "default": 4,
                    "minimum": 1,
                    "maximum": 8,
                    "description": "Maximum graph traversal depth.",
                },
            },
            "required": ["target"],
        },
        "example_args": {
            "target": "ods-order-status",
            "direction": "both",
            "max_hops": 3,
        },
    },
    {
        "name": "search_code_and_logic",
        "title": "混合代码检索 + 1-Hop 关联展开",
        "description": (
            "Search Flink Java DataStream operators, POJOs, Nacos configs, and offline SQL logic "
            "using Hybrid Search (Full-text + pgvector) + optional Rerank + 1-Hop class/config expansion."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language question, business metric, or code symbol.",
                },
                "target_asset": {
                    "type": "string",
                    "default": "",
                    "description": "Optional table or Kafka topic to narrow search scope via lineage.",
                },
                "job_id": {
                    "type": "string",
                    "default": "",
                    "description": "Optional exact job_id filter.",
                },
                "top_k": {
                    "type": "integer",
                    "default": 5,
                    "minimum": 1,
                    "maximum": 15,
                    "description": "Number of top code chunks to return.",
                },
                "expand_1hop": {
                    "type": "boolean",
                    "default": True,
                    "description": "Whether to attach 1-hop referenced POJO/Constant/Config chunks.",
                },
            },
            "required": ["query"],
        },
        "example_args": {
            "query": "status transition logic",
            "top_k": 5,
            "expand_1hop": True,
        },
    },
    {
        "name": "trace_lineage_chain",
        "title": "血缘驱动多作业链路串联上下文",
        "description": (
            "Trace an end-to-end upstream -> core -> downstream job chain around a business question "
            "or target asset, returning ordered per-stage code chunks and Nacos configs for holistic analysis."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Business question or logic to trace across multiple jobs.",
                },
                "target_asset": {
                    "type": "string",
                    "default": "",
                    "description": "Optional starting table, Kafka topic, or job_id.",
                },
                "top_k": {
                    "type": "integer",
                    "default": 5,
                    "minimum": 1,
                    "maximum": 10,
                    "description": "Initial retrieval hits used to locate the core job.",
                },
                "max_chain_jobs": {
                    "type": "integer",
                    "default": 5,
                    "minimum": 2,
                    "maximum": 8,
                    "description": "Maximum number of chained jobs across upstream/core/downstream.",
                },
            },
            "required": ["query"],
        },
        "example_args": {
            "query": "status transition logic",
            "top_k": 5,
            "max_chain_jobs": 5,
        },
    },
    {
        "name": "analyze_impact",
        "title": "变更影响半径分析 (Blast Radius)",
        "description": (
            "Calculate downstream Blast Radius for modifying a table, Kafka topic, or job: "
            "returns risk level (LOW/MEDIUM/HIGH/CRITICAL), affected downstream jobs, depth distribution, and edges."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Table name, Kafka topic, or job_id to evaluate blast radius for.",
                },
                "max_hops": {
                    "type": "integer",
                    "default": 5,
                    "minimum": 1,
                    "maximum": 8,
                    "description": "Maximum downstream traversal depth.",
                },
            },
            "required": ["target"],
        },
        "example_args": {
            "target": "ods-order-status",
            "max_hops": 5,
        },
    },
    {
        "name": "query_metric_impact",
        "title": "业务表 → 受影响指标清单查询",
        "description": (
            "Given a business table, Kafka topic, or job, deterministically traverse downstream lineage "
            "and list all impacted metrics mounted on downstream DWS/ADS tables or topics (SQL auto-extracted + manual catalog)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Upstream business table name, Kafka topic, or job_id.",
                },
                "max_hops": {
                    "type": "integer",
                    "default": 5,
                    "minimum": 1,
                    "maximum": 8,
                    "description": "Maximum downstream lineage traversal depth.",
                },
            },
            "required": ["target"],
        },
        "example_args": {
            "target": "ods.order_detail",
            "max_hops": 5,
        },
    },
    {
        "name": "get_job_card",
        "title": "作业拓扑画像卡 (Job Card)",
        "description": (
            "Get structured Job Topology Card including sources, sinks, operators, "
            "and Flink streaming features (Window, Watermark, StateTTL, SideOutput, Broadcast)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_query": {
                    "type": "string",
                    "description": "Repository name or full/partial job_id.",
                },
            },
            "required": ["job_query"],
        },
        "example_args": {
            "job_query": "ExecFlinkTask",
        },
    },
    {
        "name": "get_recent_mr_diff",
        "title": "近期 GitLab 提交与 MR 变更排查",
        "description": (
            "Query recent GitLab commits and merged MRs for a repository to investigate recent regressions."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "repo_name": {
                    "type": "string",
                    "description": "GitLab repository name.",
                },
                "days": {
                    "type": "integer",
                    "default": 7,
                    "minimum": 1,
                    "maximum": 90,
                    "description": "Lookback window in days.",
                },
                "max_commits": {
                    "type": "integer",
                    "default": 5,
                    "minimum": 1,
                    "maximum": 20,
                    "description": "Maximum commits to inspect.",
                },
            },
            "required": ["repo_name"],
        },
        "example_args": {
            "repo_name": "my-flink-job",
            "days": 7,
            "max_commits": 5,
        },
    },
]


def get_public_tool_schemas() -> list[dict[str, Any]]:
    """Return MCP-spec tool definitions (excluding UI-only example_args)."""
    out: list[dict[str, Any]] = []
    for t in MCP_TOOLS:
        out.append(
            {
                "name": t["name"],
                "description": t["description"],
                "inputSchema": t["inputSchema"],
            }
        )
    return out


def _trim_chunks(chunks: list[dict[str, Any]], max_chars: int = 3500) -> list[dict[str, Any]]:
    trimmed: list[dict[str, Any]] = []
    for ch in chunks:
        item = dict(ch)
        code = item.get("code_text", "")
        if isinstance(code, str) and len(code) > max_chars:
            item["code_text"] = code[:max_chars] + "\n... [truncated]"
        trimmed.append(item)
    return trimmed


def execute_mcp_tool(engine: CodeRagEngine, name: str, arguments: dict[str, Any]) -> Any:
    args = arguments if isinstance(arguments, dict) else {}
    if name == "query_lineage":
        target = str(args.get("target", "")).strip()
        if not target:
            raise ValueError("Missing required argument: target")
        direction = str(args.get("direction", "upstream")).strip() or "upstream"
        max_hops = int(args.get("max_hops", 4))
        return engine.query_lineage(target=target, direction=direction, max_hops=max_hops)

    if name == "search_code_and_logic":
        query = str(args.get("query", "")).strip()
        if not query:
            raise ValueError("Missing required argument: query")
        res = engine.search_code_and_logic(
            query=query,
            target_asset=str(args.get("target_asset", "")).strip(),
            job_id=str(args.get("job_id", "")).strip(),
            top_k=int(args.get("top_k", 5)),
            expand_1hop=bool(args.get("expand_1hop", True)),
        )
        res["results"] = _trim_chunks(res.get("results", []), 3500)
        res["related_1hop_chunks"] = _trim_chunks(res.get("related_1hop_chunks", []), 2500)
        return res

    if name == "trace_lineage_chain":
        query = str(args.get("query", "")).strip()
        if not query:
            raise ValueError("Missing required argument: query")
        target_asset = str(args.get("target_asset", "")).strip()
        top_k = int(args.get("top_k", 5))
        max_chain_jobs = int(args.get("max_chain_jobs", 5))
        search_res = engine.search_code_and_logic(
            query=query,
            target_asset=target_asset,
            top_k=top_k,
            expand_1hop=False,
        )
        chain = engine.build_lineage_chain(
            query=query,
            initial_results=search_res.get("results", []),
            target_asset=target_asset,
            max_chain_jobs=max_chain_jobs,
        )
        for st in chain.get("stages", []):
            st["chunks"] = _trim_chunks(st.get("chunks", []), 2400)
        return chain

    if name == "analyze_impact":
        target = str(args.get("target", "")).strip()
        if not target:
            raise ValueError("Missing required argument: target")
        max_hops = int(args.get("max_hops", 5))
        return engine.analyze_impact(target=target, max_hops=max_hops)

    if name == "query_metric_impact":
        target = str(args.get("target", "")).strip()
        if not target:
            raise ValueError("Missing required argument: target")
        max_hops = int(args.get("max_hops", 5))
        return engine.query_metric_impact(target=target, max_hops=max_hops)

    if name == "get_job_card":
        job_query = str(args.get("job_query", "")).strip()
        if not job_query:
            raise ValueError("Missing required argument: job_query")
        return engine.get_job_card(job_query=job_query)

    if name == "get_recent_mr_diff":
        repo_name = str(args.get("repo_name", "")).strip()
        if not repo_name:
            raise ValueError("Missing required argument: repo_name")
        return get_recent_mr_diff(
            repo_name=repo_name,
            days=int(args.get("days", 7)),
            max_commits=int(args.get("max_commits", 5)),
        )

    raise KeyError(f"Unknown MCP tool: {name}")


def _handle_single_rpc(
    engine: CodeRagEngine, req: dict[str, Any], session_id: str | None
) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(req, dict):
        return (
            {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}},
            session_id,
        )

    method = str(req.get("method", ""))
    req_id = req.get("id")
    params = req.get("params") if isinstance(req.get("params"), dict) else {}

    # Notifications have no "id" and expect no JSON-RPC response body (HTTP 202)
    is_notification = "id" not in req or method.startswith("notifications/")
    if is_notification and method in ("notifications/initialized", "notifications/cancelled", "initialized"):
        return None, session_id

    if method == "initialize":
        client_ver = str(params.get("protocolVersion", "")).strip()
        negotiated = client_ver if client_ver in SUPPORTED_PROTOCOL_VERSIONS else DEFAULT_PROTOCOL_VERSION
        new_sid = session_id or uuid.uuid4().hex
        return (
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": negotiated,
                    "capabilities": {
                        "tools": {"listChanged": False},
                    },
                    "serverInfo": {
                        "name": MCP_SERVER_NAME,
                        "version": MCP_SERVER_VERSION,
                    },
                    "instructions": (
                        "Code-UnderStand provides multi-hop data lineage, hybrid Flink/SQL/Nacos code search, "
                        "blast radius impact analysis, and lineage-guided multi-job chaining."
                    ),
                },
            },
            new_sid,
        )

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}, session_id

    if method == "tools/list":
        return (
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": get_public_tool_schemas()},
            },
            session_id,
        )

    if method == "tools/call":
        tool_name = str(params.get("name", "")).strip()
        tool_args = params.get("arguments") or {}
        try:
            result_obj = execute_mcp_tool(engine, tool_name, tool_args)
            text_out = json.dumps(result_obj, ensure_ascii=False, indent=2)
            return (
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": text_out}],
                        "isError": False,
                    },
                },
                session_id,
            )
        except KeyError as exc:
            return (
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": str(exc)},
                },
                session_id,
            )
        except Exception as exc:
            return (
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Tool execution error: {exc}"}],
                        "isError": True,
                    },
                },
                session_id,
            )

    if is_notification:
        return None, session_id

    return (
        {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        },
        session_id,
    )


def handle_mcp_jsonrpc(
    engine: CodeRagEngine, payload: Any, session_id: str | None = None
) -> tuple[int, Any, dict[str, str]]:
    """Process a single or batched MCP Streamable HTTP JSON-RPC 2.0 payload."""
    extra_headers: dict[str, str] = {}
    if isinstance(payload, list):
        if not payload:
            return (
                400,
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Empty batch"}},
                extra_headers,
            )
        responses: list[dict[str, Any]] = []
        sid = session_id
        for item in payload:
            resp, sid = _handle_single_rpc(engine, item, sid)
            if resp is not None:
                responses.append(resp)
        if sid:
            extra_headers["Mcp-Session-Id"] = sid
        if not responses:
            return 202, None, extra_headers
        return 200, responses, extra_headers

    resp, sid = _handle_single_rpc(engine, payload, session_id)
    if sid:
        extra_headers["Mcp-Session-Id"] = sid
    if resp is None:
        return 202, None, extra_headers
    return 200, resp, extra_headers
