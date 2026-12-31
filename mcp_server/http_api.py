#!/usr/bin/env python3
"""
Zero-dependency HTTP API & Web Admin Server for DW Code RAG.
Supports:
  - GET    /                     (Web Admin UI: Git Repo Sync, Cascade Delete & Live Search)
  - GET    /health
  - GET    /api/v1/repos         (List all Git repos + live PG/JSON sync stats)
  - POST   /api/v1/repos/sync    (Async sync selected Git repos -> parse + ingest PG)
  - POST   /api/v1/repos/delete  (Batch delete synced repos + cascade purge PG & local caches)
  - DELETE /api/v1/repos/<name>  (Delete single synced repo + cascade purge)
  - GET    /api/v1/tasks         (List background sync tasks & progress)
  - GET    /api/v1/tasks/<id>    (Get single task progress)
  - POST   /retrieval            (Dify External Knowledge API compatible!)
  - POST   /api/v1/lineage
  - POST   /api/v1/search
  - POST   /api/v1/job-card
  - POST   /api/v1/mr-diff
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mcp_server.mcp_http import (
    DEFAULT_PROTOCOL_VERSION,
    MCP_SERVER_NAME,
    MCP_SERVER_VERSION,
    MCP_TOOLS,
    handle_mcp_jsonrpc,
)
from retrieval.engine import CodeRagEngine
from retrieval.gitlab_diff import get_recent_mr_diff
from retrieval.llm_answer import (
    delete_llm_model,
    load_llm_settings,
    save_llm_settings,
    set_default_llm_model,
    synthesize_answer,
    synthesize_impact_report,
    upsert_llm_model,
)
from services.repo_manager import RepoManager

WEB_INDEX = ROOT / "web" / "index.html"
WEB_VENDOR_DIR = ROOT / "web" / "vendor"
ENGINE: CodeRagEngine | None = None
REPO_MGR: RepoManager | None = None
API_KEY: str = ""
ENABLE_MCP: bool = os.getenv("ENABLE_MCP", "true").strip().lower() not in ("0", "false", "no", "off")
MCP_API_TOKEN: str = os.getenv("MCP_API_TOKEN", "").strip()


def _reload_engine_if_json_mode() -> None:
    global ENGINE
    if ENGINE is not None and ENGINE.mode == "json_fallback":
        ENGINE = CodeRagEngine(pg_dsn=ENGINE.pg_dsn, artifacts_path=str(ENGINE.artifacts_path))


def format_dify_retrieval(query: str, top_k: int, score_threshold: float) -> dict[str, Any]:
    """Return response strictly conforming to Dify External Knowledge API specification."""
    assert ENGINE is not None
    res = ENGINE.search_code_and_logic(query=query, top_k=top_k, expand_1hop=True)
    records: list[dict[str, Any]] = []

    all_hits = list(res.get("results", [])) + list(res.get("related_1hop_chunks", []))
    for ch in all_hits:
        score = float(ch.get("rerank_score", ch.get("score", 0.5)))
        norm_score = score if 0.0 <= score <= 1.0 else round(score / (score + 10.0), 4)
        if score_threshold > 0 and norm_score < score_threshold:
            continue
        content = (
            f"### {ch['symbol']} ({ch['chunk_type']})\n"
            f"- Job: `{ch['job_id']}`\n"
            f"- Source: {ch.get('source_link', ch['file_path'])}\n"
            f"- Summary: {ch.get('business_summary', '')}\n\n"
            f"```\n{ch.get('code_text', '')[:3500]}\n```"
        )
        records.append(
            {
                "content": content,
                "score": norm_score,
                "title": f"{ch['repo_name']} :: {ch['symbol']}",
                "metadata": {
                    "job_id": ch["job_id"],
                    "repo_name": ch["repo_name"],
                    "file_path": ch["file_path"],
                    "source_link": ch.get("source_link", ""),
                    "chunk_type": ch["chunk_type"],
                },
            }
        )
    return {"records": records}


class RagHttpHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep console concise
        return

    def _send_json(self, code: int, payload: Any, extra_headers: dict[str, str] | None = None) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, Mcp-Session-Id, MCP-Protocol-Version")
        self.send_header("Access-Control-Expose-Headers", "Mcp-Session-Id")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _send_empty(self, code: int, extra_headers: dict[str, str] | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Length", "0")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, Mcp-Session-Id, MCP-Protocol-Version")
        self.send_header("Access-Control-Expose-Headers", "Mcp-Session-Id")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()

    def _send_html(self, code: int, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_static_bytes(self, content_type: str, data: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "public, max-age=86400")
        self.end_headers()
        self.wfile.write(data)

    def _check_auth(self) -> bool:
        if not API_KEY:
            return True
        auth = self.headers.get("Authorization", "")
        if auth == f"Bearer {API_KEY}":
            return True
        self._send_json(401, {"error_code": 1001, "error_msg": "Invalid Authorization Bearer token"})
        return False

    def _check_mcp_auth(self) -> bool:
        token = MCP_API_TOKEN or API_KEY
        if not token:
            return True
        auth = self.headers.get("Authorization", "")
        if auth == f"Bearer {token}":
            return True
        self._send_json(
            401,
            {"jsonrpc": "2.0", "id": None, "error": {"code": -32001, "message": "Unauthorized: invalid Bearer token"}},
        )
        return False

    def _read_body_any(self) -> Any:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8", errors="replace")
        return json.loads(raw) if raw.strip() else {}

    def _read_body(self) -> dict[str, Any]:
        data = self._read_body_any()
        return data if isinstance(data, dict) else {}

    def do_OPTIONS(self) -> None:
        self._send_empty(204)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        assert ENGINE is not None and REPO_MGR is not None

        if path in ("/", "/admin", "/index.html"):
            if WEB_INDEX.is_file():
                self._send_html(200, WEB_INDEX.read_text(encoding="utf-8"))
            else:
                self._send_html(404, "<h1>web/index.html not found</h1>")
            return

        if path.startswith("/vendor/"):
            fname = Path(unquote(path[len("/vendor/") :])).name
            if fname.endswith((".js", ".css")):
                fpath = (WEB_VENDOR_DIR / fname).resolve()
                if fpath.is_file() and fpath.parent == WEB_VENDOR_DIR.resolve():
                    ctype = "application/javascript; charset=utf-8" if fname.endswith(".js") else "text/css; charset=utf-8"
                    self._send_static_bytes(ctype, fpath.read_bytes())
                    return
            self._send_json(404, {"error": f"Vendor asset not found: {fname}"})
            return

        if path == "/health":
            llm_cfg = load_llm_settings(masked=True)
            self._send_json(
                200,
                {
                    "status": "ok",
                    "mode": ENGINE.mode,
                    "reranker_enabled": bool(ENGINE.rerank_url or llm_cfg.get("rerank_api_url")),
                    "embedding_enabled": bool(ENGINE.embedding_url),
                    "llm_configured": bool(llm_cfg.get("llm_configured")),
                    "llm_model": llm_cfg.get("llm_model", ""),
                    "mcp_enabled": ENABLE_MCP,
                    "mcp_endpoint": "/mcp" if ENABLE_MCP else "",
                    "mcp_tools": len(MCP_TOOLS) if ENABLE_MCP else 0,
                },
            )
            return

        if path == "/mcp":
            if not ENABLE_MCP:
                self._send_json(404, {"error": "Remote MCP is disabled (set ENABLE_MCP=true to enable)"})
                return
            if not self._check_mcp_auth():
                return
            self._send_json(
                200,
                {
                    "name": MCP_SERVER_NAME,
                    "version": MCP_SERVER_VERSION,
                    "transport": "streamable-http",
                    "protocolVersion": DEFAULT_PROTOCOL_VERSION,
                    "tools_count": len(MCP_TOOLS),
                    "hint": "Send MCP JSON-RPC 2.0 requests (initialize, tools/list, tools/call) via POST /mcp",
                },
            )
            return

        if path == "/api/v1/mcp/info":
            if not self._check_auth():
                return
            self._send_json(
                200,
                {
                    "enabled": ENABLE_MCP,
                    "server_name": MCP_SERVER_NAME,
                    "version": MCP_SERVER_VERSION,
                    "transport": "streamable-http",
                    "protocol_version": DEFAULT_PROTOCOL_VERSION,
                    "endpoint_path": "/mcp",
                    "auth_required": bool(MCP_API_TOKEN or API_KEY),
                    "tools": MCP_TOOLS,
                },
            )
            return

        if path == "/api/v1/llm-config":
            if not self._check_auth():
                return
            self._send_json(200, load_llm_settings(masked=True))
            return

        if path == "/api/v1/metrics":
            if not self._check_auth():
                return
            try:
                qs = parse_qs(urlparse(self.path).query)
                kw = (qs.get("q") or [""])[0]
                asset = (qs.get("asset") or [""])[0]
                stype = (qs.get("source_type") or [""])[0]
                limit = int((qs.get("limit") or ["200"])[0])
                self._send_json(200, ENGINE.list_metrics(keyword=kw, asset=asset, source_type=stype, limit=limit))
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        if path == "/api/v1/repos":
            if not self._check_auth():
                return
            try:
                self._send_json(200, REPO_MGR.list_repos())
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        if path == "/api/v1/tasks":
            if not self._check_auth():
                return
            self._send_json(200, {"tasks": REPO_MGR.list_tasks()})
            return

        if path.startswith("/api/v1/tasks/"):
            if not self._check_auth():
                return
            task_id = unquote(path.split("/api/v1/tasks/", 1)[1]).strip("/")
            task = REPO_MGR.get_task(task_id)
            if task is None:
                self._send_json(404, {"error": f"Task not found: {task_id}"})
            else:
                self._send_json(200, task)
            return

        self._send_json(404, {"error": f"Unknown path: {path}"})

    def do_DELETE(self) -> None:
        path = urlparse(self.path).path
        if path == "/mcp":
            if not ENABLE_MCP:
                self._send_json(404, {"error": "Remote MCP is disabled"})
                return
            if not self._check_mcp_auth():
                return
            self._send_empty(204)
            return

        if not self._check_auth():
            return
        assert REPO_MGR is not None

        if path.startswith("/api/v1/repos/"):
            repo_name = unquote(path.split("/api/v1/repos/", 1)[1]).strip("/")
            try:
                res = REPO_MGR.delete_repos([repo_name])
                _reload_engine_if_json_mode()
                self._send_json(200, res)
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        if path.startswith("/api/v1/projects/"):
            repo_name = unquote(path.split("/api/v1/projects/", 1)[1]).strip("/")
            try:
                res = REPO_MGR.remove_project_config(repo_name=repo_name, purge_data=True)
                _reload_engine_if_json_mode()
                self._send_json(200, res)
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        if path.startswith("/api/v1/llm-models/"):
            model_id = unquote(path.split("/api/v1/llm-models/", 1)[1]).strip("/")
            try:
                self._send_json(200, delete_llm_model(model_id))
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        if path.startswith("/api/v1/metrics/"):
            metric_id = unquote(path.split("/api/v1/metrics/", 1)[1]).strip("/")
            try:
                assert ENGINE is not None
                self._send_json(200, ENGINE.delete_metric(metric_id))
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        self._send_json(404, {"error": f"Unknown DELETE path: {path}"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        assert ENGINE is not None and REPO_MGR is not None

        if path == "/mcp":
            if not ENABLE_MCP:
                self._send_json(404, {"error": "Remote MCP is disabled (set ENABLE_MCP=true to enable)"})
                return
            if not self._check_mcp_auth():
                return
            try:
                payload = self._read_body_any()
                status_code, resp_obj, extra_headers = handle_mcp_jsonrpc(
                    ENGINE, payload, session_id=self.headers.get("Mcp-Session-Id")
                )
                if resp_obj is None:
                    self._send_empty(status_code, extra_headers=extra_headers)
                else:
                    self._send_json(status_code, resp_obj, extra_headers=extra_headers)
            except json.JSONDecodeError as exc:
                self._send_json(
                    400,
                    {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}},
                )
            except Exception as exc:
                self._send_json(
                    500,
                    {"jsonrpc": "2.0", "id": None, "error": {"code": -32603, "message": f"Internal error: {exc}"}},
                )
            return

        if not self._check_auth():
            return

        try:
            body = self._read_body()
            if path == "/api/v1/projects":
                res = REPO_MGR.upsert_project_config(
                    repo_name=body.get("repo_name", ""),
                    git_url=body.get("git_url", ""),
                    branch=body.get("branch", "develop"),
                    repo_kind=body.get("repo_kind", "flink"),
                    enabled=bool(body.get("enabled", True)),
                    description=body.get("description", ""),
                )
                self._send_json(200, res)
            elif path == "/api/v1/repos/sync":
                repos = body.get("repos") or []
                pull_nacos = bool(body.get("pull_nacos", True))
                embed_jobs = bool(body.get("embed_job_summaries", True))
                embed_chunks = bool(body.get("embed_chunks", False))
                sql_max_files = int(body.get("sql_max_files", 0))
                task = REPO_MGR.start_sync_task(
                    repos=repos,
                    pull_nacos=pull_nacos,
                    embed_job_summaries=embed_jobs,
                    embed_chunks=embed_chunks,
                    sql_max_files=sql_max_files,
                )
                self._send_json(202, task)
            elif path == "/api/v1/repos/update":
                repos = body.get("repos") or []
                branch = str(body.get("branch", "develop")).strip() or "develop"
                pull_git = bool(body.get("pull_git", True))
                pull_nacos = bool(body.get("pull_nacos", True))
                embed_jobs = bool(body.get("embed_job_summaries", True))
                embed_chunks = bool(body.get("embed_chunks", False))
                sql_max_files = int(body.get("sql_max_files", 0))
                task = REPO_MGR.start_update_task(
                    repos=repos,
                    branch=branch,
                    pull_git=pull_git,
                    pull_nacos=pull_nacos,
                    embed_job_summaries=embed_jobs,
                    embed_chunks=embed_chunks,
                    sql_max_files=sql_max_files,
                )
                self._send_json(202, task)
            elif path == "/api/v1/nacos/pull-all":
                task = REPO_MGR.start_pull_all_nacos_task()
                self._send_json(202, task)
            elif path == "/api/v1/repos/delete":
                repos = body.get("repos") or []
                res = REPO_MGR.delete_repos(repos)
                _reload_engine_if_json_mode()
                self._send_json(200, res)
            elif path == "/retrieval":
                query = body.get("query", "")
                setting = body.get("retrieval_setting") or {}
                top_k = int(setting.get("top_k", 6))
                threshold = float(setting.get("score_threshold", 0.0))
                self._send_json(200, format_dify_retrieval(query, top_k, threshold))
            elif path == "/api/v1/impact":
                target = str(body.get("target", "")).strip()
                if not target:
                    self._send_json(400, {"error": "target is required"})
                    return
                max_hops = int(body.get("max_hops", 4))
                use_llm = bool(body.get("use_llm", False))
                model_id = str(body.get("model_id", "")).strip()

                down = ENGINE.query_lineage(target=target, direction="downstream", max_hops=max_hops)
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

                all_jobs = sorted(direct_jobs | indirect_jobs)
                total_impact = len(all_jobs) + len(affected_tables)
                risk_level = "HIGH" if total_impact >= 8 else ("MEDIUM" if total_impact >= 3 else "LOW")

                impact_summary = {
                    "target": target,
                    "max_hops": max_hops,
                    "risk_level": risk_level,
                    "direct_jobs": sorted(direct_jobs),
                    "indirect_jobs": sorted(indirect_jobs - direct_jobs),
                    "affected_tables": sorted(affected_tables),
                    "affected_topics": sorted(affected_topics),
                    "total_edges": len(edges),
                }

                job_cards: list[dict[str, Any]] = []
                for jid in all_jobs[:8]:
                    cr = ENGINE.get_job_card(jid)
                    if cr.get("jobs"):
                        job_cards.append(cr["jobs"][0])

                llm_report = (
                    synthesize_impact_report(target, impact_summary, job_cards, model_id=model_id)
                    if use_llm and edges
                    else {"llm_used": False, "answer_markdown": "", "notice": ""}
                )

                self._send_json(
                    200,
                    {
                        "mode": down["mode"],
                        "target": target,
                        "direction": "downstream",
                        "max_hops": max_hops,
                        "is_blast_radius": True,
                        "impact": impact_summary,
                        "related_jobs": all_jobs,
                        "edges": edges,
                        "edge_count": len(edges),
                        "llm": llm_report,
                    },
                )
            elif path == "/api/v1/lineage":
                target = body["target"]
                direction = body.get("direction", "upstream")
                max_hops = int(body.get("max_hops", 3))
                if direction == "both":
                    up = ENGINE.query_lineage(target=target, direction="upstream", max_hops=max_hops)
                    down = ENGINE.query_lineage(target=target, direction="downstream", max_hops=max_hops)
                    seen_e: set[tuple[str, str, str, str]] = set()
                    merged_edges: list[dict[str, Any]] = []
                    for e in up.get("edges", []) + down.get("edges", []):
                        k = (e["src_type"], e["src_name"], e["dst_type"], e["dst_name"])
                        if k not in seen_e:
                            seen_e.add(k)
                            merged_edges.append(e)
                    res = {
                        "mode": up["mode"],
                        "target": target,
                        "direction": "both",
                        "max_hops": max_hops,
                        "edge_count": len(merged_edges),
                        "related_jobs": sorted(set(up.get("related_jobs", [])) | set(down.get("related_jobs", []))),
                        "edges": merged_edges,
                    }
                else:
                    res = ENGINE.query_lineage(target=target, direction=direction, max_hops=max_hops)
                self._send_json(200, res)
            elif path == "/api/v1/llm-models":
                self._send_json(200, upsert_llm_model(body))
            elif path.startswith("/api/v1/llm-models/") and path.endswith("/default"):
                model_id = unquote(path[len("/api/v1/llm-models/") : -len("/default")]).strip("/")
                self._send_json(200, set_default_llm_model(model_id))
            elif path == "/api/v1/llm-config":
                saved = save_llm_settings(body)
                # Apply updated rerank settings to live ENGINE immediately
                raw_cfg = load_llm_settings(masked=False)
                ENGINE.rerank_url = str(raw_cfg.get("rerank_api_url", ""))
                ENGINE.rerank_key = str(raw_cfg.get("rerank_api_key", ""))
                ENGINE.rerank_model = str(raw_cfg.get("rerank_model", "bge-reranker-v2-m3"))
                self._send_json(200, saved)
            elif path == "/api/v1/ask":
                query = str(body.get("query", "")).strip()
                if not query:
                    self._send_json(400, {"error": "query is required"})
                    return
                target_asset = str(body.get("target_asset", "")).strip()
                job_id = str(body.get("job_id", "")).strip()
                top_k = int(body.get("top_k", 5))
                use_llm = bool(body.get("use_llm", True))
                model_id = str(body.get("model_id", "")).strip()
                persona = str(body.get("persona", "engineer")).strip() or "engineer"
                chain_lineage = bool(body.get("chain_lineage", True))

                search_res = ENGINE.search_code_and_logic(
                    query=query,
                    target_asset=target_asset,
                    job_id=job_id,
                    top_k=top_k,
                    expand_1hop=True,
                )
                # Build multi-hop upstream -> core -> downstream chain if enabled
                lineage_chain = (
                    ENGINE.build_lineage_chain(
                        query=query,
                        initial_results=search_res.get("results", []),
                        target_asset=target_asset or job_id,
                        max_chain_jobs=5,
                    )
                    if chain_lineage
                    else {"enabled": False, "seed": "", "chain_edges": [], "stages": []}
                )

                # Collect Job Cards for top hit jobs
                hit_job_ids: list[str] = []
                for ch in search_res.get("results", []):
                    jid = ch.get("job_id", "")
                    if jid and jid not in hit_job_ids:
                        hit_job_ids.append(jid)
                job_cards: list[dict[str, Any]] = []
                for jid in hit_job_ids[:4]:
                    card_res = ENGINE.get_job_card(jid)
                    if card_res.get("jobs"):
                        job_cards.append(card_res["jobs"][0])

                llm_res = (
                    synthesize_answer(
                        query=query,
                        search_res=search_res,
                        job_cards=job_cards,
                        model_id=model_id,
                        persona=persona,
                        lineage_chain=lineage_chain,
                    )
                    if use_llm
                    else {"llm_used": False, "model_id": "", "model_name": "", "model": "", "persona": persona, "persona_label": persona, "chain_used": False, "answer_markdown": "", "notice": "已关闭大模型解读，仅展示结构化代码检索结果。"}
                )
                chain_summary = {
                    "enabled": bool(lineage_chain.get("enabled")),
                    "seed": lineage_chain.get("seed", ""),
                    "edge_count": len(lineage_chain.get("chain_edges", [])),
                    "stages": [
                        {"stage": s["stage"], "job_id": s["job_id"], "chunk_count": len(s.get("chunks", []))}
                        for s in lineage_chain.get("stages", [])
                    ],
                }
                self._send_json(
                    200,
                    {
                        "query": query,
                        "mode": search_res["mode"],
                        "scoped_jobs": search_res.get("scoped_jobs", []),
                        "reranker_used": search_res.get("reranker_used", False),
                        "lineage_chain": chain_summary,
                        "llm": llm_res,
                        "job_cards": job_cards,
                        "results": search_res.get("results", []),
                        "related_1hop_chunks": search_res.get("related_1hop_chunks", []),
                    },
                )
            elif path == "/api/v1/metric-impact":
                target = str(body.get("target", "")).strip()
                if not target:
                    self._send_json(400, {"error": "target is required"})
                    return
                max_hops = int(body.get("max_hops", 5))
                self._send_json(200, ENGINE.query_metric_impact(target=target, max_hops=max_hops))
            elif path == "/api/v1/metrics/extract-sql":
                self._send_json(200, ENGINE.extract_metrics_from_stored_sql())
            elif path == "/api/v1/metrics":
                items: list[dict[str, Any]] = []
                if isinstance(body.get("csv"), str) and body["csv"].strip():
                    reader = csv.DictReader(io.StringIO(body["csv"].strip()))
                    for row in reader:
                        clean_row = {str(k).strip().lower(): str(v or "").strip() for k, v in row.items() if k}
                        items.append(
                            {
                                "metric_name": clean_row.get("metric_name") or clean_row.get("指标名") or clean_row.get("name") or "",
                                "asset_name": clean_row.get("asset_name") or clean_row.get("表名") or clean_row.get("table") or clean_row.get("topic") or "",
                                "column_name": clean_row.get("column_name") or clean_row.get("字段名") or clean_row.get("column") or "",
                                "description": clean_row.get("description") or clean_row.get("口径") or clean_row.get("口径说明") or "",
                                "domain": clean_row.get("domain") or clean_row.get("业务域") or "",
                                "expression": clean_row.get("expression") or clean_row.get("公式") or "",
                                "source_type": "manual",
                            }
                        )
                elif isinstance(body.get("items"), list):
                    items = body["items"]
                elif body.get("asset_name"):
                    items = [body]
                if not items:
                    self._send_json(400, {"error": "Provide 'asset_name'+'metric_name', 'items' list, or 'csv' text"})
                    return
                self._send_json(200, ENGINE.upsert_metrics(items, default_source_type="manual"))
            elif path == "/api/v1/search":
                res = ENGINE.search_code_and_logic(
                    query=body["query"],
                    target_asset=body.get("target_asset", ""),
                    job_id=body.get("job_id", ""),
                    top_k=int(body.get("top_k", 6)),
                    expand_1hop=bool(body.get("expand_1hop", True)),
                )
                self._send_json(200, res)
            elif path == "/api/v1/job-card":
                res = ENGINE.get_job_card(job_query=body["job_query"])
                self._send_json(200, res)
            elif path == "/api/v1/mr-diff":
                res = get_recent_mr_diff(
                    repo_name=body["repo_name"],
                    days=int(body.get("days", 7)),
                    max_commits=int(body.get("max_commits", 5)),
                )
                self._send_json(200, res)
            else:
                self._send_json(404, {"error": f"Unknown path: {path}"})
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})


def main() -> None:
    global ENGINE, REPO_MGR, API_KEY, ENABLE_MCP, MCP_API_TOKEN
    parser = argparse.ArgumentParser(description="Start DW Code RAG HTTP API & Web Admin Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--pg-dsn", default=os.getenv("PG_DSN", ""))
    parser.add_argument("--artifacts", default=os.getenv("ARTIFACTS_PATH", ""))
    parser.add_argument("--api-key", default=os.getenv("RAG_API_KEY", ""))
    parser.add_argument("--disable-mcp", action="store_true", help="Disable remote /mcp Streamable HTTP endpoint")
    args = parser.parse_args()

    API_KEY = args.api_key
    if args.disable_mcp:
        ENABLE_MCP = False
    MCP_API_TOKEN = os.getenv("MCP_API_TOKEN", "").strip()
    llm_raw = load_llm_settings(masked=False)
    ENGINE = CodeRagEngine(
        pg_dsn=args.pg_dsn,
        artifacts_path=args.artifacts,
        rerank_url=str(llm_raw.get("rerank_api_url", "")),
        rerank_key=str(llm_raw.get("rerank_api_key", "")),
        rerank_model=str(llm_raw.get("rerank_model", "bge-reranker-v2-m3")),
    )
    REPO_MGR = RepoManager(pg_dsn=args.pg_dsn, artifacts_path=args.artifacts)
    server = ThreadingHTTPServer((args.host, args.port), RagHttpHandler)
    mcp_note = f", mcp=http://{args.host}:{args.port}/mcp" if ENABLE_MCP else ", mcp=disabled"
    print(f"[http_api] Web Admin & API running at http://{args.host}:{args.port} (mode={ENGINE.mode}{mcp_note})")
    server.serve_forever()


if __name__ == "__main__":
    main()
