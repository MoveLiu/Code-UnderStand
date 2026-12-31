#!/usr/bin/env python3
"""
Offline SQL & DolphinScheduler DAG Parser powered by SQLGlot.
Outputs unified Job Artifact JSON conforming to schemas/job_artifact.schema.json.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp

HEADER_RE = re.compile(r"^----([a-zA-Z0-9_]+)\s*:\s*(.*)$")
VAR_RE = re.compile(r"\$\{[^}]+\}|\$\[[^\]]+\]")
SET_RESET_RE = re.compile(
    r"^\s*(SET|RESET)\s+[^;]*;?\s*$", re.IGNORECASE | re.MULTILINE
)
ATTACH_PARTITION_RE = re.compile(
    r"ALTER\s+TABLE\s+([a-zA-Z0-9_.\"`]+)\s+ATTACH\s+PARTITION\s+([a-zA-Z0-9_.\"`]+)",
    re.IGNORECASE,
)

DIALECT_MAP = {
    "postgresql": "postgres",
    "postgres": "postgres",
    "hologres": "postgres",
    "mysql": "mysql",
    "doris": "mysql",
    "starrocks": "mysql",
    "clickhouse": "clickhouse",
    "hive": "hive",
    "spark": "spark",
    "odps": "hive",
    "maxcompute": "hive",
}

TMP_SCHEMAS = {"tmp", "pg_temp"}

TECH_SKIP_COLS = {
    "id", "dt", "ds", "pt", "stat_date", "biz_date", "date_id", "day_id",
    "etl_time", "dw_create_time", "dw_update_time", "create_time", "update_time",
    "created_at", "updated_at", "gmt_create", "gmt_modified", "load_time",
    "insert_time", "sync_time", "is_deleted", "del_flag", "tenant_id",
}
INLINE_COMMENT_RE = re.compile(r"(?:--([^\n]+)|/\*([^*]+)\*/)")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def normalize_table_name(table: exp.Table) -> str:
    parts = [p for p in [table.catalog, table.db, table.name] if p]
    return ".".join(parts).lower()


def is_tmp_table(table_name: str) -> bool:
    if not table_name:
        return True
    parts = table_name.lower().split(".")
    if len(parts) >= 2 and parts[-2] in TMP_SCHEMAS:
        return True
    return parts[-1].startswith("tmp_")


def sanitize_sql(sql_text: str) -> str:
    cleaned = SET_RESET_RE.sub("", sql_text)
    cleaned = VAR_RE.sub("'__PARAM__'", cleaned)
    return cleaned.strip()


def split_dolphin_tasks(content: str) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Split a DolphinScheduler .sql script into DAG header metadata and task blocks."""
    lines = content.splitlines()
    dag_meta: dict[str, str] = {}
    tasks: list[dict[str, Any]] = []

    current_task: dict[str, Any] | None = None
    in_dag_header = True

    for idx, line in enumerate(lines, start=1):
        m = HEADER_RE.match(line.strip())
        if m:
            key, val = m.group(1).strip(), m.group(2).strip()
            if key == "task_level":
                in_dag_header = False
                if current_task is not None:
                    current_task["end_line"] = idx - 1
                    tasks.append(current_task)
                current_task = {
                    "meta": {"task_level": val},
                    "start_line": idx,
                    "end_line": idx,
                    "sql_lines": [],
                }
            elif in_dag_header:
                dag_meta[key] = val
            elif current_task is not None:
                current_task["meta"][key] = val
        else:
            if current_task is not None:
                current_task["sql_lines"].append(line)

    if current_task is not None:
        current_task["end_line"] = len(lines)
        tasks.append(current_task)

    # Fallback: plain SQL file without Dolphin headers
    if not tasks:
        tasks.append(
            {
                "meta": {"task_level": "00", "task_name": "main_sql"},
                "start_line": 1,
                "end_line": len(lines),
                "sql_lines": lines,
            }
        )

    return dag_meta, tasks


def analyze_sql_block(sql_text: str, dialect: str) -> dict[str, Any]:
    """Use SQLGlot to extract target tables, source tables, CTEs, and metric aliases."""
    sanitized = sanitize_sql(sql_text)
    sources: set[str] = set()
    targets: set[str] = set()
    metrics: list[str] = []
    parse_errors: list[str] = []

    if not sanitized:
        return {"sources": [], "targets": [], "metrics": [], "parse_errors": []}

    # Hologres partition swap pattern: ALTER TABLE <final_target> ATTACH PARTITION <staging_tbl>
    staging_tables: set[str] = set()
    for m in ATTACH_PARTITION_RE.finditer(sanitized):
        final_tbl = m.group(1).replace('"', "").replace("`", "").lower()
        staging_tbl = m.group(2).replace('"', "").replace("`", "").lower()
        if final_tbl:
            targets.add(final_tbl)
        if staging_tbl:
            staging_tables.add(staging_tbl)
            staging_tables.add(staging_tbl.split(".")[-1])

    try:
        statements = sqlglot.parse(sanitized, read=dialect)
    except Exception as exc:
        parse_errors.append(str(exc))
        statements = []

    for stmt in statements:
        if stmt is None:
            continue

        cte_names = {
            cte.alias_or_name.lower()
            for cte in stmt.find_all(exp.CTE)
            if cte.alias_or_name
        }

        # Target tables: CREATE TABLE / INSERT INTO / UPDATE / DELETE / MERGE
        stmt_targets: set[str] = set()
        if isinstance(stmt, (exp.Create, exp.Insert, exp.Merge, exp.Update)):
            this_node = stmt.this
            if isinstance(this_node, exp.Schema):
                this_node = this_node.this
            if isinstance(this_node, exp.Table):
                t_name = normalize_table_name(this_node)
                if t_name:
                    stmt_targets.add(t_name)
                    targets.add(t_name)

        # Skip pure DROP TABLE statements from polluting lineage
        if isinstance(stmt, exp.Drop):
            continue

        # Source tables: all Table nodes not equal to target and not CTE alias
        for tbl in stmt.find_all(exp.Table):
            t_name = normalize_table_name(tbl)
            if not t_name:
                continue
            if t_name in cte_names or tbl.name.lower() in cte_names:
                continue
            if t_name in stmt_targets:
                continue
            sources.add(t_name)

        # Extract top-level aggregated / computed metric aliases
        select_node = stmt.find(exp.Select)
        if select_node is not None:
            for proj in select_node.expressions:
                if isinstance(proj, exp.Alias):
                    alias_name = proj.alias
                    if proj.find(exp.AggFunc) or proj.find(exp.Case):
                        if alias_name and alias_name not in metrics:
                            metrics.append(alias_name)

    metric_defs = extract_metric_definitions(
        sql_text=sql_text,
        dialect=dialect,
        fallback_targets=[t for t in sorted(targets) if not is_tmp_table(t)],
    )

    return {
        "sources": sorted(sources - staging_tables),
        "targets": sorted(targets),
        "staging_tables": sorted(staging_tables),
        "metrics": metrics[:60],
        "metric_defs": metric_defs[:80],
        "parse_errors": parse_errors,
    }


def _build_line_comment_map(sql_text: str) -> dict[str, str]:
    """Map column/alias tokens appearing on SQL lines to their inline -- or /* */ comments."""
    cmap: dict[str, str] = {}
    for raw_line in sql_text.splitlines():
        m = INLINE_COMMENT_RE.search(raw_line)
        if not m:
            continue
        comment = (m.group(1) or m.group(2) or "").strip(" -*/\t")
        if not comment or len(comment) > 120:
            continue
        code_part = raw_line[: m.start()].strip().rstrip(",")
        if not code_part:
            continue
        # Look for `AS col_name` or trailing identifier
        m_as = re.search(r"\bAS\s+[\"`]?([a-zA-Z_][a-zA-Z0-9_]*)[\"`]?\s*$", code_part, re.IGNORECASE)
        if m_as:
            cmap[m_as.group(1).lower()] = comment
            continue
        m_col = re.search(r"(?:\.|^)[\"`]?([a-zA-Z_][a-zA-Z0-9_]*)[\"`]?\s*$", code_part)
        if m_col:
            cmap[m_col.group(1).lower()] = comment
    return cmap


def extract_metric_definitions(
    sql_text: str,
    dialect: str = "postgres",
    fallback_targets: list[str] | None = None,
) -> list[dict[str, str]]:
    """
    Lightweight static extraction of output metric/column definitions from INSERT/CTAS SQL statements.
    Zero LLM calls; captures column_name, calculation expression, and inline Chinese comments.
    """
    sanitized = sanitize_sql(sql_text)
    if not sanitized:
        return []

    comment_map = _build_line_comment_map(sql_text)
    # Detect Hologres partition swap targets (final target table for staging partition inserts)
    attach_map: dict[str, str] = {}
    for m in ATTACH_PARTITION_RE.finditer(sanitized):
        final_tbl = m.group(1).replace('"', "").replace("`", "").lower()
        staging_tbl = m.group(2).replace('"', "").replace("`", "").lower()
        if final_tbl and staging_tbl:
            attach_map[staging_tbl] = final_tbl
            attach_map[staging_tbl.split(".")[-1]] = final_tbl

    try:
        statements = sqlglot.parse(sanitized, read=dialect)
    except Exception:
        return []

    results: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    fb_target = next((t for t in (fallback_targets or []) if t and not is_tmp_table(t)), "")

    for stmt in statements:
        if not isinstance(stmt, (exp.Insert, exp.Create)):
            continue

        # Identify target table and optional explicit INSERT column list
        target_tbl = ""
        insert_cols: list[str] = []
        this_node = stmt.this
        if isinstance(this_node, exp.Schema):
            if isinstance(this_node.this, exp.Table):
                target_tbl = normalize_table_name(this_node.this)
            for col_expr in this_node.expressions or []:
                if isinstance(col_expr, exp.Identifier):
                    insert_cols.append(col_expr.name.lower())
        elif isinstance(this_node, exp.Table):
            target_tbl = normalize_table_name(this_node)

        # Map staging partition table back to final parent table if attached
        if target_tbl in attach_map:
            target_tbl = attach_map[target_tbl]
        elif target_tbl.split(".")[-1] in attach_map:
            target_tbl = attach_map[target_tbl.split(".")[-1]]

        if not target_tbl or is_tmp_table(target_tbl):
            if fb_target:
                target_tbl = fb_target
            else:
                continue

        # Find outer SELECT expression of INSERT / CTAS
        query_expr = stmt.expression
        if isinstance(query_expr, exp.Union):
            select_node = query_expr.this if isinstance(query_expr.this, exp.Select) else query_expr.find(exp.Select)
        elif isinstance(query_expr, exp.Select):
            select_node = query_expr
        else:
            select_node = stmt.find(exp.Select)

        if select_node is None:
            continue

        for idx, proj in enumerate(select_node.expressions):
            if isinstance(proj, exp.Star):
                continue

            # Determine column name
            col_name = ""
            if isinstance(proj, exp.Alias) and proj.alias:
                col_name = proj.alias.lower()
            elif idx < len(insert_cols) and insert_cols[idx]:
                col_name = insert_cols[idx]
            elif isinstance(proj, exp.Column) and proj.name:
                col_name = proj.name.lower()

            if not col_name:
                continue

            inline_comment = comment_map.get(col_name, "")
            is_computed = bool(
                proj.find(exp.AggFunc)
                or proj.find(exp.Case)
                or proj.find(exp.Binary)
                or proj.find(exp.Coalesce)
                or proj.find(exp.Window)
            )
            has_cjk_comment = bool(CJK_RE.search(inline_comment))

            # Skip pure technical audit/partition columns unless explicitly computed or commented in Chinese
            if col_name in TECH_SKIP_COLS and not has_cjk_comment:
                continue
            # Keep computed metrics, commented columns, or DWS/ADS/DM output columns
            tbl_leaf = target_tbl.split(".")[-1]
            is_mart_table = any(
                k in tbl_leaf for k in ("ads_", "dws_", "dm_", "rpt_", "metric", "stat", "day_", "month_", "year_")
            )
            if not (is_computed or has_cjk_comment or is_mart_table):
                continue

            key = (target_tbl, col_name)
            if key in seen:
                continue
            seen.add(key)

            raw_expr = proj.this if isinstance(proj, exp.Alias) else proj
            expr_sql = raw_expr.sql(dialect=dialect)
            if len(expr_sql) > 280:
                expr_sql = expr_sql[:280] + "..."

            metric_name = inline_comment if has_cjk_comment else col_name
            results.append(
                {
                    "asset_name": target_tbl,
                    "column_name": col_name,
                    "metric_name": metric_name,
                    "metric_code": col_name,
                    "expression": expr_sql,
                    "description": inline_comment,
                }
            )

    return results


def parse_sql_file(
    sql_path: Path, repo_root: Path, repo_name: str, default_dialect: str = "postgres"
) -> dict[str, Any]:
    content = sql_path.read_text(encoding="utf-8", errors="replace")
    rel_path = sql_path.relative_to(repo_root).as_posix()

    dag_meta, tasks = split_dolphin_tasks(content)
    dag_name = dag_meta.get("dag_name") or sql_path.stem
    dag_desc = dag_meta.get("dag_description", "")
    job_id = f"{repo_name}::{dag_name}"

    all_internal_targets: set[str] = set()
    all_raw_sources: set[str] = set()
    all_raw_targets: set[str] = set()
    internal_edges: list[dict[str, str]] = []
    chunks: list[dict[str, Any]] = []

    for idx, task in enumerate(tasks, start=1):
        t_meta = task["meta"]
        t_level = t_meta.get("task_level", f"{idx:02d}")
        t_name = t_meta.get("task_name", f"task_{idx}")
        t_desc = t_meta.get("task_description", "")
        ds_type = t_meta.get("data_source_type", "").lower()
        dialect = DIALECT_MAP.get(ds_type, default_dialect)

        sql_body = "\n".join(task["sql_lines"]).strip()
        if not sql_body:
            continue

        analysis = analyze_sql_block(sql_body, dialect=dialect)
        t_sources = analysis["sources"]
        t_targets = analysis["targets"]

        all_raw_sources.update(t_sources)
        all_raw_targets.update(t_targets)
        all_internal_targets.update(analysis.get("staging_tables", []))
        for tgt in t_targets:
            if is_tmp_table(tgt):
                all_internal_targets.add(tgt)

        for src in t_sources:
            for tgt in t_targets:
                internal_edges.append(
                    {
                        "src_type": "table",
                        "src_name": src,
                        "dst_type": "table",
                        "dst_name": tgt,
                        "task_name": f"[{t_level}] {t_name}",
                    }
                )

        chunk_id = f"{job_id}::task_{idx:02d}_{t_level}"
        summary_parts = [p for p in [dag_desc, t_name, t_desc] if p]
        chunks.append(
            {
                "chunk_id": chunk_id,
                "chunk_type": "sql_task",
                "file_path": rel_path,
                "symbol": f"{dag_name}::{t_level}.{t_name}",
                "start_line": task["start_line"],
                "end_line": task["end_line"],
                "calls": t_sources + t_targets,
                "business_summary": " | ".join(summary_parts),
                "code_text": sql_body,
                "metadata": {
                    "task_level": t_level,
                    "task_name": t_name,
                    "data_source": t_meta.get("data_source", ""),
                    "dialect": dialect,
                    "sources": t_sources,
                    "targets": t_targets,
                    "metrics": analysis["metrics"],
                    "metric_defs": analysis.get("metric_defs", []),
                    "parse_errors": analysis["parse_errors"],
                },
            }
        )

    # Net external sources (exclude tmp tables created inside this DAG)
    net_sources = sorted(
        s for s in all_raw_sources if s not in all_internal_targets and not is_tmp_table(s)
    )
    # Net final sinks (exclude tmp tables)
    net_sinks = sorted(t for t in all_raw_targets if not is_tmp_table(t))

    return {
        "job_id": job_id,
        "job_type": "offline_sql_dag",
        "repo_name": repo_name,
        "entry_file": rel_path,
        "commit_sha": "",
        "dag_description": dag_desc,
        "business_summary": f"离线 SQL DAG [{dag_name}]: {dag_desc}。上游表 {len(net_sources)} 张，目标表 {len(net_sinks)} 张。",
        "lineage": {
            "sources": [
                {"type": "table", "name": s, "confidence": "explicit"} for s in net_sources
            ],
            "sinks": [
                {"type": "table", "name": t, "confidence": "explicit"} for t in net_sinks
            ],
            "internal_edges": internal_edges,
        },
        "stream_features": {},
        "chunks": chunks,
        "metadata": {
            "dag_meta": dag_meta,
            "task_count": len(chunks),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse offline SQL / Dolphin DAG files with SQLGlot")
    parser.add_argument("--repo-path", required=True, help="Path to SQL repository root")
    parser.add_argument("--repo-name", default="", help="Repository name (defaults to directory name)")
    parser.add_argument("--include", default="", help="Optional substring filter on relative file path")
    parser.add_argument("--max-files", type=int, default=0, help="Limit number of SQL files (0 = all)")
    parser.add_argument("--dialect", default="postgres", help="Default SQLGlot dialect")
    parser.add_argument("--output", required=True, help="Output JSON file path")
    args = parser.parse_args()

    repo_root = Path(args.repo_path).resolve()
    repo_name = args.repo_name or repo_root.name

    sql_files = sorted(repo_root.rglob("*.sql"))
    if args.include:
        sql_files = [p for p in sql_files if args.include in p.relative_to(repo_root).as_posix()]
    if args.max_files > 0:
        sql_files = sql_files[: args.max_files]

    artifacts = []
    for sql_file in sql_files:
        artifacts.append(parse_sql_file(sql_file, repo_root, repo_name, default_dialect=args.dialect))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifacts, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[sql_parser] Parsed {len(artifacts)} SQL files -> {out_path}")


if __name__ == "__main__":
    main()
