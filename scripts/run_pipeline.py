#!/usr/bin/env python3
"""
End-to-end Stage 1 Ingestion Orchestrator.
Dispatches Java Flink repos to flink-ast-parser.jar and SQL repos to sql_parser.py,
filters blacklisted repos (e.g. DELETE-*), merges unified artifacts, and optionally ingests into PostgreSQL.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
SQL_PARSER = ROOT / "parsers" / "sql_parser.py"
JAVA_PARSER_JAR = ROOT / "parsers" / "java-flink-parser" / "target" / "flink-ast-parser.jar"
RULES_FILE = ROOT / "config" / "connector-rules.yml"


def find_nacos_config(config_root: Path, repo_name: str) -> Path | None:
    candidates = [
        config_root / "data" / f"{repo_name}.properties",
        config_root / f"{repo_name}.properties",
    ]
    for c in candidates:
        if c.is_file():
            return c
    for p in config_root.rglob(f"{repo_name}.properties"):
        return p
    return None


def is_excluded(repo_name: str, prefixes: list[str]) -> bool:
    return any(repo_name.startswith(p) for p in prefixes)


def run_pipeline(
    repos: list[str],
    sql_max_files: int,
    output_path: Path,
    ingest_pg: bool,
    pg_dsn: str,
) -> list[dict[str, Any]]:
    rules = yaml.safe_load(RULES_FILE.read_text(encoding="utf-8"))
    assets = rules["dw_assets"]
    repos_root = Path(assets["repos_root"])
    config_root = Path(assets["config_root"])
    exclude_prefixes = rules.get("exclude_repo_prefixes", ["DELETE-", "."])

    if not repos:
        repos = sorted(
            d.name for d in repos_root.iterdir()
            if d.is_dir() and not is_excluded(d.name, exclude_prefixes)
        )

    tmp_dir = ROOT / "output" / "_parts"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    all_artifacts: list[dict[str, Any]] = []
    failed_repos: list[dict[str, str]] = []

    for repo_name in repos:
        if is_excluded(repo_name, exclude_prefixes):
            print(f"[skip] Excluded repo: {repo_name}")
            continue

        repo_dir = repos_root / repo_name
        if not repo_dir.is_dir():
            print(f"[warn] Repo directory not found: {repo_dir}")
            continue

        has_java = any(repo_dir.rglob("*.java"))
        has_sql = any(repo_dir.rglob("*.sql"))

        # 1) Java Flink repo -> JavaParser Fat Jar
        if has_java and (repo_name.endswith("-flink") or (repo_dir / "pom.xml").is_file()):
            if not JAVA_PARSER_JAR.is_file():
                raise FileNotFoundError(f"Java parser jar not built: {JAVA_PARSER_JAR}")
            part_out = tmp_dir / f"{repo_name}.java.json"
            cmd = [
                "java", "-jar", str(JAVA_PARSER_JAR),
                "--repo-path", str(repo_dir),
                "--repo-name", repo_name,
                "--rules", str(RULES_FILE),
                "--output", str(part_out),
            ]
            nacos_cfg = find_nacos_config(config_root, repo_name)
            if nacos_cfg:
                cmd.extend(["--config-file", str(nacos_cfg)])
            try:
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                parsed = json.loads(part_out.read_text(encoding="utf-8"))
                all_artifacts.extend(parsed)
            except Exception as exc:
                failed_repos.append({"repo": repo_name, "stage": "java", "error": str(exc)[:300]})

        # 2) Offline SQL repo -> SQLGlot
        if has_sql and not repo_name.endswith("-flink"):
            part_out = tmp_dir / f"{repo_name}.sql.json"
            cmd = [
                sys.executable, str(SQL_PARSER),
                "--repo-path", str(repo_dir),
                "--repo-name", repo_name,
                "--output", str(part_out),
            ]
            if sql_max_files > 0:
                cmd.extend(["--max-files", str(sql_max_files)])
            try:
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                parsed = json.loads(part_out.read_text(encoding="utf-8"))
                all_artifacts.extend(parsed)
            except Exception as exc:
                failed_repos.append({"repo": repo_name, "stage": "sql", "error": str(exc)[:300]})

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(all_artifacts, ensure_ascii=False, indent=2), encoding="utf-8")
    total_chunks = sum(len(a.get("chunks", [])) for a in all_artifacts)
    print(f"[pipeline] Repos scanned={len(repos)} | Jobs={len(all_artifacts)} | Chunks={total_chunks} | Failed={len(failed_repos)} -> {output_path}")
    if failed_repos:
        fail_log = output_path.parent / "failed_repos.json"
        fail_log.write_text(json.dumps(failed_repos, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[pipeline] Failed repo details -> {fail_log}")

    if ingest_pg:
        from ingestion.ingest_pg import ingest_artifacts

        stats = ingest_artifacts(all_artifacts, dsn=pg_dsn)
        print(f"[pipeline] PG ingest stats: {stats}")

    return all_artifacts


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DW Code RAG Stage 1 parsing & ingestion pipeline")
    parser.add_argument(
        "--repos",
        default="ALL",
        help="Comma-separated repo names (use 'ALL' for all non-excluded repos)",
    )
    parser.add_argument("--sql-max-files", type=int, default=15, help="Max SQL files per SQL repo (0 = all)")
    parser.add_argument("--output", default=str(ROOT / "output" / "sample_artifacts.json"))
    parser.add_argument("--ingest-pg", action="store_true", help="Also ingest into PostgreSQL + pgvector")
    parser.add_argument(
        "--pg-dsn",
        default="postgresql://rag_user:rag_password_change_me@localhost:5432/dw_code_rag",
    )
    args = parser.parse_args()

    repos = [] if args.repos.strip().upper() == "ALL" else [r.strip() for r in args.repos.split(",") if r.strip()]
    run_pipeline(
        repos=repos,
        sql_max_files=args.sql_max_files,
        output_path=Path(args.output),
        ingest_pg=args.ingest_pg,
        pg_dsn=args.pg_dsn,
    )


if __name__ == "__main__":
    main()
