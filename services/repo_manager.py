#!/usr/bin/env python3
"""
Git Repository Sync & Cascade Delete Manager for DW Code RAG.
Responsibilities:
  1. Scan available Git repositories from configured repos_root (excluding blacklist).
  2. Merge live PostgreSQL (or JSON fallback) sync statistics per repository.
  3. Run asynchronous sync tasks (JavaParser + SQLGlot -> PG upsert + optional BGE-M3 summary embedding).
  4. Cascade delete a synced repository: atomically purge PG rows (rag_jobs, rag_lineage_edges, rag_code_chunks)
     AND remove generated local cache files (output/_parts/<repo>.*.json & entries in merged JSONs),
     while NEVER touching read-only source code snapshots.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from .nacos_client import NacosClient, build_nacos_config_chunk, is_nacos_configured

ROOT = Path(__file__).resolve().parents[1]
RULES_FILE = ROOT / "config" / "connector-rules.yml"
SQL_PARSER = ROOT / "parsers" / "sql_parser.py"
JAVA_PARSER_JAR = ROOT / "parsers" / "java-flink-parser" / "target" / "flink-ast-parser.jar"
PARTS_DIR = ROOT / "output" / "_parts"
PROJECTS_CONFIG_FILE = Path(
    os.getenv("DW_PROJECTS_CONFIG", str(ROOT / "config" / "gitlab-projects.json"))
)
GITLAB_CONFIG_FILE = Path(
    os.getenv("DW_GITLAB_CONFIG", "./data/user-config/gitlab_url.json")
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")


def _force_rmtree(path: Path) -> None:
    """Windows-safe rmtree that clears read-only attributes (e.g. .git/objects/pack/*.idx)."""
    if not path.exists():
        return

    def _handle_err(func: Any, p: str, _exc: Any) -> None:
        try:
            os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
            func(p)
        except Exception:
            pass

    shutil.rmtree(path, onexc=_handle_err)


class RepoManager:
    def __init__(self, pg_dsn: str = "", artifacts_path: str = "") -> None:
        self.pg_dsn = pg_dsn or os.getenv("PG_DSN", "")
        default_art = ROOT / "output" / "all_artifacts.json"
        if not default_art.is_file():
            default_art = ROOT / "output" / "sample_artifacts.json"
        self.artifacts_path = Path(artifacts_path or os.getenv("ARTIFACTS_PATH", str(default_art)))
        self.mode = "postgres" if self.pg_dsn else "json_fallback"

        self._lock = threading.Lock()
        self._tasks: dict[str, dict[str, Any]] = {}
        self._running_repos: set[str] = set()

    def _load_rules(self) -> dict[str, Any]:
        rules = yaml.safe_load(RULES_FILE.read_text(encoding="utf-8"))
        assets = rules.setdefault("dw_assets", {})
        if os.getenv("DW_REPOS_ROOT"):
            assets["repos_root"] = os.getenv("DW_REPOS_ROOT")
        if os.getenv("DW_CONFIG_ROOT"):
            assets["config_root"] = os.getenv("DW_CONFIG_ROOT")
        return rules

    def _find_nacos_config(self, config_root: Path, repo_name: str) -> Path | None:
        for cand in [config_root / "data" / f"{repo_name}.properties", config_root / f"{repo_name}.properties"]:
            if cand.is_file():
                return cand
        for p in config_root.rglob(f"{repo_name}.properties"):
            return p
        return None

    # ------------------------------------------------------------------
    # 0. Project-local GitLab Config Registry (PG rag_git_projects + config/gitlab-projects.json)
    # ------------------------------------------------------------------
    def _load_local_projects_json(self) -> dict[str, dict[str, Any]]:
        if not PROJECTS_CONFIG_FILE.is_file():
            return {}
        data = json.loads(PROJECTS_CONFIG_FILE.read_text(encoding="utf-8"))
        return {p["repo_name"]: p for p in data.get("projects", []) if p.get("repo_name")}

    def _save_local_projects_json(self, proj_map: dict[str, dict[str, Any]]) -> None:
        PROJECTS_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
        ordered = [proj_map[k] for k in sorted(proj_map.keys())]
        PROJECTS_CONFIG_FILE.write_text(
            json.dumps({"projects": ordered}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _load_configured_projects(self) -> dict[str, dict[str, Any]]:
        if self.mode == "postgres":
            import psycopg

            proj_map: dict[str, dict[str, Any]] = {}
            with psycopg.connect(self.pg_dsn, connect_timeout=10) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT repo_name, git_url, branch, repo_kind, enabled, description
                        FROM rag_git_projects
                        ORDER BY repo_name
                        """
                    )
                    for r in cur.fetchall():
                        proj_map[r[0]] = {
                            "repo_name": r[0],
                            "git_url": r[1],
                            "branch": r[2] or "develop",
                            "repo_kind": r[3] or "flink",
                            "enabled": bool(r[4]),
                            "description": r[5] or "",
                        }
            if proj_map:
                return proj_map
        return self._load_local_projects_json()

    def upsert_project_config(
        self,
        repo_name: str,
        git_url: str,
        branch: str = "develop",
        repo_kind: str = "flink",
        enabled: bool = True,
        description: str = "",
    ) -> dict[str, Any]:
        repo_name = repo_name.strip()
        git_url = git_url.strip()
        branch = (branch or "develop").strip()
        if not repo_name or not git_url:
            raise ValueError("repo_name and git_url are required")

        record = {
            "repo_name": repo_name,
            "git_url": git_url,
            "branch": branch,
            "repo_kind": repo_kind or "flink",
            "enabled": bool(enabled),
            "description": description.strip(),
        }

        if self.mode == "postgres":
            import psycopg

            with psycopg.connect(self.pg_dsn, connect_timeout=10) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO rag_git_projects (repo_name, git_url, branch, repo_kind, enabled, description, updated_at)
                        VALUES (%s, %s, %s, %s, %s, %s, NOW())
                        ON CONFLICT (repo_name) DO UPDATE SET
                            git_url = EXCLUDED.git_url,
                            branch = EXCLUDED.branch,
                            repo_kind = EXCLUDED.repo_kind,
                            enabled = EXCLUDED.enabled,
                            description = EXCLUDED.description,
                            updated_at = NOW()
                        """,
                        (
                            record["repo_name"],
                            record["git_url"],
                            record["branch"],
                            record["repo_kind"],
                            record["enabled"],
                            record["description"],
                        ),
                    )
                conn.commit()

        # Also mirror into project-local config/gitlab-projects.json
        local_map = self._load_local_projects_json()
        local_map[repo_name] = record
        try:
            self._save_local_projects_json(local_map)
        except Exception:
            pass

        return {"status": "ok", "project": record}

    def remove_project_config(self, repo_name: str, purge_data: bool = True) -> dict[str, Any]:
        repo_name = repo_name.strip()
        if not repo_name:
            raise ValueError("repo_name is required")

        purge_res: dict[str, Any] = {}
        if purge_data:
            purge_res = self.delete_repos([repo_name])

        if self.mode == "postgres":
            import psycopg

            with psycopg.connect(self.pg_dsn, connect_timeout=10) as conn:
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM rag_git_projects WHERE repo_name = %s", (repo_name,))
                conn.commit()

        local_map = self._load_local_projects_json()
        if repo_name in local_map:
            del local_map[repo_name]
            try:
                self._save_local_projects_json(local_map)
            except Exception:
                pass

        return {"status": "ok", "repo_name": repo_name, "purged": purge_res}

    # ------------------------------------------------------------------
    # 1. List available Git repos merged with live DB sync status
    # ------------------------------------------------------------------
    def list_repos(self) -> dict[str, Any]:
        rules = self._load_rules()
        repos_root = Path(rules["dw_assets"]["repos_root"])
        config_root = Path(rules["dw_assets"]["config_root"])
        exclude_prefixes = rules.get("exclude_repo_prefixes", ["DELETE-", "."])

        configured_map = self._load_configured_projects()

        disk_repos: dict[str, dict[str, Any]] = {}
        if repos_root.is_dir():
            for d in sorted(repos_root.iterdir()):
                if not d.is_dir():
                    continue
                if any(d.name.startswith(p) for p in exclude_prefixes):
                    continue
                name = d.name
                if name.endswith("-flink"):
                    kind = "flink"
                elif "script" in name or "sql" in name or "offline" in name or "datafusion" in name:
                    kind = "sql"
                elif name.endswith("-api"):
                    kind = "api"
                else:
                    kind = "other"
                disk_repos[name] = {
                    "repo_name": name,
                    "repo_kind": kind,
                    "on_disk": True,
                }

        db_stats = self._fetch_db_repo_stats()

        all_names = sorted(set(configured_map.keys()) | set(disk_repos.keys()) | set(db_stats.keys()))
        items: list[dict[str, Any]] = []
        synced_count = 0
        total_jobs = 0
        total_chunks = 0
        total_edges = 0
        total_job_vecs = 0
        total_chunk_vecs = 0

        with self._lock:
            running = set(self._running_repos)

        for name in all_names:
            c_info = configured_map.get(name)
            d_info = disk_repos.get(name, {"repo_name": name, "repo_kind": "other", "on_disk": False})
            s_info = db_stats.get(name)
            is_synced = s_info is not None and s_info["job_count"] > 0
            if name in running:
                status = "syncing"
            elif is_synced:
                status = "synced"
                synced_count += 1
            else:
                status = "unsynced"

            jc = s_info["job_count"] if s_info else 0
            cc = s_info["chunk_count"] if s_info else 0
            ec = s_info["edge_count"] if s_info else 0
            jv = s_info["embedded_jobs"] if s_info else 0
            cv = s_info["embedded_chunks"] if s_info else 0
            total_jobs += jc
            total_chunks += cc
            total_edges += ec
            total_job_vecs += jv
            total_chunk_vecs += cv

            items.append(
                {
                    "repo_name": name,
                    "repo_kind": (c_info["repo_kind"] if c_info else d_info["repo_kind"]),
                    "git_url": c_info["git_url"] if c_info else "",
                    "branch": c_info["branch"] if c_info else "develop",
                    "enabled": c_info["enabled"] if c_info else True,
                    "description": c_info["description"] if c_info else "",
                    "configured": c_info is not None,
                    "has_nacos_config": self._find_nacos_config(config_root, name) is not None,
                    "on_disk": d_info["on_disk"],
                    "status": status,
                    "job_count": jc,
                    "chunk_count": cc,
                    "edge_count": ec,
                    "embedded_jobs": jv,
                    "embedded_chunks": cv,
                    "commit_sha": s_info.get("commit_sha", "") if s_info else "",
                    "updated_at": s_info["updated_at"] if s_info else "",
                }
            )

        return {
            "mode": self.mode,
            "summary": {
                "total_repos": len(items),
                "synced_repos": synced_count,
                "unsynced_repos": len(items) - synced_count,
                "total_jobs": total_jobs,
                "total_chunks": total_chunks,
                "total_edges": total_edges,
                "embedded_jobs": total_job_vecs,
                "embedded_chunks": total_chunk_vecs,
            },
            "repos": items,
        }

    def _fetch_db_repo_stats(self) -> dict[str, dict[str, Any]]:
        stats: dict[str, dict[str, Any]] = {}
        if self.mode == "postgres":
            import psycopg

            with psycopg.connect(self.pg_dsn, connect_timeout=10) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT j.repo_name,
                               COUNT(DISTINCT j.job_id) AS job_count,
                               COUNT(DISTINCT j.job_id) FILTER (WHERE j.summary_embedding IS NOT NULL) AS embedded_jobs,
                               MAX(j.commit_sha) AS commit_sha,
                               MAX(j.updated_at) AS last_updated
                        FROM rag_jobs j
                        GROUP BY j.repo_name
                        """
                    )
                    for repo, jc, jv, csha, upd in cur.fetchall():
                        stats[repo] = {
                            "job_count": int(jc),
                            "embedded_jobs": int(jv),
                            "chunk_count": 0,
                            "embedded_chunks": 0,
                            "edge_count": 0,
                            "commit_sha": csha or "",
                            "updated_at": upd.astimezone().strftime("%Y-%m-%d %H:%M:%S") if upd else "",
                        }

                    cur.execute(
                        """
                        SELECT repo_name,
                               COUNT(*) AS chunk_count,
                               COUNT(*) FILTER (WHERE embedding IS NOT NULL) AS embedded_chunks
                        FROM rag_code_chunks
                        GROUP BY repo_name
                        """
                    )
                    for repo, cc, cv in cur.fetchall():
                        if repo in stats:
                            stats[repo]["chunk_count"] = int(cc)
                            stats[repo]["embedded_chunks"] = int(cv)

                    cur.execute(
                        """
                        SELECT j.repo_name, COUNT(e.id) AS edge_count
                        FROM rag_lineage_edges e
                        JOIN rag_jobs j ON e.job_id = j.job_id
                        GROUP BY j.repo_name
                        """
                    )
                    for repo, ec in cur.fetchall():
                        if repo in stats:
                            stats[repo]["edge_count"] = int(ec)
            return stats

        # JSON fallback mode
        if self.artifacts_path.is_file():
            arts = json.loads(self.artifacts_path.read_text(encoding="utf-8"))
            for a in arts:
                repo = a["repo_name"]
                entry = stats.setdefault(
                    repo,
                    {
                        "job_count": 0,
                        "embedded_jobs": 0,
                        "chunk_count": 0,
                        "embedded_chunks": 0,
                        "edge_count": 0,
                        "updated_at": "",
                    },
                )
                entry["job_count"] += 1
                entry["chunk_count"] += len(a.get("chunks", []))
                lin = a.get("lineage", {})
                entry["edge_count"] += len(lin.get("sources", [])) + len(lin.get("sinks", []))
        return stats

    # ------------------------------------------------------------------
    # 2. Async Sync / Update Selected Repositories (+ Nacos Pull)
    # ------------------------------------------------------------------
    def start_sync_task(
        self,
        repos: list[str],
        pull_nacos: bool = True,
        embed_job_summaries: bool = True,
        embed_chunks: bool = False,
        sql_max_files: int = 0,
    ) -> dict[str, Any]:
        return self._start_job_task(
            action="sync",
            repos=repos,
            pull_git=False,
            pull_nacos=pull_nacos,
            branch="",
            embed_job_summaries=embed_job_summaries,
            embed_chunks=embed_chunks,
            sql_max_files=sql_max_files,
        )

    def start_update_task(
        self,
        repos: list[str],
        branch: str = "develop",
        pull_git: bool = True,
        pull_nacos: bool = True,
        embed_job_summaries: bool = True,
        embed_chunks: bool = False,
        sql_max_files: int = 0,
    ) -> dict[str, Any]:
        """Pull latest GitLab code snapshot & Nacos config and sync-update PostgreSQL records."""
        return self._start_job_task(
            action="update",
            repos=repos,
            pull_git=pull_git,
            pull_nacos=pull_nacos,
            branch=branch,
            embed_job_summaries=embed_job_summaries,
            embed_chunks=embed_chunks,
            sql_max_files=sql_max_files,
        )

    def start_pull_all_nacos_task(self) -> dict[str, Any]:
        """Pull latest Nacos configs for all configured repositories."""
        all_repos = [r["repo_name"] for r in self.list_repos()["repos"]]
        task_id = str(uuid.uuid4())[:8]
        task = {
            "task_id": task_id,
            "action": "nacos_pull",
            "repos": all_repos,
            "status": "running",
            "created_at": _now_iso(),
            "finished_at": "",
            "progress": {"done": 0, "total": len(all_repos), "current_repo": ""},
            "results": [],
            "error": "",
        }
        with self._lock:
            self._tasks[task_id] = task

        def _worker() -> None:
            rules = self._load_rules()
            config_root = Path(rules["dw_assets"]["config_root"])
            client = NacosClient()
            pulled_ok = 0
            not_found = 0
            errors = 0
            try:
                for idx, rname in enumerate(all_repos, start=1):
                    with self._lock:
                        self._tasks[task_id]["progress"]["current_repo"] = rname
                    res = client.pull_project_config(rname, config_root)
                    if res.get("status") == "ok":
                        pulled_ok += 1
                    elif res.get("status") == "not_found":
                        not_found += 1
                    else:
                        errors += 1
                    with self._lock:
                        self._tasks[task_id]["progress"]["done"] = idx
                self._append_task_result(
                    task_id,
                    {
                        "repo": f"全量 Nacos ({len(all_repos)} 项目)",
                        "status": "ok",
                        "jobs": pulled_ok,
                        "chunks": not_found,
                        "elapsed_s": 0,
                        "nacos_summary": f"成功拉取 {pulled_ok} 份，无配置 {not_found} 项，失败 {errors} 项",
                    },
                )
                with self._lock:
                    self._tasks[task_id]["status"] = "done"
                    self._tasks[task_id]["progress"]["current_repo"] = ""
                    self._tasks[task_id]["finished_at"] = _now_iso()
            except Exception as exc:
                with self._lock:
                    self._tasks[task_id]["status"] = "failed"
                    self._tasks[task_id]["error"] = str(exc)
                    self._tasks[task_id]["finished_at"] = _now_iso()

        threading.Thread(target=_worker, daemon=True).start()
        return task

    def _start_job_task(
        self,
        action: str,
        repos: list[str],
        pull_git: bool,
        pull_nacos: bool,
        branch: str,
        embed_job_summaries: bool,
        embed_chunks: bool,
        sql_max_files: int,
    ) -> dict[str, Any]:
        clean_repos = [r.strip() for r in repos if r and r.strip()]
        if not clean_repos:
            raise ValueError("repos list cannot be empty")

        task_id = str(uuid.uuid4())[:8]
        task = {
            "task_id": task_id,
            "action": action,
            "repos": clean_repos,
            "branch": branch,
            "pull_git": pull_git,
            "pull_nacos": pull_nacos,
            "status": "running",
            "created_at": _now_iso(),
            "finished_at": "",
            "progress": {"done": 0, "total": len(clean_repos), "current_repo": ""},
            "results": [],
            "error": "",
        }
        with self._lock:
            self._tasks[task_id] = task
            self._running_repos.update(clean_repos)

        t = threading.Thread(
            target=self._run_sync_worker,
            args=(task_id, clean_repos, pull_git, pull_nacos, branch, embed_job_summaries, embed_chunks, sql_max_files),
            daemon=True,
        )
        t.start()
        return task

    def _pull_latest_git_snapshot(self, repo_name: str, repos_root: Path, branch: str) -> tuple[str, str]:
        """Read-only shallow clone from GitLab using project-stored URL, record commit SHA, remove .git, and atomically replace snapshot."""
        # 1) Resolve git_url & default branch from project-stored config first
        configured = self._load_configured_projects().get(repo_name)
        repo_url = (configured or {}).get("git_url", "")
        cfg_branch = (configured or {}).get("branch", "")

        # 2) Resolve credentials from env vars first, fallback to DW_GITLAB_CONFIG
        username = os.getenv("GITLAB_USERNAME", "")
        token = os.getenv("GITLAB_TOKEN", "")
        if GITLAB_CONFIG_FILE.is_file():
            cfg = json.loads(GITLAB_CONFIG_FILE.read_text(encoding="utf-8-sig"))
            if not username:
                username = cfg.get("username", "")
            if not token:
                token = cfg.get("gitlab-token") or cfg.get("access_token", "")
            if not repo_url:
                repo_url = cfg.get(repo_name, "")
                if not repo_url:
                    base_url = cfg.get("base_url", "").rstrip("/")
                    group = cfg.get("group", "").strip("/")
                    if base_url and group:
                        repo_url = f"{base_url}/{group}/{repo_name}"

        if not repo_url:
            raise ValueError(f"GitLab URL not configured for repo: {repo_name}")
        if not repo_url.endswith(".git"):
            repo_url = repo_url + ".git"

        authed_url = repo_url
        if username and token and repo_url.startswith("https://"):
            authed_url = repo_url.replace("https://", f"https://{urllib.parse.quote(username, safe='')}:{token}@", 1)

        repos_root.mkdir(parents=True, exist_ok=True)
        tmp_parent = repos_root / f".tmp_clone_{uuid.uuid4().hex[:8]}"
        tmp_parent.mkdir(parents=True, exist_ok=True)
        tmp_repo = tmp_parent / repo_name
        used_branch = branch or cfg_branch or "develop"
        try:
            env = dict(os.environ)
            env["GIT_TERMINAL_PROMPT"] = "0"
            clone_cmd = ["git", "clone", "--depth", "1", "-b", used_branch, authed_url, str(tmp_repo)]
            res = subprocess.run(clone_cmd, capture_output=True, text=True, timeout=120, encoding="utf-8", errors="replace", env=env)
            if res.returncode != 0:
                if tmp_repo.exists():
                    _force_rmtree(tmp_repo)
                used_branch = "default"
                res2 = subprocess.run(
                    ["git", "clone", "--depth", "1", authed_url, str(tmp_repo)],
                    capture_output=True, text=True, timeout=120, encoding="utf-8", errors="replace", env=env,
                )
                if res2.returncode != 0:
                    safe_err = (res2.stderr or res.stderr or "git clone failed").replace(token, "***")
                    raise RuntimeError(safe_err[:260])

            rev = subprocess.run(
                ["git", "-C", str(tmp_repo), "rev-parse", "--short", "HEAD"],
                capture_output=True, text=True, check=True, timeout=15, encoding="utf-8", errors="replace",
            )
            commit_sha = rev.stdout.strip()

            # Remove .git directory per project read-only snapshot rule (Windows read-only safe)
            _force_rmtree(tmp_repo / ".git")

            dest = repos_root / repo_name
            backup = repos_root / f".{repo_name}.old_{uuid.uuid4().hex[:6]}"
            if dest.exists():
                dest.rename(backup)
            try:
                tmp_repo.rename(dest)
                if backup.exists():
                    _force_rmtree(backup)
            except Exception:
                if backup.exists() and not dest.exists():
                    backup.rename(dest)
                raise

            return commit_sha, used_branch
        finally:
            _force_rmtree(tmp_parent)

    def _run_sync_worker(
        self,
        task_id: str,
        repos: list[str],
        pull_git: bool,
        pull_nacos: bool,
        branch: str,
        embed_job_summaries: bool,
        embed_chunks: bool,
        sql_max_files: int,
    ) -> None:
        rules = self._load_rules()
        repos_root = Path(rules["dw_assets"]["repos_root"])
        config_root = Path(rules["dw_assets"]["config_root"])
        PARTS_DIR.mkdir(parents=True, exist_ok=True)

        embedding_url = os.getenv("EMBEDDING_API_URL", "")
        embedding_key = os.getenv("EMBEDDING_API_KEY", "local-bge-m3")
        embedding_model = os.getenv("EMBEDDING_MODEL", "bge-m3")
        nacos_client = NacosClient() if (pull_nacos and is_nacos_configured()) else None

        try:
            for idx, repo_name in enumerate(repos, start=1):
                with self._lock:
                    self._tasks[task_id]["progress"]["current_repo"] = repo_name

                t0 = time.time()
                commit_sha = ""
                pulled_branch = ""
                nacos_status = "skipped"
                try:
                    if pull_git:
                        commit_sha, pulled_branch = self._pull_latest_git_snapshot(repo_name, repos_root, branch)

                    if nacos_client is not None:
                        n_res = nacos_client.pull_project_config(repo_name, config_root)
                        nacos_status = n_res.get("status", "not_found")

                    repo_dir = repos_root / repo_name
                    if not repo_dir.is_dir():
                        self._append_task_result(
                            task_id, {"repo": repo_name, "status": "failed", "error": f"Directory not found: {repo_dir}"}
                        )
                        continue

                    parsed_artifacts: list[dict[str, Any]] = []
                    has_java = any(repo_dir.rglob("*.java"))
                    has_sql = any(repo_dir.rglob("*.sql"))
                    nacos_cfg = self._find_nacos_config(config_root, repo_name)

                    if has_java and (repo_name.endswith("-flink") or (repo_dir / "pom.xml").is_file()):
                        part_out = PARTS_DIR / f"{repo_name}.java.json"
                        cmd = [
                            "java", "-jar", str(JAVA_PARSER_JAR),
                            "--repo-path", str(repo_dir),
                            "--repo-name", repo_name,
                            "--rules", str(RULES_FILE),
                            "--output", str(part_out),
                        ]
                        if nacos_cfg:
                            cmd.extend(["--config-file", str(nacos_cfg)])
                        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                        parsed_artifacts.extend(json.loads(part_out.read_text(encoding="utf-8")))

                    if has_sql and not repo_name.endswith("-flink"):
                        part_out = PARTS_DIR / f"{repo_name}.sql.json"
                        cmd = [
                            sys.executable, str(SQL_PARSER),
                            "--repo-path", str(repo_dir),
                            "--repo-name", repo_name,
                            "--output", str(part_out),
                        ]
                        if sql_max_files > 0:
                            cmd.extend(["--max-files", str(sql_max_files)])
                        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                        parsed_artifacts.extend(json.loads(part_out.read_text(encoding="utf-8")))

                    if commit_sha:
                        for art in parsed_artifacts:
                            art["commit_sha"] = commit_sha

                    # Attach sanitized Nacos config as a searchable flink_config chunk
                    if nacos_cfg and parsed_artifacts:
                        nacos_chunk = build_nacos_config_chunk(
                            parsed_artifacts[0]["job_id"], repo_name, nacos_cfg
                        )
                        if nacos_chunk:
                            chunks_list = parsed_artifacts[0].setdefault("chunks", [])
                            chunks_list = [c for c in chunks_list if c.get("chunk_id") != nacos_chunk["chunk_id"]]
                            chunks_list.append(nacos_chunk)
                            parsed_artifacts[0]["chunks"] = chunks_list

                    # Incremental fingerprint upsert into PG (preserves unchanged embeddings, prunes deleted jobs/chunks)
                    before_del = {"jobs_deleted": 0, "edges_deleted": 0, "chunks_deleted": 0}
                    ingest_stats: dict[str, Any] = {"jobs": len(parsed_artifacts), "chunks": 0, "edges": 0}
                    if self.mode == "postgres":
                        if parsed_artifacts:
                            from ingestion.ingest_pg import ingest_artifacts

                            ingest_stats = ingest_artifacts(
                                parsed_artifacts,
                                dsn=self.pg_dsn,
                                embedding_url=embedding_url if embed_chunks else "",
                                embedding_key=embedding_key,
                                embedding_model=embedding_model,
                                batch_size=2,
                                max_embed_chars=600,
                                skip_existing_embeddings=True,
                            )
                            # Prune jobs that no longer exist in this repository
                            valid_jids = [a["job_id"] for a in parsed_artifacts]
                            before_del = self._prune_stale_jobs_in_pg(repo_name, valid_jids)
                            if embed_job_summaries and not embed_chunks and embedding_url:
                                self._embed_repo_job_summaries(repo_name, embedding_url, embedding_key, embedding_model)
                            if nacos_cfg and not embed_chunks and embedding_url:
                                self._embed_repo_nacos_chunk(repo_name, embedding_url, embedding_key, embedding_model)
                        else:
                            before_del = self._delete_repo_from_pg(repo_name)
                    else:
                        self._upsert_repo_in_json(repo_name, parsed_artifacts)
                        ingest_stats["chunks"] = sum(len(a.get("chunks", [])) for a in parsed_artifacts)

                    self._append_task_result(
                        task_id,
                        {
                            "repo": repo_name,
                            "status": "ok",
                            "commit_sha": commit_sha,
                            "branch": pulled_branch,
                            "nacos": nacos_status,
                            "elapsed_s": round(time.time() - t0, 1),
                            "replaced_old": before_del,
                            **ingest_stats,
                        },
                    )
                except Exception as exc:
                    self._append_task_result(
                        task_id,
                        {"repo": repo_name, "status": "failed", "elapsed_s": round(time.time() - t0, 1), "error": str(exc)[:300]},
                    )
                finally:
                    with self._lock:
                        self._tasks[task_id]["progress"]["done"] = idx
                        self._running_repos.discard(repo_name)

            with self._lock:
                self._tasks[task_id]["status"] = "done"
                self._tasks[task_id]["progress"]["current_repo"] = ""
                self._tasks[task_id]["finished_at"] = _now_iso()
        except Exception as exc:
            with self._lock:
                self._tasks[task_id]["status"] = "failed"
                self._tasks[task_id]["error"] = str(exc)
                self._tasks[task_id]["finished_at"] = _now_iso()
                for r in repos:
                    self._running_repos.discard(r)

    def _embed_repo_job_summaries(self, repo_name: str, api_url: str, api_key: str, model: str) -> None:
        import psycopg
        from ingestion.backfill_embeddings import embed_batch, vec_str

        with psycopg.connect(self.pg_dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT job_id, repo_name, dag_description, business_summary
                    FROM rag_jobs
                    WHERE repo_name = %s AND summary_embedding IS NULL
                    """,
                    (repo_name,),
                )
                rows = cur.fetchall()
                for i in range(0, len(rows), 8):
                    batch = rows[i : i + 8]
                    texts = [f"{r[0]} {r[1]} {r[2] or ''} {r[3] or ''}"[:500] for r in batch]
                    vecs = embed_batch(texts, api_url, api_key, model)
                    for (jid, *_), v in zip(batch, vecs):
                        cur.execute(
                            "UPDATE rag_jobs SET summary_embedding = %s::vector WHERE job_id = %s",
                            (vec_str(v), jid),
                        )
                    conn.commit()

    def _embed_repo_nacos_chunk(self, repo_name: str, api_url: str, api_key: str, model: str) -> None:
        import psycopg
        from ingestion.backfill_embeddings import embed_batch, vec_str

        with psycopg.connect(self.pg_dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT chunk_id, symbol, business_summary, code_text
                    FROM rag_code_chunks
                    WHERE repo_name = %s AND chunk_id LIKE '%%::nacos_config' AND embedding IS NULL
                    """,
                    (repo_name,),
                )
                rows = cur.fetchall()
                for cid, sym, bsum, code in rows:
                    text = f"{sym}\n{bsum or ''}\n{(code or '')[:1000]}"
                    vec = embed_batch([text], api_url, api_key, model)[0]
                    cur.execute(
                        "UPDATE rag_code_chunks SET embedding = %s::vector WHERE chunk_id = %s",
                        (vec_str(vec), cid),
                    )
                conn.commit()

    def _append_task_result(self, task_id: str, item: dict[str, Any]) -> None:
        with self._lock:
            self._tasks[task_id]["results"].append(item)

    def list_tasks(self) -> list[dict[str, Any]]:
        with self._lock:
            return sorted(self._tasks.values(), key=lambda x: x["created_at"], reverse=True)[:30]

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self._tasks.get(task_id)

    # ------------------------------------------------------------------
    # 3. Delete Synced Repositories & Cascade Purge All Generated Data
    # ------------------------------------------------------------------
    def delete_repos(self, repos: list[str]) -> dict[str, Any]:
        clean_repos = [r.strip() for r in repos if r and r.strip()]
        if not clean_repos:
            raise ValueError("repos list cannot be empty")

        details: list[dict[str, Any]] = []
        totals = {"jobs_deleted": 0, "edges_deleted": 0, "chunks_deleted": 0, "cache_files_deleted": 0}

        for repo_name in clean_repos:
            pg_del = {"jobs_deleted": 0, "edges_deleted": 0, "chunks_deleted": 0}
            if self.mode == "postgres":
                pg_del = self._delete_repo_from_pg(repo_name)

            # Remove generated local cache files under output/_parts/ and strip from merged JSONs
            removed_files = self._purge_local_caches(repo_name)

            totals["jobs_deleted"] += pg_del["jobs_deleted"]
            totals["edges_deleted"] += pg_del["edges_deleted"]
            totals["chunks_deleted"] += pg_del["chunks_deleted"]
            totals["cache_files_deleted"] += len(removed_files)

            details.append(
                {
                    "repo_name": repo_name,
                    **pg_del,
                    "removed_cache_files": removed_files,
                }
            )

        return {
            "status": "ok",
            "mode": self.mode,
            "totals": totals,
            "details": details,
        }

    def _delete_repo_from_pg(self, repo_name: str) -> dict[str, int]:
        import psycopg

        with psycopg.connect(self.pg_dsn) as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM rag_code_chunks WHERE repo_name = %s", (repo_name,))
                chunks_del = cur.rowcount or 0

                cur.execute(
                    """
                    DELETE FROM rag_lineage_edges
                    WHERE job_id IN (SELECT job_id FROM rag_jobs WHERE repo_name = %s)
                    """,
                    (repo_name,),
                )
                edges_del = cur.rowcount or 0

                cur.execute("DELETE FROM rag_jobs WHERE repo_name = %s", (repo_name,))
                jobs_del = cur.rowcount or 0
                cur.execute("SELECT to_regclass('public.rag_metrics')")
                if (cur.fetchone() or [None])[0]:
                    cur.execute(
                        "DELETE FROM rag_metrics WHERE repo_name = %s AND source_type = 'sql_auto'",
                        (repo_name,),
                    )
            conn.commit()
        return {
            "jobs_deleted": jobs_del,
            "edges_deleted": edges_del,
            "chunks_deleted": chunks_del,
        }

    def _prune_stale_jobs_in_pg(self, repo_name: str, valid_job_ids: list[str]) -> dict[str, int]:
        import psycopg

        with psycopg.connect(self.pg_dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM rag_jobs WHERE repo_name = %s AND NOT (job_id = ANY(%s))",
                    (repo_name, valid_job_ids),
                )
                jobs_del = cur.rowcount or 0
            conn.commit()
        return {"jobs_deleted": jobs_del, "edges_deleted": 0, "chunks_deleted": 0}

    def _purge_local_caches(self, repo_name: str) -> list[str]:
        removed: list[str] = []
        # 1) Remove per-repo parsed JSON files under output/_parts/
        for suffix in (".java.json", ".sql.json"):
            p = PARTS_DIR / f"{repo_name}{suffix}"
            if p.is_file():
                p.unlink()
                removed.append(p.relative_to(ROOT).as_posix())

        # 2) Strip repo entries from merged JSON artifacts so fallback mode stays consistent
        for merged_name in ("all_artifacts.json", "sample_artifacts.json"):
            mp = ROOT / "output" / merged_name
            if mp.is_file():
                try:
                    data = json.loads(mp.read_text(encoding="utf-8"))
                    filtered = [a for a in data if a.get("repo_name") != repo_name]
                    if len(filtered) != len(data):
                        mp.write_text(json.dumps(filtered, ensure_ascii=False, indent=2), encoding="utf-8")
                        removed.append(f"{mp.relative_to(ROOT).as_posix()} (removed {len(data) - len(filtered)} jobs)")
                except Exception:
                    pass
        return removed

    def _upsert_repo_in_json(self, repo_name: str, new_artifacts: list[dict[str, Any]]) -> None:
        self.artifacts_path.parent.mkdir(parents=True, exist_ok=True)
        existing: list[dict[str, Any]] = []
        if self.artifacts_path.is_file():
            existing = json.loads(self.artifacts_path.read_text(encoding="utf-8"))
        filtered = [a for a in existing if a.get("repo_name") != repo_name]
        filtered.extend(new_artifacts)
        self.artifacts_path.write_text(json.dumps(filtered, ensure_ascii=False, indent=2), encoding="utf-8")
