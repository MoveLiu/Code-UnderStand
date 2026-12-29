#!/usr/bin/env python3
"""
GitLab Recent Commits & Merge Requests Diff Tool.
Reads credentials safely from environment variables (GITLAB_BASE_URL, GITLAB_TOKEN, GITLAB_GROUP)
to comply with local read-only snapshot rules (no .git directory in local snapshots).
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote

import requests


def get_recent_mr_diff(
    repo_name: str,
    days: int = 7,
    max_commits: int = 5,
    base_url: str = "",
    token: str = "",
    group: str = "",
) -> dict[str, Any]:
    gitlab_url = (base_url or os.getenv("GITLAB_BASE_URL", "")).rstrip("/")
    gitlab_token = token or os.getenv("GITLAB_TOKEN", "")
    gitlab_group = (group or os.getenv("GITLAB_GROUP", "")).strip("/")

    if not gitlab_url or not gitlab_token:
        return {
            "status": "unconfigured",
            "repo_name": repo_name,
            "message": "Set GITLAB_BASE_URL and GITLAB_TOKEN environment variables to query GitLab MR/Commit Diffs.",
            "commits": [],
            "merge_requests": [],
        }

    project_path = f"{gitlab_group}/{repo_name}" if gitlab_group else repo_name
    encoded_project = quote(project_path, safe="")
    headers = {"PRIVATE-TOKEN": gitlab_token}
    since_iso = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()

    # 1. Recent commits
    commits_resp = requests.get(
        f"{gitlab_url}/api/v4/projects/{encoded_project}/repository/commits",
        headers=headers,
        params={"since": since_iso, "per_page": max_commits},
        timeout=20,
    )
    commits_resp.raise_for_status()
    commits_out: list[dict[str, Any]] = []
    for c in commits_resp.json()[:max_commits]:
        sha = c["id"]
        diff_resp = requests.get(
            f"{gitlab_url}/api/v4/projects/{encoded_project}/repository/commits/{sha}/diff",
            headers=headers,
            timeout=20,
        )
        changed_files = []
        if diff_resp.ok:
            for d in diff_resp.json()[:10]:
                changed_files.append(
                    {
                        "new_path": d.get("new_path", ""),
                        "diff_preview": (d.get("diff", "") or "")[:800],
                    }
                )
        commits_out.append(
            {
                "short_id": c.get("short_id", sha[:8]),
                "title": c.get("title", ""),
                "author": c.get("author_name", ""),
                "created_at": c.get("created_at", ""),
                "web_url": c.get("web_url", ""),
                "changed_files": changed_files,
            }
        )

    # 2. Recent merged MRs
    mr_resp = requests.get(
        f"{gitlab_url}/api/v4/projects/{encoded_project}/merge_requests",
        headers=headers,
        params={"state": "merged", "updated_after": since_iso, "per_page": max_commits},
        timeout=20,
    )
    mrs_out: list[dict[str, Any]] = []
    if mr_resp.ok:
        for mr in mr_resp.json()[:max_commits]:
            mrs_out.append(
                {
                    "iid": mr.get("iid"),
                    "title": mr.get("title", ""),
                    "author": (mr.get("author") or {}).get("name", ""),
                    "merged_at": mr.get("merged_at", ""),
                    "web_url": mr.get("web_url", ""),
                }
            )

    return {
        "status": "ok",
        "repo_name": repo_name,
        "days": days,
        "commits": commits_out,
        "merge_requests": mrs_out,
    }
