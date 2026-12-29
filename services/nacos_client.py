#!/usr/bin/env python3
"""
Nacos 2.x Configuration Puller & Sanitized RAG Chunk Builder.
- Authenticates via Nacos 2.x /nacos/v1/auth/login (accessToken).
- Pulls project configs into data/configs/data/<repo>.properties.
- Strictly redacts all sensitive credentials (password/secret/token/username/keys)
  before indexing into rag_code_chunks so LLM can cite real business thresholds safely.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import requests

DEFAULT_NACOS_CONFIG_FILE = Path(
    os.getenv("DW_NACOS_CONFIG", "./data/user-config/nacos.json")
)

SENSITIVE_KEY_RE = re.compile(
    r"(pass(word|wd)?|pwd|secret|token|access[_-]?key|private[_-]?key|api[_-]?key|user[_-]?name|auth)",
    re.IGNORECASE,
)
INLINE_CRED_RE = re.compile(r"(://[^:\s/]+:)([^@\s/]+)(@)")


def load_nacos_settings() -> dict[str, str]:
    cfg: dict[str, str] = {
        "server_addr": os.getenv("NACOS_SERVER_ADDR", ""),
        "port": os.getenv("NACOS_PORT", ""),
        "scheme": os.getenv("NACOS_SCHEME", "https"),
        "namespace": os.getenv("NACOS_NAMESPACE", ""),
        "group": os.getenv("NACOS_GROUP", "DEFAULT_GROUP"),
        "username": os.getenv("NACOS_USERNAME", ""),
        "password": os.getenv("NACOS_PASSWORD", ""),
    }
    if not cfg["server_addr"] and DEFAULT_NACOS_CONFIG_FILE.is_file():
        try:
            raw = json.loads(DEFAULT_NACOS_CONFIG_FILE.read_text(encoding="utf-8-sig"))
            n = raw.get("nacos", raw)
            for k in ("server_addr", "port", "scheme", "namespace", "group", "username", "password"):
                if not cfg[k] and n.get(k) is not None:
                    cfg[k] = str(n.get(k, "")).strip()
        except Exception:
            pass
    return cfg


def is_nacos_configured() -> bool:
    cfg = load_nacos_settings()
    return bool(cfg.get("server_addr"))


class NacosClient:
    def __init__(self) -> None:
        self.cfg = load_nacos_settings()
        self._token: str = ""

    def _base_url(self) -> str:
        addr = self.cfg["server_addr"].strip()
        port = self.cfg.get("port", "").strip()
        scheme = self.cfg.get("scheme", "https").strip() or "https"
        if port and ":" not in addr:
            addr = f"{addr}:{port}"
        return f"{scheme}://{addr}"

    def login(self) -> str:
        if self._token:
            return self._token
        user = self.cfg.get("username", "")
        pwd = self.cfg.get("password", "")
        if not user or not pwd:
            return ""
        url = f"{self._base_url()}/nacos/v1/auth/login"
        resp = requests.post(
            url,
            data={"username": user, "password": pwd},
            timeout=15,
        )
        resp.raise_for_status()
        self._token = resp.json().get("accessToken", "")
        return self._token

    def pull_project_config(self, repo_name: str, config_root: Path) -> dict[str, Any]:
        """Try pulling Nacos config for repo_name using common dataId patterns."""
        if not self.cfg.get("server_addr"):
            return {"status": "unconfigured", "repo_name": repo_name, "path": ""}

        token = self.login()
        group = self.cfg.get("group", "DEFAULT_GROUP") or "DEFAULT_GROUP"
        namespace = self.cfg.get("namespace", "")
        base = self._base_url()

        candidates = [
            repo_name,
            f"{repo_name}.properties",
            f"{repo_name}.yml",
            f"{repo_name}.yaml",
        ]
        for data_id in candidates:
            params: dict[str, str] = {"dataId": data_id, "group": group}
            if namespace:
                params["tenant"] = namespace
            if token:
                params["accessToken"] = token
            url = f"{base}/nacos/v1/cs/configs?{urlencode(params)}"
            try:
                resp = requests.get(url, timeout=20)
                if resp.status_code == 200 and resp.text.strip():
                    out_dir = config_root / "data"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    out_path = out_dir / f"{repo_name}.properties"
                    out_path.write_text(resp.text, encoding="utf-8")
                    return {
                        "status": "ok",
                        "repo_name": repo_name,
                        "data_id": data_id,
                        "path": str(out_path),
                        "bytes": len(resp.text.encode("utf-8")),
                    }
            except Exception as exc:
                return {"status": "error", "repo_name": repo_name, "error": str(exc)[:200]}

        return {"status": "not_found", "repo_name": repo_name, "path": ""}


def sanitize_nacos_content(raw_text: str) -> tuple[str, list[str]]:
    """Redact all sensitive keys/passwords and collect key business config names."""
    sanitized_lines: list[str] = []
    highlight_keys: list[str] = []

    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("!"):
            sanitized_lines.append(line)
            continue

        # Support both key=value (.properties) and key: value (.yml)
        sep = "=" if "=" in line else (":" if ":" in line else "")
        if not sep:
            sanitized_lines.append(line)
            continue

        key, val = line.split(sep, 1)
        key_clean = key.strip()
        if SENSITIVE_KEY_RE.search(key_clean):
            sanitized_lines.append(f"{key}{sep}***REDACTED***")
        else:
            safe_val = INLINE_CRED_RE.sub(r"\1***REDACTED***\3", val)
            sanitized_lines.append(f"{key}{sep}{safe_val}")
            low_k = key_clean.lower()
            if any(
                w in low_k
                for w in ("topic", "table", "dormancy", "status", "fault", "window", "ttl", "threshold", "duration", "interval", "rate", "filter")
            ):
                if len(highlight_keys) < 25:
                    highlight_keys.append(f"{key_clean}={safe_val.strip()[:60]}")

    return "\n".join(sanitized_lines), highlight_keys


def build_nacos_config_chunk(
    job_id: str, repo_name: str, config_path: Path
) -> dict[str, Any] | None:
    """Create a sanitized flink_config chunk from a Nacos properties/yaml file."""
    if not config_path.is_file():
        return None
    raw = config_path.read_text(encoding="utf-8", errors="replace")
    if not raw.strip():
        return None

    sanitized, highlights = sanitize_nacos_content(raw)
    line_count = len(sanitized.splitlines())
    summary = (
        f"Nacos 线上运行配置 ({repo_name})，包含 Topic/表映射、业务阈值、状态码与流控参数。"
        + (f" 关键配置项：{'; '.join(highlights[:10])}" if highlights else "")
    )
    return {
        "chunk_id": f"{job_id}::nacos_config",
        "chunk_type": "flink_config",
        "file_path": f"nacos/{repo_name}.properties",
        "symbol": f"{repo_name}.nacos.properties",
        "start_line": 1,
        "end_line": line_count,
        "calls": [],
        "business_summary": summary,
        "code_text": sanitized,
        "metadata": {
            "source": "nacos",
            "sanitized": True,
            "highlight_count": len(highlights),
        },
    }
