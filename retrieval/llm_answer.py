#!/usr/bin/env python3
"""
Multi-Model LLM Configuration Manager & RAG Answer Synthesizer.
Supports multiple OpenAI-compatible models (DeepSeek, Qwen, Ollama, vLLM, OpenAI),
with one default model and per-query model selection.
Persists settings into config/llm-settings.json (or DW_LLM_CONFIG) with API key masking.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[1]
LLM_CONFIG_FILE = Path(os.getenv("DW_LLM_CONFIG", str(ROOT / "config" / "llm-settings.json")))

PERSONA_PROMPTS: dict[str, tuple[str, str]] = {
    "engineer": (
        "研发视角",
        """你是一名资深大数据与 Flink/数仓架构师，专门帮助研发快速读懂 Java Flink (DataStream/Table API) 与离线 SQL 代码。

请严格基于提供的【召回代码切片】【作业画像与流控特征】【关联血缘】回答用户问题，输出结构清晰的中文 Markdown 报告：
1. **核心结论**：1~3 句话直答问题。
2. **核心实现逻辑**：按执行顺序分点拆解关键代码逻辑（算子链、过滤条件、State/TTL、窗口、阈值、聚合公式等）。
3. **涉及作业与数据流向**：列出涉及的 Flink 作业或 SQL DAG 及上下游 Topic / 表。
4. **关键代码出处**：列出最核心的类名/SQL 块、文件路径与行号。

严格约束：只能基于提供的代码与元数据作答，严禁编造未出现的字段、阈值或表名。""",
    ),
    "analyst": (
        "业务/分析视角",
        """你是一名资深数据产品与业务数据分析师，擅长将复杂的 Flink/SQL 底层代码翻译成业务与分析师能秒懂的指标口径说明。

请严格基于提供的【召回代码切片】【Nacos 线上配置】【关联血缘】回答用户问题，避免堆砌底层 Java 类语法，按以下结构输出中文 Markdown：
1. **一句话业务口径**：用通俗业务语言总结计算规则或逻辑含义。
2. **关键过滤条件与线上阈值**：明确列出生效的过滤条件、时间窗口、状态码与 Nacos 线上参数值（如有）。
3. **数据来源与产出表**：清楚说明数据从哪来、最终落到哪张业务表/看板表。
4. **口径注意事项**：指出可能影响数值波动的边界情况（如跨零点、去重、降频、延迟等）。

严格约束：严禁编造代码中未出现的业务规则或阈值。""",
    ),
    "oncall": (
        "值班排查视角",
        """你是一名经验丰富的大数据值班 SRE 与实时数仓排障专家，目标是帮值班同学在 3 分钟内定位数据异常（没数据/偏低/偏高/延迟/误告警）的根因。

请严格基于提供的【召回代码切片】【作业流控特征】【Nacos 线上配置】【关联血缘】输出面向排障的中文 Markdown 行动清单：
1. **高概率根因假设（按可能性排序 Top 3）**：结合代码过滤条件、Window/Watermark、State TTL、SideOutput 与 Nacos 阈值给出最可能的原因。
2. **关键检查点（Checklist）**：给出具体要核查的 Topic、表、Nacos 参数、Flink 状态/反压点。
3. **涉及作业与源码定位**：列出需重点排查的作业、类名、文件路径与行号。

严格约束：所有排查点必须有代码或配置依据，严禁凭空猜测。""",
    ),
}

IMPACT_SYSTEM_PROMPT = """你是一名资深数据架构师，正在执行【变更爆炸半径（Blast Radius）风险评估】。
请基于提供的目标资产、下游受波及的作业（分直接/间接）、受影响的终端表以及作业流控特征，输出简洁专业的中文 Markdown 评估报告：
1. **影响范围与风险定级**：明确受影响层级、高危实时任务与核心结果表。
2. **潜在破坏点分析**：指出字段变更、枚举新增、格式改动或延迟可能引发的 Flink 反序列化失败、状态不兼容或下游 SQL 聚合异常。
3. **发版与回归验证清单**：按先后顺序给出变更前的兼容建议与上线后的核心验收表/指标。"""


def mask_secret(secret: str) -> str:
    if not secret:
        return ""
    if len(secret) <= 6:
        return "***"
    return secret[:3] + "***" + secret[-3:]


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", text.strip().lower()).strip("-")
    return slug[:40] or f"model-{uuid.uuid4().hex[:6]}"


def _save_raw(data: dict[str, Any]) -> None:
    LLM_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    LLM_CONFIG_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        os.chmod(LLM_CONFIG_FILE, 0o600)
    except Exception:
        pass


def _ensure_single_default(models: list[dict[str, Any]], preferred_id: str = "") -> str:
    if not models:
        return ""
    default_id = preferred_id
    if not default_id or not any(m["id"] == default_id for m in models):
        existing = [m["id"] for m in models if m.get("is_default")]
        default_id = existing[0] if existing else models[0]["id"]
    for m in models:
        m["is_default"] = (m["id"] == default_id)
    return default_id


def _load_raw_store() -> dict[str, Any]:
    store: dict[str, Any] = {
        "models": [],
        "default_model_id": "",
        "rerank_api_url": os.getenv("RERANK_API_URL", ""),
        "rerank_api_key": os.getenv("RERANK_API_KEY", ""),
        "rerank_model": os.getenv("RERANK_MODEL", "bge-reranker-v2-m3"),
    }

    if LLM_CONFIG_FILE.is_file():
        try:
            saved = json.loads(LLM_CONFIG_FILE.read_text(encoding="utf-8"))
            if isinstance(saved.get("models"), list):
                store["models"] = saved["models"]
                store["default_model_id"] = saved.get("default_model_id", "")
            elif saved.get("llm_api_url") and saved.get("llm_model"):
                # Auto-migrate legacy single-model format
                mid = _slugify(saved["llm_model"])
                store["models"] = [
                    {
                        "id": mid,
                        "name": saved["llm_model"],
                        "api_url": saved["llm_api_url"],
                        "model": saved["llm_model"],
                        "api_key": saved.get("llm_api_key", ""),
                        "temperature": float(saved.get("temperature", 0.2)),
                        "is_default": True,
                    }
                ]
                store["default_model_id"] = mid

            for rk in ("rerank_api_url", "rerank_api_key", "rerank_model"):
                if saved.get(rk) is not None and saved.get(rk) != "":
                    store[rk] = saved[rk]
        except Exception:
            pass

    # Fallback to env var single model if store has no models yet
    if not store["models"] and os.getenv("LLM_API_URL") and os.getenv("LLM_MODEL"):
        env_model = os.getenv("LLM_MODEL", "")
        mid = _slugify(env_model)
        store["models"] = [
            {
                "id": mid,
                "name": env_model,
                "api_url": os.getenv("LLM_API_URL", ""),
                "model": env_model,
                "api_key": os.getenv("LLM_API_KEY", ""),
                "temperature": float(os.getenv("LLM_TEMPERATURE", "0.2")),
                "is_default": True,
            }
        ]
        store["default_model_id"] = mid

    store["default_model_id"] = _ensure_single_default(store["models"], store.get("default_model_id", ""))
    return store


def load_llm_settings(masked: bool = False) -> dict[str, Any]:
    store = _load_raw_store()
    if not masked:
        return store

    masked_models = []
    default_name = ""
    for m in store["models"]:
        if m.get("is_default"):
            default_name = m.get("name") or m.get("model", "")
        masked_models.append(
            {
                "id": m["id"],
                "name": m.get("name") or m.get("model", ""),
                "api_url": m.get("api_url", ""),
                "model": m.get("model", ""),
                "api_key_masked": mask_secret(str(m.get("api_key", ""))),
                "temperature": float(m.get("temperature", 0.2)),
                "is_default": bool(m.get("is_default", False)),
            }
        )

    return {
        "llm_configured": len(masked_models) > 0,
        "default_model_id": store["default_model_id"],
        "default_model_name": default_name,
        "llm_model": default_name,
        "models": masked_models,
        "rerank_api_url": store.get("rerank_api_url", ""),
        "rerank_api_key_masked": mask_secret(str(store.get("rerank_api_key", ""))),
        "rerank_model": store.get("rerank_model", "bge-reranker-v2-m3"),
    }


def upsert_llm_model(payload: dict[str, Any]) -> dict[str, Any]:
    store = _load_raw_store()
    api_url = str(payload.get("api_url", "")).strip()
    model = str(payload.get("model", "")).strip()
    name = str(payload.get("name", "")).strip() or model
    if not api_url or not model:
        raise ValueError("api_url and model are required")

    req_id = str(payload.get("id", "")).strip()
    api_key = str(payload.get("api_key", "")).strip()
    temperature = float(payload.get("temperature", 0.2))
    is_default = bool(payload.get("is_default", False))

    models: list[dict[str, Any]] = store["models"]
    target = next((m for m in models if req_id and m["id"] == req_id), None)

    if target is not None:
        target["name"] = name
        target["api_url"] = api_url
        target["model"] = model
        target["temperature"] = temperature
        if api_key and "***" not in api_key:
            target["api_key"] = api_key
        mid = target["id"]
    else:
        mid = req_id or _slugify(name)
        existing_ids = {m["id"] for m in models}
        if mid in existing_ids:
            mid = f"{mid}-{uuid.uuid4().hex[:4]}"
        models.append(
            {
                "id": mid,
                "name": name,
                "api_url": api_url,
                "model": model,
                "api_key": "" if "***" in api_key else api_key,
                "temperature": temperature,
                "is_default": is_default,
            }
        )

    preferred = mid if (is_default or len(models) == 1) else store.get("default_model_id", "")
    store["default_model_id"] = _ensure_single_default(models, preferred)
    _save_raw(store)
    return load_llm_settings(masked=True)


def set_default_llm_model(model_id: str) -> dict[str, Any]:
    store = _load_raw_store()
    if not any(m["id"] == model_id for m in store["models"]):
        raise ValueError(f"Model not found: {model_id}")
    store["default_model_id"] = _ensure_single_default(store["models"], model_id)
    _save_raw(store)
    return load_llm_settings(masked=True)


def delete_llm_model(model_id: str) -> dict[str, Any]:
    store = _load_raw_store()
    before = len(store["models"])
    store["models"] = [m for m in store["models"] if m["id"] != model_id]
    if len(store["models"]) == before:
        raise ValueError(f"Model not found: {model_id}")
    preferred = "" if store.get("default_model_id") == model_id else store.get("default_model_id", "")
    store["default_model_id"] = _ensure_single_default(store["models"], preferred)
    _save_raw(store)
    return load_llm_settings(masked=True)


def save_llm_settings(patch: dict[str, Any]) -> dict[str, Any]:
    """Save Rerank settings (and optionally upsert a model if legacy single-model fields are sent)."""
    store = _load_raw_store()
    for key in ("rerank_api_url", "rerank_api_key", "rerank_model"):
        if key in patch:
            val = patch[key]
            if key == "rerank_api_key" and (val == "" or "***" in str(val)):
                continue
            store[key] = val
    _save_raw(store)

    if patch.get("llm_api_url") and patch.get("llm_model"):
        return upsert_llm_model(
            {
                "name": patch.get("name") or patch["llm_model"],
                "api_url": patch["llm_api_url"],
                "model": patch["llm_model"],
                "api_key": patch.get("llm_api_key", ""),
                "temperature": patch.get("temperature", 0.2),
                "is_default": True,
            }
        )
    return load_llm_settings(masked=True)


def _normalize_chat_url(base_or_full: str) -> str:
    url = base_or_full.strip().rstrip("/")
    if not url:
        return ""
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return url + "/chat/completions"
    return url + "/v1/chat/completions"


CHAIN_ADDENDUM = """

【链路串联分析模式已开启】
提供的依据已经按真实的血缘上下游顺序（上游生产 → 核心处理 → 下游消费）组织。请在回答中务必做到：
1. 先给出一条清晰的 **端到端全景链路**（标明 `源 Topic/表 → 作业 A → 中间 Topic/表 → 作业 B → 目标`）。
2. 按 **上游 → 核心 → 下游** 的顺序逐跳拆解每一环的逻辑、过滤条件与 Nacos 线上阈值。
3. 明确指出 **跨环节的衔接关系与潜在口径/延迟风险**（如上游计算输出的状态或降频结果，下游消费时如何二次处理）。"""


def build_rag_context(
    search_res: dict[str, Any],
    job_cards: list[dict[str, Any]],
    lineage_chain: dict[str, Any] | None = None,
) -> str:
    parts: list[str] = []

    # When multi-job lineage chaining is active, organize context in topological order
    if lineage_chain and lineage_chain.get("enabled") and lineage_chain.get("stages"):
        edges = lineage_chain.get("chain_edges") or []
        if edges:
            edge_lines = [
                f"- ({e['src_type']}) `{e['src_name']}` ──▶ ({e['dst_type']}) `{e['dst_name']}`"
                for e in edges[:20]
            ]
            parts.append("## 端到端血缘串联拓扑\n" + "\n".join(edge_lines))

        stage_cn = {"upstream": "上游生产环节", "core": "核心计算环节", "downstream": "下游消费环节"}
        for idx, st in enumerate(lineage_chain["stages"], start=1):
            role_label = stage_cn.get(st["stage"], st["stage"])
            jid = st["job_id"]
            jc = st.get("job_card") or {}
            sf = jc.get("stream_features") or {}
            srcs = [s["name"] for s in (jc.get("sources") or [])[:8]]
            sinks = [s["name"] for s in (jc.get("sinks") or [])[:8]]

            block = [
                f"## 第 {idx} 环【{role_label}】：`{jid}` ({jc.get('job_type', '')})",
                f"- 摘要：{jc.get('business_summary', '')}",
                f"- Sources: {', '.join(srcs) or '-'} ｜ Sinks: {', '.join(sinks) or '-'}",
                f"- 流控特征: windows={sf.get('windows', [])}, state_ttls={sf.get('state_ttls', [])[:2]}, side_outputs={sf.get('side_outputs', [])[:2]}",
            ]
            for ch in st.get("chunks", [])[:3]:
                code = (ch.get("code_text") or "")[:4500]
                block.append(
                    f"### 源码 `{ch['symbol']}` ({ch['chunk_type']}, `{ch['file_path']}` L{ch.get('start_line', 1)}-L{ch.get('end_line', 1)})\n"
                    f"```\n{code}\n```"
                )
            parts.append("\n".join(block))
        return "\n\n".join(parts)

    if job_cards:
        parts.append("## 涉及作业画像与流控特征")
        for jc in job_cards[:4]:
            sf = jc.get("stream_features") or {}
            srcs = [s["name"] for s in (jc.get("sources") or [])[:10]]
            sinks = [s["name"] for s in (jc.get("sinks") or [])[:10]]
            parts.append(
                f"- 作业 `{jc['job_id']}` ({jc['job_type']}): {jc.get('business_summary', '')}\n"
                f"  - Sources: {', '.join(srcs) or '-'}\n"
                f"  - Sinks: {', '.join(sinks) or '-'}\n"
                f"  - 流控特征: windows={sf.get('windows', [])}, watermarks={sf.get('watermarks', [])}, "
                f"state_ttls={sf.get('state_ttls', [])[:3]}, side_outputs={sf.get('side_outputs', [])[:3]}"
            )

    parts.append("\n## 召回的核心代码切片")
    for idx, ch in enumerate(search_res.get("results", []), start=1):
        code = (ch.get("code_text") or "")[:8000]
        parts.append(
            f"### [{idx}] {ch['symbol']} ({ch['chunk_type']})\n"
            f"- 所属作业: `{ch['job_id']}`\n"
            f"- 文件路径: `{ch['file_path']}` (L{ch.get('start_line', 1)}-L{ch.get('end_line', 1)})\n"
            f"- 摘要: {ch.get('business_summary', '')}\n"
            f"```\n{code}\n```"
        )

    extra = search_res.get("related_1hop_chunks", [])
    if extra:
        parts.append("\n## 1-Hop 关联数据结构 / 常量类")
        for idx, ch in enumerate(extra[:3], start=1):
            code = (ch.get("code_text") or "")[:1400]
            parts.append(
                f"### [关联 {idx}] {ch['symbol']} (由 {ch.get('expanded_from', '')} 引用)\n"
                f"- 文件路径: `{ch['file_path']}`\n"
                f"```\n{code}\n```"
            )

    return "\n\n".join(parts)


def synthesize_answer(
    query: str,
    search_res: dict[str, Any],
    job_cards: list[dict[str, Any]],
    model_id: str = "",
    persona: str = "engineer",
    lineage_chain: dict[str, Any] | None = None,
) -> dict[str, Any]:
    store = _load_raw_store()
    models = store.get("models", [])
    persona_key = persona if persona in PERSONA_PROMPTS else "engineer"
    persona_label, system_prompt = PERSONA_PROMPTS[persona_key]
    chain_active = bool(lineage_chain and lineage_chain.get("enabled"))
    if chain_active:
        system_prompt = system_prompt + CHAIN_ADDENDUM

    if not models:
        return {
            "llm_used": False,
            "model_id": "",
            "model_name": "",
            "model": "",
            "persona": persona_key,
            "persona_label": persona_label,
            "chain_used": chain_active,
            "answer_markdown": "",
            "notice": "尚未配置大模型。请点击页面右上角「⚙ 模型配置」添加一个或多个 OpenAI 兼容模型并设为默认。",
        }

    chosen = None
    if model_id:
        chosen = next((m for m in models if m["id"] == model_id), None)
    if chosen is None:
        chosen = next((m for m in models if m.get("is_default")), models[0])

    chat_url = _normalize_chat_url(str(chosen.get("api_url", "")))
    model = str(chosen.get("model", "")).strip()
    api_key = str(chosen.get("api_key", "")).strip()
    temperature = float(chosen.get("temperature", 0.2))

    context_text = build_rag_context(search_res, job_cards, lineage_chain=lineage_chain)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"用户问题：{query}\n\n以下是从代码库与血缘图谱中检索到的依据：\n\n{context_text}",
            },
        ],
    }

    resp = requests.post(chat_url, headers=headers, json=payload, timeout=120)
    resp.raise_for_status()
    data = resp.json()
    answer = data["choices"][0]["message"]["content"]
    usage = data.get("usage", {})
    return {
        "llm_used": True,
        "model_id": chosen["id"],
        "model_name": chosen.get("name") or model,
        "model": model,
        "persona": persona_key,
        "persona_label": persona_label,
        "chain_used": chain_active,
        "answer_markdown": answer,
        "usage": usage,
        "notice": "",
    }


def synthesize_impact_report(
    target: str,
    impact_summary: dict[str, Any],
    job_cards: list[dict[str, Any]],
    model_id: str = "",
) -> dict[str, Any]:
    """Generate an AI Blast Radius impact & regression checklist report."""
    store = _load_raw_store()
    models = store.get("models", [])
    if not models:
        return {"llm_used": False, "answer_markdown": "", "notice": "未配置大模型，仅展示量化爆炸半径统计。"}

    chosen = next((m for m in models if model_id and m["id"] == model_id), None)
    if chosen is None:
        chosen = next((m for m in models if m.get("is_default")), models[0])

    chat_url = _normalize_chat_url(str(chosen.get("api_url", "")))
    model = str(chosen.get("model", "")).strip()
    api_key = str(chosen.get("api_key", "")).strip()

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    card_lines = []
    for jc in job_cards[:8]:
        sf = jc.get("stream_features") or {}
        card_lines.append(
            f"- {jc['job_id']} ({jc['job_type']}): {jc.get('business_summary', '')} | "
            f"windows={sf.get('windows', [])}, ttl={len(sf.get('state_ttls', []))}"
        )

    user_msg = (
        f"待变更目标资产：`{target}`\n"
        f"爆炸半径量化统计：{json.dumps(impact_summary, ensure_ascii=False)}\n\n"
        f"受波及的核心下游作业画像：\n" + ("\n".join(card_lines) or "（无详细作业画像）")
    )

    resp = requests.post(
        chat_url,
        headers=headers,
        json={
            "model": model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": IMPACT_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
        },
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    return {
        "llm_used": True,
        "model_id": chosen["id"],
        "model_name": chosen.get("name") or model,
        "answer_markdown": data["choices"][0]["message"]["content"],
        "notice": "",
    }
