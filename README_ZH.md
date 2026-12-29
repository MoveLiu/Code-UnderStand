# Code-UnderStand

<p align="center">
  <b>面向 Java Flink、离线 SQL 与 Nacos 配置的代码血缘解析、爆炸半径评估与多模型 RAG / MCP 引擎</b>
</p>

<p align="center">
  <a href="README.md">English</a> | <a href="README_ZH.md"><b>简体中文</b></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License" />
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Java-11%2B-ED8B00.svg" alt="Java 11+" />
  <img src="https://img.shields.io/badge/PostgreSQL-pgvector-336791.svg" alt="PostgreSQL pgvector" />
  <img src="https://img.shields.io/badge/Protocol-MCP-10b981.svg" alt="MCP" />
</p>

---

## 为什么需要 Code-UnderStand？

普通的文档 RAG 工具在数据工程代码库场景下很容易失效：
- 按固定字数切块会把 **Java Flink DataStream** 算子（`ProcessFunction` / `AggregateFunction`）拦腰截断，丢失跨文件引用链（`Main → Operator → POJO → Constants`）。
- 真实血缘往往分散在 **Nacos 线上配置**、**Kafka Topic**、**CDC 源表** 和 **离线 SQL DAG**（如 DolphinScheduler、Hologres `ATTACH PARTITION`）中。
- 回答 *“这个指标怎么算的？线上阈值是多少？改了这张表会影响哪些下游？”* 需要把 **静态代码 + 多跳血缘 + 脱敏 Nacos 线上配置** 融为一体。

**Code-UnderStand** 通过确定性 AST/SQL 解析、Nacos 强脱敏配置融合、**PostgreSQL + `pgvector`** 单库混合检索、离线内置的 **Cytoscape + Dagre** 血缘与爆炸半径交互图以及标准 **MCP Server**，一站式打通数据工程代码智能理解与排查闭环。

---

## 系统架构

```mermaid
flowchart LR
    GL["GitLab 仓库\n(Java Flink + 离线 SQL)"] --> JP["JavaParser + SymbolSolver\n(DataStream 拓扑与流控特征)"]
    GL --> SG["SQLGlot 解析器\n(Dolphin DAG 与表级血缘)"]
    NC["Nacos 2.x\n(脱敏线上配置)"] --> JP
    JP --> JSON["统一中间产物 JSON\n(Job Card + 血缘边 + 代码切片)"]
    SG --> JSON
    NC --> JSON
    JSON --> PG["PostgreSQL + pgvector\n(rag_jobs / rag_lineage_edges / rag_code_chunks)"]
    PG --> RET["双路混合检索 (关键词 + pgvector RRF)\n+ 可选 Rerank + 1-Hop 代码扩召回"]
    RET --> UI["Web 管理台与交互式血缘 DAG\n(Cytoscape + Dagre / 多模型 / 角色视角问答)"]
    RET --> MCP["标准 MCP Server\n(Cursor / Claude / AI IDE)"]
    RET --> DIFY["Dify 外部知识库\n(POST /retrieval)"]
```

---

## 核心特性

### 1. 多模态确定性代码与配置解析
- **Java Flink 解析器（`JavaParser + JavaSymbolSolver`）**：静态扫描入口类与 DataStream/Table API 算子链，提取 Source/Sink、1-Hop 关联 DTO/常量类，并自动打标 `Window`、`Watermark`、`StateTtlConfig`、`SideOutput`、`Broadcast` 等流计算高危特征。
- **离线 SQL 解析器（`SQLGlot`）**：支持 DolphinScheduler `----task_level` 任务分块与 Hologres `ALTER TABLE ... ATTACH PARTITION` 分区挂载语法，自动剥离 `tmp.*` 中间表噪音并提取聚合指标别名。
- **Nacos 2.x 实时拉取与强脱敏**：通过 Nacos 2.x `accessToken` 拉取项目线上配置，自动将 `password`、`secret`、`token`、`username`、`access_key` 等敏感键替换为 `***REDACTED***`，将业务阈值、Topic/表映射、流控参数作为 `flink_config` 切片入库，让大模型直接结合代码与线上阈值作答。

### 2. PostgreSQL + `pgvector` 混合检索与指纹增量同步
- **单库一体化底座**：承载作业画像（`rag_jobs`）、多跳血缘与代码调用图（`rag_lineage_edges`，支持递归 CTE 双向追踪）以及带 1024 维 HNSW 向量索引的代码切片（`rag_code_chunks`）。
- **SHA-256 内容指纹增量同步**：为每个作业与代码切片计算内容哈希，更新/重同步仓库时**自动复用未变更切片的向量**，仅重算新增或变更切片，大幅降低 CPU Embedding 开销。
- **高可用超时降级**：当 Embedding 服务繁忙或超时时，自动捕获并平滑降级为 PostgreSQL 多关键词检索，保障在线问答不中断。

### 3. 开箱即用的 Web 管理台与多模型智能问答
- **GitLab 项目配置存储与级联清理**：支持在页面直接新增/编辑需要解析的 GitLab 项目（持久化于 `rag_git_projects` 与 `config/gitlab-projects.json`），一键拉取最新代码与 Nacos 配置同步更新数据库；删除项目时自动级联清除 PG 数据与本地缓存（绝不删除本地只读源码）。
- **交互式血缘 DAG 图与变更爆炸半径评估（离线内置 `Cytoscape.js + Dagre`）**：支持双向 2~5 跳自动分层排版、缩放拖拽、导出 PNG、单击节点查看流控特征与一键向 AI 提问、双击以节点为中心重绘；内置 **💥 爆炸半径（Blast Radius）** 风险定级（`HIGH / MEDIUM / LOW`）与下游红线高亮，支持一键生成 AI 发版风险评估报告。
- **多模型管理与角色自适应问答（Persona-Adaptive QA）**：支持配置多个 OpenAI 兼容大模型（DeepSeek / Qwen / Ollama / vLLM 等），指定默认模型并在问答时自由切换；支持按 **研发视角 / 业务分析视角 / 值班排查视角** 动态调整 AI 解读深度与输出结构。

### 4. 生态集成就绪
- **标准 MCP Server（`mcp_server/server.py`）**：暴露 `query_lineage`、`search_code_and_logic`、`get_job_card`、`get_recent_mr_diff`，无缝接入 Cursor / Claude / Antigravity。
- **Dify 外部知识库接口**：原生兼容 `POST /retrieval`，可直接挂载为 Dify External Knowledge API 并接入群聊机器人。

---

## 项目结构

```text
Code-UnderStand/
├── Dockerfile                        # 多阶段构建（Maven 编译 JavaParser + Python/JRE 运行时）
├── docker-compose.yml                # 本地一键启动 PostgreSQL 16 + pgvector
├── docker-compose.prod.yml           # 生产容器编排
├── .env.example                      # 环境变量模板
├── sql/init_schema.sql               # PG + pgvector 建表与 HNSW/GIN 索引脚本
├── schemas/job_artifact.schema.json  # JavaParser 与 SQLGlot 统一中间产物契约
├── config/
│   ├── connector-rules.yml           # Flink Connector、Nacos 键名与黑名单规则
│   └── gitlab-projects.example.json  # GitLab 解析项目配置模板
├── parsers/
│   ├── sql_parser.py                 # 离线 SQL / Dolphin DAG 解析器 (SQLGlot)
│   └── java-flink-parser/            # Java Flink AST 解析器 (JavaParser)
├── ingestion/
│   ├── ingest_pg.py                  # 指纹增量写入 PostgreSQL + pgvector
│   └── backfill_embeddings.py        # 断点续传向量补齐工具
├── retrieval/
│   ├── engine.py                     # 双路混合检索 + Rerank + 1-Hop 扩召回
│   ├── llm_answer.py                 # 多模型管理、角色自适应问答与爆炸半径报告
│   └── gitlab_diff.py                # GitLab 近期 Commit / MR Diff 查询
├── services/
│   ├── repo_manager.py               # 异步同步、GitLab 更新与级联清理管理器
│   └── nacos_client.py               # Nacos 2.x 拉取客户端与敏感字段脱敏切片
├── mcp_server/
│   ├── server.py                     # 标准 MCP Server (stdio / sse / streamable-http)
│   └── http_api.py                   # 零依赖 HTTP API & Web 管理台托管
├── web/
│   ├── index.html                    # 单页 Web 管理台（仓库管理 / 血缘 DAG / 多模型问答）
│   └── vendor/                       # 离线内置 Cytoscape.js + Dagre
└── scripts/
    ├── init_pg.py                    # 初始化 PostgreSQL 表结构与扩展
    ├── run_pipeline.py               # 批量解析总控脚本
    ├── verify_lineage.py             # 血缘验收脚本（支持离线 JSON / PG 递归 CTE）
    └── verify_stage2.py              # 检索与 MCP 工具验收脚本
```

---

## 快速开始

### 1. 启动 PostgreSQL + `pgvector`
```bash
docker compose up -d
```

### 2. 准备环境变量与项目配置
```bash
cp .env.example .env
cp config/gitlab-projects.example.json config/gitlab-projects.json
# 按需修改 .env 中的 PG_DSN、EMBEDDING_API_URL、GITLAB_TOKEN、NACOS 等配置
```

### 3. 启动 Web 管理台与 API 服务（Docker 方式）
```bash
docker compose -f docker-compose.prod.yml up -d --build
```
启动后访问 `http://localhost:8091/`：
1. 点击 **「+ 配置 GitLab 项目」** 添加需要解析的 Flink / SQL 仓库，点击 **「更新」** 拉取代码并解析入库；
2. 点击右上角 **「⚙ 模型配置」** 添加一个或多个 OpenAI 兼容大模型并设为默认；
3. 切到 **「在线血缘与智能问答」** 体验交互式血缘 DAG 图、**爆炸半径评估** 与多角色 AI 解读。

### 4. 本地开发运行（无 Docker）
```bash
pip install -r requirements.txt
cd parsers/java-flink-parser && mvn clean package -DskipTests && cd ../..
python scripts/init_pg.py
python mcp_server/http_api.py --host 0.0.0.0 --port 8091
```

### 5. MCP 客户端接入示例
```json
{
  "mcpServers": {
    "Code-UnderStand": {
      "command": "python",
      "args": ["/path/to/Code-UnderStand/mcp_server/server.py", "stdio"],
      "env": {
        "PG_DSN": "postgresql://rag_user:password@localhost:5432/dw_code_rag",
        "EMBEDDING_API_URL": "http://localhost:11434/v1/embeddings",
        "EMBEDDING_MODEL": "bge-m3"
      }
    }
  }
}
```

### 6. Dify 外部知识库接入
* Endpoint：`POST http://<your-host>:8091/retrieval`
* Authorization：`Bearer <RAG_API_KEY>`（若启动时设置了 `--api-key`）

---

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
