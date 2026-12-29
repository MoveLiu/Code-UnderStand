# DW Code RAG

面向 **Java Flink (DataStream / Table API) + 离线 SQL (DolphinScheduler / PostgreSQL / Hologres) + Nacos 配置** 的开源代码血缘解析、混合检索（PostgreSQL + `pgvector`）与多模型智能问答底座。

---

## 核心特性

* **多模态静态代码解析**
  * **Java Flink 解析器（`JavaParser + JavaSymbolSolver`）**：静态扫描入口类与 DataStream 算子链，提取 Source/Sink、1-Hop 关联 DTO/常量类，并自动打标 `Window`、`Watermark`、`StateTtlConfig`、`SideOutput`、`Broadcast` 等流控高危特征。
  * **离线 SQL 解析器（`SQLGlot`）**：支持 DolphinScheduler `----task_level` 任务分块与 Hologres `ATTACH PARTITION` 分区挂载语法，自动剥离 `tmp.*` 中间表噪音并提取核心聚合指标别名。
  * **Nacos 2.x 实时拉取与强脱敏**：自动拉取项目配置，强脱敏所有 `password`/`secret`/`token`/`username` 等敏感键后，将业务阈值、Topic/表映射、流控参数作为 `flink_config` 切片入库，让大模型直接结合代码与线上阈值作答。
* **PostgreSQL + `pgvector` 一体化存储与混合检索**
  * 单库承载作业画像（`rag_jobs`）、多跳血缘与代码调用图（`rag_lineage_edges`，支持递归 CTE 双向追踪）、代码切片与 1024 维 HNSW 向量索引（`rag_code_chunks`）。
  * **双路混合检索（关键词 + `pgvector` 余弦 RRF 融合）+ 可选 Rerank + 1-Hop 代码扩召回**，内置 Embedding 超时自动降级保护。
* **开箱即用的 Web 管理台与交互式血缘 DAG 图**
  * **GitLab 项目配置存储与指纹增量同步**：支持页面新增/编辑 GitLab 解析项目、一键拉取最新代码与 Nacos 配置同步更新数据库；内置 **SHA-256 内容指纹去重**，未变更切片自动复用已有向量，大幅降低 Embedding 开销；删除项目自动级联清除 PG 与本地缓存。
  * **交互式血缘 DAG 图与变更爆炸半径评估（离线内置 `Cytoscape.js + Dagre`）**：支持双向 2~5 跳自动分层排版、缩放拖拽、导出 PNG、单击节点查看流控特征与一键向 AI 提问、双击重绘；内置 **Blast Radius（爆炸半径）** 风险定级与下游红线高亮，支持一键生成 AI 发版风险评估报告。
  * **多模型管理与角色自适应问答（Persona-Adaptive QA）**：支持配置多个 OpenAI 兼容大模型自由切换，并支持按 **研发视角 / 业务分析视角 / 值班排查视角** 动态调整 AI 解读深度与输出结构。
* **生态集成就绪**
  * **标准 MCP Server**（`mcp_server/server.py`）：暴露 `query_lineage`、`search_code_and_logic`、`get_job_card`、`get_recent_mr_diff`，无缝接入 Cursor / Claude / Antigravity。
  * **Dify 外部知识库兼容接口**：原生提供 `POST /retrieval`，可直接挂载为 Dify External Knowledge API。

---

## 项目结构

```text
dw-code-rag/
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
│   ├── ingest_pg.py                  # 写入 PostgreSQL + pgvector（支持可选 Embedding）
│   └── backfill_embeddings.py        # 断点续传向量补齐工具
├── retrieval/
│   ├── engine.py                     # 双路混合检索 + Rerank + 1-Hop 扩召回
│   ├── llm_answer.py                 # 多模型配置管理与 RAG 中文结构化问答
│   └── gitlab_diff.py                # GitLab 近期 Commit / MR Diff 查询
├── services/
│   ├── repo_manager.py               # GitLab 同步、更新与级联清理管理器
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

### 1. 启动 PostgreSQL + pgvector
```bash
docker compose up -d
```

### 2. 准备环境变量与项目配置
```bash
cp .env.example .env
cp config/gitlab-projects.example.json config/gitlab-projects.json
# 按需修改 .env 中的 PG_DSN、EMBEDDING_API_URL、GITLAB_TOKEN 等配置
```

### 3. 启动 Web 管理台与 API 服务（Docker 方式）
```bash
docker compose -f docker-compose.prod.yml up -d --build
```
启动后访问 `http://localhost:8091/`：
1. 点击 **「+ 配置 GitLab 项目」** 添加需要解析的 Flink / SQL 仓库，点击 **「更新」** 拉取代码并解析入库；
2. 点击右上角 **「⚙ 模型配置」** 添加一个或多个 OpenAI 兼容大模型并设为默认；
3. 切到 **「在线血缘与智能问答」** 体验交互式血缘 DAG 图与 AI 结构化解读。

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
    "dw-code-rag": {
      "command": "python",
      "args": ["/path/to/dw-code-rag/mcp_server/server.py", "stdio"],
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
* Endpoint: `POST http://<your-host>:8091/retrieval`
* Authorization: `Bearer <RAG_API_KEY>`（若启动时设置了 `--api-key`）

---

## License

[MIT License](LICENSE)
