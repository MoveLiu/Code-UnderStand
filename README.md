# Code-UnderStand

<p align="center">
  <b>Code-to-Lineage RAG, Blast Radius &amp; MCP Engine for Java Flink, Offline SQL &amp; Nacos Configs</b>
</p>

<p align="center">
  <a href="README.md"><b>English</b></a> | <a href="README_ZH.md">简体中文</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License" />
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Java-11%2B-ED8B00.svg" alt="Java 11+" />
  <img src="https://img.shields.io/badge/PostgreSQL-pgvector-336791.svg" alt="PostgreSQL pgvector" />
  <img src="https://img.shields.io/badge/Protocol-MCP-10b981.svg" alt="MCP" />
</p>

---

## Why Code-UnderStand?

Generic document RAG tools break down on data engineering repositories:
- Fixed-size text chunking splits **Java Flink DataStream** operators (`ProcessFunction` / `AggregateFunction`) and loses cross-file references (`Main -> Operator -> POJO -> Constants`).
- Data lineage is hidden across **Nacos runtime configs**, **Kafka Topics**, **CDC sources**, and **offline SQL DAGs** (e.g., DolphinScheduler & Hologres `ATTACH PARTITION`).
- Answering *"Why did this metric drop?"* requires combining **static code + multi-hop lineage + live Nacos business thresholds**.

**Code-UnderStand** solves this with deterministic AST/SQL parsing, sanitized Nacos config fusion, a unified **PostgreSQL + `pgvector`** hybrid graph-vector backend, an interactive **Cytoscape + Dagre** lineage/blast-radius UI, and a standard **MCP Server**.

---

## Architecture

```mermaid
flowchart LR
    GL["GitLab Repos\n(Java Flink + Offline SQL)"] --> JP["JavaParser + SymbolSolver\n(DataStream DAG & Stream Features)"]
    GL --> SG["SQLGlot Parser\n(Dolphin DAG & Table Lineage)"]
    NC["Nacos 2.x\n(Sanitized Runtime Configs)"] --> JP
    JP --> JSON["Unified Job Artifact JSON\n(Job Card + Lineage + Chunks)"]
    SG --> JSON
    NC --> JSON
    JSON --> PG["PostgreSQL + pgvector\n(rag_jobs / rag_lineage_edges / rag_code_chunks)"]
    PG --> RET["Hybrid Search (Keyword + pgvector RRF)\n+ Optional Rerank + 1-Hop Code Expansion"]
    RET --> UI["Web Admin & DAG UI\n(Cytoscape + Dagre / Multi-LLM / Persona QA)"]
    RET --> MCP["MCP Server\n(Cursor / Claude / IDE)"]
    RET --> DIFY["Dify External Knowledge\n(POST /retrieval)"]
```

---

## Key Features

### 1. Deterministic Code & Config Intelligence
- **Java Flink AST Parser (`JavaParser + JavaSymbolSolver`)**: Extracts entry classes, DataStream/Table API operator topologies, 1-hop referenced DTOs/constants, and flags high-risk streaming features (`Window`, `Watermark`, `StateTtlConfig`, `SideOutput`, `Broadcast`).
- **Offline SQL Parser (`SQLGlot`)**: Splits DolphinScheduler `----task_level` blocks, supports PostgreSQL/Hologres (`ALTER TABLE ... ATTACH PARTITION`), strips `tmp.*` staging noise, and extracts aggregated metric aliases.
- **Nacos 2.x Pull & Sanitization**: Pulls live project configs via Nacos 2.x `accessToken`, automatically redacts all sensitive keys (`password`, `secret`, `token`, `username`, `access_key`), and indexes business thresholds/topics/tables as searchable `flink_config` chunks.

### 2. PostgreSQL + `pgvector` Hybrid Retrieval & Incremental Sync
- **Single-Database Stack**: Stores Job Cards (`rag_jobs`), multi-hop data lineage & code call edges (`rag_lineage_edges` with recursive CTE), and code chunks with 1024-dim HNSW vector indexes (`rag_code_chunks`).
- **SHA-256 Fingerprint Incremental Sync**: Computes content fingerprints per job and chunk so re-syncing/updating repositories **reuses unchanged embeddings** and only recomputes modified slices.
- **Graceful Degradation**: Automatically falls back to multi-keyword PG search if the Embedding service times out or is temporarily unavailable.

### 3. Interactive Web Console & Multi-Model QA
- **GitLab Project Registry & Cascade Delete**: Add/edit GitLab repos directly in the UI (`rag_git_projects` + `config/gitlab-projects.json`), pull latest code & Nacos configs with one click, and cascade-purge all PG records & local caches on delete.
- **Interactive Lineage DAG & Blast Radius (`Cytoscape.js + Dagre`, bundled offline)**: Bidirectional 2–5 hop auto-layout, zoom/pan, PNG export, click-to-inspect node details & stream features, double-click to re-center, and **💥 Blast Radius** risk assessment (`HIGH / MEDIUM / LOW`) with red downstream highlighting and AI release-risk reports.
- **Multi-Model Registry & Persona-Adaptive QA**: Manage multiple OpenAI-compatible LLMs (DeepSeek, Qwen, Ollama, vLLM, etc.), set a default model, switch models per query, and toggle between **Engineer**, **Business/Analyst**, and **On-Call SRE** personas.

### 4. Ecosystem Integration
- **Standard MCP Server (`mcp_server/server.py`)**: Exposes `query_lineage`, `search_code_and_logic`, `get_job_card`, and `get_recent_mr_diff` over `stdio`, `sse`, or `streamable-http`.
- **Dify External Knowledge API**: Native `POST /retrieval` endpoint ready for Dify chatflows and IM bots.

---

## Project Structure

```text
Code-UnderStand/
├── Dockerfile                        # Multi-stage build (Maven JavaParser + Python/JRE runtime)
├── docker-compose.yml                # Local PostgreSQL 16 + pgvector
├── docker-compose.prod.yml           # Production container compose
├── .env.example                      # Environment variable template
├── sql/init_schema.sql               # PostgreSQL + pgvector schema & HNSW/GIN indexes
├── schemas/job_artifact.schema.json  # Unified artifact JSON schema
├── config/
│   ├── connector-rules.yml           # Flink connector, Nacos key patterns & exclusion rules
│   └── gitlab-projects.example.json  # Sample GitLab project registry
├── parsers/
│   ├── sql_parser.py                 # Offline SQL / Dolphin DAG parser (SQLGlot)
│   └── java-flink-parser/            # Java Flink AST parser (JavaParser + Maven Shade)
├── ingestion/
│   ├── ingest_pg.py                  # Fingerprint incremental PG + pgvector ingestion
│   └── backfill_embeddings.py        # Resumable embedding backfill CLI
├── retrieval/
│   ├── engine.py                     # Hybrid search (Keyword + pgvector RRF) + Rerank + 1-Hop
│   ├── llm_answer.py                 # Multi-model registry, persona QA & blast-radius reports
│   └── gitlab_diff.py                # GitLab recent commits & MR diff tool
├── services/
│   ├── repo_manager.py               # Async sync, GitLab pull update & cascade delete manager
│   └── nacos_client.py               # Nacos 2.x client & credential-redacting chunk builder
├── mcp_server/
│   ├── server.py                     # Standard MCP Server
│   └── http_api.py                   # Zero-dependency HTTP API & Web UI host
├── web/
│   ├── index.html                    # Single-page Admin, DAG Visualizer & AI QA Console
│   └── vendor/                       # Bundled offline Cytoscape.js + Dagre
└── scripts/
    ├── init_pg.py                    # Initialize PG extensions & tables
    ├── run_pipeline.py               # Batch parser orchestrator
    ├── verify_lineage.py             # Offline JSON / Live PG lineage verifier
    └── verify_stage2.py              # End-to-end retrieval & MCP verifier
```

---

## Quick Start

### 1. Start PostgreSQL + `pgvector`
```bash
docker compose up -d
```

### 2. Configure Environment & Project List
```bash
cp .env.example .env
cp config/gitlab-projects.example.json config/gitlab-projects.json
# Edit .env with your PG_DSN, EMBEDDING_API_URL, GITLAB_TOKEN, NACOS credentials, etc.
```

### 3. Launch Web Console & API via Docker
```bash
docker compose -f docker-compose.prod.yml up -d --build
```
Open `http://localhost:8091/`:
1. Click **"+ 配置 GitLab 项目"** to register your Flink / SQL repositories and click **"更新"** to pull & index.
2. Click **"⚙ 模型配置"** in the top-right corner to add one or more OpenAI-compatible LLMs and set a default model.
3. Switch to **"在线血缘与智能问答"** to explore interactive DAG lineage, run **Blast Radius** impact analysis, and ask persona-adaptive AI questions.

### 4. Local Development (Without Docker)
```bash
pip install -r requirements.txt
cd parsers/java-flink-parser && mvn clean package -DskipTests && cd ../..
python scripts/init_pg.py
python mcp_server/http_api.py --host 0.0.0.0 --port 8091
```

### 5. Connect via MCP (Cursor / Claude / AI IDEs)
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

### 6. Connect to Dify External Knowledge Base
- **Endpoint**: `POST http://<your-host>:8091/retrieval`
- **Authorization**: `Bearer <RAG_API_KEY>` (when started with `--api-key`)

---

## License

This project is licensed under the [MIT License](LICENSE).
