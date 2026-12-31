-- DW Code RAG (Flink + SQL) PostgreSQL + pgvector Schema
-- Default embedding dimension: 1024 (BGE-M3 / Qwen3-Embedding-0.6B)

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- 0. 项目内持久化存储：需要解析的 GitLab 项目配置表（不存 Token 明文）
CREATE TABLE IF NOT EXISTS rag_git_projects (
    repo_name        TEXT PRIMARY KEY,
    git_url          TEXT NOT NULL,
    branch           TEXT DEFAULT 'develop',
    repo_kind        TEXT DEFAULT 'flink',          -- 'flink' | 'sql' | 'api' | 'other'
    enabled          BOOLEAN DEFAULT TRUE,
    description      TEXT DEFAULT '',
    created_at       TIMESTAMPTZ DEFAULT NOW(),
    updated_at       TIMESTAMPTZ DEFAULT NOW()
);

-- 1. 作业级画像表 (Job Card: Flink Job 或 离线 SQL DAG)
CREATE TABLE IF NOT EXISTS rag_jobs (
    job_id           TEXT PRIMARY KEY,              -- e.g. "order-status-exec-flink::ExecFlinkTask" or "dw-sql-scripts::04.day.dws_order_day_data"
    job_type         TEXT NOT NULL,                 -- 'flink_datastream' | 'flink_table_sql' | 'offline_sql_dag'
    repo_name        TEXT NOT NULL,
    entry_file       TEXT NOT NULL,
    commit_sha       TEXT DEFAULT '',
    dag_description  TEXT DEFAULT '',
    business_summary TEXT DEFAULT '',               -- DeepWiki 或 LLM 生成的中文业务摘要
    stream_features  JSONB DEFAULT '{}'::jsonb,     -- Watermark, Window, StateTTL, SideOutput, Broadcast, Checkpoint
    sources          JSONB DEFAULT '[]'::jsonb,     -- [{"type": "kafka_topic|pg_cdc|table", "name": "..."}]
    sinks            JSONB DEFAULT '[]'::jsonb,     -- [{"type": "kafka_topic|hologres_table|table", "name": "..."}]
    metadata         JSONB DEFAULT '{}'::jsonb,
    summary_embedding vector(1024),
    summary_tsv      tsvector GENERATED ALWAYS AS (
        to_tsvector('simple', coalesce(job_id, '') || ' ' || coalesce(repo_name, '') || ' ' || coalesce(dag_description, '') || ' ' || coalesce(business_summary, ''))
    ) STORED,
    updated_at       TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_rag_jobs_repo ON rag_jobs (repo_name);
CREATE INDEX IF NOT EXISTS idx_rag_jobs_type ON rag_jobs (job_type);
CREATE INDEX IF NOT EXISTS idx_rag_jobs_tsv ON rag_jobs USING GIN (summary_tsv);
CREATE INDEX IF NOT EXISTS idx_rag_jobs_sources_gin ON rag_jobs USING GIN (sources);
CREATE INDEX IF NOT EXISTS idx_rag_jobs_sinks_gin ON rag_jobs USING GIN (sinks);
CREATE INDEX IF NOT EXISTS idx_rag_jobs_embedding_hnsw
    ON rag_jobs USING hnsw (summary_embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- 2. 统一血缘与代码调用边表 (支持递归 CTE 多跳血缘查询)
CREATE TABLE IF NOT EXISTS rag_lineage_edges (
    id               BIGSERIAL PRIMARY KEY,
    edge_type        TEXT NOT NULL,                 -- 'data_lineage' | 'code_call'
    src_type         TEXT NOT NULL,                 -- 'kafka_topic' | 'table' | 'pg_cdc' | 'job' | 'symbol'
    src_name         TEXT NOT NULL,
    dst_type         TEXT NOT NULL,
    dst_name         TEXT NOT NULL,
    job_id           TEXT NOT NULL REFERENCES rag_jobs(job_id) ON DELETE CASCADE,
    confidence       TEXT DEFAULT 'explicit',       -- 'explicit' | 'inferred' | 'nacos_config'
    extra            JSONB DEFAULT '{}'::jsonb,
    updated_at       TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE (edge_type, src_type, src_name, dst_type, dst_name, job_id)
);

CREATE INDEX IF NOT EXISTS idx_lineage_src ON rag_lineage_edges (edge_type, src_name);
CREATE INDEX IF NOT EXISTS idx_lineage_dst ON rag_lineage_edges (edge_type, dst_name);
CREATE INDEX IF NOT EXISTS idx_lineage_job ON rag_lineage_edges (job_id);

-- 3. 细粒度代码切片表 (AST 算子类/方法 / POJO / SQL Task Block)
CREATE TABLE IF NOT EXISTS rag_code_chunks (
    chunk_id         TEXT PRIMARY KEY,              -- e.g. "order-status-exec-flink::StatusKeyedCoProcessFunction#processElement1"
    job_id           TEXT NOT NULL REFERENCES rag_jobs(job_id) ON DELETE CASCADE,
    repo_name        TEXT NOT NULL,
    chunk_type       TEXT NOT NULL,                 -- 'flink_main' | 'flink_operator' | 'flink_pojo' | 'flink_config' | 'sql_task' | 'sql_template'
    file_path        TEXT NOT NULL,
    symbol           TEXT NOT NULL,
    start_line       INT DEFAULT 1,
    end_line         INT DEFAULT 1,
    calls            JSONB DEFAULT '[]'::jsonb,     -- 1-Hop 引用的类/常量/表
    business_summary TEXT DEFAULT '',
    code_text        TEXT NOT NULL,
    metadata         JSONB DEFAULT '{}'::jsonb,
    embedding        vector(1024),
    content_tsv      tsvector GENERATED ALWAYS AS (
        to_tsvector('simple', coalesce(symbol, '') || ' ' || coalesce(file_path, '') || ' ' || coalesce(business_summary, '') || ' ' || coalesce(code_text, ''))
    ) STORED,
    updated_at       TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_chunks_job ON rag_code_chunks (job_id);
CREATE INDEX IF NOT EXISTS idx_chunks_repo ON rag_code_chunks (repo_name);
CREATE INDEX IF NOT EXISTS idx_chunks_symbol_trgm ON rag_code_chunks USING GIN (symbol gin_trgm_ops);
CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON rag_code_chunks USING GIN (content_tsv);
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON rag_code_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- 4. 轻量指标目录表 (自动从 SQL 提取 + 手动/CSV 导入，挂接在表/Topic 血缘末端)
CREATE TABLE IF NOT EXISTS rag_metrics (
    metric_id        TEXT PRIMARY KEY,              -- e.g. "sql::dws.order_day::total_power" or "manual::..."
    metric_name      TEXT NOT NULL,                 -- 指标中文名或业务名
    metric_code      TEXT DEFAULT '',               -- 指标英文编码
    asset_name       TEXT NOT NULL,                 -- 所属表名或 Kafka Topic（与 rag_lineage_edges 对齐）
    column_name      TEXT DEFAULT '',               -- 对应字段名
    expression       TEXT DEFAULT '',               -- SQL 计算表达式或口径公式
    description      TEXT DEFAULT '',               -- 业务口径说明 / 注释
    domain           TEXT DEFAULT '',               -- 业务域（可选）
    source_type      TEXT NOT NULL DEFAULT 'sql_auto', -- 'sql_auto' | 'manual'
    repo_name        TEXT DEFAULT '',               -- 来源仓库（sql_auto 随仓库更新/删除，manual 永久保留）
    job_id           TEXT DEFAULT '',               -- 来源作业 ID
    updated_at       TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_rag_metrics_asset ON rag_metrics (lower(asset_name));
CREATE INDEX IF NOT EXISTS idx_rag_metrics_repo ON rag_metrics (repo_name);
CREATE INDEX IF NOT EXISTS idx_rag_metrics_source ON rag_metrics (source_type);
