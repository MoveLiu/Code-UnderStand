# Stage 1: Build Java Flink AST Parser (JavaParser + SymbolSolver)
FROM maven:3.9-eclipse-temurin-17 AS java-builder
WORKDIR /build
COPY parsers/java-flink-parser/pom.xml /build/pom.xml
COPY parsers/java-flink-parser/src /build/src
RUN mvn clean package -DskipTests -q

# Stage 2: Runtime (Python + JRE + Git)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=Asia/Shanghai

RUN apt-get update \
    && apt-get install -y --no-install-recommends default-jre-headless git ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY config /app/config
COPY schemas /app/schemas
COPY sql /app/sql
COPY parsers/sql_parser.py /app/parsers/sql_parser.py
COPY --from=java-builder /build/target/flink-ast-parser.jar /app/parsers/java-flink-parser/target/flink-ast-parser.jar
COPY ingestion /app/ingestion
COPY retrieval /app/retrieval
COPY services /app/services
COPY mcp_server /app/mcp_server
COPY web /app/web
COPY scripts /app/scripts

RUN mkdir -p /app/output/_parts /data/repos /data/configs /data/user-config

EXPOSE 8091

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -sf http://127.0.0.1:8091/health || exit 1

CMD ["python", "/app/mcp_server/http_api.py", "--host", "0.0.0.0", "--port", "8091"]
