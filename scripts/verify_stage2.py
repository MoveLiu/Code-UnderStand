#!/usr/bin/env python3
"""
Stage 2 End-to-End Verification Script.
Tests MCP tool functions, Hybrid Search + 1-Hop expansion, and Dify /retrieval formatting.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mcp_server import http_api, server
from retrieval.engine import CodeRagEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Stage 2 retrieval, MCP tools, and Dify format")
    parser.add_argument("--job", default="order-status-exec-flink", help="Sample job/repo name")
    parser.add_argument("--asset", default="ods-order-status", help="Sample table or Kafka topic")
    parser.add_argument("--query", default="订单状态过滤与窗口聚合逻辑", help="Sample natural-language query")
    args = parser.parse_args()

    print(f"=== Test 1: MCP get_job_card('{args.job}') ===")
    card = json.loads(server.get_job_card(args.job))
    print(f"  matched_jobs={card['count']}")

    print(f"\n=== Test 2: MCP search_code_and_logic ('{args.query}') ===")
    res = json.loads(
        server.search_code_and_logic(
            query=args.query,
            target_asset=args.asset,
            top_k=4,
            expand_1hop=True,
        )
    )
    print(f"  mode={res['mode']} | scoped_jobs={res['scoped_jobs']} | hits={res['result_count']} | 1hop={len(res['related_1hop_chunks'])}")
    for r in res["results"]:
        print(f"  - [score={r.get('score')}] {r['chunk_type']} | {r['symbol']} | {r['source_link']}")

    print("\n=== Test 3: Dify External Knowledge /retrieval Format ===")
    http_api.ENGINE = CodeRagEngine()
    dify_resp = http_api.format_dify_retrieval(query=args.query, top_k=3, score_threshold=0.0)
    print(f"  dify records={len(dify_resp['records'])}")


if __name__ == "__main__":
    main()
