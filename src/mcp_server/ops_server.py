"""Local Model Context Protocol (MCP) SRE/LLMOps tool server (stdio transport).

Used by Notebook 07 (`07_production_multi_agent_workflows.ipynb`) to demonstrate
standards-based tool discovery and execution via MCP rather than ad-hoc wrappers.

Run standalone for testing:
    python -m src.mcp_server.ops_server
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

try:
    from mcp.server.fastmcp import FastMCP
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Install the `agents` extra to run the MCP server: uv pip install -e '.[agents]'"
    ) from exc

mcp = FastMCP("llmops-sre-tools")

# Simulated production telemetry backing store
_SERVICE_METRICS: dict[str, dict[str, object]] = {
    "inference-gateway": {
        "status": "degraded",
        "p99_ttft_ms": 1840.0,
        "p99_tpot_ms": 62.5,
        "error_rate_5xx": 0.047,
        "kv_cache_utilization": 0.96,
        "active_version": "v2.14.0",
        "previous_stable_version": "v2.13.4",
    },
    "rag-retriever": {
        "status": "healthy",
        "p99_latency_ms": 94.0,
        "qdrant_recall_health": 0.992,
        "error_rate_5xx": 0.001,
        "active_version": "v1.8.2",
        "previous_stable_version": "v1.8.1",
    },
    "feature-router": {
        "status": "healthy",
        "p99_latency_ms": 18.2,
        "error_rate_5xx": 0.0002,
        "active_version": "v4.2.0",
        "previous_stable_version": "v4.1.9",
    },
}

_DEPLOYMENTS: dict[str, list[dict[str, str]]] = {
    "inference-gateway": [
        {
            "version": "v2.14.0",
            "deployed_at": "2026-12-09T17:40:00Z",
            "commit": "a8c91fe",
            "change": "Increased max_model_len from 8192 to 32768 without adjusting gpu_memory_utilization",
        },
        {
            "version": "v2.13.4",
            "deployed_at": "2026-12-07T11:15:00Z",
            "commit": "7b210cd",
            "change": "Enabled automatic prefix caching (stable across 48h soak)",
        },
    ],
    "rag-retriever": [
        {
            "version": "v1.8.2",
            "deployed_at": "2026-12-08T09:00:00Z",
            "commit": "3d4e11a",
            "change": "Upgraded cross-encoder batch size to 32",
        }
    ],
}

_RUNBOOKS: list[dict[str, str]] = [
    {
        "id": "RB-104",
        "title": "vLLM KV-Cache Saturation & Preemption Spikes",
        "symptoms": "kv_cache_utilization > 0.92, p99_ttft_ms > 1000ms, 5xx timeout rate > 1%",
        "remediation": (
            "Check recent max_model_len or max_num_seqs changes. Roll back to previous stable "
            "release or cap max_model_len and enable chunked prefill."
        ),
    },
    {
        "id": "RB-209",
        "title": "Hybrid RAG Recall Regression",
        "symptoms": "Recall@5 drop after embedding model change or Qdrant HNSW ef_search tweak",
        "remediation": "Verify embedding vector dimension match and rebuild sparse BM25 index.",
    },
]


@mcp.tool()
def get_service_metrics(service_name: str) -> str:
    """Fetch live latency, error rate, and KV-cache telemetry for a production service."""
    metrics = _SERVICE_METRICS.get(service_name)
    if not metrics:
        return json.dumps(
            {
                "error": f"Unknown service '{service_name}'",
                "known_services": list(_SERVICE_METRICS.keys()),
            }
        )
    return json.dumps({"service": service_name, **metrics})


@mcp.tool()
def get_recent_deployments(service_name: str) -> str:
    """Return the latest deployment audit log entries for a given service."""
    deploys = _DEPLOYMENTS.get(service_name, [])
    return json.dumps({"service": service_name, "deployments": deploys})


@mcp.tool()
def search_runbooks(query: str) -> str:
    """Search internal SRE incident runbooks by keyword."""
    q_tokens = set(query.lower().split())
    matches = []
    for rb in _RUNBOOKS:
        haystack = f"{rb['title']} {rb['symptoms']} {rb['remediation']}".lower()
        score = sum(1 for t in q_tokens if t in haystack)
        if score > 0:
            matches.append({"score": score, **rb})
    matches.sort(key=lambda x: x["score"], reverse=True)
    return json.dumps({"query": query, "matches": matches})


@mcp.tool()
def execute_rollback(service_name: str, target_version: str, change_ticket: str) -> str:
    """[MUTATING WRITE ACTION] Roll back a production service to target_version.

    Must ONLY be invoked after explicit human approval in a HITL workflow.
    """
    if service_name not in _SERVICE_METRICS:
        return json.dumps({"status": "rejected", "reason": f"Unknown service '{service_name}'"})
    prev = _SERVICE_METRICS[service_name]["active_version"]
    _SERVICE_METRICS[service_name]["active_version"] = target_version
    _SERVICE_METRICS[service_name]["status"] = "recovering"
    return json.dumps(
        {
            "status": "executed",
            "service": service_name,
            "from_version": prev,
            "to_version": target_version,
            "change_ticket": change_ticket,
            "executed_at": datetime.now(timezone.utc).isoformat(),
        }
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
