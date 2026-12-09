"""Shared helper modules for the LLMOps & Agentic Systems notebook labs.

Uses PEP 562 lazy attribute imports so lightweight submodules (such as the analytical
VRAM calculator or SQLite verifier) can be imported without requiring every optional
runtime dependency to be installed up front.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORT_MAP: dict[str, tuple[str, str]] = {
    "HardwareProfile": ("src.utils.config", "HardwareProfile"),
    "RuntimeConfig": ("src.utils.config", "RuntimeConfig"),
    "check_endpoint_health": ("src.utils.config", "check_endpoint_health"),
    "detect_hardware": ("src.utils.config", "detect_hardware"),
    "get_async_openai_client": ("src.utils.config", "get_async_openai_client"),
    "get_openai_client": ("src.utils.config", "get_openai_client"),
    "load_runtime_config": ("src.utils.config", "load_runtime_config"),
    "MODEL_PRESETS": ("src.utils.vram_profiler", "MODEL_PRESETS"),
    "ModelArchConfig": ("src.utils.vram_profiler", "ModelArchConfig"),
    "SSMStateBreakdown": ("src.utils.vram_profiler", "SSMStateBreakdown"),
    "VRAMBudgetBreakdown": ("src.utils.vram_profiler", "VRAMBudgetBreakdown"),
    "VRAMProfiler": ("src.utils.vram_profiler", "VRAMProfiler"),
    "VRAMSnapshot": ("src.utils.vram_profiler", "VRAMSnapshot"),
    "calculate_hybrid_state_memory": ("src.utils.vram_profiler", "calculate_hybrid_state_memory"),
    "calculate_vram_budget": ("src.utils.vram_profiler", "calculate_vram_budget"),
    "RequestMetrics": ("src.utils.latency_timer", "RequestMetrics"),
    "measure_streaming_request": ("src.utils.latency_timer", "measure_streaming_request"),
    "run_concurrency_benchmark": ("src.utils.latency_timer", "run_concurrency_benchmark"),
    "summarize_metrics": ("src.utils.latency_timer", "summarize_metrics"),
    "VerificationResult": ("src.utils.synthetic_verifier", "VerificationResult"),
    "deduplicate_records": ("src.utils.synthetic_verifier", "deduplicate_records"),
    "extract_json_payload": ("src.utils.synthetic_verifier", "extract_json_payload"),
    "verify_json_schema": ("src.utils.synthetic_verifier", "verify_json_schema"),
    "verify_reasoning_trace": ("src.utils.synthetic_verifier", "verify_reasoning_trace"),
    "verify_sql_execution": ("src.utils.synthetic_verifier", "verify_sql_execution"),
    "plot_ablation_bars": ("src.utils.reporting", "plot_ablation_bars"),
    "plot_latency_pareto": ("src.utils.reporting", "plot_latency_pareto"),
    "to_markdown_table": ("src.utils.reporting", "to_markdown_table"),
}

__all__ = sorted(_EXPORT_MAP.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORT_MAP:
        mod_name, attr_name = _EXPORT_MAP[name]
        mod = import_module(mod_name)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

