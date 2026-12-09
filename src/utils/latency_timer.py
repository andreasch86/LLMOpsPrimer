"""Streaming token latency instrumentation (TTFT, TPOT, ITL percentiles, concurrency throughput)."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class RequestMetrics:
    """Per-request streaming latency and throughput breakdown."""

    ttft_ms: float
    tpot_ms: float
    e2e_ms: float
    prompt_tokens: int
    completion_tokens: int
    tokens_per_sec: float
    itl_p50_ms: float
    itl_p95_ms: float
    itl_p99_ms: float
    output_text: str = ""
    status: str = "ok"
    error: str | None = None
    itl_samples_ms: list[float] = field(default_factory=list, repr=False)


def _estimate_tokens(text: str) -> int:
    """Fallback token estimator when a local backend omits `usage` in streaming chunks."""
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:  # noqa: BLE001
        return max(1, int(len(text.split()) * 1.33))


def measure_streaming_request(
    client: Any,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int = 256,
    temperature: float = 0.0,
    extra_body: dict[str, Any] | None = None,
) -> RequestMetrics:
    """Send a streaming chat completion request and measure exact TTFT, TPOT, and ITL."""
    t_start = time.perf_counter()
    t_first: float | None = None
    t_prev: float | None = None
    itl_ms: list[float] = []
    chunks_text: list[str] = []
    prompt_tokens = 0
    completion_tokens = 0

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }
    if extra_body:
        kwargs["extra_body"] = extra_body

    # Request usage telemetry if backend supports stream_options (OpenAI, vLLM, SGLang, Ollama>=0.5)
    try:
        stream = client.chat.completions.create(
            **kwargs, stream_options={"include_usage": True}
        )
    except Exception:  # noqa: BLE001
        stream = client.chat.completions.create(**kwargs)

    try:
        for chunk in stream:
            now = time.perf_counter()
            if getattr(chunk, "usage", None):
                prompt_tokens = getattr(chunk.usage, "prompt_tokens", 0) or prompt_tokens
                completion_tokens = (
                    getattr(chunk.usage, "completion_tokens", 0) or completion_tokens
                )
            if not getattr(chunk, "choices", None):
                continue
            delta = chunk.choices[0].delta
            content = getattr(delta, "content", None) or ""
            if content:
                if t_first is None:
                    t_first = now
                elif t_prev is not None:
                    itl_ms.append((now - t_prev) * 1000.0)
                t_prev = now
                chunks_text.append(content)
    except Exception as exc:  # noqa: BLE001
        e2e_ms = (time.perf_counter() - t_start) * 1000.0
        return RequestMetrics(
            ttft_ms=0.0,
            tpot_ms=0.0,
            e2e_ms=e2e_ms,
            prompt_tokens=0,
            completion_tokens=0,
            tokens_per_sec=0.0,
            itl_p50_ms=0.0,
            itl_p95_ms=0.0,
            itl_p99_ms=0.0,
            status="error",
            error=f"{type(exc).__name__}: {exc}",
        )

    t_end = time.perf_counter()
    full_text = "".join(chunks_text)
    if completion_tokens == 0:
        completion_tokens = _estimate_tokens(full_text) if full_text else 0
    if prompt_tokens == 0:
        prompt_text = " ".join(str(m.get("content", "")) for m in messages)
        prompt_tokens = _estimate_tokens(prompt_text)

    e2e_ms = (t_end - t_start) * 1000.0
    ttft_ms = ((t_first - t_start) * 1000.0) if t_first is not None else e2e_ms
    decode_ms = max(0.0, (t_end - (t_first or t_start)) * 1000.0)
    tpot_ms = decode_ms / max(completion_tokens - 1, 1) if completion_tokens > 1 else 0.0
    tok_s = (completion_tokens / (decode_ms / 1000.0)) if decode_ms > 0 else 0.0

    arr = np.array(itl_ms, dtype=float) if itl_ms else np.array([0.0])
    return RequestMetrics(
        ttft_ms=round(ttft_ms, 2),
        tpot_ms=round(tpot_ms, 2),
        e2e_ms=round(e2e_ms, 2),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        tokens_per_sec=round(tok_s, 2),
        itl_p50_ms=round(float(np.percentile(arr, 50)), 2),
        itl_p95_ms=round(float(np.percentile(arr, 95)), 2),
        itl_p99_ms=round(float(np.percentile(arr, 99)), 2),
        output_text=full_text,
        itl_samples_ms=itl_ms,
    )


async def _async_measure_one(
    client: Any,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    temperature: float,
    sem: asyncio.Semaphore,
    extra_body: dict[str, Any] | None = None,
) -> RequestMetrics:
    async with sem:
        t_start = time.perf_counter()
        t_first: float | None = None
        t_prev: float | None = None
        itl_ms: list[float] = []
        chunks_text: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }
        if extra_body:
            kwargs["extra_body"] = extra_body

        try:
            stream = await client.chat.completions.create(**kwargs)
            async for chunk in stream:
                now = time.perf_counter()
                if getattr(chunk, "usage", None):
                    prompt_tokens = getattr(chunk.usage, "prompt_tokens", 0) or prompt_tokens
                    completion_tokens = (
                        getattr(chunk.usage, "completion_tokens", 0) or completion_tokens
                    )
                if not getattr(chunk, "choices", None):
                    continue
                content = getattr(chunk.choices[0].delta, "content", None) or ""
                if content:
                    if t_first is None:
                        t_first = now
                    elif t_prev is not None:
                        itl_ms.append((now - t_prev) * 1000.0)
                    t_prev = now
                    chunks_text.append(content)
        except Exception as exc:  # noqa: BLE001
            return RequestMetrics(
                ttft_ms=0.0,
                tpot_ms=0.0,
                e2e_ms=(time.perf_counter() - t_start) * 1000.0,
                prompt_tokens=0,
                completion_tokens=0,
                tokens_per_sec=0.0,
                itl_p50_ms=0.0,
                itl_p95_ms=0.0,
                itl_p99_ms=0.0,
                status="error",
                error=f"{type(exc).__name__}: {exc}",
            )

        t_end = time.perf_counter()
        full_text = "".join(chunks_text)
        if completion_tokens == 0:
            completion_tokens = _estimate_tokens(full_text) if full_text else 0
        if prompt_tokens == 0:
            prompt_tokens = _estimate_tokens(" ".join(str(m.get("content", "")) for m in messages))

        e2e_ms = (t_end - t_start) * 1000.0
        ttft_ms = ((t_first - t_start) * 1000.0) if t_first is not None else e2e_ms
        decode_ms = max(0.0, (t_end - (t_first or t_start)) * 1000.0)
        tpot_ms = decode_ms / max(completion_tokens - 1, 1) if completion_tokens > 1 else 0.0
        tok_s = (completion_tokens / (decode_ms / 1000.0)) if decode_ms > 0 else 0.0
        arr = np.array(itl_ms, dtype=float) if itl_ms else np.array([0.0])

        return RequestMetrics(
            ttft_ms=round(ttft_ms, 2),
            tpot_ms=round(tpot_ms, 2),
            e2e_ms=round(e2e_ms, 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            tokens_per_sec=round(tok_s, 2),
            itl_p50_ms=round(float(np.percentile(arr, 50)), 2),
            itl_p95_ms=round(float(np.percentile(arr, 95)), 2),
            itl_p99_ms=round(float(np.percentile(arr, 99)), 2),
            output_text=full_text,
            itl_samples_ms=itl_ms,
        )


async def run_concurrency_benchmark(
    async_client: Any,
    model: str,
    prompts: list[list[dict[str, Any]]],
    concurrency: int = 4,
    max_tokens: int = 128,
    temperature: float = 0.0,
    extra_body: dict[str, Any] | None = None,
) -> tuple[list[RequestMetrics], dict[str, float]]:
    """Run concurrent streaming requests and return per-request metrics + aggregate throughput."""
    sem = asyncio.Semaphore(concurrency)
    t0 = time.perf_counter()
    results = await asyncio.gather(
        *[
            _async_measure_one(
                async_client, model, msgs, max_tokens, temperature, sem, extra_body
            )
            for msgs in prompts
        ]
    )
    wall_s = time.perf_counter() - t0
    summary = summarize_metrics(results, wall_time_s=wall_s)
    summary["concurrency"] = float(concurrency)
    return list(results), summary


def summarize_metrics(
    results: list[RequestMetrics], wall_time_s: float | None = None
) -> dict[str, float]:
    """Aggregate streaming request telemetry into production SLO percentiles."""
    ok = [r for r in results if r.status == "ok"]
    if not ok:
        return {
            "n_requests": float(len(results)),
            "success_rate": 0.0,
            "ttft_p50_ms": 0.0,
            "ttft_p95_ms": 0.0,
            "tpot_p50_ms": 0.0,
            "tpot_p95_ms": 0.0,
            "system_tok_s": 0.0,
        }

    ttfts = np.array([r.ttft_ms for r in ok], dtype=float)
    tpots = np.array([r.tpot_ms for r in ok], dtype=float)
    e2es = np.array([r.e2e_ms for r in ok], dtype=float)
    total_out_tokens = sum(r.completion_tokens for r in ok)
    total_time_s = wall_time_s if wall_time_s is not None else (sum(r.e2e_ms for r in ok) / 1000.0)

    return {
        "n_requests": float(len(results)),
        "success_rate": round(len(ok) / max(len(results), 1), 4),
        "ttft_p50_ms": round(float(np.percentile(ttfts, 50)), 2),
        "ttft_p95_ms": round(float(np.percentile(ttfts, 95)), 2),
        "tpot_p50_ms": round(float(np.percentile(tpots, 50)), 2),
        "tpot_p95_ms": round(float(np.percentile(tpots, 95)), 2),
        "e2e_p50_ms": round(float(np.percentile(e2es, 50)), 2),
        "e2e_p95_ms": round(float(np.percentile(e2es, 95)), 2),
        "mean_per_req_tok_s": round(float(np.mean([r.tokens_per_sec for r in ok])), 2),
        "system_tok_s": round(total_out_tokens / max(total_time_s, 1e-6), 2),
    }
