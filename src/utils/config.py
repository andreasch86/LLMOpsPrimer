"""Local-first runtime configuration, hardware detection, and OpenAI client factory."""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from typing import Any, Literal

import httpx
import psutil
from dotenv import load_dotenv

BackendName = Literal["ollama", "vllm", "sglang", "llamacpp", "openai"]


@dataclass(frozen=True)
class RuntimeConfig:
    """Resolved inference and observability configuration for a lab session."""

    backend: BackendName
    base_url: str
    api_key: str
    model: str
    teacher_model: str
    otlp_endpoint: str
    qdrant_url: str | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "base_url": self.base_url,
            "model": self.model,
            "teacher_model": self.teacher_model,
            "api_key_set": bool(self.api_key and self.api_key != "not-needed"),
            "otlp_endpoint": self.otlp_endpoint,
            "qdrant_url": self.qdrant_url or ":memory:",
        }


@dataclass(frozen=True)
class HardwareProfile:
    """Host CPU/RAM/accelerator summary for hardware-aware lab execution."""

    os_name: str
    arch: str
    cpu_cores: int
    ram_gb: float
    accelerator: Literal["cuda", "mps", "cpu"]
    gpu_name: str | None = None
    vram_gb: float | None = None
    bf16_supported: bool = False


def load_runtime_config(
    backend_override: BackendName | None = None,
    model_override: str | None = None,
    teacher_model_override: str | None = None,
) -> RuntimeConfig:
    """Load local-first configuration from `.env` with explicit overrides."""
    load_dotenv(override=False)
    backend: BackendName = (
        backend_override or os.getenv("LLMOPS_BACKEND", "ollama").strip().lower()  # type: ignore[assignment]
    )

    defaults: dict[BackendName, tuple[str, str, str, str]] = {
        "ollama": (
            os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            "ollama",
            os.getenv("OLLAMA_MODEL", "qwen2.5:3b"),
            os.getenv("OLLAMA_TEACHER_MODEL", "qwen2.5:14b"),
        ),
        "vllm": (
            os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1"),
            os.getenv("VLLM_API_KEY", "local-vllm-token"),
            os.getenv("VLLM_MODEL", "Qwen/Qwen2.5-3B-Instruct"),
            os.getenv("VLLM_MODEL", "Qwen/Qwen2.5-3B-Instruct"),
        ),
        "sglang": (
            os.getenv("SGLANG_BASE_URL", "http://localhost:30000/v1"),
            os.getenv("SGLANG_API_KEY", "local-sglang-token"),
            os.getenv("SGLANG_MODEL", "Qwen/Qwen2.5-3B-Instruct"),
            os.getenv("SGLANG_MODEL", "Qwen/Qwen2.5-3B-Instruct"),
        ),
        "llamacpp": (
            os.getenv("LLAMACPP_BASE_URL", "http://localhost:8080/v1"),
            "llamacpp",
            os.getenv("LLAMACPP_MODEL", "qwen2.5-3b-instruct-q4_k_m.gguf"),
            os.getenv("LLAMACPP_MODEL", "qwen2.5-3b-instruct-q4_k_m.gguf"),
        ),
        "openai": (
            os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            os.getenv("OPENAI_API_KEY", ""),
            os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            os.getenv("OPENAI_TEACHER_MODEL", "gpt-4o"),
        ),
    }

    if backend not in defaults:
        raise ValueError(f"Unsupported backend '{backend}'. Choose from {list(defaults.keys())}.")

    base_url, api_key, default_model, default_teacher = defaults[backend]
    return RuntimeConfig(
        backend=backend,
        base_url=base_url.rstrip("/"),
        api_key=api_key or "not-needed",
        model=model_override or default_model,
        teacher_model=teacher_model_override or default_teacher,
        otlp_endpoint=os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:6006/v1/traces"),
        qdrant_url=os.getenv("QDRANT_URL") or None,
    )


def get_openai_client(cfg: RuntimeConfig, timeout: float = 120.0) -> Any:
    """Construct a synchronous OpenAI-compatible SDK client."""
    from openai import OpenAI

    return OpenAI(base_url=cfg.base_url, api_key=cfg.api_key, timeout=timeout)


def get_async_openai_client(cfg: RuntimeConfig, timeout: float = 120.0) -> Any:
    """Construct an asynchronous OpenAI-compatible SDK client."""
    from openai import AsyncOpenAI

    return AsyncOpenAI(base_url=cfg.base_url, api_key=cfg.api_key, timeout=timeout)


def detect_hardware() -> HardwareProfile:
    """Detect local compute hardware (CUDA, Apple Silicon MPS, or CPU)."""
    ram_gb = round(psutil.virtual_memory().total / (1024**3), 2)
    cpu_cores = os.cpu_count() or 1
    os_name = platform.system()
    arch = platform.machine()

    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return HardwareProfile(
                os_name=os_name,
                arch=arch,
                cpu_cores=cpu_cores,
                ram_gb=ram_gb,
                accelerator="cuda",
                gpu_name=props.name,
                vram_gb=round(props.total_memory / (1024**3), 2),
                bf16_supported=bool(torch.cuda.is_bf16_supported()),
            )
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return HardwareProfile(
                os_name=os_name,
                arch=arch,
                cpu_cores=cpu_cores,
                ram_gb=ram_gb,
                accelerator="mps",
                gpu_name="Apple Silicon Unified Memory (MPS)",
                vram_gb=ram_gb,
                bf16_supported=True,
            )
    except ImportError:
        pass

    return HardwareProfile(
        os_name=os_name,
        arch=arch,
        cpu_cores=cpu_cores,
        ram_gb=ram_gb,
        accelerator="cpu",
        gpu_name=None,
        vram_gb=None,
        bf16_supported=False,
    )


def check_endpoint_health(
    base_url: str, api_key: str = "not-needed", timeout: float = 2.5
) -> tuple[bool, str]:
    """Non-blocking probe against an OpenAI-compatible `/models` endpoint."""
    url = f"{base_url.rstrip('/')}/models"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        resp = httpx.get(url, headers=headers, timeout=timeout)
        if resp.status_code < 400:
            payload = resp.json()
            models = [m.get("id", "unknown") for m in payload.get("data", [])[:5]]
            return True, f"Reachable ({len(payload.get('data', []))} models; sample: {models})"
        return False, f"HTTP {resp.status_code}: {resp.text[:160]}"
    except Exception as exc:  # noqa: BLE001
        return False, f"Unreachable ({type(exc).__name__}: {exc})"
