"""GPU/MPS/Host VRAM profiler and analytical Transformer KV-cache sizing engine."""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from typing import Literal

WeightPrecision = Literal["fp16", "bf16", "fp8", "int8", "awq_int4", "gguf_q4_k_m", "nf4"]
KVCachePrecision = Literal["fp16", "bf16", "fp8", "int8"]


@dataclass(frozen=True)
class ModelArchConfig:
    """Architectural parameters that govern weight memory and KV-cache footprint."""

    name: str
    params_billions: float
    num_layers: int
    hidden_size: int
    num_attention_heads: int
    num_kv_heads: int  # < num_attention_heads => GQA; == 1 => MQA
    vocab_size: int
    max_position_embeddings: int
    head_dim_override: int | None = None

    @property
    def head_dim(self) -> int:
        return self.head_dim_override or (self.hidden_size // self.num_attention_heads)

    @property
    def gqa_ratio(self) -> float:
        return self.num_attention_heads / self.num_kv_heads


MODEL_PRESETS: dict[str, ModelArchConfig] = {
    "Qwen2.5-3B-Instruct": ModelArchConfig(
        name="Qwen2.5-3B-Instruct",
        params_billions=3.09,
        num_layers=36,
        hidden_size=2048,
        num_attention_heads=16,
        num_kv_heads=2,  # Aggressive 8:1 GQA -> tiny KV cache per token
        vocab_size=151936,
        max_position_embeddings=32768,
    ),
    "Qwen2.5-7B-Instruct": ModelArchConfig(
        name="Qwen2.5-7B-Instruct",
        params_billions=7.61,
        num_layers=28,
        hidden_size=3584,
        num_attention_heads=28,
        num_kv_heads=4,  # 7:1 GQA
        vocab_size=152064,
        max_position_embeddings=131072,
    ),
    "Qwen2.5-14B-Instruct": ModelArchConfig(
        name="Qwen2.5-14B-Instruct",
        params_billions=14.77,
        num_layers=48,
        hidden_size=5120,
        num_attention_heads=40,
        num_kv_heads=8,  # 5:1 GQA
        vocab_size=152064,
        max_position_embeddings=131072,
    ),
    "Llama-3.2-3B-Instruct": ModelArchConfig(
        name="Llama-3.2-3B-Instruct",
        params_billions=3.21,
        num_layers=28,
        hidden_size=3072,
        num_attention_heads=24,
        num_kv_heads=8,  # 3:1 GQA
        vocab_size=128256,
        max_position_embeddings=131072,
    ),
    "Llama-3.1-8B-Instruct": ModelArchConfig(
        name="Llama-3.1-8B-Instruct",
        params_billions=8.03,
        num_layers=32,
        hidden_size=4096,
        num_attention_heads=32,
        num_kv_heads=8,  # 4:1 GQA
        vocab_size=128256,
        max_position_embeddings=131072,
    ),
    "Llama-3.1-70B-Instruct": ModelArchConfig(
        name="Llama-3.1-70B-Instruct",
        params_billions=70.55,
        num_layers=80,
        hidden_size=8192,
        num_attention_heads=64,
        num_kv_heads=8,  # 8:1 GQA
        vocab_size=128256,
        max_position_embeddings=131072,
    ),
}

# Effective average bytes per parameter (including quantisation group scales/zeros & unquantised norms/lm_head)
WEIGHT_BYTES_PER_PARAM: dict[WeightPrecision, float] = {
    "fp16": 2.00,
    "bf16": 2.00,
    "fp8": 1.05,
    "int8": 1.08,
    "awq_int4": 0.58,  # 4-bit weights + FP16 scales/zeros (g=128) + FP16 embeddings/lm_head
    "gguf_q4_k_m": 0.61,  # ~4.85 bits per weight mixed-precision k-quants
    "nf4": 0.60,  # bitsandbytes NF4 + double quant + FP16 non-linear layers
}

KV_BYTES_PER_ELEM: dict[KVCachePrecision, float] = {
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
}


@dataclass(frozen=True)
class VRAMBudgetBreakdown:
    """Detailed GPU memory allocation breakdown and capacity ceilings."""

    model_name: str
    weight_precision: WeightPrecision
    kv_precision: KVCachePrecision
    seq_len: int
    batch_size: int
    weights_gb: float
    kv_bytes_per_token: int
    kv_cache_gb: float
    activations_and_overhead_gb: float
    total_vram_gb: float
    gpu_vram_gb: float
    fits_on_gpu: bool
    headroom_gb: float
    max_concurrent_seqs_at_len: int
    roofline_decode_tok_s: float

    def to_dict(self) -> dict[str, object]:
        return {
            "model": self.model_name,
            "weight_prec": self.weight_precision,
            "kv_prec": self.kv_precision,
            "seq_len": self.seq_len,
            "batch": self.batch_size,
            "weights_gb": round(self.weights_gb, 2),
            "kv_kb_per_tok": round(self.kv_bytes_per_token / 1024, 2),
            "kv_cache_gb": round(self.kv_cache_gb, 2),
            "overhead_gb": round(self.activations_and_overhead_gb, 2),
            "total_vram_gb": round(self.total_vram_gb, 2),
            "fits": self.fits_on_gpu,
            "max_batch": self.max_concurrent_seqs_at_len,
            "roofline_tok_s": round(self.roofline_decode_tok_s, 1),
        }


def calculate_vram_budget(
    arch: ModelArchConfig,
    weight_precision: WeightPrecision = "bf16",
    kv_precision: KVCachePrecision = "bf16",
    seq_len: int = 8192,
    batch_size: int = 16,
    gpu_vram_gb: float = 24.0,
    gpu_bandwidth_gb_s: float = 300.0,  # NVIDIA L4 ~300 GB/s; RTX 4090 ~1008 GB/s; A100 ~2039 GB/s
    gpu_memory_utilization: float = 0.90,
    cuda_context_and_graph_gb: float = 1.2,
    tp_size: int = 1,
) -> VRAMBudgetBreakdown:
    """Analytical VRAM & KV-cache sizing model for Transformer serving engines.

    KV-cache exact formula per token:
        2 (K and V) * num_layers * num_kv_heads * head_dim * bytes_per_kv_elem
    """
    gib = 1024**3
    weights_bytes = arch.params_billions * 1e9 * WEIGHT_BYTES_PER_PARAM[weight_precision]
    weights_gb_per_gpu = (weights_bytes / gib) / tp_size

    kv_bytes_per_token = int(
        2 * arch.num_layers * arch.num_kv_heads * arch.head_dim * KV_BYTES_PER_ELEM[kv_precision]
    )
    kv_cache_gb_per_gpu = ((kv_bytes_per_token * seq_len * batch_size) / gib) / tp_size

    # Prefill activation scratchpad scales roughly with chunked-prefill token budget (capped at 4096)
    effective_prefill_tokens = min(seq_len * batch_size, 4096)
    activation_gb = (
        effective_prefill_tokens * arch.hidden_size * 2 * 6 / gib  # intermediate MLP/attn buffers
    ) / tp_size
    overhead_gb = cuda_context_and_graph_gb + activation_gb

    total_vram_gb = weights_gb_per_gpu + kv_cache_gb_per_gpu + overhead_gb
    usable_vram_gb = gpu_vram_gb * gpu_memory_utilization
    fits = total_vram_gb <= usable_vram_gb
    headroom_gb = usable_vram_gb - total_vram_gb

    kv_budget_gb = max(0.0, usable_vram_gb - weights_gb_per_gpu - overhead_gb)
    kv_per_seq_gb = ((kv_bytes_per_token * seq_len) / gib) / tp_size
    max_seqs = int(kv_budget_gb // kv_per_seq_gb) if kv_per_seq_gb > 0 else 0

    # Decode phase is memory-bandwidth bound at batch=1: each output token streams all weights once
    # Plus KV-cache read for the active sequence.
    bytes_read_per_step_gb = weights_gb_per_gpu + kv_per_seq_gb
    roofline_decode_tok_s = (
        gpu_bandwidth_gb_s / bytes_read_per_step_gb if bytes_read_per_step_gb > 0 else 0.0
    )

    return VRAMBudgetBreakdown(
        model_name=arch.name,
        weight_precision=weight_precision,
        kv_precision=kv_precision,
        seq_len=seq_len,
        batch_size=batch_size,
        weights_gb=weights_gb_per_gpu,
        kv_bytes_per_token=kv_bytes_per_token,
        kv_cache_gb=kv_cache_gb_per_gpu,
        activations_and_overhead_gb=overhead_gb,
        total_vram_gb=total_vram_gb,
        gpu_vram_gb=gpu_vram_gb,
        fits_on_gpu=fits,
        headroom_gb=headroom_gb,
        max_concurrent_seqs_at_len=max_seqs,
        roofline_decode_tok_s=roofline_decode_tok_s,
    )


@dataclass
class VRAMSnapshot:
    """Measured runtime memory snapshot captured by VRAMProfiler."""

    label: str
    elapsed_s: float
    device: str
    peak_gpu_allocated_mb: float
    peak_gpu_reserved_mb: float
    host_rss_delta_mb: float
    host_rss_end_mb: float


class VRAMProfiler:
    """Context manager measuring peak GPU/MPS VRAM and host RSS across a block."""

    def __init__(self, label: str = "block", clear_cache_before: bool = True) -> None:
        self.label = label
        self.clear_cache_before = clear_cache_before
        self.snapshot: VRAMSnapshot | None = None
        self._start_t: float = 0.0
        self._start_rss_mb: float = 0.0
        self._device: str = "cpu"

    def __enter__(self) -> VRAMProfiler:
        import psutil

        gc.collect()
        self._proc = psutil.Process()
        self._start_rss_mb = self._proc.memory_info().rss / (1024**2)

        try:
            import torch

            if torch.cuda.is_available():
                self._device = "cuda"
                if self.clear_cache_before:
                    torch.cuda.empty_cache()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                self._device = "mps"
                if self.clear_cache_before:
                    torch.mps.empty_cache()
                torch.mps.synchronize()
        except ImportError:
            self._device = "cpu"

        self._start_t = time.perf_counter()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        peak_alloc_mb = 0.0
        peak_reserved_mb = 0.0

        try:
            import torch

            if self._device == "cuda":
                torch.cuda.synchronize()
                peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024**2)
                peak_reserved_mb = torch.cuda.max_memory_reserved() / (1024**2)
            elif self._device == "mps":
                torch.mps.synchronize()
                peak_alloc_mb = torch.mps.current_allocated_memory() / (1024**2)
                peak_reserved_mb = torch.mps.driver_allocated_memory() / (1024**2)
        except ImportError:
            pass

        elapsed_s = time.perf_counter() - self._start_t
        end_rss_mb = self._proc.memory_info().rss / (1024**2)
        self.snapshot = VRAMSnapshot(
            label=self.label,
            elapsed_s=round(elapsed_s, 4),
            device=self._device,
            peak_gpu_allocated_mb=round(peak_alloc_mb, 2),
            peak_gpu_reserved_mb=round(peak_reserved_mb, 2),
            host_rss_delta_mb=round(end_rss_mb - self._start_rss_mb, 2),
            host_rss_end_mb=round(end_rss_mb, 2),
        )


@dataclass(frozen=True)
class SSMStateBreakdown:
    """Analytical inference state memory comparing Transformer KV cache vs. SSM/Hybrid state."""

    architecture_label: str
    num_attn_layers: int
    num_ssm_layers: int
    seq_len: int
    batch_size: int
    kv_cache_mb: float
    ssm_state_mb: float
    total_state_mb: float
    bytes_per_token_growth: int

    def to_dict(self) -> dict[str, object]:
        return {
            "architecture": self.architecture_label,
            "attn_layers": self.num_attn_layers,
            "ssm_layers": self.num_ssm_layers,
            "seq_len": self.seq_len,
            "batch": self.batch_size,
            "kv_cache_mb": round(self.kv_cache_mb, 2),
            "ssm_state_mb": round(self.ssm_state_mb, 2),
            "total_state_mb": round(self.total_state_mb, 2),
            "growth_bytes_per_tok": self.bytes_per_token_growth,
        }


def calculate_hybrid_state_memory(
    architecture_label: str,
    num_attn_layers: int,
    num_ssm_layers: int,
    d_model: int,
    num_kv_heads: int,
    head_dim: int,
    d_state: int = 16,
    d_conv: int = 4,
    expand: int = 2,
    seq_len: int = 16384,
    batch_size: int = 16,
    state_bytes_per_elem: int = 2,  # BF16/FP16 = 2 bytes; FP32 SSM state = 4 bytes
) -> SSMStateBreakdown:
    """Compute exact runtime state memory for Pure Transformer, Pure Mamba, or Hybrid SSM-Attention.

    - Each Attention layer grows linearly with sequence length:
      2 (K, V) * num_kv_heads * head_dim * seq_len * batch_size * state_bytes
    - Each Mamba SSM layer maintains a CONSTANT-size recurrent state + short causal conv buffer:
      d_inner = expand * d_model
      ssm_state = d_inner * d_state * batch_size * 4  (FP32 recurrent state for numerical stability)
      conv_state = d_inner * (d_conv - 1) * batch_size * state_bytes
    """
    mib = 1024**2
    kv_bytes_per_tok_all_attn = 2 * num_attn_layers * num_kv_heads * head_dim * state_bytes_per_elem
    kv_total_bytes = kv_bytes_per_tok_all_attn * seq_len * batch_size

    d_inner = expand * d_model
    per_ssm_layer_bytes = (d_inner * d_state * 4) + (d_inner * (d_conv - 1) * state_bytes_per_elem)
    ssm_total_bytes = num_ssm_layers * per_ssm_layer_bytes * batch_size

    return SSMStateBreakdown(
        architecture_label=architecture_label,
        num_attn_layers=num_attn_layers,
        num_ssm_layers=num_ssm_layers,
        seq_len=seq_len,
        batch_size=batch_size,
        kv_cache_mb=kv_total_bytes / mib,
        ssm_state_mb=ssm_total_bytes / mib,
        total_state_mb=(kv_total_bytes + ssm_total_bytes) / mib,
        bytes_per_token_growth=kv_bytes_per_tok_all_attn,
    )

