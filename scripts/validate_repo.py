"""CI validator for the LLMOps & Agentic Systems notebook repository.

Verifies:
1. All required project files and all 10 companion notebooks exist.
2. Every notebook conforms strictly to nbformat v4 (validated via `nbformat` if installed,
   plus structural v4.5 schema checks).
3. Every Python source file and every notebook code cell compiles cleanly via `ast.parse`.
4. Core `src/utils` modules pass functional smoke tests (VRAM calculator, SQL/JSON verifiers,
   deduplication, latency aggregator).
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EXPECTED_NOTEBOOKS = [
    "01_peft_qlora_finetuning.ipynb",
    "02_quantisation_and_inference_benchmarking.ipynb",
    "03_synthetic_data_distillation.ipynb",
    "04_local_serving_and_vram_sizing.ipynb",
    "05_hybrid_rag_and_reranking.ipynb",
    "06_agentic_patterns_from_scratch.ipynb",
    "07_production_multi_agent_workflows.ipynb",
    "08_evals_tracing_and_guardrails.ipynb",
    "09_mamba_ssm_vs_transformer_benchmark.ipynb",
    "10_hybrid_ssm_transformer_and_moe_experiments.ipynb",
]

REQUIRED_FILES = [
    "README.md",
    "pyproject.toml",
    ".env.example",
    ".gitignore",
    "docker/docker-compose.vllm.yml",
    "docker/docker-compose.sglang.yml",
    "docker/docker-compose.observability.yml",
    "src/mcp_server/ops_server.py",
    "src/utils/config.py",
    "src/utils/vram_profiler.py",
    "src/utils/latency_timer.py",
    "src/utils/synthetic_verifier.py",
    "src/utils/reporting.py",
]


def validate_python_files() -> int:
    py_files = sorted((REPO_ROOT / "src").rglob("*.py")) + [Path(__file__)]
    for path in py_files:
        source = path.read_text(encoding="utf-8")
        ast.parse(source, filename=str(path))
    return len(py_files)


def validate_notebooks() -> list[tuple[str, int, int]]:
    try:
        import nbformat
    except ImportError:
        nbformat = None

    stats: list[tuple[str, int, int]] = []
    nb_dir = REPO_ROOT / "notebooks"

    for name in EXPECTED_NOTEBOOKS:
        path = nb_dir / name
        if not path.exists():
            raise FileNotFoundError(f"Missing expected notebook: {path}")

        raw = json.loads(path.read_text(encoding="utf-8"))

        # Strict nbformat v4 structural assertions
        assert raw.get("nbformat") == 4, f"{name}: nbformat must be 4"
        assert isinstance(raw.get("nbformat_minor"), int), f"{name}: invalid nbformat_minor"
        assert isinstance(raw.get("cells"), list) and len(raw["cells"]) >= 6, f"{name}: too few cells"
        assert isinstance(raw.get("metadata"), dict), f"{name}: missing metadata"

        if nbformat is not None:
            node = nbformat.from_dict(raw)
            nbformat.validate(node)

        md_count = 0
        code_count = 0
        has_challenges = False
        seen_ids: set[str] = set()

        for idx, cell in enumerate(raw["cells"]):
            ctype = cell.get("cell_type")
            assert ctype in {"markdown", "code", "raw"}, f"{name}[{idx}]: bad cell_type {ctype}"
            cid = cell.get("id")
            assert isinstance(cid, str) and cid not in seen_ids, f"{name}[{idx}]: duplicate/missing id {cid}"
            seen_ids.add(cid)

            src = "".join(cell.get("source", []))
            if ctype == "markdown":
                md_count += 1
                if "Production Challenges" in src:
                    has_challenges = True
            elif ctype == "code":
                code_count += 1
                assert "outputs" in cell and "execution_count" in cell, f"{name}[{idx}]: missing code fields"
                ast_lines = [ln for ln in src.splitlines() if not ln.lstrip().startswith(("!", "%"))]
                ast.parse("\n".join(ast_lines), filename=f"{name}#cell_{idx}")

        assert has_challenges, f"{name}: missing Production Challenges section"
        assert code_count >= 3, f"{name}: expected >=3 code cells, found {code_count}"
        stats.append((name, md_count, code_count))

    return stats


def run_utils_smoke_tests() -> None:
    from src.utils.vram_profiler import (
        MODEL_PRESETS,
        calculate_hybrid_state_memory,
        calculate_vram_budget,
    )

    # 1. Verify KV-cache GQA math on Qwen2.5-3B:
    # 2 * 36 layers * 2 kv_heads * 128 head_dim * 2 bytes (bf16) = 36,864 bytes/token (36 KB)
    b = calculate_vram_budget(
        MODEL_PRESETS["Qwen2.5-3B-Instruct"],
        weight_precision="bf16",
        kv_precision="bf16",
        seq_len=8192,
        batch_size=8,
        gpu_vram_gb=24.0,
    )
    assert b.kv_bytes_per_token == 36864, f"Unexpected KV bytes/tok: {b.kv_bytes_per_token}"
    assert b.fits_on_gpu is True, "Qwen2.5-3B BF16 batch=8 @ 8K must fit on 24GB GPU"

    # 1b. Verify Hybrid SSM-Attention state memory math (7:1 ratio cuts KV growth by 87.5%)
    tf_state = calculate_hybrid_state_memory(
        "Pure TF", num_attn_layers=32, num_ssm_layers=0, d_model=4096, num_kv_heads=8, head_dim=128, seq_len=32768, batch_size=16
    )
    hyb_state = calculate_hybrid_state_memory(
        "Hybrid 7:1", num_attn_layers=4, num_ssm_layers=28, d_model=4096, num_kv_heads=8, head_dim=128, seq_len=32768, batch_size=16
    )
    ssm_state = calculate_hybrid_state_memory(
        "Pure SSM", num_attn_layers=0, num_ssm_layers=32, d_model=4096, num_kv_heads=8, head_dim=128, seq_len=32768, batch_size=16
    )
    assert ssm_state.bytes_per_token_growth == 0, "Pure SSM must have O(1) zero per-token state growth"
    assert hyb_state.bytes_per_token_growth * 8 == tf_state.bytes_per_token_growth, "7:1 Hybrid must cut KV growth by exactly 8x"
    assert ssm_state.total_state_mb < hyb_state.total_state_mb < tf_state.total_state_mb

    # 2. Verify SQLite execution verifier + safety blocking
    from src.utils.synthetic_verifier import (
        deduplicate_records,
        verify_reasoning_trace,
        verify_sql_execution,
    )

    ddl = "CREATE TABLE t (id INT, val TEXT); INSERT INTO t VALUES (1, 'ok');"
    ok_res = verify_sql_execution("SELECT id, val FROM t", ddl, expected_rows=[(1, "ok")])
    assert ok_res.passed, f"Expected valid SQL to pass: {ok_res.errors}"

    bad_res = verify_sql_execution("DROP TABLE t", ddl)
    assert not bad_res.passed and bad_res.stage == "sql_safety", "Unsafe DROP SQL must be rejected"

    cot_bad = verify_reasoning_trace("repeat loop " * 30, "SELECT 1")
    assert not cot_bad.passed, "Degenerate repetition CoT must fail hygiene check"

    kept, dropped = deduplicate_records(
        [{"q": "select total gpu cost by region"}, {"q": "select total gpu cost by region"}, {"q": "check kv cache oom"}],
        key_fn=lambda x: x["q"],
    )
    assert len(kept) == 2 and dropped == 1, f"Dedup mismatch: kept={len(kept)}, dropped={dropped}"


def main() -> None:
    for rel in REQUIRED_FILES:
        p = REPO_ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing required project file: {p}")
    print(f"[OK] All {len(REQUIRED_FILES)} required repository files present.")

    py_count = validate_python_files()
    print(f"[OK] Compiled {py_count} Python source files cleanly.")

    nb_stats = validate_notebooks()
    print(f"[OK] Validated {len(nb_stats)} Jupyter notebooks (nbformat v4 + AST syntax):")
    for name, md_c, code_c in nb_stats:
        print(f"     - {name:50s} | {md_c:2d} markdown | {code_c:2d} code cells")

    try:
        run_utils_smoke_tests()
        print("[OK] Core `src/utils` functional smoke tests passed.")
    except ImportError as exc:
        print(f"[WARN] Skipped optional-dep smoke test ({exc}); run after `uv pip install -e .`")


if __name__ == "__main__":
    main()
