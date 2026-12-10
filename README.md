# LLMOps & Agentic Systems: Hands-On Developer Course

An engaging, hands-on course of **10 companion PDF chapters (`lessons/`)** and **10 interactive Jupyter Notebooks (`notebooks/`)** built so **any developer**—whether from backend, full-stack, data, DevOps, or ML backgrounds—with basic familiarity with LLMs and Machine Learning can become genuinely proficient in **LLMOps**, **AgentOps**, and **Post-Transformer Architectures** (Mamba SSM / Hybrid / MoE).

Each chapter pairs clear, modern definitions and real-world engineering scenarios with a step-by-step notebook focused on **systems mechanics, GPU memory math, latency tails (TTFT/TPOT), deterministic verification, state durability, and interactive playgrounds**.

---

## Architecture & Repository Layout

```text
.
├── LICENSE                                    # Apache License 2.0 (Copyright 2026 Andrea Head)
├── README.md                                  # Course overview, hardware matrix, Colab & local setup, 10-week roadmap
├── LLMOps & Agentic Systems Study Guide.pdf   # Executive syllabus covering Modules 1–8
├── pyproject.toml                             # uv/pip dependency groups (inference, finetuning, rag, agents, evals, ssm)
├── lessons/
│   ├── Chapter_01_Adaptation_and_Fine_Tuning.pdf             # Companion Chapter 1 PDF
│   └── Chapter_02_Quantisation_and_Inference_Optimisation.pdf # Companion Chapter 2 PDF (Chapters 3–10 in progress)
├── docker/
│   ├── docker-compose.vllm.yml                # vLLM serving stack (Automatic Prefix Caching + structured outputs)
│   ├── docker-compose.sglang.yml              # SGLang serving stack (RadixAttention + compressed FSM decoding)
│   └── docker-compose.observability.yml       # Local Arize Phoenix (OTLP) + Qdrant vector DB
├── src/
│   ├── mcp_server/
│   │   └── ops_server.py                      # Local MCP server (FastMCP/stdio) for Notebook 07 tool integration
│   └── utils/
│       ├── config.py                          # Local-first OpenAI client factory (Ollama/vLLM/SGLang -> Cloud API)
│       ├── vram_profiler.py                   # Live GPU/MPS memory profiler + analytical KV-cache & VRAM sizing engine
│       ├── latency_timer.py                   # Streaming TTFT / TPOT / ITL / throughput benchmark harness
│       ├── synthetic_verifier.py              # Programmatic verifiers (JSON Schema, SQLite execution, AST, dedup)
│       └── reporting.py                       # Standardized Markdown metric tables & latency/pareto charts
├── scripts/
│   └── validate_repo.py                       # CI validator: nbformat v4 check, Python AST check, utils self-test
└── notebooks/
    ├── 01_peft_qlora_finetuning.ipynb         # SOLID QLoRA SFT on strict JSON/SQL + interactive playground + forgetting eval
    ├── 02_quantisation_and_inference_benchmarking.ipynb # FP16 vs AWQ vs GGUF Q4_K_M: TTFT, TPOT, VRAM, batching
    ├── 03_synthetic_data_distillation.ipynb   # Teacher CoT generation -> deterministic execution filters -> Student SFT
    ├── 04_local_serving_and_vram_sizing.ipynb # KV-cache math (GQA/MQA), vLLM/SGLang configs, prefix caching, JSON schema
    ├── 05_hybrid_rag_and_reranking.ipynb      # Dense + BM25 + RRF + Cross-Encoder Reranker (Recall@5 & MRR ablations)
    ├── 06_agentic_patterns_from_scratch.ipynb # Pure-Python ReAct, Plan-and-Execute, Reflection w/ token budgets
    ├── 07_production_multi_agent_workflows.ipynb # LangGraph Orchestrator-Worker + MCP server + SQLite checkpointer + HITL
    ├── 08_evals_tracing_and_guardrails.ipynb  # CI Eval harness (schema, RAG, trajectories) + OpenTelemetry + semantic cache
    ├── 09_mamba_ssm_vs_transformer_benchmark.ipynb # Pure-PyTorch Selective SSM vs Transformer: O(1) state, 1K-32K scaling, recall
    └── 10_hybrid_ssm_transformer_and_moe_experiments.ipynb # Jamba/Zamba Hybrid SSM-Attention (3:1, 7:1) + Sparse MoE top-k routing
```

---

## Hardware Requirements & Local vs. Cloud GPU Strategy

Every notebook is **hardware-aware** and exposes a single top-level configuration block (`LLMOPS_BACKEND`) to switch between local open-weight runtimes, free Google Colab GPUs, and cloud OpenAI-compatible APIs without rewriting lab logic.

| Tier | Typical Hardware | What Runs Locally | Recommended Strategy |
| :--- | :--- | :--- | :--- |
| **Tier 0: Laptop CPU / Apple Silicon (16–24 GB Unified)** | M2/M3/M4 MacBook Pro, Linux/Windows Laptop | `Ollama` / `llama.cpp` (3B–8B Q4_K_M), Notebooks **03, 04 (calc + Ollama), 05, 06, 07, 08, 09 (pure-PyTorch SSM), 10 (modular Hybrid/MoE)** natively. | Use free **Google Colab T4 GPU** (one-click badges below!) or a burst cloud GPU for live CUDA labs (`01`, `02`, `04`), or use each notebook's built-in CPU/MPS analytical fallback. |
| **Tier 1: Single Consumer/Prosumer GPU (16–24 GB VRAM)** | RTX 3090 / 4090, NVIDIA L4, A10G, Colab T4 | **All 10 labs locally**, including 3B–7B QLoRA (Lab 01), AWQ vs FP16 vs GGUF benchmarking (Lab 02), vLLM/SGLang (Lab 04), and CUDA `mamba-ssm` (Lab 09). | Ideal sweet spot. Use `Qwen/Qwen2.5-3B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`, or `state-spaces/mamba-130m-hf` / `mamba-2.8b-hf`. |
| **Tier 2: High-VRAM / Workstation (48–80 GB VRAM)** | A100 80GB, L40S, Mac Studio 64–128 GB (for GGUF/MLX) | 7B–14B teachers + 3B–8B students side-by-side, high-concurrency continuous batching sweeps (`batch=1..64`). | Run both teacher and student locally for Lab 03; run high-concurrency prefix-caching stress tests in Lab 04. |

### Cloud GPU Burst Notes (for Labs 01, 02, 04)
- **Free option:** Google Colab provides a free **NVIDIA T4 (16 GB VRAM)**—sufficient for live 3B QLoRA training and the interactive playground in Lab 01.
- **Recommended ephemeral GPUs:** 1× NVIDIA L4 (24 GB, ~$0.70/hr) or 1× RTX 4090 (24 GB, ~$0.40/hr) on RunPod, Modal, Lambda, or GCP `g2-standard-8`.
- **No-GPU fallback:** Labs 03, 05, 06, 07, and 08 can point `LLMOPS_BACKEND=openai` (or any OpenAI-compatible gateway like OpenRouter / Together / Fireworks) by setting `OPENAI_API_KEY` in `.env`. Labs 01, 02, and 04 gracefully detect missing CUDA GPUs and run dry-run analytical/CPU or Ollama paths so you can inspect mechanics before provisioning GPU compute.

---

## Quickstart Setup

### 1. Local Environment Installation (`uv` recommended)

```bash
# Create virtual environment with Python 3.12
uv venv --python 3.12
source .venv/bin/activate

# Install core notebook packages (JupyterLab, pandas, matplotlib, jsonschema, openai)
uv pip install -e .

# Optional: install domain-specific groups as you reach each module
uv pip install -e ".[rag,agents,evals,ssm]"
# On Linux + NVIDIA CUDA, also add inference & finetuning groups:
# uv pip install -e ".[inference,finetuning]"

# Register this .venv as a named Jupyter kernel (prevents ModuleNotFoundError in JupyterLab)
uv run python -m ipykernel install --user --name llmops-primer --display-name "LLMOpsPrimer"

# Launch JupyterLab using this .venv and pick the "LLMOpsPrimer" kernel in the top-right corner
uv run jupyter lab
```

> **Note on `pip`:** Standard `python3 -m venv .venv` and `pip install -e .` work identically. To configure an optional model endpoint locally, create a `.env` file in the repo root (e.g., `LLMOPS_BACKEND=ollama` or `LLMOPS_BACKEND=openai` + `OPENAI_API_KEY=...`).

### 2. Local Inference Runtime (Ollama Quickstart)

```bash
# Pull default 3B student/agent model and optional 14B teacher model
ollama pull qwen2.5:3b
ollama pull qwen2.5:14b   # Optional: for Notebook 03 distillation teacher
```

### 3. Optional Docker Infrastructure (Labs 04, 05, 08)

```bash
# Local Arize Phoenix (OTLP traces UI at http://localhost:6006) + Qdrant (http://localhost:6333)
docker compose -f docker/docker-compose.observability.yml up -d

# Production vLLM serving (requires NVIDIA Container Toolkit)
docker compose -f docker/docker-compose.vllm.yml up -d

# Production SGLang serving (requires NVIDIA Container Toolkit)
docker compose -f docker/docker-compose.sglang.yml up -d
```

### 4. Validate Repository Integrity

```bash
python scripts/validate_repo.py
```

---

## Running on Google Colab (Free Cloud GPU & Zero Local Setup)

You can open, dissect, and run every notebook in this repository directly in your browser using **Google Colab** (including Colab's free **NVIDIA T4 16 GB GPU**, which is sufficient for live 3B 4-bit QLoRA training in Lab 01).

### 1. Open a Notebook
Click any **Open in Colab** badge in the [10-Week Course Roadmap](#10-week-course-roadmap-chapters--hands-on-notebooks) below, or navigate directly to:
```text
https://colab.research.google.com/github/andreasch86/LLMOpsPrimer/blob/main/notebooks/<notebook_name>.ipynb
```

### 2. Select Your Runtime
- **GPU Labs (`01`, `02`, `09`, `10`):** In Colab, click **Runtime → Change runtime type → T4 GPU**. *(Lab 01 automatically detects T4 hardware and switches from `bf16` to `fp16`.)*
- **CPU / API Labs (`03`, `05`, `06`, `07`, `08`):** The default **CPU** runtime works cleanly.

### 3. Just Run Cell 1 (Automatic Repo & `src/` Bootstrap)
Every notebook's first code cell automatically detects Google Colab (`"google.colab" in sys.modules`), clones this repository into `/content/LLMOpsPrimer` so `src/utils/` is immediately importable, and installs lightweight core dependencies (`python-dotenv`, `tabulate`, `jsonschema`, `httpx`, `openai`, `psutil`) without triggering a Colab runtime restart.

- **Lab 01 (`01_peft_qlora_finetuning.ipynb`):** Also auto-installs `peft`, `trl`, `bitsandbytes`, `datasets`, and `accelerate` when a T4 GPU runtime is active.
- **Labs 05, 07, 08 (Optional Extras):** If running those labs in Colab, run the matching one-liner in a cell after Cell 1:

```python
# Lab 05 (Hybrid RAG):
!pip install -q qdrant-client rank-bm25 sentence-transformers

# Lab 07 (Multi-Agent & MCP):
!pip install -q langgraph langgraph-checkpoint-sqlite langchain-core langchain-openai mcp

# Lab 08 (Evals & OpenTelemetry):
!pip install -q opentelemetry-api opentelemetry-sdk opentelemetry-exporter-otlp sentence-transformers
```

### 4. (Optional) Pass an API Key Safely via Colab Secrets
For labs that call an inference endpoint (`01` live baseline, `03`, `06`, `07`, `08`), store `OPENAI_API_KEY` in Colab's left sidebar (**Secrets / Key icon**), toggle **Notebook access** on, and run:

```python
import os
from google.colab import userdata

os.environ["LLMOPS_BACKEND"] = "openai"
os.environ["OPENAI_API_KEY"] = userdata.get("OPENAI_API_KEY")
os.environ["OPENAI_MODEL"] = "gpt-4o-mini"
```

> **No API key yet?** Lab 01 still runs end-to-end without an endpoint by falling back to verified reference baseline scores.

### Colab Notes & Limitations
- **Ephemeral filesystem:** Colab resets local files when a runtime disconnects. Download any trained LoRA adapters (`outputs/`) or mount Google Drive (`from google.colab import drive; drive.mount('/content/drive')`) to persist results.
- **Docker stacks (`docker/*.yml`):** Docker containers (`vLLM`, `SGLang`, local `Arize Phoenix`) cannot run inside Colab. Labs 04, 05, and 08 still run in Colab using their built-in analytical VRAM calculator, in-memory Qdrant (`:memory:`), and cloud/mock modes.

---

## 10-Week Course Roadmap (Chapters + Hands-On Notebooks)

| Week | Chapter PDF | Notebook | Colab | Core Systems Focus | Key Deliverable / Artifact |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **1** | [`Chapter 1`](lessons/Chapter_01_Adaptation_and_Fine_Tuning.pdf) | [`01_peft_qlora_finetuning.ipynb`](notebooks/01_peft_qlora_finetuning.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/andreasch86/LLMOpsPrimer/blob/main/notebooks/01_peft_qlora_finetuning.ipynb) | NF4 double quantisation, LoRA rank (`r`) / `alpha` scaling, target modules, catastrophic forgetting measurement. | Trained SQL/JSON LoRA adapter + interactive playground + forgetting curve. |
| **2** | [`Chapter 2`](lessons/Chapter_02_Quantisation_and_Inference_Optimisation.pdf) | [`02_quantisation_and_inference_benchmarking.ipynb`](notebooks/02_quantisation_and_inference_benchmarking.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/andreasch86/LLMOpsPrimer/blob/main/notebooks/02_quantisation_and_inference_benchmarking.ipynb) | Prefill (compute-bound) vs. Decode (memory-bandwidth-bound), FP16 vs. AWQ vs. GGUF Q4_K_M, TTFT/TPOT/VRAM Pareto curve. | Multi-format latency/VRAM benchmark plots, quality gate & roofline playground. |
| **3** | *Coming soon* | [`03_synthetic_data_distillation.ipynb`](notebooks/03_synthetic_data_distillation.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/andreasch86/LLMOpsPrimer/blob/main/notebooks/03_synthetic_data_distillation.ipynb) | Sequence-level distillation, teacher CoT sampling, rejection sampling via deterministic verifiers (SQLite + JSON Schema), dedup. | Clean, execution-verified JSONL SFT dataset ready for Notebook 01. |
| **4** | *Coming soon* | [`04_local_serving_and_vram_sizing.ipynb`](notebooks/04_local_serving_and_vram_sizing.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/andreasch86/LLMOpsPrimer/blob/main/notebooks/04_local_serving_and_vram_sizing.ipynb) | Exact KV-cache memory equations (GQA/MQA/FP8), continuous batching, Automatic Prefix Caching (APC), guided FSM JSON decoding. | Production VRAM sizing calculator + live vLLM/SGLang prefix-cache latency audit. |
| **5** | *Coming soon* | [`05_hybrid_rag_and_reranking.ipynb`](notebooks/05_hybrid_rag_and_reranking.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/andreasch86/LLMOpsPrimer/blob/main/notebooks/05_hybrid_rag_and_reranking.ipynb) | Dense bi-encoders vs. BM25 lexical recall, Reciprocal Rank Fusion (RRF), Cross-Encoder reranking, Recall@5 & MRR ablations. | Quantified 4-way retrieval ablation table on Qdrant in-memory / `pgvector`. |
| **6** | *Coming soon* | [`06_agentic_patterns_from_scratch.ipynb`](notebooks/06_agentic_patterns_from_scratch.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/andreasch86/LLMOpsPrimer/blob/main/notebooks/06_agentic_patterns_from_scratch.ipynb) | Raw tool-calling loops: ReAct (step/token budgets + error self-correction), Plan-and-Execute (replanning), Reflection (deterministic verifier). | Zero-framework Python implementations of 3 core agent architectures. |
| **7** | *Coming soon* | [`07_production_multi_agent_workflows.ipynb`](notebooks/07_production_multi_agent_workflows.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/andreasch86/LLMOpsPrimer/blob/main/notebooks/07_production_multi_agent_workflows.ipynb) | Typed StateGraph (Orchestrator–Worker), local MCP tool server over stdio, SQLite checkpoint durability, Human-in-the-Loop interrupts. | Resumable LangGraph multi-agent system with live MCP tools & HITL write approval. |
| **8** | *Coming soon* | [`08_evals_tracing_and_guardrails.ipynb`](notebooks/08_evals_tracing_and_guardrails.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/andreasch86/LLMOpsPrimer/blob/main/notebooks/08_evals_tracing_and_guardrails.ipynb) | CI evaluation gate (deterministic + RAG + Agent Trajectory evals), OpenTelemetry OTLP spans (Phoenix/Langfuse), semantic caching. | Automated CI eval runner emitting structured pass/fail gates & OTLP traces. |
| **9** | *Coming soon* | [`09_mamba_ssm_vs_transformer_benchmark.ipynb`](notebooks/09_mamba_ssm_vs_transformer_benchmark.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/andreasch86/LLMOpsPrimer/blob/main/notebooks/09_mamba_ssm_vs_transformer_benchmark.ipynb) | Selective State Space Models (Mamba / Mamba-2), $O(1)$ recurrent state vs. $O(L)$ KV cache, 1K–32K TPOT/VRAM scaling, fixed-state recall limits. | Pure-PyTorch Selective SSM + 1K–32K benchmark plots & associative recall accuracy curve. |
| **10** | *Coming soon* | [`10_hybrid_ssm_transformer_and_moe_experiments.ipynb`](notebooks/10_hybrid_ssm_transformer_and_moe_experiments.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/andreasch86/LLMOpsPrimer/blob/main/notebooks/10_hybrid_ssm_transformer_and_moe_experiments.ipynb) | Jamba/Zamba Hybrid SSM–Attention (3:1 / 7:1 ratios), Sparse MoE FFN with top-$k$ routing & load-balancing auxiliary loss, active vs. total params. | Modular PyTorch LM + 4-way architecture ablation table (VRAM, active params, recall). |

---

## Course Design Principles

1. **SOLID, Digestible Labs:** Each code cell does one clear job, prints human-readable results, and is paired with plain-English explanations before and after execution.
2. **No Toy Abstractions:** When a concept matters operationally (e.g., TTFT vs. TPOT streaming measurement, RRF fusion, ReAct tool-loop state machines, KV-cache byte accounting), we implement it transparently in `src/utils/` or directly in notebook cells before introducing frameworks.
3. **Deterministic Verification Everywhere:** LLM-as-a-judge is treated as a *secondary* signal. Every lab prioritizes schema validation, SQL/code execution checks, retrieval IR metrics, and exact trajectory assertions first.
4. **Hands-On Playgrounds & Production Challenges:** Every notebook invites you to experiment directly with custom inputs and concludes with realistic operational challenges (forgetting mitigation, KV-cache OOM under tail prompts, prompt-injection defense, adapter hot-swapping).

---

## License

Copyright 2026 Andrea Head.

Licensed under the [Apache License, Version 2.0](LICENSE) (the "License"); you may not use this repository except in compliance with the License. You may obtain a copy of the License at <http://www.apache.org/licenses/LICENSE-2.0>.

Unless required by applicable law or agreed to in writing, software and materials distributed under the License are distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the [LICENSE](LICENSE) file for the specific language governing permissions, patent grants, trademark exclusions, and limitations under the License.
