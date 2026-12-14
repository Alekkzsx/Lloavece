# Lloavece-Koder

**Lloavece-Koder** is a **100% from-scratch, open-source bilingual (EN / PT-BR) Sparse Mixture-of-Experts (MoE) LLM** built in Brazil specifically for **Software Engineering, algorithmic reasoning, and execution-grounded agentic coding**.

Zero forks, zero inherited external model weights: custom byte-level BPE tokenizer, native PyTorch Transformer + Fine-Grained MoE architecture, parallel execution Sandbox, Multi-Agent Debate engine, OpenAI-compatible local API, and autonomous repository `CodingAgent`.

---

## Key Technical Highlights

1. **Custom Byte-Level BPE Tokenizer (`lloavece.tokenizer`)**
   - `32,768` vocabulary over 256 UTF-8 bytes (zero `<unk>` across programming languages and Portuguese/English text).
   - Code-aware pre-tokenization preserving indentation, digits, and operators.
   - Native control tokens for chat, structured reasoning (`<|thought|>`, `<|/thought|>`), Fill-in-the-Middle (`<|fim_prefix|>`, `<|fim_suffix|>`, `<|fim_middle|>`), and tool-calling (`<|tool_call|>`, `<|tool_result|>`).

2. **Native Fine-Grained MoE Architecture (`lloavece.model`)**
   - **24-layer Decoder-Only Transformer**: `dim=768`, `12` Q-heads / `4` KV-heads **GQA** with **QK-Norm**, **RMSNorm**, **RoPE** (supporting `2048 → 8192` ABF context extension with `rope_theta=500000.0`), and **SwiGLU**.
   - **616,750,848 total parameters / 277,012,224 active parameters per token**:
     - `1` Shared Expert (`hidden_dim=2048`) + `8` Routed Experts (`expert_hidden_dim=1024`, `top_k=2`) with Switch-style auxiliary load-balancing loss (`aux_loss_coef=0.01`).
   - **Lossless Progressive Growth**:
     - Depth expansion (`12L → 24L` dense, `163.6M` params) and Sparse MoE Upcycling (`163.6M → 616.8M` MoE) verified mathematically with **`0.00e+00` step-0 max logit difference**.
   - **GPU-Accelerated Dispatch & Inference**:
     - Ordered `torch.bincount` + `torch.argsort` expert routing (eliminating per-expert `torch.where` CPU-GPU syncs).
     - Multi-prompt left-padded KV-cache generation (`generate_prompts_batch` / `chat_prompts_batch`) with exact RoPE position offsets and causal padding masks.

3. **Execution-Grounded Self-Improvement & Multi-Agent Debate (`lloavece.self_improve`, `lloavece.agent`)**
   - **Multi-Agent Debate (`lloavece.agent.debate`)**: Single-Shot `primary` fast-pass (`temperature=0.0`, guaranteeing `Debate >= Single-Shot`) + Specialist Proposers (`algorithmic`, `defensive`, `idiomatic`) → parallel isolated Sandbox Judge (with Adversarial QA assertion generation when tests are absent) → Critic analyzing real Python `Traceback` → Monotonic Refiner + automatic DPO preference pair extraction.
   - **Execution-Guided RFT + DPO (`scripts/self_improve_moe.py`)**: Batched rollouts (`up to 64 parallel sequences on A100-80GB`), Debate rescue distillation into Single-Shot RFT, precomputed reference logprobs with VRAM offloading for fast DPO, strict held-out decontamination (`Lloavece-Eval`, `MBPP-Sanitized`, `HumanEval`), and automatic GPU profiling (`a100_80`, `a100_40`, `l4`, `t4`, `cpu`).
   - **Autonomous Repository Agent (`lloavece.agent.loop`)**: Workspace-confined `read_file`, `write_file`, `edit_file`, `grep_search`, `list_files`, and `run_command` with automatic failure/Traceback recovery prompting and optional `solve_with_debate`.

---

## Verified Empirical Progression (From Scratch, ~346M Pretraining Tokens)

All evaluations are strictly held-out and executed in isolated Python sandboxes with real unit tests. Despite having seen **only `~0.35B` (`346M`) pretraining tokens** on a single Colab GPU (<0.01% of typical open-weight pretraining budgets), Lloavece-Koder shows consistent measurable gains across every engineering milestone:

| Milestone | Architecture (Total / Active) | Lloavece-Eval (10) | MBPP-Sanitized (Held-Out) | HumanEval (164) | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Dense v2 (Post-SFT)** | `163.6M` Dense | `20.00%` (2/10) | — | — | `0` syntax errors |
| **Dense Champion (+ RFT/DPO)** | `163.6M` Dense | `40.00%` (4/10) | `5.00%–6.00%` | — | 3 rounds execution-guided RFT+DPO |
| **MoE Post-Upcycle SFT** *(Single-Shot)* | `616.8M` / `277M` MoE | `20.00%` (2/10) | `0.00%` (0/20) | — | Pre-RFT/DPO baseline |
| **MoE Post-Upcycle SFT** *(+ Debate)* | `616.8M` / `277M` MoE | `40.00%` (4/10) | `10.00%` (2/20) | — | Debate doubled unseen MBPP over Dense |
| **MoE + Self-Improvement (RFT+DPO)** *(Single-Shot)* | `616.8M` / `277M` MoE | **`50.00%` (5/10)** | `14.00%` (7/50) | — | Promoted as official champion |
| **MoE + Self-Improvement (RFT+DPO)** *(+ Debate)* | `616.8M` / `277M` MoE | `30.00%` (3/10)* | **`18.00%` (9/50)** | — | *Fixed afterwards via `primary` fast-pass |
| **MoE + Bilingual Polish (Stage 1)** *(Single-Shot)* | `616.8M` / `277M` MoE | `30.00%` (3/10) | **`16.00%` (8/50)** | **`7.32%` (12/164)** | Clean PT-BR + FP16 & INT8 exported |
| **MoE + Bilingual Polish (Stage 1)** *(+ Debate)* | `616.8M` / `277M` MoE | **`40.00%` (4/10)** | — | — | Verified `Debate >= Single-Shot` |

---

## Research Roadmap (Open Science)

All code, training recipes, evaluation harnesses, and trained weights are developed openly:
- **Stage 1 (Completed):** Monotonic `primary` fast-pass in Multi-Agent Debate, bilingual EN/PT-BR polish, full `HumanEval (164)` & `MBPP-Sanitized (257)` CLI benchmarking, and `FP16`/`INT8` export.
- **Stage 2 (In Progress):** Long-context RoPE ABF scaling (`2048 → 8192`, `rope_theta=500000.0`) with multi-file elite repository CPT and multi-turn SWE trajectories.
- **Stage 3 (Next):** Execution-guided structured reasoning (`<|thought|>...<|/thought|>`) + multi-billion-token streaming pretraining across curated open corpora (`FineWeb-Edu`, `FineMath`, `FineWeb-2 PT-BR`, `The Stack v2`, `OpenCoder`) and Modular MoE / Branch-Train-MiX (BTX) scaling (targeting PyTorch/XLA on Cloud TPUs and multi-GPU clusters).

---

## Quick Start

### Local Setup & Automated Test Suite (`38 passed`)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```

### CLI Usage (Local CPU `INT8` or GPU `FP16`)

```bash
# Interactive bilingual coding chat
lloavece chat --model path/to/Lloavece-Koder-int8

# OpenAI-compatible API server (/v1/chat/completions)
lloavece serve --model path/to/Lloavece-Koder-fp16 --port 8000

# Autonomous workspace coding agent
lloavece agent --model path/to/Lloavece-Koder-fp16 --workspace . --goal "Fix failing unit tests"

# Solve a task using Sandbox-grounded Multi-Agent Debate
lloavece debate --model path/to/Lloavece-Koder-fp16 --goal "def sum_even(nums: list[int]) -> int:"

# Run official benchmarks (Lloavece-Eval, MBPP-Sanitized, HumanEval)
lloavece eval --model path/to/Lloavece-Koder-fp16 --benchmark all --mbpp-limit 50 --humaneval-limit 164 --batch-size 20
lloavece eval --model path/to/Lloavece-Koder-fp16 --benchmark eval --debate --rounds 2
```

### Training Pipelines (Google Colab / GPU)

```bash
pip install -e ".[data]"

# 1. Sparse Upcycling (Dense 163.6M -> MoE 616.8M / 277M active) + 3-Phase Training
PYTHONPATH=src python -u scripts/train_moe_upcycle.py --drive-dir /content/drive/MyDrive/Lloavece

# 2. Execution-Guided MoE Self-Improvement (Batched Rollouts + Debate Distillation + RFT + DPO)
PYTHONPATH=src python -u scripts/self_improve_moe.py --drive-dir /content/drive/MyDrive/Lloavece --gpu-profile auto

# 3. Stage 1: Bilingual PT-BR Polish + HumanEval/MBPP Benchmark + FP16/INT8 Export
PYTHONPATH=src python -u scripts/polish_bilingual_moe.py --drive-dir /content/drive/MyDrive/Lloavece --export-int8

# 4. Stage 2: Long-Context RoPE Extension (2048 -> 8192) + Multi-Turn SWE SFT
PYTHONPATH=src python -u scripts/extend_context_moe.py --drive-dir /content/drive/MyDrive/Lloavece --target-seq-len 8192
```

---

## Repository Layout

- `src/lloavece/tokenizer/` — Byte-level BPE tokenizer (`CodeTokenizer`)
- `src/lloavece/model/` — Transformer, GQA + QK-Norm, RoPE, `MoEFeedForward`, depth expansion & lossless Sparse Upcycling
- `src/lloavece/train/` — Pretraining/SFT (`trainer.py`), precomputed-ref DPO (`dpo.py`), GPU auto-profiler (`hardware.py`), FP16/INT8 exporter (`export.py`)
- `src/lloavece/runtime/` — KV-cache inference engine with multi-prompt batched decoding (`LloaveceEngine`)
- `src/lloavece/agent/` — Autonomous `CodingAgent`, workspace tools (`tools.py`), and `MultiAgentDebate` (`debate.py`)
- `src/lloavece/self_improve/` — Strict decontamination, curriculum loaders (`HumanEval`, `MBPP`, `OpenCoder`, `OpenCodeInstruct`, `AceCode-87K`), and parallel execution Sandbox
- `src/lloavece/server/` — FastAPI OpenAI-compatible server
- `scripts/` — End-to-end training, upcycling, self-improvement, bilingual polish, and 8K context scripts
- `tests/` — Comprehensive automated test suite (`38` unit & integration tests)
