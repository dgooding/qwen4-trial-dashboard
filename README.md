# Qwen4 Local Offload — Trial by Fire Dashboard

[![Apple Silicon MLX](https://img.shields.io/badge/Apple_Silicon-MLX-0ea5e9?style=flat-square&logo=apple&logoColor=white)](https://github.com/ml-explore/mlx)
[![Model](https://img.shields.io/badge/Model-Qwen4--35B--A3B--oQ6e--mtp-10b981?style=flat-square)](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ6e-mtp)
[![Runtime](https://img.shields.io/badge/Runtime-oMLX_MTP-8b5cf6?style=flat-square)](https://github.com/jundot/omlx)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3b82f6?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate?style=flat-square)](LICENSE)

A live Apple Silicon telemetry and token-savings benchmark dashboard proving how **`Gemini 4 Neon (High)` Orchestrator (`Plan → Execute`)** paired with local **`Qwen4-35B-A3B-oQ6e-mtp`** (served via **oMLX** with SSD N-gram offload & Multi-Token Prediction) slashes cloud token and cost burn.

![Qwen4 Trial by Fire Dashboard](docs/dashboard-preview.png)

---

## Verified M1 Max (64 GB) Trial by Fire Benchmarks

Measured locally on an **Apple M1 Max (64 GB unified memory, 56 GB GPU wired cap)** running `mlx-community/Qwen4-35B-A3B-oQ6e-mtp` via `oMLX`:

- **Total Tokens Saved:** `38,427` (`39,467` raw prompt tokens distilled down to `1,040` returned to cloud — **97.4% reduction**)
- **Warm Decode & MTP:** **54.6 tok/s** average throughput (`71.9%` average MTP draft acceptance, `2.01 tok/cycle`)
- **Memory Footprint:** `30.12 / 64 GB` resident (`17.52 GB` reclaimed via NVMe SSD N-gram offload, `33.88 GB` headroom)
- **3-Tier Orchestrator Cost Cut (@ 40 tasks/day):** `$40.20/mo` (Single Frontier) → `$17.59/mo` (Orchestrator Only) → **`$0.41/mo`** (Orchestrator + Local Qwen4 MCP — **99.0% total cut**)

| Benchmark Trial | Raw → Distilled Tokens | Reduction | Speed | MTP Accept |
| :--- | :--- | :--- | :--- | :--- |
| **Giant Build Log Triage** | `17,467 → 202` | **-98.8%** (`17,265` saved) | `54.1 tok/s` (`3.76s`) | `82.5%` (`2.14x`) |
| **410 KB Real File Compression** | `14,387 → 350` | **-97.6%** (`14,037` saved) | `45.8 tok/s` (`7.66s`) | `61.3%` (`1.78x`) |
| **Messy Ops Thread → Strict JSON** | `5,519 → 201` | **-96.4%** (`5,318` saved) | `63.3 tok/s` (`3.18s`) | `77.8%` (`2.32x`) • Valid JSON |
| **Multi-Module Bug Hunt (MTP Sprint)** | `2,094 → 287` | **-86.3%** (`1,807` saved) | `55.1 tok/s` (`5.21s`) | `66.0%` (`1.80x`) |

---

## Features

- **Gemini Orchestrator — 3-Tier Stack:** Live cost & routing breakdown showing **Phase 1 Planner** (`Gemini 4 Neon High`), **Phase 2 Fast Executor**, and **Tier 3 Local Qwen4 (`local-llm` MCP, `$0.00`)** with a 3-bar monthly cost comparison.
- **4 Real Benchmark Trials:** Run all 4 workloads together (`Run Full Trial by Fire`) or individually against your live `oMLX` server (`POST /api/run-trial`).
- **Token Burn Chart (Log / Linear Toggle):** Compare raw cloud-only prompt burn against tiny local-distilled summaries returned to your frontier model.
- **Speed & MTP Telemetry:** Parses live `oMLX` completion and Multi-Token Prediction logs (`tok/s`, `accept %`, `tok/cycle`).
- **64 GB M1 Max Memory Budget:** Visualizes resident MLX weights vs RAM saved via SSD N-gram offload vs free KV cache headroom.
- **Dual-Line Interactive Cloud ROI Calculator:** Adjust daily heavy offload tasks (`5–200/day`) to compare cumulative **Full 3-Tier Stack** vs **Orchestrator-Only** cloud savings.
- **Live Local Offload Playground:** Paste arbitrary logs, JSON, or text and compress them locally with rendered markdown/syntax-highlighted JSON output (`POST /api/custom-compress`).

---

## Quick Start

### 1. Start `oMLX` with Qwen4
```bash
omlx serve --host 127.0.0.1 --port 8000 --model-dir ~/.omlx/models --headless
```

### 2. Install Dependencies & Run Dashboard
```bash
git clone https://github.com/dgooding/qwen4-trial-dashboard.git
cd qwen4-trial-dashboard

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python app.py
```

Open **http://127.0.0.1:8787** and click **Run Full Trial by Fire**.

---

## Configuration

Optional environment variables supported by [app.py](app.py):

| Variable | Default | Description |
| :--- | :--- | :--- |
| `OMLX_BASE` | `http://127.0.0.1:8000` | Base URL of the local `oMLX` / OpenAI-compatible server |
| `OMLX_MODEL` | `Qwen4-35B-A3B-oQ6e-mtp` | Model ID served by `oMLX` |
| `ORCHESTRATOR_MODEL` | `Gemini 4 Neon (High)` | Planner model label displayed in the 3-tier orchestrator telemetry |
| `OMLX_ERR_LOG` | `~/.omlx/server.err.log` | Path to `oMLX` log file for MTP and throughput parsing |
| `TRIAL_SAMPLE_FILE` | `~/.gemini/antigravity/scratch/sample.txt` | Large file used by the `file_compress` trial |
| `TRIAL_FALLBACK_FILE` | `app.py` | Fallback file used when `TRIAL_SAMPLE_FILE` does not exist |
