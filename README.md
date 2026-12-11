# Qwen4 Local Offload — Trial by Fire Dashboard

[![Apple Silicon MLX](https://img.shields.io/badge/Apple_Silicon-MLX-0ea5e9?style=flat-square&logo=apple&logoColor=white)](https://github.com/ml-explore/mlx)
[![Model](https://img.shields.io/badge/Model-Qwen4--35B--A3B--oQ6e--mtp-10b981?style=flat-square)](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ6e-mtp)
[![Runtime](https://img.shields.io/badge/Runtime-oMLX_MTP-8b5cf6?style=flat-square)](https://github.com/jundot/omlx)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3b82f6?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate?style=flat-square)](LICENSE)

A live Apple Silicon telemetry and token-savings benchmark dashboard proving how much cloud token burn a local **`Qwen4-35B-A3B-oQ6e-mtp`** instance (served via **oMLX** with SSD N-gram offload & Multi-Token Prediction) eliminates when paired with cloud coding agents.

![Qwen4 Trial by Fire Dashboard](docs/dashboard-preview.png)

---

## Verified M1 Max (64 GB) Trial by Fire Benchmarks

Measured locally on an **Apple M1 Max (64 GB unified memory, 56 GB GPU wired cap)** running `mlx-community/Qwen4-35B-A3B-oQ6e-mtp` via `oMLX`:

- **Total Tokens Saved:** `38,470` (`39,467` raw prompt tokens distilled down to `997` returned to cloud — **97.5% reduction**)
- **Memory Footprint:** `30.12 / 64 GB` resident (`17.52 GB` reclaimed via NVMe SSD N-gram offload, `33.88 GB` headroom)
- **MTP Speculative Acceleration:** **84% average draft acceptance** (`2.81 tok/cycle`) across the 4 trials

| Benchmark Trial | Raw → Distilled Tokens | Reduction | Speed | MTP Accept |
| :--- | :--- | :--- | :--- | :--- |
| **Giant Build Log Triage** | `17,467 → 199` | **-98.9%** (`17,268` saved) | `6.3 tok/s` (`31.51s`) | `84.8%` (`2.94x`) |
| **410 KB Real File Compression** | `14,387 → 346` | **-97.6%** (`14,041` saved) | `12.1 tok/s` (`28.52s`) | `77.1%` (`2.43x`) |
| **Messy Ops Thread → Strict JSON** | `5,519 → 201` | **-96.4%** (`5,318` saved) | `16.0 tok/s` (`12.57s`) | `95.2%` (`3.37x`) • Valid JSON |
| **Multi-Module Bug Hunt (MTP Sprint)** | `2,094 → 251` | **-88.0%** (`1,843` saved) | `35.8 tok/s` (`7.03s`) | `78.9%` (`2.52x`) |

---

## Features

- **4 Real Benchmark Trials:** Run all 4 workloads together (`Run Full Trial by Fire`) or individually against your live `oMLX` server (`POST /api/run-trial`).
- **Token Burn Chart (Linear / Log Toggle):** Compare raw cloud-only prompt burn against tiny local-distilled summaries returned to your frontier model.
- **Speed & MTP Telemetry:** Parses live `oMLX` completion and Multi-Token Prediction logs (`tok/s`, `accept %`, `tok/cycle`).
- **64 GB M1 Max Memory Budget:** Visualizes resident MLX weights vs RAM saved via SSD N-gram offload vs free KV cache headroom.
- **Interactive Cloud ROI Calculator:** Adjust daily heavy offload tasks (`5–200/day`) to project monthly and annual cloud cost avoidance.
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
| `OMLX_ERR_LOG` | `~/.omlx/server.err.log` | Path to `oMLX` log file for MTP and throughput parsing |
| `TRIAL_SAMPLE_FILE` | `~/.gemini/antigravity/scratch/sample.txt` | Large file used by the `file_compress` trial |
| `TRIAL_FALLBACK_FILE` | `app.py` | Fallback file used when `TRIAL_SAMPLE_FILE` does not exist |
