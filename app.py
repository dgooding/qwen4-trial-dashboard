#!/usr/bin/env python3
"""Qwen4 Trial by Fire & Token-Savings Dashboard backend.

Serves a live telemetry UI and runs real benchmarks against the local oMLX
server (Qwen4-35B-A3B-oQ6e-mtp on http://127.0.0.1:8000).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

BASE_DIR = Path(__file__).resolve().parent
INDEX_PATH = BASE_DIR / "index.html"
RESULTS_PATH = BASE_DIR / "results.json"
SAMPLE_TXT_PATH = Path(
    os.environ.get(
        "TRIAL_SAMPLE_FILE",
        str(Path.home() / ".gemini/antigravity/scratch/sample.txt"),
    )
)
FALLBACK_SAMPLE_PATH = Path(
    os.environ.get("TRIAL_FALLBACK_FILE", str(Path(__file__).resolve()))
)
OMLX_ERR_LOG = Path(
    os.environ.get("OMLX_ERR_LOG", str(Path.home() / ".omlx/server.err.log"))
)

OMLX_BASE = os.environ.get("OMLX_BASE", "http://127.0.0.1:8000").rstrip("/")
OMLX_MODEL = os.environ.get("OMLX_MODEL", "Qwen4-35B-A3B-oQ6e-mtp")
ORCHESTRATOR_MODEL = os.environ.get("ORCHESTRATOR_MODEL", "Gemini 4 Neon (High)")

# Frontier reference pricing ($3.00 / 1M input, $15.00 / 1M output)
FRONTIER_INPUT_PER_M = 3.00
FRONTIER_OUTPUT_PER_M = 15.00

TOTAL_MAC_RAM_GB = 64.0
GPU_WIRED_LIMIT_GB = 56.0
FULL_MODEL_GB = 47.64
_TRIAL_LOCK = asyncio.Lock()

CHAT_LOG_RE = re.compile(
    r"Chat completion:\s*model=([^,]+),\s*(\d+)\s*tokens in\s*([\d.]+)s\s*\(([\d.]+)\s*tok/s\),\s*prompt:\s*(\d+)"
)
MTP_LOG_RE = re.compile(
    r"MTP\[\d+\].*?tokens=(\d+)\s+cycles=(\d+)\s+tok/cycle=([\d.]+)\s+accept=(\d+)/(\d+)\s+\(([\d.]+)%\)"
)


def _read_results() -> dict[str, Any]:
    if not RESULTS_PATH.is_file():
        return {"trials": {}, "history": []}
    try:
        data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("trials", {})
            data.setdefault("history", [])
            return data
    except Exception:
        pass
    return {"trials": {}, "history": []}


def _write_results(data: dict[str, Any]) -> None:
    tmp_path = RESULTS_PATH.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp_path.replace(RESULTS_PATH)


def _tail_log_lines(max_lines: int = 400) -> list[str]:
    if not OMLX_ERR_LOG.is_file():
        return []
    try:
        with OMLX_ERR_LOG.open("rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 131072))
            chunk = f.read().decode("utf-8", errors="replace")
        return chunk.splitlines()[-max_lines:]
    except Exception:
        return []


def _parse_omlx_logs() -> dict[str, Any]:
    lines = _tail_log_lines(500)
    completions: list[dict[str, Any]] = []
    mtp_runs: list[dict[str, Any]] = []

    for line in lines:
        m_chat = CHAT_LOG_RE.search(line)
        if m_chat:
            ts = line[:19] if len(line) >= 19 else ""
            completions.append(
                {
                    "timestamp": ts,
                    "model": m_chat.group(1),
                    "completion_tokens": int(m_chat.group(2)),
                    "elapsed_s": float(m_chat.group(3)),
                    "tok_per_sec": float(m_chat.group(4)),
                    "prompt_tokens": int(m_chat.group(5)),
                }
            )
        m_mtp = MTP_LOG_RE.search(line)
        if m_mtp:
            ts = line[:19] if len(line) >= 19 else ""
            mtp_runs.append(
                {
                    "timestamp": ts,
                    "tokens": int(m_mtp.group(1)),
                    "cycles": int(m_mtp.group(2)),
                    "tok_per_cycle": float(m_mtp.group(3)),
                    "accepted": int(m_mtp.group(4)),
                    "drafted": int(m_mtp.group(5)),
                    "accept_pct": float(m_mtp.group(6)),
                }
            )

    return {
        "completions": completions[-20:],
        "mtp_runs": mtp_runs[-20:],
        "latest_completion": completions[-1] if completions else None,
        "latest_mtp": mtp_runs[-1] if mtp_runs else None,
    }


def _build_log_triage_prompt() -> tuple[str, str]:
    lines: list[str] = []
    services = ["auth-proxy", "scheduler", "worker-1", "worker-2", "cache-node", "ingestor", "metrics"]
    for i in range(1, 265):
        svc = services[i % len(services)]
        ts = f"2026-12-11T02:{10 + (i // 60):02d}:{i % 60:02d}.{(i * 137) % 1000:03d}Z"
        if i == 74:
            lines.append(
                f"L{i:03d}: {ts} ERROR [worker-3] FATAL OutOfMemoryError: container worker-3 killed by cgroup limit "
                "(rss=8192MB limit=8192MB) during batch_embed_chunk offset=194200"
            )
        elif i == 149:
            lines.append(
                f"L{i:03d}: {ts} ERROR [api-gateway] TLS_HANDSHAKE_FAILED: upstream certificate expired "
                "notAfter=2026-12-10T23:59:59Z SAN=edge.internal.local errno=ECONNRESET"
            )
        elif i == 218:
            lines.append(
                f"L{i:03d}: {ts} CRITICAL [postgres-pool] PoolExhaustedError: 100/100 connections active for >30s; "
                "query_wait_timeout on orders_ledger (lock held by txid=984211)"
            )
        else:
            lines.append(
                f"L{i:03d}: {ts} INFO  [{svc}] heartbeat ok queue_depth={i % 17} p99_ms={12 + (i * 7) % 45} "
                f"cache_hit={(82 + i % 15)}% req_id=req-{10000 + i}"
            )
    payload = "\n".join(lines)
    question = (
        "Each log line is prefixed with L001..L264. Find the 3 fatal/critical errors buried in this log. "
        "Output ONLY 3 concise bullet points (one per error) with the exact line number (L###), service, root cause, and 1-line fix."
    )
    return payload, question


def _build_file_compress_prompt() -> tuple[str, str]:
    if SAMPLE_TXT_PATH.is_file():
        raw = SAMPLE_TXT_PATH.read_text(encoding="utf-8", errors="replace")[:36000]
    elif FALLBACK_SAMPLE_PATH.is_file():
        base = FALLBACK_SAMPLE_PATH.read_text(encoding="utf-8", errors="replace")
        raw = (base + "\n") * 6
        raw = raw[:36000]
    else:
        raw = "No sample file found.\n" * 400
    question = (
        "Compress this large document into a crisp 5-bullet executive digest covering its main topics, "
        "key entities/sections, and notable takeaways. Keep under 160 words."
    )
    return raw, question


def _build_json_extract_prompt() -> tuple[str, str]:
    notes = [
        "Slack #ops-war-room export (mixed chatter + incident notes):",
        "[01:12] @maya: hey seeing 502s on checkout-api after deploy #882. Latency spiked to 4.2s.",
        "[01:14] @devon: rolling back deploy #882, wait no - redis-session cluster is at 99% CPU due to unindexed KEYS * call in session_cleanup.py.",
        "[01:15] @maya: okay INC-401 (SEV-1) checkout-api 502s -> root cause is KEYS * scan blocking redis-session; fix: replace KEYS * with SCAN cursor + hotfix PR #904.",
        "[01:19] @alex: unrelated noise - anyone want coffee? also check billing-cron.",
        "[01:22] @alex: oh wait billing-cron actually failed too: INC-402 (SEV-2) on billing-worker. Stripe webhook signature mismatch because STRIPE_WEBHOOK_SECRET rotated in prod vault without restarting pods. Fix: rollout restart deployment/billing-worker.",
        "[01:28] @priya: morning folks, quick note on search-indexer: INC-403 (SEV-3) search-indexer stalled on shard-4 due to disk watermark 95% full from unrotated debug logs. Fix: truncate /var/log/indexer/*.log and enable logrotate daily.",
    ]
    chatter = []
    for i in range(1, 95):
        chatter.append(
            f"[01:{30 + (i % 29):02d}] @bot-{i % 5}: telemetry tick cluster=us-west-2 node=ip-10-0-{i % 12}-{i % 250} "
            f"cpu={20 + i % 40}% mem={45 + i % 30}% status=nominal ack={1000 + i}"
        )
    payload = "\n".join(notes[:4] + chatter[:45] + notes[4:] + chatter[45:])
    question = (
        'Extract ONLY the real incidents into strict, compact, valid JSON matching: '
        '{"incidents":[{"id":"INC-...","service":"...","severity":"SEV-...","root_cause":"...","fix":"..."}]}. '
        "Return raw JSON only with no markdown fences or commentary."
    )
    return payload, question


def _build_code_sprint_prompt() -> tuple[str, str]:
    snippet = '''# module_a/cache.py
import asyncio
import time

class AsyncTTLCache:
    def __init__(self, ttl: float = 30.0):
        self._store = {}
        self._ttl = ttl
        self._lock = asyncio.Lock()

    async def get_or_set(self, key: str, loader):
        now = time.monotonic()
        if key in self._store:
            val, exp = self._store[key]
            if now < exp:
                return val
        # BUG 1: loader() awaited outside lock -> thundering herd / duplicate loads
        val = await loader()
        async with self._lock:
            self._store[key] = (val, time.monotonic() + self._ttl)
        return val

# module_b/worker.ts
export async function processBatch(items: string[], handler: (x: string) => Promise<void>) {
  const results: Promise<void>[] = [];
  for (const item of items) {
    // BUG 2: unbounded fire-and-forget / unhandled rejection risk if handler throws before Promise.all
    results.push(handler(item));
  }
  await Promise.all(results);
}

# module_c/rate_limiter.py
class TokenBucket:
    def __init__(self, rate: float, capacity: int):
        self.rate = rate
        self.capacity = capacity
        self.tokens = capacity
        self.last = time.time()

    def allow(self) -> bool:
        now = time.time()  # BUG 3: wall-clock time.time() can jump backward on NTP skew -> negative tokens
        self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)
        self.last = now
        if self.tokens >= 1:
            self.tokens -= 1
            return True
        return False
'''
    filler = "\n".join(
        f"# helper_stub_{i}.py: def noop_{i}(x): return x" for i in range(1, 90)
    )
    payload = snippet + "\n" + filler
    question = (
        "Identify the 3 subtle concurrency/timing bugs across module_a, module_b, and module_c. "
        "Give 3 crisp bullet points: file/symbol, bug, and 1-line fix."
    )
    return payload, question


TRIALS_META = [
    {
        "id": "log_triage",
        "title": "Giant Build Log Triage",
        "subtitle": "264-line noisy CI log with 3 buried fatal errors",
        "builder": _build_log_triage_prompt,
        "max_tokens": 640,
        "temperature": 0.1,
    },
    {
        "id": "file_compress",
        "title": "410 KB Real File Compression",
        "subtitle": "36,000-char slice of scratch/sample.txt distilled locally",
        "builder": _build_file_compress_prompt,
        "max_tokens": 384,
        "temperature": 0.2,
    },
    {
        "id": "json_extract",
        "title": "Messy Ops Thread → Strict JSON",
        "subtitle": "Unstructured incident war-room log parsed to schema",
        "builder": _build_json_extract_prompt,
        "max_tokens": 420,
        "temperature": 0.0,
    },
    {
        "id": "code_sprint",
        "title": "Multi-Module Bug Hunt (MTP Sprint)",
        "subtitle": "Python + TypeScript race/timing bug pinpoint",
        "builder": _build_code_sprint_prompt,
        "max_tokens": 384,
        "temperature": 0.1,
    },
]


def _estimate_cost_usd(prompt_tokens: int, completion_tokens: int) -> float:
    return (prompt_tokens / 1_000_000) * FRONTIER_INPUT_PER_M + (
        completion_tokens / 1_000_000
    ) * FRONTIER_OUTPUT_PER_M


def _extract_json_valid(text: str) -> bool:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        return isinstance(parsed, (dict, list))
    except Exception:
        return False


async def _run_single_trial(client: httpx.AsyncClient, meta: dict[str, Any]) -> dict[str, Any]:
    raw_input, question = meta["builder"]()
    system_prompt = (
        "You are a fast, exact local offload processor running on Apple Silicon. "
        "Keep answers ultra-concise and strictly grounded in the provided input."
    )
    user_prompt = f"Task: {question}\n\n---\n{raw_input}"
    payload = {
        "model": OMLX_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": meta["max_tokens"],
        "temperature": meta["temperature"],
        "chat_template_kwargs": {"reasoning_effort": "low"},
    }

    t0 = time.perf_counter()
    resp = await client.post(f"{OMLX_BASE}/v1/chat/completions", json=payload)
    resp.raise_for_status()
    elapsed_s = round(time.perf_counter() - t0, 2)
    data = resp.json()

    choice = (data.get("choices") or [{}])[0]
    finish_reason = choice.get("finish_reason") or "unknown"
    msg = choice.get("message") or {}
    output_text = (msg.get("content") or "").strip()
    if not output_text and msg.get("reasoning_content"):
        output_text = str(msg["reasoning_content"]).strip()

    usage = data.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens") or max(1, len(user_prompt) // 4))
    completion_tokens = int(usage.get("completion_tokens") or max(1, len(output_text) // 4))
    tokens_saved = max(0, prompt_tokens - completion_tokens)
    reduction_pct = round((tokens_saved / prompt_tokens) * 100, 1) if prompt_tokens > 0 else 0.0

    # Pull latest completion + MTP telemetry from oMLX log
    logs = _parse_omlx_logs()
    latest_comp = logs.get("latest_completion") or {}
    latest_mtp = logs.get("latest_mtp") or {}
    tok_per_sec = float(
        latest_comp.get("tok_per_sec")
        or (completion_tokens / elapsed_s if elapsed_s > 0 else 0.0)
    )

    cloud_only_cost = _estimate_cost_usd(prompt_tokens, completion_tokens)
    hybrid_cost = _estimate_cost_usd(completion_tokens, 0)
    cost_saved_usd = max(0.0, cloud_only_cost - hybrid_cost)

    result: dict[str, Any] = {
        "id": meta["id"],
        "title": meta["title"],
        "subtitle": meta["subtitle"],
        "raw_chars": len(raw_input),
        "output_chars": len(output_text),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "tokens_saved": tokens_saved,
        "reduction_pct": reduction_pct,
        "elapsed_s": elapsed_s,
        "tok_per_sec": round(tok_per_sec, 1),
        "mtp_accept_pct": latest_mtp.get("accept_pct"),
        "mtp_tok_per_cycle": latest_mtp.get("tok_per_cycle"),
        "cost_saved_usd": round(cost_saved_usd, 6),
        "finish_reason": finish_reason,
        "output_preview": output_text,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if meta["id"] == "json_extract":
        result["json_valid"] = _extract_json_valid(output_text)
    return result


async def homepage(_request: Request) -> HTMLResponse:
    if INDEX_PATH.is_file():
        return HTMLResponse(INDEX_PATH.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>index.html missing</h1>", status_code=404)


async def get_telemetry(_request: Request) -> JSONResponse:
    health: dict[str, Any] = {"status": "offline"}
    models: list[dict[str, Any]] = []
    async with httpx.AsyncClient(timeout=3.0) as client:
        try:
            r_health = await client.get(f"{OMLX_BASE}/health")
            if r_health.status_code == 200:
                health = r_health.json()
        except Exception as exc:
            health = {"status": "offline", "error": str(exc)}
        try:
            r_models = await client.get(f"{OMLX_BASE}/v1/models")
            if r_models.status_code == 200:
                models = r_models.json().get("data", [])
        except Exception:
            models = []

    pool = health.get("engine_pool") or {}
    mem_bytes = int(pool.get("current_model_memory") or 0)
    loaded = mem_bytes > 0
    resident_gb = round(mem_bytes / (1024 ** 3), 2) if loaded else 0.0
    offloaded_gb = round(max(0.0, FULL_MODEL_GB - resident_gb), 2) if loaded else 0.0
    free_headroom_gb = round(max(0.0, TOTAL_MAC_RAM_GB - resident_gb), 2)

    logs = _parse_omlx_logs()
    persisted = _read_results()
    trials_map: dict[str, Any] = persisted.get("trials", {})
    ordered_trials = [trials_map[m["id"]] for m in TRIALS_META if m["id"] in trials_map]

    total_prompt = sum(t.get("prompt_tokens", 0) for t in ordered_trials)
    total_completion = sum(t.get("completion_tokens", 0) for t in ordered_trials)
    total_saved = sum(t.get("tokens_saved", 0) for t in ordered_trials)
    avg_reduction = round((total_saved / total_prompt) * 100, 1) if total_prompt > 0 else 0.0
    total_cost_saved = round(sum(t.get("cost_saved_usd", 0.0) for t in ordered_trials), 5)

    mtp_vals = [t["mtp_accept_pct"] for t in ordered_trials if t.get("mtp_accept_pct") is not None]
    avg_mtp_accept = round(sum(mtp_vals) / len(mtp_vals), 1) if mtp_vals else (
        logs["latest_mtp"]["accept_pct"] if logs.get("latest_mtp") else None
    )
    tok_s_vals = [t["tok_per_sec"] for t in ordered_trials if t.get("tok_per_sec")]
    avg_tok_s = round(sum(tok_s_vals) / len(tok_s_vals), 1) if tok_s_vals else (
        logs["latest_completion"]["tok_per_sec"] if logs.get("latest_completion") else None
    )
    cyc_vals = [t["mtp_tok_per_cycle"] for t in ordered_trials if t.get("mtp_tok_per_cycle")]
    avg_tok_cycle = round(sum(cyc_vals) / len(cyc_vals), 2) if cyc_vals else (
        logs["latest_mtp"]["tok_per_cycle"] if logs.get("latest_mtp") else None
    )

    # 3-Tier Orchestrator Stack Cost Comparison (25% Planner @ 1.0x + 75% Executor @ 0.25x = 0.4375x)
    planner_share_pct = 25
    executor_share_pct = 75
    orch_multiplier = (planner_share_pct / 100.0) * 1.0 + (executor_share_pct / 100.0) * 0.25
    n_trials = len(ordered_trials)
    avg_prompt = (total_prompt / n_trials) if n_trials else 9867.0
    avg_comp = (total_completion / n_trials) if n_trials else 260.0
    single_frontier_usd = _estimate_cost_usd(int(avg_prompt), int(avg_comp))
    orchestrator_only_usd = single_frontier_usd * orch_multiplier
    full_3tier_usd = _estimate_cost_usd(int(avg_comp), 0) * orch_multiplier
    combined_savings_pct = (
        round((1.0 - (full_3tier_usd / single_frontier_usd)) * 100.0, 1)
        if single_frontier_usd > 0
        else 0.0
    )

    return JSONResponse(
        {
            "omlx": {
                "status": health.get("status", "offline"),
                "model": health.get("default_model") or OMLX_MODEL,
                "pid": health.get("pid"),
                "models": models,
            },
            "orchestrator": {
                "planner_model": ORCHESTRATOR_MODEL,
                "mode": "Plan → Execute (2-Phase)",
                "local_mcp": f"local-llm ({OMLX_MODEL})",
                "planner_share_pct": planner_share_pct,
                "executor_share_pct": executor_share_pct,
                "effective_multiplier": round(orch_multiplier, 4),
                "stack_comparison": {
                    "single_frontier_usd": round(single_frontier_usd, 6),
                    "orchestrator_only_usd": round(orchestrator_only_usd, 6),
                    "full_3tier_usd": round(full_3tier_usd, 6),
                    "monthly_single_usd_at_40": round(single_frontier_usd * 40 * 30, 2),
                    "monthly_orch_only_usd_at_40": round(orchestrator_only_usd * 40 * 30, 2),
                    "monthly_3tier_usd_at_40": round(full_3tier_usd * 40 * 30, 2),
                    "combined_savings_pct": combined_savings_pct,
                },
            },
            "memory": {
                "loaded": loaded,
                "total_ram_gb": TOTAL_MAC_RAM_GB,
                "gpu_wired_limit_gb": GPU_WIRED_LIMIT_GB,
                "full_model_gb": FULL_MODEL_GB,
                "resident_gb": resident_gb,
                "offloaded_ssd_gb": offloaded_gb,
                "free_headroom_gb": free_headroom_gb,
            },
            "summary": {
                "trials_completed": len(ordered_trials),
                "total_prompt_tokens": total_prompt,
                "total_completion_tokens": total_completion,
                "total_tokens_saved": total_saved,
                "avg_reduction_pct": avg_reduction,
                "total_cost_saved_usd": total_cost_saved,
                "avg_tok_per_sec": avg_tok_s,
                "avg_mtp_accept_pct": avg_mtp_accept,
                "avg_tok_per_cycle": avg_tok_cycle,
            },
            "trials": ordered_trials,
            "trials_catalog": [
                {"id": m["id"], "title": m["title"], "subtitle": m["subtitle"]} for m in TRIALS_META
            ],
            "logs": logs,
        }
    )


async def run_trial(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        body = {}
    trial_id = (body.get("trial_id") or "all").strip()
    targets = TRIALS_META if trial_id == "all" else [m for m in TRIALS_META if m["id"] == trial_id]
    if not targets:
        return JSONResponse({"error": f"Unknown trial_id: {trial_id}"}, status_code=400)

    ran: list[dict[str, Any]] = []
    async with _TRIAL_LOCK:
        persisted = _read_results()
        async with httpx.AsyncClient(timeout=180.0) as client:
            for meta in targets:
                try:
                    res = await _run_single_trial(client, meta)
                except Exception as exc:
                    return JSONResponse(
                        {"error": f"Trial '{meta['id']}' failed: {exc}", "completed": ran},
                        status_code=502,
                    )
                persisted["trials"][meta["id"]] = res
                persisted["history"].append(
                    {
                        "id": res["id"],
                        "timestamp": res["timestamp"],
                        "tokens_saved": res["tokens_saved"],
                        "reduction_pct": res["reduction_pct"],
                        "tok_per_sec": res["tok_per_sec"],
                        "mtp_accept_pct": res.get("mtp_accept_pct"),
                    }
                )
                persisted["history"] = persisted["history"][-40:]
                _write_results(persisted)
                ran.append(res)

    return JSONResponse({"status": "ok", "ran": ran})


async def custom_compress(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    raw_text = (body.get("text") or "").strip()
    question = (body.get("question") or "Summarize the key facts, errors, or structure in concise bullets.").strip()
    if not raw_text:
        return JSONResponse({"error": "Provide non-empty 'text' to compress."}, status_code=400)

    user_prompt = f"Task: {question}\n\n---\n{raw_text[:120000]}"
    payload = {
        "model": OMLX_MODEL,
        "messages": [
            {
                "role": "system",
                "content": "You are a concise local offload processor. Extract only what is asked with zero fluff.",
            },
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": 512,
        "temperature": 0.2,
        "chat_template_kwargs": {"reasoning_effort": "low"},
    }

    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=180.0) as client:
            resp = await client.post(f"{OMLX_BASE}/v1/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()
    except Exception as exc:
        return JSONResponse({"error": f"oMLX request failed: {exc}"}, status_code=502)

    elapsed_s = round(time.perf_counter() - t0, 2)
    msg = ((data.get("choices") or [{}])[0]).get("message") or {}
    output_text = (msg.get("content") or msg.get("reasoning_content") or "").strip()
    usage = data.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens") or max(1, len(user_prompt) // 4))
    completion_tokens = int(usage.get("completion_tokens") or max(1, len(output_text) // 4))
    tokens_saved = max(0, prompt_tokens - completion_tokens)
    reduction_pct = round((tokens_saved / prompt_tokens) * 100, 1) if prompt_tokens > 0 else 0.0

    logs = _parse_omlx_logs()
    latest_comp = logs.get("latest_completion") or {}
    latest_mtp = logs.get("latest_mtp") or {}
    tok_per_sec = float(
        latest_comp.get("tok_per_sec")
        or (completion_tokens / elapsed_s if elapsed_s > 0 else 0.0)
    )

    return JSONResponse(
        {
            "output": output_text,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "tokens_saved": tokens_saved,
            "reduction_pct": reduction_pct,
            "elapsed_s": elapsed_s,
            "tok_per_sec": round(tok_per_sec, 1),
            "mtp_accept_pct": latest_mtp.get("accept_pct"),
        }
    )


app = Starlette(
    routes=[
        Route("/", homepage, methods=["GET"]),
        Route("/api/telemetry", get_telemetry, methods=["GET"]),
        Route("/api/run-trial", run_trial, methods=["POST"]),
        Route("/api/custom-compress", custom_compress, methods=["POST"]),
    ]
)

def main() -> None:
    host = os.environ.get("DASHBOARD_HOST", "127.0.0.1")
    port = int(os.environ.get("DASHBOARD_PORT", "8787"))
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
