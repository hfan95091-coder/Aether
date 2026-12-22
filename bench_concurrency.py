#!/usr/bin/env python3
"""Concurrency benchmark for Qwen4-35B-A3B eGPU (8060S + RX 7800 XT) Strata server."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import hfengine_config as hc

CFG = hc.load_config()
WORK_DIR = hc.REPO_DIR
STRATA_HOME: Path | None = Path(CFG["strata_home"]) if CFG.get("strata_home") else None
BASE_DIR = STRATA_HOME or Path("")
PY_EXE = Path(hc.python_exe(CFG))
SERVER_PY = BASE_DIR / "serve" / "server.py"


def _hip_dll() -> str:
    rb = hc.rocm_bin(CFG)
    cands: list[Path] = []
    if rb:
        cands += [rb / "amdhip64_7.dll", rb / "amdhip64.dll"]
    if STRATA_HOME is not None:
        cands.append(STRATA_HOME / "engine" / "amdhip64_7.dll")
    for p in cands:
        if p.is_file():
            return str(p)
    return ""

PROMPTS = [
    "请分点详细解释大语言模型推理中 KV Cache 量化（INT8/FP8）的原理、显存收益以及对长上下文精度的影响。",
    "Write a clean, self-contained Python implementation of a thread-safe Token Bucket rate limiter with async support and brief usage examples.",
    "请解释 PostgreSQL 中 MVCC（多版本并发控制）与 VACUUM 机制的关系，以及高并发写入场景下表膨胀的排查方法。",
    "Explain how GPU pipeline parallelism overlaps micro-batches across two heterogeneous GPUs connected over a high-latency interconnect like USB4/PCIe.",
    "Write a concise C++20 lock-free single-producer single-consumer (SPSC) ring buffer using std::atomic with acquire/release memory ordering.",
    "请用清晰的步骤分析在分布式微服务架构中，熔断器（Circuit Breaker）、限流与重试退避策略如何配合避免雪崩效应。",
    "Compare continuous batching (iteration-level scheduling) versus static batching in LLM serving, focusing on TTFT, ITL, and GPU memory bandwidth utilization.",
    "请详细说明 Linux epoll 的边缘触发（ET）与水平触发（LT）的核心区别，以及在高并发网络服务器中的最佳实践。",
]


def read_all_hip_mem() -> list[dict]:
    dll = _hip_dll()
    out = []
    if not dll:
        return out
    try:
        lib = ctypes.CDLL(dll)
        cnt = ctypes.c_int(0)
        if lib.hipGetDeviceCount(ctypes.byref(cnt)) != 0:
            return out
        for i in range(cnt.value):
            if lib.hipSetDevice(i) != 0:
                continue
            free = ctypes.c_size_t()
            total = ctypes.c_size_t()
            if lib.hipMemGetInfo(ctypes.byref(free), ctypes.byref(total)) == 0:
                out.append({
                    "dev": i,
                    "total_gib": round(total.value / 1024**3, 2),
                    "used_gib": round((total.value - free.value) / 1024**3, 2),
                    "free_gib": round(free.value / 1024**3, 2),
                })
    except OSError:
        pass
    return out


def wait_ready(base_url: str, proc: subprocess.Popen, timeout_s: int = 240) -> tuple[bool, float, str]:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            return False, time.perf_counter() - t0, f"exited code {proc.returncode}"
        try:
            with urllib.request.urlopen(f"{base_url}/v1/models", timeout=5) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    models = data.get("data") or []
                    if models:
                        return True, time.perf_counter() - t0, models[0]["id"]
        except Exception:
            pass
        time.sleep(0.5)
    return False, time.perf_counter() - t0, "timeout"


def kill_tree(pid: int) -> None:
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)


def stream_one(
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    barrier: threading.Barrier | None = None,
    timeout: int = 600,
) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "reasoning_effort": "off",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        method="POST",
    )
    if barrier is not None:
        barrier.wait()
    t_start = time.perf_counter()
    t_first = None
    content_parts: list[str] = []
    usage = None
    timings = None
    err = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    ev = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if ev.get("usage"):
                    usage = ev["usage"]
                if ev.get("timings"):
                    timings = ev["timings"]
                choices = ev.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    c = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")
                    if c:
                        if t_first is None:
                            t_first = time.perf_counter()
                        content_parts.append(c)
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
    t_end = time.perf_counter()
    text = "".join(content_parts)
    e2e_s = t_end - t_start
    ttft_s = (t_first - t_start) if t_first is not None else e2e_s
    gen_s = (t_end - t_first) if t_first is not None else 0.0
    p_tok = (usage or {}).get("prompt_tokens") or 0
    c_tok = (usage or {}).get("completion_tokens") or 0
    req_dec_tps = ((c_tok - 1) / gen_s) if (c_tok > 1 and gen_s > 0.01) else 0.0
    srv_dec_tps = (timings or {}).get("predicted_per_second") if isinstance(timings, dict) else None
    srv_pf_tps = (timings or {}).get("prompt_per_second") if isinstance(timings, dict) else None
    ok = (err is None) and (c_tok >= 32) and (len(text.strip()) >= 30)
    return {
        "ok": ok,
        "error": err,
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "t_start": t_start,
        "t_first": t_first if t_first is not None else t_end,
        "t_end": t_end,
        "ttft_s": round(ttft_s, 3),
        "gen_s": round(gen_s, 3),
        "e2e_s": round(e2e_s, 3),
        "req_dec_tps": round(req_dec_tps, 2),
        "srv_dec_tps": round(srv_dec_tps, 2) if srv_dec_tps else None,
        "srv_pf_tps": round(srv_pf_tps, 2) if srv_pf_tps else None,
        "preview": text.strip()[:60].replace("\n", " "),
    }


def run_wave(base_url: str, model: str, conc: int, max_tokens: int, shared_sys: str | None = None) -> dict:
    barrier = threading.Barrier(conc)
    salt = int(time.time() * 1000) % 100000
    tasks_msgs = []
    for i in range(conc):
        q = f"[C{conc}-R{i+1}-{salt}] {PROMPTS[i % len(PROMPTS)]}"
        msgs = []
        if shared_sys:
            msgs.append({"role": "system", "content": shared_sys})
        msgs.append({"role": "user", "content": q})
        tasks_msgs.append(msgs)

    with ThreadPoolExecutor(max_workers=conc) as ex:
        futs = [ex.submit(stream_one, base_url, model, m, max_tokens, barrier) for m in tasks_msgs]
        items = [f.result() for f in futs]

    ok_items = [x for x in items if x["ok"]]
    t0 = min(x["t_start"] for x in items)
    t_first_min = min(x["t_first"] for x in items)
    t1 = max(x["t_end"] for x in items)
    wall_s = max(t1 - t0, 1e-6)
    pure_gen_s = max(t1 - t_first_min, 1e-6)
    tot_p = sum(x["prompt_tokens"] for x in ok_items)
    tot_c = sum(x["completion_tokens"] for x in ok_items)
    agg_e2e_tps = tot_c / wall_s
    agg_gen_tps = tot_c / pure_gen_s

    ttfts = sorted(x["ttft_s"] for x in ok_items)
    e2es = sorted(x["e2e_s"] for x in ok_items)
    req_tps = [x["req_dec_tps"] for x in ok_items if x["req_dec_tps"] > 0]
    srv_tps = [x["srv_dec_tps"] for x in ok_items if x["srv_dec_tps"]]

    summary = {
        "concurrency": conc,
        "shared_prefix": bool(shared_sys),
        "ok": len(ok_items),
        "total": conc,
        "wall_s": round(wall_s, 3),
        "total_prompt_tokens": tot_p,
        "total_completion_tokens": tot_c,
        "agg_e2e_tps": round(agg_e2e_tps, 2),
        "agg_gen_tps": round(agg_gen_tps, 2),
        "per_req_dec_med_tps": round(statistics.median(req_tps), 2) if req_tps else 0.0,
        "per_req_dec_min_tps": round(min(req_tps), 2) if req_tps else 0.0,
        "srv_dec_med_tps": round(statistics.median(srv_tps), 2) if srv_tps else None,
        "ttft_med_s": round(statistics.median(ttfts), 3) if ttfts else None,
        "ttft_max_s": round(max(ttfts), 3) if ttfts else None,
        "e2e_med_s": round(statistics.median(e2es), 3) if e2es else None,
        "e2e_max_s": round(max(e2es), 3) if e2es else None,
        "vram_after": read_all_hip_mem(),
        "requests": [
            {k: v for k, v in x.items() if k not in ("t_start", "t_first", "t_end")}
            for x in items
        ],
    }
    tag = f"C={conc}" + (" (shared-sys)" if shared_sys else "")
    print(
        f"  [{tag:16s}] ok={summary['ok']}/{conc} | wall={summary['wall_s']:5.2f}s | "
        f"agg_e2e={summary['agg_e2e_tps']:6.2f} agg_gen={summary['agg_gen_tps']:6.2f} tok/s | "
        f"per_req_med={summary['per_req_dec_med_tps']:5.2f} min={summary['per_req_dec_min_tps']:5.2f} tok/s | "
        f"TTFT med={summary['ttft_med_s']}s max={summary['ttft_max_s']}s",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--levels", default="1,2,4,8")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--extra-parallel", type=int, default=0, help="Pass --parallel N to server.py")
    args = ap.parse_args()

    if STRATA_HOME is None or not SERVER_PY.is_file():
        print("[ERROR] 未配置 Strata 引擎包（strata_home）。运行 setup.bat 或在 config.json 中设置 strata_home。")
        sys.exit(1)
    cfg_path = Path(args.cfg)
    try:
        if "{{" in cfg_path.read_text(encoding="utf-8"):
            cfg_path = hc.materialize_strata_config(cfg_path, CFG)
    except OSError:
        pass

    out_dir = hc.RESULTS_DIR
    log_dir = hc.LOG_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    stdout_path = log_dir / f"conc_{args.name}_stdout.log"
    stderr_path = log_dir / f"conc_{args.name}_stderr.log"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(STRATA_HOME)

    cmd = [str(PY_EXE), str(SERVER_PY), "--engine", "strata", "--config", str(cfg_path), "--port", str(args.port)]
    if args.extra_parallel > 1:
        cmd += ["--parallel", str(args.extra_parallel)]

    print(f"=== Concurrency Bench [{args.name}] port={args.port} ===", flush=True)
    with open(stdout_path, "w", encoding="utf-8") as fout, open(stderr_path, "w", encoding="utf-8") as ferr:
        proc = subprocess.Popen(cmd, cwd=str(BASE_DIR), env=env, stdout=fout, stderr=ferr)
        try:
            ok, startup_s, info = wait_ready(f"http://127.0.0.1:{args.port}", proc, timeout_s=240)
            vram0 = read_all_hip_mem()
            print(f"  ready={ok} startup={startup_s:.1f}s model={info} vram={vram0}", flush=True)
            if not ok:
                sys.exit(1)

            base_url = f"http://127.0.0.1:{args.port}"
            # Warmup
            _ = stream_one(base_url, info, [{"role": "user", "content": "Reply OK."}], 16)

            levels = [int(x.strip()) for x in args.levels.split(",") if x.strip()]
            waves = []
            for c in levels:
                waves.append(run_wave(base_url, info, c, args.max_tokens, shared_sys=None))

            # Realistic coding-agent shared system prompt (~1.2K tokens) with C=4 concurrent requests
            shared_sys = (
                "You are a senior systems performance engineer helping optimize GPU inference workloads. "
                "Follow strict engineering precision, avoid fluff, and provide actionable technical points.\n\n"
                + ("Reference context paragraph: Heterogeneous dual-GPU pipeline parallelism pairs an integrated "
                   "RDNA3.5 UMA GPU with an external RDNA3 discrete GPU over USB4. By partitioning layers across "
                   "devices and keeping routed MoE experts resident in VRAM, activation handoff shrinks to ~160 KB "
                   "per verify window while maximizing combined memory bandwidth and KV capacity.\n") * 22
            )
            waves.append(run_wave(base_url, info, 4, args.max_tokens, shared_sys=shared_sys))

            res = {
                "name": args.name,
                "cfg": str(cfg_path),
                "startup_s": round(startup_s, 2),
                "vram_loaded": vram0,
                "max_tokens": args.max_tokens,
                "waves": waves,
            }
            out_json = out_dir / f"conc_{args.name}.json"
            out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"=== Saved {out_json} ===", flush=True)
        finally:
            kill_tree(proc.pid)
            time.sleep(2.0)


if __name__ == "__main__":
    main()
