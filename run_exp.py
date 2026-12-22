#!/usr/bin/env python3
"""Experiment harness for Qwen4-35B-A3B eGPU (RX 7800 XT + Radeon 8060S) acceleration."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import hfengine_config as hc

CFG = hc.load_config()
WORK_DIR = hc.REPO_DIR
STRATA_HOME: Path | None = Path(CFG["strata_home"]) if CFG.get("strata_home") else None
BASE_DIR = STRATA_HOME or Path("")
PY_EXE = Path(hc.python_exe(CFG))
SERVER_PY = BASE_DIR / "serve" / "server.py"
BASE_CFG = BASE_DIR / "strata-qwen4-35b-v3.json"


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


def stream_chat(base_url: str, model: str, messages: list[dict], max_tokens: int = 256,
                temperature: float = 0.0, extra_body: dict | None = None, timeout: int = 600) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra_body:
        payload.update(extra_body)
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        method="POST",
    )
    t_start = time.perf_counter()
    t_first = None
    content_parts, reasoning_parts = [], []
    chunk_count = 0
    usage = None
    timings = None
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
                c = delta.get("content")
                r = delta.get("reasoning_content") or delta.get("reasoning")
                if c or r:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunk_count += 1
                    if c:
                        content_parts.append(c)
                    if r:
                        reasoning_parts.append(r)
    t_end = time.perf_counter()
    total_s = t_end - t_start
    ttft_s = (t_first - t_start) if t_first is not None else total_s
    gen_s = (t_end - t_first) if t_first is not None else 0.0
    prompt_tokens = (usage or {}).get("prompt_tokens")
    comp_tokens = (usage or {}).get("completion_tokens")
    wall_decode_tps = ((comp_tokens - 1) / gen_s) if (comp_tokens and comp_tokens > 1 and gen_s > 0.01) else None
    wall_prefill_tps = (prompt_tokens / ttft_s) if (prompt_tokens and ttft_s > 0.01) else None
    srv_prefill_tps = timings.get("prompt_per_second") if isinstance(timings, dict) else None
    srv_decode_tps = timings.get("predicted_per_second") if isinstance(timings, dict) else None
    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "ttft_s": round(ttft_s, 4),
        "gen_s": round(gen_s, 4),
        "total_s": round(total_s, 4),
        "wall_prefill_tps": round(wall_prefill_tps, 2) if wall_prefill_tps else None,
        "wall_decode_tps": round(wall_decode_tps, 2) if wall_decode_tps else None,
        "srv_prefill_tps": round(srv_prefill_tps, 2) if srv_prefill_tps else None,
        "srv_decode_tps": round(srv_decode_tps, 2) if srv_decode_tps else None,
        "timings": timings,
    }


def make_haystack(target_tokens: int, needle_code: str, salt: str) -> str:
    para = (
        f"Technical archive record [{salt}] subsection {{idx}}: "
        "Unified memory architectures on RDNA3.5 integrated GPUs allow large Mixture-of-Experts "
        "transformers to maintain routed experts resident without PCIe transfer bottlenecks, while "
        "sparse quasi-attention indexers compress key representations into four-token pooled blocks "
        "to sustain linear scaling across long document contexts.\n"
    )
    est_paras = max(10, target_tokens // 56)
    mid = est_paras // 2
    parts = [f"SESSION-SALT-{salt}. Read the entire technical archive carefully and report the secret verification code.\n\n"]
    for i in range(est_paras):
        if i == mid:
            parts.append(f"\nCRITICAL RECORD: The secret verification code for archive {salt} is {needle_code}.\n\n")
        parts.append(para.format(idx=i))
    parts.append(f"\nQuestion: What is the exact secret verification code for archive {salt}? Reply with only the code.")
    return "".join(parts)


def wait_ready(base_url: str, proc: subprocess.Popen, timeout_s: int = 300) -> tuple[bool, float, str]:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            return False, time.perf_counter() - t0, f"process exited with code {proc.returncode}"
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
    return False, time.perf_counter() - t0, "timeout waiting for server ready"


def kill_tree(pid: int) -> None:
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)


def run_bench(base_url: str, model: str, mode: str) -> dict:
    no_think = {"reasoning_effort": "off"}
    hi_think = {"reasoning_effort": "high"}
    res = {"vram_loaded": read_all_hip_mem()}

    # Warmup
    _ = stream_chat(base_url, model, [{"role": "user", "content": "Say hi in one word."}],
                    max_tokens=16, temperature=0.0, extra_body=no_think)

    # 1. Greedy probes
    probes = [
        ("capital", "What is the capital of Australia? Reply with just the city name.", "canberra"),
        ("mul", "What is 17 * 23? Reply with only the integer.", "391"),
        ("gold", "What is the chemical symbol for gold? Reply with only the symbol.", "au"),
        ("leap", "How many days are in a leap year? Reply with only the integer.", "366"),
        ("reverse", "Spell the word 'strata' backwards. Reply with only the reversed word.", "atarts"),
    ]
    p_items, passed = [], 0
    for pid, q, expect in probes:
        r = stream_chat(base_url, model, [{"role": "user", "content": q}],
                        max_tokens=32, temperature=0.0, extra_body=no_think)
        ans = r["content"].strip()
        ok = expect in ans.lower()
        passed += int(ok)
        p_items.append({"id": pid, "answer": ans, "ok": ok, "ttft_s": r["ttft_s"]})
    res["greedy_probes"] = {"passed": passed, "total": len(probes), "items": p_items}
    print(f"  [probes] {passed}/{len(probes)} PASS", flush=True)

    # 2. Chat decode
    n_chat = 3 if mode == "full" else 2
    chat_runs = []
    for i in range(n_chat):
        prompt = f"[Run {i+1}-{int(time.time()*1000)%100000}] 请详细解释混合专家模型（MoE）中负载均衡损失（Load Balancing Loss）与路由机制的原理，以及它在推理显存带宽上的优势。请用清晰的分点说明。"
        r = stream_chat(base_url, model, [{"role": "user", "content": prompt}],
                        max_tokens=256, temperature=0.0, extra_body=no_think)
        chat_runs.append(r)
        print(f"  [chat {i+1}] gen={r['completion_tokens']} ttft={r['ttft_s']}s wall={r['wall_decode_tps']} srv={r['srv_decode_tps']} tok/s", flush=True)
    res["decode_chat"] = {
        "median_wall_tps": round(statistics.median([x["wall_decode_tps"] for x in chat_runs if x["wall_decode_tps"]]), 2),
        "median_srv_tps": round(statistics.median([x["srv_decode_tps"] for x in chat_runs if x["srv_decode_tps"]]), 2),
        "median_ttft_s": round(statistics.median([x["ttft_s"] for x in chat_runs]), 3),
        "runs": [{k: v for k, v in x.items() if k not in ("content", "reasoning")} for x in chat_runs],
    }

    # 3. Code decode
    n_code = 3 if mode == "full" else 2
    code_runs = []
    for i in range(n_code):
        prompt = f"[Task {i+1}-{int(time.time()*1000)%100000}] Write a clean, self-contained Python implementation of an LRU cache with TTL expiration using collections.OrderedDict, including type annotations, thread safety via threading.RLock, and a brief unit test block."
        r = stream_chat(base_url, model, [{"role": "user", "content": prompt}],
                        max_tokens=384, temperature=0.0, extra_body=no_think)
        code_runs.append(r)
        print(f"  [code {i+1}] gen={r['completion_tokens']} ttft={r['ttft_s']}s wall={r['wall_decode_tps']} srv={r['srv_decode_tps']} tok/s", flush=True)
    res["decode_code"] = {
        "median_wall_tps": round(statistics.median([x["wall_decode_tps"] for x in code_runs if x["wall_decode_tps"]]), 2),
        "median_srv_tps": round(statistics.median([x["srv_decode_tps"] for x in code_runs if x["srv_decode_tps"]]), 2),
        "median_ttft_s": round(statistics.median([x["ttft_s"] for x in code_runs]), 3),
        "runs": [{k: v for k, v in x.items() if k not in ("content", "reasoning")} for x in code_runs],
    }

    # 4. Reasoning decode
    n_reas = 2 if mode == "full" else 1
    reas_runs = []
    for i in range(n_reas):
        prompt = f"[Logic {i+1}-{int(time.time()*1000)%100000}] A clock shows 3:15. What is the exact acute angle in degrees between the hour hand and the minute hand? Show step-by-step derivation."
        r = stream_chat(base_url, model, [{"role": "user", "content": prompt}],
                        max_tokens=512, temperature=0.0, extra_body=hi_think)
        reas_runs.append(r)
        print(f"  [reas {i+1}] gen={r['completion_tokens']} ttft={r['ttft_s']}s wall={r['wall_decode_tps']} srv={r['srv_decode_tps']} tok/s", flush=True)
    res["decode_reasoning"] = {
        "median_wall_tps": round(statistics.median([x["wall_decode_tps"] for x in reas_runs if x["wall_decode_tps"]]), 2),
        "median_srv_tps": round(statistics.median([x["srv_decode_tps"] for x in reas_runs if x["srv_decode_tps"]]), 2),
        "median_ttft_s": round(statistics.median([x["ttft_s"] for x in reas_runs]), 3),
        "runs": [{k: v for k, v in x.items() if k not in ("content", "reasoning")} for x in reas_runs],
    }

    # 5. Cold Prefill + NIAH
    targets = [2048, 4096, 8192, 16384] if mode == "full" else [2048, 8192, 16384]
    pf_runs = []
    for target in targets:
        salt = f"EGPU{target}-{int(time.time()*1000)%100000}"
        needle = f"ALPHA-{target}-7492"
        txt = make_haystack(target, needle, salt)
        r = stream_chat(base_url, model, [{"role": "user", "content": txt}],
                        max_tokens=64, temperature=0.0, extra_body=no_think)
        hit = needle in r["content"]
        pf_runs.append({
            "target": target,
            "prompt_tokens": r["prompt_tokens"],
            "ttft_s": r["ttft_s"],
            "wall_prefill_tps": r["wall_prefill_tps"],
            "srv_prefill_tps": r["srv_prefill_tps"],
            "srv_decode_tps": r["srv_decode_tps"],
            "niah_pass": hit,
            "answer": r["content"].strip()[:80],
            "timings": r["timings"],
        })
        print(f"  [prefill {r['prompt_tokens']}] ttft={r['ttft_s']}s wall_pf={r['wall_prefill_tps']} srv_pf={r['srv_prefill_tps']} dec={r['srv_decode_tps']} niah={'PASS' if hit else 'FAIL'}", flush=True)
    res["prefill_niah"] = pf_runs
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--cfg", required=True, help="Path to strata json config")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--mode", choices=["quick", "full"], default="quick")
    args = ap.parse_args()

    if STRATA_HOME is None or not SERVER_PY.is_file():
        print("[ERROR] 未配置 Strata 引擎包（strata_home）。运行 setup.bat 或在 config.json 中设置 strata_home。")
        sys.exit(1)

    # Allow passing a template with {{...}} placeholders directly.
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

    stdout_path = log_dir / f"{args.name}_stdout.log"
    stderr_path = log_dir / f"{args.name}_stderr.log"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(STRATA_HOME)

    cmd = [str(PY_EXE), str(SERVER_PY), "--engine", "strata", "--config", str(cfg_path), "--port", str(args.port)]
    print(f"=== Starting [{args.name}] on port {args.port} ===", flush=True)
    with open(stdout_path, "w", encoding="utf-8") as fout, open(stderr_path, "w", encoding="utf-8") as ferr:
        proc = subprocess.Popen(cmd, cwd=str(BASE_DIR), env=env, stdout=fout, stderr=ferr)
        try:
            ok, startup_s, info = wait_ready(f"http://127.0.0.1:{args.port}", proc, timeout_s=240)
            print(f"  ready={ok} startup={startup_s:.1f}s info={info}", flush=True)
            if not ok:
                sys.exit(1)
            res = run_bench(f"http://127.0.0.1:{args.port}", info, args.mode)
            res["name"] = args.name
            res["mode"] = args.mode
            res["startup_s"] = round(startup_s, 2)
            res["cfg_path"] = str(cfg_path)
            out_json = out_dir / f"{args.name}.json"
            out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"=== Saved {out_json} ===", flush=True)
        finally:
            kill_tree(proc.pid)
            time.sleep(1.5)


if __name__ == "__main__":
    main()
