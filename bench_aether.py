#!/usr/bin/env python3
"""Exact head-to-head shootout harness for Aether-Hetero using run_exp.py's identical run_bench(mode='full')."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_exp  # noqa: E402
import hfengine_config as hc  # noqa: E402

CFG = hc.load_config()
WORK_DIR = hc.REPO_DIR
AETHER_EXE = hc.aether_exe(CFG)
PORT = 8091
BASE_URL = f"http://127.0.0.1:{PORT}"


def smoke_extra(base_url: str, model: str) -> dict:
    """Verify non-streaming, temperature>0 sampling, Chinese UTF-8 streaming, and multi-turn prefix reuse."""
    out = {}
    # 1. Non-streaming JSON + Chinese UTF-8
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "用一句话说明什么是双显卡流水线并行。"}],
        "max_tokens": 64,
        "temperature": 0.6,
        "top_p": 0.9,
        "stream": False,
        "reasoning_effort": "off",
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        j = json.loads(resp.read().decode("utf-8"))
    msg = j["choices"][0]["message"]["content"]
    out["non_stream_temp06"] = {
        "ok": len(msg.strip()) > 5 and "\ufffd" not in msg,
        "len": len(msg),
        "sample": msg[:60],
        "timings": j.get("timings"),
    }

    # 2. Multi-turn prefix reuse check
    m1 = [{"role": "user", "content": "记住代号：OMEGA-42。只回复“已记住”。"}]
    r1 = run_exp.stream_chat(base_url, model, m1, max_tokens=24, temperature=0.0, extra_body={"reasoning_effort": "off"})
    m2 = m1 + [
        {"role": "assistant", "content": r1["content"]},
        {"role": "user", "content": "刚才让你记住的代号是什么？只回复代号。"},
    ]
    r2 = run_exp.stream_chat(base_url, model, m2, max_tokens=24, temperature=0.0, extra_body={"reasoning_effort": "off"})
    cache_n = (r2.get("timings") or {}).get("cache_n", 0)
    out["multi_turn_reuse"] = {
        "turn1": r1["content"].strip(),
        "turn2": r2["content"].strip(),
        "recall_ok": "OMEGA-42" in r2["content"],
        "cache_n": cache_n,
        "prompt_tokens_t2": r2["prompt_tokens"],
        "ttft_t2_s": r2["ttft_s"],
    }
    return out


def main() -> None:
    if not AETHER_EXE.is_file():
        print(f"[ERROR] 未找到 Aether 引擎: {AETHER_EXE}（运行 setup.bat 下载或 aether\\build.bat 编译）")
        sys.exit(1)
    if not CFG.get("shard1") or not Path(CFG["shard1"]).is_file():
        print("[ERROR] 未找到模型分片，请先运行 setup.bat 配置模型目录。")
        sys.exit(1)
    out_dir = hc.RESULTS_DIR
    log_dir = hc.LOG_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    stdout_path = log_dir / "final_aether_egpu_128k_k18_stdout.log"
    stderr_path = log_dir / "final_aether_egpu_128k_k18_stderr.log"

    env = hc.aether_env(CFG)

    cmd = [
        str(AETHER_EXE),
        "--serve",
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--split", "18",
        "--ctx", "131072",
        "--model", hc.MODEL_ID,
        "--shard1", CFG["shard1"],
        "--shard2", CFG["shard2"],
    ]
    print("=== Starting Aether-Hetero HTTP Server on port 8091 ===", flush=True)
    with open(stdout_path, "w", encoding="utf-8") as fout, open(stderr_path, "w", encoding="utf-8") as ferr:
        proc = subprocess.Popen(cmd, cwd=str(WORK_DIR), env=env, stdout=fout, stderr=ferr)
        try:
            ok, startup_s, model_id = run_exp.wait_ready(BASE_URL, proc, timeout_s=180)
            print(f"  ready={ok} startup={startup_s:.2f}s model={model_id}", flush=True)
            if not ok:
                sys.exit(1)

            res = run_exp.run_bench(BASE_URL, model_id, "full")
            res["name"] = "final_aether_egpu_128k_k18"
            res["mode"] = "full"
            res["startup_s"] = round(startup_s, 2)
            res["engine"] = "aether-hetero (clean-room C++/HIP, zero Strata)"
            res["extra_smoke"] = smoke_extra(BASE_URL, model_id)
            print(f"  [extra] non_stream_temp06={res['extra_smoke']['non_stream_temp06']['ok']} "
                  f"multi_turn_recall={res['extra_smoke']['multi_turn_reuse']['recall_ok']} "
                  f"cache_n={res['extra_smoke']['multi_turn_reuse']['cache_n']}", flush=True)

            out_json = out_dir / "final_aether_egpu_128k_k18.json"
            out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"=== Saved {out_json} ===", flush=True)
        finally:
            run_exp.kill_tree(proc.pid)
            time.sleep(1.5)


if __name__ == "__main__":
    main()
