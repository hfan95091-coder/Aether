#!/usr/bin/env python3
"""K-sweep for Aether-Hetero: for each layer split K, measure server-path decode
throughput (greedy + sampling) and the real VRAM footprint printed by the engine.

Usage: python sweep_k.py [K1 K2 ...]
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_exp  # noqa: E402
import hfengine_config as hc  # noqa: E402

CFG = hc.load_config()
WORK = hc.REPO_DIR
_PROF = WORK / "aether" / "build" / "aether_prof.exe"
EXE = _PROF if _PROF.is_file() else hc.aether_exe(CFG)
LOGD = hc.LOG_DIR / "sweep"
PORT = 8093
BASE = f"http://127.0.0.1:{PORT}"
MODEL = hc.MODEL_ID

VRAM_RE = re.compile(r"\[Aether\] GPU (\d) VRAM: used ([\d.]+) GiB / ([\d.]+) GiB \(free ([\d.]+) GiB\)")

QS_GREEDY = "Write a clean, self-contained Python implementation of an LRU cache with TTL expiration using collections.OrderedDict, including unit tests."
QS_SAMPLE = "请用清晰的要点解释为什么外部显卡通过 USB4 连接时，流水线并行比张量并行更适合大语言模型推理。"


def run_one(k: int) -> dict:
    LOGD.mkdir(parents=True, exist_ok=True)
    out_p = LOGD / f"k{k:02d}_stdout.log"
    err_p = LOGD / f"k{k:02d}_stderr.log"

    env = hc.aether_env(CFG)
    env["AETHER_PROF"] = "1"

    cmd = [str(EXE), "--serve", "--host", "127.0.0.1", "--port", str(PORT),
           "--split", str(k), "--ctx", "131072", "--model", MODEL,
           "--shard1", CFG.get("shard1", ""), "--shard2", CFG.get("shard2", "")]

    rec: dict = {"k": k}
    t0 = time.time()
    with open(out_p, "w", encoding="utf-8") as fo, open(err_p, "w", encoding="utf-8") as fe:
        proc = subprocess.Popen(cmd, cwd=str(WORK), env=env, stdout=fo, stderr=fe)
        try:
            ok, startup_s, mid = run_exp.wait_ready(BASE, proc, timeout_s=240)
            if not ok:
                rec["status"] = "NOT_READY"
                return rec
            rec["startup_s"] = round(startup_s, 2)
            time.sleep(1.0)

            txt = out_p.read_text(encoding="utf-8", errors="replace")
            for m in VRAM_RE.finditer(txt):
                d = int(m.group(1))
                rec[f"gpu{d}_used"] = float(m.group(2))
                rec[f"gpu{d}_total"] = float(m.group(3))
                rec[f"gpu{d}_free"] = float(m.group(4))

            # warmup
            run_exp.stream_chat(BASE, mid, [{"role": "user", "content": "Say hi."}],
                                max_tokens=8, temperature=0.0, extra_body={"reasoning_effort": "off"})

            g = run_exp.stream_chat(BASE, mid, [{"role": "user", "content": QS_GREEDY}],
                                    max_tokens=256, temperature=0.0,
                                    extra_body={"reasoning_effort": "off"})
            rec["greedy_tps"] = round(g["timings"]["predicted_per_second"], 2)
            rec["greedy_ttft"] = round(g["ttft_s"], 3)

            s = run_exp.stream_chat(BASE, mid, [{"role": "user", "content": QS_SAMPLE}],
                                    max_tokens=256, temperature=0.7,
                                    extra_body={"reasoning_effort": "off", "top_p": 0.95})
            rec["sample_tps"] = round(s["timings"]["predicted_per_second"], 2)
            rec["sample_ttft"] = round(s["ttft_s"], 3)

            # Pull the [PROF ...] breakdown lines emitted by the instrumented build
            txt2 = out_p.read_text(encoding="utf-8", errors="replace")
            rec["prof"] = [ln.strip() for ln in txt2.splitlines() if ln.startswith("[PROF")]
            rec["status"] = "OK"
        except Exception as e:  # noqa: BLE001
            rec["status"] = f"ERR:{type(e).__name__}:{str(e)[:120]}"
        finally:
            try:
                run_exp.kill_tree(proc.pid)
            except Exception:  # noqa: BLE001
                pass
            time.sleep(2.0)

    rec["wall_s"] = round(time.time() - t0, 1)
    err = err_p.read_text(encoding="utf-8", errors="replace").strip()
    if rec["status"] != "OK" and err:
        rec["stderr_tail"] = err[-400:]
    return rec


def main() -> None:
    ks = [int(x) for x in sys.argv[1:]] or [16, 17, 18, 19, 20, 21, 22]
    results = []
    print(f"{'K':>3} {'status':<10} {'greedy':>7} {'sample':>7} {'g1_used':>8} {'g1_free':>8} {'start':>6}")
    print("-" * 62)
    for k in ks:
        r = run_one(k)
        results.append(r)
        print(f"{r['k']:>3} {r.get('status','?'):<10} "
              f"{r.get('greedy_tps', 0):>7.1f} {r.get('sample_tps', 0):>7.1f} "
              f"{r.get('gpu1_used', 0):>8.2f} {r.get('gpu1_free', 0):>8.2f} "
              f"{r.get('startup_s', 0):>6.1f}", flush=True)
        hc.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (hc.RESULTS_DIR / "sweep_k.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSaved -> results/sweep_k.json")


if __name__ == "__main__":
    main()
