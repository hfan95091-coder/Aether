#!/usr/bin/env python3
"""Summarize all concurrency benchmark JSONs and exact CUDA1 VRAM headroom from Strata logs."""
from __future__ import annotations

import json
import re
from pathlib import Path

import hfengine_config as hc

WORK = hc.REPO_DIR
RES = hc.RESULTS_DIR
LOGS = hc.LOG_DIR


def parse_log_meta(name: str) -> dict:
    # Map conc result name to engine log filename
    candidates = [
        LOGS / f"{name}.log",
        LOGS / "strata-qwen4-35b-egpu-128k.log" if "128k_serial" in name else LOGS / f"{name}.log",
        LOGS / "strata-qwen4-35b-egpu-batch8-32k.log" if "batch8_groups2_32k" in name else LOGS / f"{name}.log",
    ]
    log_path = next((p for p in candidates if p.exists()), None)
    meta = {"cuda1_free_mib": None, "experts_resident": None, "batch_info": None}
    if not log_path:
        return meta
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    m1 = re.findall(r"CUDA1:\s+(\d+)\s+MiB of VRAM free with everything loaded", txt)
    if m1:
        meta["cuda1_free_mib"] = int(m1[-1])
    m2 = re.findall(r"token graph hit path:\s+(\d+)\s+resident experts", txt)
    if m2:
        meta["experts_resident"] = int(m2[-1])
    m3 = re.findall(r"batch windows of up to (\d+) sequences", txt)
    if m3:
        meta["batch_info"] = f"batch={m3[-1]}"
    return meta


def main() -> None:
    files = sorted(RES.glob("conc_*.json"))
    for p in files:
        d = json.loads(p.read_text(encoding="utf-8"))
        name = d["name"]
        meta = parse_log_meta(name)
        print(f"\n=== {name} (startup={d['startup_s']}s, CUDA1_free={meta['cuda1_free_mib']} MiB, experts={meta['experts_resident']}) ===")
        for w in d["waves"]:
            tag = f"C={w['concurrency']}" + ("+sys" if w.get("shared_prefix") else "")
            print(
                f"  {tag:8s} | ok={w['ok']}/{w['total']} | wall={w['wall_s']:5.2f}s | "
                f"agg_e2e={w['agg_e2e_tps']:6.2f} agg_gen={w['agg_gen_tps']:6.2f} tok/s | "
                f"per_req={w['per_req_dec_med_tps']:5.2f} (min {w['per_req_dec_min_tps']:5.2f}) | "
                f"TTFT med={w['ttft_med_s']}s max={w['ttft_max_s']}s"
            )


if __name__ == "__main__":
    main()
