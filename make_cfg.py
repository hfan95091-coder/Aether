#!/usr/bin/env python3
"""Generate clean Strata experiment configs in runtime/configs/."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import hfengine_config as hc

CFG = hc.load_config()
BASE_DIR = Path(CFG["strata_home"]) if CFG.get("strata_home") else None
CFG_DIR = hc.RUNTIME_DIR / "configs"
LOG_DIR = hc.LOG_DIR


def make_cfg(
    name: str,
    *,
    gpus: list[int],
    layer_split: str | None = None,
    gpu_order: str | None = "as_given",
    expert_cache: str = "auto",
    prefill: int = 8192,
    kv: str = "int8",
    kv_resident: int = 65536,
    max_context: int = 262144,
    pipeline_windows: int | None = None,
    trim_stage_weights: bool = True,
    vram_reserve_mib: int | None = None,
    vram_reserve_later_mib: int | None = None,
    no_prefill_borrow: bool = False,
    resident_budget_gib: int = 4,
    spec: int = 4,
    spec_min_p: float = 0.35,
    lookup_chain: int = 3,
    extra_args: list[str] | None = None,
    env_overrides: dict[str, str | None] | None = None,
    include_vision: bool = True,
    prompt_cache_tail: bool = False,
) -> Path:
    if BASE_DIR is None or not (BASE_DIR / "strata-qwen4-35b-v3.json").is_file():
        print("[ERROR] 未配置 Strata 引擎包（strata_home）。运行 setup.bat 后重试。")
        sys.exit(1)
    if not CFG.get("shard2"):
        print("[ERROR] 未配置模型分片 2（shard2）。运行 setup.bat 后重试。")
        sys.exit(1)
    base_cfg = json.loads((BASE_DIR / "strata-qwen4-35b-v3.json").read_text(encoding="utf-8"))
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    cfg = json.loads(json.dumps(base_cfg))
    cfg["version"] = f"egpu-{name}"
    cfg["gpu"] = gpus
    if layer_split is not None:
        cfg["layer_split"] = layer_split
    else:
        cfg.pop("layer_split", None)
    if gpu_order is not None:
        cfg["gpu_order"] = gpu_order
    cfg["log"] = str((LOG_DIR / f"{name}_engine.log").resolve()).replace("\\", "/")
    cfg["port"] = 8091
    if not include_vision:
        cfg.pop("vision", None)

    args = [
        "--pack", "Strata-data/packs/qwen4-35b-ud-q4_k_m",
        "--native", "Strata-data/trunk/qwen4-35b-a3b-ud-q4_k_m-trunk40.gguf",
        "--native-dense-gguf", "Strata-data/trunk/qwen4-35b-a3b-ud-q4_k_m-trunk40.gguf",
        "--ple-gguf", CFG["shard2"],
        "--expert-profile", "data/expert-profile-qwen4-35b.bin",
        "--expert-cache", str(expert_cache),
        "--prefill", str(prefill),
    ]
    if no_prefill_borrow:
        args.append("--no-prefill-borrow")
    args += [
        "--spec", str(spec),
        "--spec-min-p", str(spec_min_p),
        "--lookup-chain", str(lookup_chain),
        "--mtp", "Strata-data/mtp/rt",
        "--mtp-hnorm", "stream",
        "--mtp-draft-vocab", "data/draft_vocab_zh57k.bin",
        "--mtp-window", "8192",
        "--max-context", str(max_context),
        "--kv", kv,
        "--kv-resident", str(kv_resident),
        "--resident-budget-gib", str(resident_budget_gib),
        "--conversation-cache-mib", "8192",
        "--conversation-cache-slots", "4",
        "--ple-io", "ram",
    ]
    if prompt_cache_tail:
        args.append("--prompt-cache-tail")
    if include_vision:
        args.append("--vision")
    if len(gpus) > 1 and trim_stage_weights:
        args.append("--trim-stage-weights")
    if pipeline_windows is not None:
        args += ["--pipeline-windows", str(pipeline_windows)]
    if vram_reserve_mib is not None:
        args += ["--vram-reserve-mib", str(vram_reserve_mib)]
    if vram_reserve_later_mib is not None:
        args += ["--vram-reserve-later-mib", str(vram_reserve_later_mib)]
    if extra_args:
        args += extra_args
    cfg["args"] = args

    env = dict(cfg.get("env") or {})
    if env_overrides:
        for k, v in env_overrides.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = str(v)
    cfg["env"] = env

    out = CFG_DIR / f"{name}.json"
    out.write_text(json.dumps(cfg, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


if __name__ == "__main__":
    make_cfg(
        "exp00_baseline_8060s",
        gpus=[0],
        expert_cache="10240",
        prefill=16384,
        kv_resident=262144,
        no_prefill_borrow=True,
        prompt_cache_tail=True,
        trim_stage_weights=False,
    )
    make_cfg(
        "exp01_split18_serial",
        gpus=[0, 1],
        layer_split="18",
        expert_cache="auto",
        prefill=8192,
        kv_resident=65536,
        pipeline_windows=0,
        vram_reserve_mib=1024,
        vram_reserve_later_mib=384,
        env_overrides={
            "STRATA_WDDM_BUDGET": "0",
            "STRATA_STAGE_TRIM": "1",
            "STRATA_SPLIT_OWN": "1",
            "STRATA_SPLIT_MTP_BATCH": "1",
        },
    )
    print("Generated exp00_baseline_8060s and exp01_split18_serial")
