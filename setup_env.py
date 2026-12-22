#!/usr/bin/env python3
"""Interactive setup wizard / environment checker for HFengine-eGPU.

Usage:
  setup.bat                 # interactive wizard (auto-detects paths, asks to confirm)
  python setup_env.py --auto    # accept all auto-detected paths, no questions
  python setup_env.py --check   # validate current config.json and exit 0/1
  python setup_env.py --show    # print the effective configuration
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

import hfengine_config as hc

RELEASE_URL = "https://github.com/hfan95091-coder/HFengine-eGPU/releases/latest/download/aether.exe"
BAR = "=" * 78


def _ask(label: str, default: str, allow_empty: bool = False) -> str:
    hint = f" [{default}]" if default else (" [留空跳过]" if allow_empty else "")
    while True:
        raw = input(f"  {label}{hint}: ").strip().strip('"')
        val = raw if raw else default
        if val or allow_empty:
            return val
        print("    不能为空，请重新输入（或输入 skip 跳过）。")


def _download_aether(cfg: dict) -> bool:
    dest = hc.aether_exe(cfg)
    if dest.is_file():
        print(f"  [ok] Aether 引擎已存在: {dest}")
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".download")
    print(f"  正在下载预编译引擎: {RELEASE_URL}")
    try:
        req = urllib.request.Request(RELEASE_URL, headers={"User-Agent": "hfengine-setup"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as f:
            shutil.copyfileobj(resp, f)
        if tmp.stat().st_size < 500_000:
            raise ValueError("downloaded file too small")
        tmp.replace(dest)
        print(f"  [ok] 已下载: {dest} ({dest.stat().st_size / 1024 / 1024:.1f} MiB)")
        return True
    except (urllib.error.URLError, OSError, ValueError) as exc:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        print(f"  [warn] 自动下载失败: {exc}")
        print("         可稍后手动下载 Release 中的 aether.exe 放到 aether/build/，")
        print("         或安装 ROCm + MSVC 后运行 aether\\build.bat 自行编译。")
        return False


def wizard(auto: bool, download: bool) -> int:
    print(BAR)
    print("  HFengine-eGPU 环境初始化（Qwen4-35B-A3B / Radeon 8060S + RX 7800 XT）")
    print(BAR)
    cfg = hc.detect_config()
    print("已自动探测到以下路径（可直接回车接受，或输入新路径）：\n")

    if auto:
        print(json.dumps(cfg, indent=2, ensure_ascii=False))
    else:
        cfg["model_dir"] = _ask("模型目录 (包含 *-00001-of-00002.gguf)", cfg["model_dir"])
        md = Path(cfg["model_dir"]) if cfg["model_dir"] else None
        default_shard1 = str(md / hc.SHARD1_NAME) if md else ""
        default_shard2 = str(md / hc.SHARD2_NAME) if md else ""
        cfg["shard1"] = _ask("GGUF 分片 1", default_shard1)
        cfg["shard2"] = _ask("GGUF 分片 2", default_shard2)
        cfg["mmproj"] = _ask("mmproj 视觉投影（可留空）", cfg.get("mmproj", ""), allow_empty=True)
        cfg["rocm_home"] = _ask("ROCm / HIP SDK 根目录（Aether 需要，可留空）", cfg.get("rocm_home", ""), allow_empty=True)
        cfg["strata_home"] = _ask("Strata 引擎包目录（可选，可留空）", cfg.get("strata_home", ""), allow_empty=True)
        cfg["python_exe"] = _ask("Python 解释器", cfg.get("python_exe", "") or sys.executable)
        cfg["aether_exe"] = _ask("aether.exe 路径（留空=默认 aether/build/aether.exe）", cfg.get("aether_exe", ""), allow_empty=True)

    for key in ("model_dir", "shard1", "shard2", "mmproj", "rocm_home", "strata_home", "python_exe", "aether_exe"):
        if cfg.get(key) in ("skip", "none", "NONE"):
            cfg[key] = ""

    hc.save_config(cfg)
    print(f"\n[ok] 配置已写入: {hc.CONFIG_PATH}\n")

    if download:
        print("检查 Aether 引擎...")
        _download_aether(cfg)

    print("环境校验：")
    ok = True
    for level, key, msg in hc.validate(cfg):
        mark = {"ok": "[ OK ]", "warn": "[WARN]", "error": "[FAIL]"}[level]
        print(f"  {mark} {msg}")
        if level == "error":
            ok = False
    print()
    if ok:
        print("基础环境就绪。接下来：")
        print("  - 双击 START-EGPU-TUI.bat 打开交互式控制台（推荐）")
        print("  - 或运行 RUN-AETHER-QWEN4-35B-EGPU.bat 直接启动 Aether-Hetero API")
        print("  - 运行 python setup_env.py --check 可随时复查环境")
    else:
        print("存在必需项缺失（见上方 [FAIL]）。请检查模型分片路径后重新运行 setup.bat。")
    return 0 if ok else 1


def check() -> int:
    cfg = hc.load_config()
    print(f"配置文件: {hc.CONFIG_PATH} ({'存在' if hc.CONFIG_PATH.is_file() else '不存在，使用自动探测'})")
    ok = True
    for level, key, msg in hc.validate(cfg):
        mark = {"ok": "[ OK ]", "warn": "[WARN]", "error": "[FAIL]"}[level]
        print(f"  {mark} {msg}")
        if level == "error":
            ok = False
    aether_ready = hc.aether_exe(cfg).is_file() and bool(cfg.get("rocm_home"))
    strata_ready = bool(cfg.get("strata_home")) and hc._strata_ok(Path(cfg["strata_home"]))
    print(f"\n可用模式: Aether-Hetero={'可用' if aether_ready else '不可用（缺引擎或 ROCm）'} | "
          f"Strata={'可用' if strata_ready else '不可用（未配置 STRATA_HOME）'}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="HFengine-eGPU setup / check")
    ap.add_argument("--auto", action="store_true", help="非交互，直接采用自动探测结果")
    ap.add_argument("--check", action="store_true", help="校验当前环境")
    ap.add_argument("--show", action="store_true", help="打印生效配置")
    ap.add_argument("--no-download", action="store_true", help="缺少 aether.exe 时不自动下载")
    args = ap.parse_args()

    if args.show:
        print(json.dumps(hc.load_config(), indent=2, ensure_ascii=False))
        return 0
    if args.check:
        return check()
    return wizard(auto=args.auto, download=not args.no_download)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n已取消。")
        sys.exit(130)
