#!/usr/bin/env python3
"""Portable command-line launcher for HFengine-eGPU (no hardcoded drive letters).

Examples:
  python launch.py aether                              # Aether-Hetero, 128K, K=18, port 8080
  python launch.py aether --slots 4 --ctx 262144 --split auto --kv-placement gpu
  python launch.py strata 128k                         # Strata single-user 128K preset
  python launch.py strata batch8-32k --web             # Strata 8-way + web monitor
  python launch.py list                                # list presets and availability
  python launch.py aether --dry-run                    # print resolved command only
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

import hfengine_config as hc

STRATA_PRESET_NAMES = [
    "128k", "256k", "512k", "1m",
    "batch4-64k", "batch4-128k", "batch4-256k",
    "batch8-32k", "batch8-64k", "batch8-128k",
]


def _port_listening(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.25)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _strata_ready(cfg: dict) -> tuple[bool, str]:
    sh = cfg.get("strata_home", "")
    if not sh:
        return False, "未配置 Strata 引擎包目录（在 config.json 设置 strata_home，或重新运行 setup.bat）"
    if not (Path(sh) / "serve" / "server.py").is_file():
        return False, f"Strata 引擎包无效（缺少 serve/server.py）: {sh}"
    return True, ""


def _aether_ready(cfg: dict) -> tuple[bool, str]:
    exe = hc.aether_exe(cfg)
    if not exe.is_file():
        return False, f"未找到 Aether 引擎: {exe}（运行 setup.bat 下载或 aether\\build.bat 编译）"
    if not cfg.get("shard1") or not Path(cfg["shard1"]).is_file():
        return False, f"未找到模型分片 1: {cfg.get('shard1') or '(未配置)'}（运行 setup.bat）"
    if not cfg.get("shard2") or not Path(cfg["shard2"]).is_file():
        return False, f"未找到模型分片 2: {cfg.get('shard2') or '(未配置)'}（运行 setup.bat）"
    return True, ""


def _wait_process(cmd: list[str], env: dict, cwd: str) -> int:
    proc = subprocess.Popen(cmd, cwd=cwd, env=env)
    try:
        return proc.wait()
    except KeyboardInterrupt:
        print("\n[i] 正在停止服务...")
        try:
            proc.terminate()
            proc.wait(timeout=8)
        except Exception:
            proc.kill()
        return 0


def run_aether(args, extra: list[str]) -> int:
    cfg = hc.load_config()
    ok, msg = _aether_ready(cfg)
    if not ok and not args.dry_run:
        print(f"[ERROR] {msg}")
        return 1
    cmd = [
        str(hc.aether_exe(cfg)), "--serve",
        "--host", args.host,
        "--port", str(args.port),
        "--slots", str(args.slots),
        "--split", str(args.split),
        "--ctx", str(args.ctx),
        "--kv-placement", str(args.kv_placement),
        "--model", hc.MODEL_ID,
        "--shard1", cfg["shard1"],
        "--shard2", cfg["shard2"],
    ] + extra
    if args.single:
        cmd.append("--single")
    env = hc.aether_env(cfg)
    if args.dry_run:
        print("cwd:", hc.REPO_DIR)
        print("cmd:", subprocess.list2cmdline(cmd))
        print("PATH prefix:", env["PATH"].split(os.pathsep)[0])
        return 0
    print("=" * 74)
    print(f"  Aether-Hetero | {args.slots} slot(s) | ctx={args.ctx} | split={args.split} | kv={args.kv_placement}")
    print(f"  API : http://{args.host}:{args.port}/v1/chat/completions")
    print(f"  Model: {cfg['shard1']}")
    print("=" * 74)
    return _wait_process(cmd, env, str(hc.REPO_DIR))


def run_strata(args) -> int:
    cfg = hc.load_config()
    ok, msg = _strata_ready(cfg)
    if not ok:
        print(f"[ERROR] {msg}")
        return 1
    name = args.preset
    tpl = hc.template_path(f"strata-qwen4-35b-egpu-{name}.json" if not name.endswith(".json") else name)
    port = args.port or cfg.get("port", 8080)
    cfg_path = hc.materialize_strata_config(tpl, cfg, overrides={"port": port})
    py = hc.python_exe(cfg)
    server_py = Path(cfg["strata_home"]) / "serve" / "server.py"
    cmd = [py, str(server_py), "--engine", "strata", "--config", str(cfg_path), "--port", str(port)]
    if args.web:
        cmd += ["--api-monitor", "--open"]
    env = dict(os.environ)
    env["PYTHONPATH"] = cfg["strata_home"]
    if args.dry_run:
        print("cwd:", cfg["strata_home"])
        print("cmd:", subprocess.list2cmdline(cmd))
        print("rendered config:", cfg_path)
        return 0
    if _port_listening(port):
        print(f"[i] 端口 {port} 已有服务在运行: http://127.0.0.1:{port}/")
        if args.web:
            webbrowser.open(f"http://127.0.0.1:{port}/")
        return 0
    print("=" * 74)
    print(f"  Strata preset: {tpl.name} | port={port} | config={cfg_path}")
    print(f"  API : http://127.0.0.1:{port}/v1   (Web: http://127.0.0.1:{port}/)")
    print("=" * 74)
    return _wait_process(cmd, env, cfg["strata_home"])


def list_presets() -> int:
    cfg = hc.load_config()
    a_ok, _ = _aether_ready(cfg)
    s_ok, _ = _strata_ready(cfg)
    print(f"配置: {hc.CONFIG_PATH} ({'存在' if hc.CONFIG_PATH.is_file() else '未创建，使用自动探测'})")
    print(f"模型: {cfg.get('shard1') or '(未找到)'}")
    print(f"ROCm: {cfg.get('rocm_home') or '(未找到)'}   Strata: {cfg.get('strata_home') or '(未配置)'}")
    print()
    print(f"  [{'x' if a_ok else ' '}] aether          Aether-Hetero 自研双卡引擎（任意并发/上下文，见 --help）")
    for name in STRATA_PRESET_NAMES:
        tpl = hc.TEMPLATE_DIR / f"strata-qwen4-35b-egpu-{name}.json"
        if tpl.is_file():
            print(f"  [{'x' if s_ok else ' '}] strata {name:<12} {tpl.stem}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="HFengine-eGPU portable launcher")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("aether", help="启动 Aether-Hetero 自研引擎")
    pa.add_argument("--host", default="127.0.0.1")
    pa.add_argument("--port", type=int, default=None)
    pa.add_argument("--slots", type=int, default=1)
    pa.add_argument("--ctx", type=int, default=131072)
    pa.add_argument("--split", default="18", help="auto 或 K(18..36)")
    pa.add_argument("--kv-placement", choices=["auto", "gpu", "uma"], default="auto")
    pa.add_argument("--single", action="store_true", help="只用 GPU 0（单卡 UMA 模式，无 eGPU 时调试用）")
    pa.add_argument("--dry-run", action="store_true")

    ps = sub.add_parser("strata", help="启动 Strata 预设")
    ps.add_argument("preset", help="预设名: " + ", ".join(STRATA_PRESET_NAMES))
    ps.add_argument("--port", type=int, default=None)
    ps.add_argument("--web", action="store_true", help="同时开启 Web 监控面板并打开浏览器")
    ps.add_argument("--dry-run", action="store_true")

    sub.add_parser("list", help="列出可用预设")
    sub.add_parser("check", help="校验环境")

    args, extra = ap.parse_known_args()
    if args.cmd == "list":
        return list_presets()
    if args.cmd == "check":
        return __import__("setup_env").check()
    if args.cmd == "aether":
        if args.port is None:
            args.port = hc.load_config().get("port", 8080)
        return run_aether(args, extra)
    if args.cmd == "strata":
        return run_strata(args)
    return 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
