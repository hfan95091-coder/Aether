#!/usr/bin/env python3
"""Interactive CMD TUI launcher for Qwen4-35B-A3B eGPU (Radeon 8060S + RX 7800 XT)."""
from __future__ import annotations

import argparse
import ctypes
import json
import msvcrt
import os
import re
import socket
import subprocess
import sys
import unicodedata
import webbrowser
from pathlib import Path

import hfengine_config as hc

CFG = hc.load_config()
WORK_DIR = hc.REPO_DIR
STRATA_HOME: Path | None = Path(CFG["strata_home"]) if CFG.get("strata_home") else None
BASE_DIR = STRATA_HOME or Path("")
PY_EXE = Path(hc.python_exe(CFG))
SERVER_PY = BASE_DIR / "serve" / "server.py"
STRATA_TEMPLATE_DIR = hc.TEMPLATE_DIR
BASE_EGPU_CFG = STRATA_TEMPLATE_DIR / "strata-qwen4-35b-egpu-128k.json"
FALLBACK_SINGLE_CFG = BASE_DIR / "strata-qwen4-35b-v3.json"
AETHER_EXE = hc.aether_exe(CFG)


def strata_available() -> bool:
    return STRATA_HOME is not None and (STRATA_HOME / "serve" / "server.py").is_file()


def aether_available() -> bool:
    return AETHER_EXE.is_file()

# ANSI colors work in modern Windows terminals, including OpenCode/Gemini CLI.
RST = "\x1b[0m"
BOLD = "\x1b[1m"
DIM = "\x1b[2m"
CYAN = "\x1b[38;2;80;210;255m"
GREEN = "\x1b[38;2;100;230;160m"
YELLOW = "\x1b[38;2;255;205;100m"
RED = "\x1b[38;2;255;110;110m"
WHITE = "\x1b[38;2;235;240;248m"
GRAY = "\x1b[38;5;240m"
BORDER = "\x1b[38;2;75;95;120m"
BG_SEL = "\x1b[48;2;28;48;78m\x1b[38;2;245;250;255m"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

LOGO_WORD = "Fengine-Q"
LOGO_GLYPHS = {
    "F": ("██████", "██    ", "█████ ", "██    ", "██    ", "      "),
    "e": ("      ", "▄████▄", "██▄▄██", "██    ", "▀████▀", "      "),
    "n": ("      ", "██▄██▄", "██▀ ██", "██  ██", "██  ██", "      "),
    "g": ("      ", "▄█████", "██  ██", "██  ██", "▀█████", "▄▄▄▄█▀"),
    "i": ("██", "  ", "██", "██", "██", "  "),
    "-": ("    ", "    ", "▄▄▄▄", "    ", "    ", "    "),
    "Q": ("▄█████▄", "██   ██", "██   ██", "██ ▀▄██", "▀█████▀", "     ▀█"),
}
LOGO_COLORS = (
    (56, 189, 248),
    (96, 165, 250),
    (167, 139, 250),
    (244, 114, 182),
)

def enable_ansi_console() -> None:
    try:
        k32 = ctypes.windll.kernel32
        k32.SetConsoleOutputCP(65001)
        k32.SetConsoleCP(65001)
        h = k32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint32()
        if k32.GetConsoleMode(h, ctypes.byref(mode)):
            k32.SetConsoleMode(h, mode.value | 0x0004)  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
    except Exception:
        pass
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def vis_width(text: str) -> int:
    """Compute terminal columns for mixed ASCII, CJK, and ANSI strings."""
    plain = ANSI_RE.sub("", text)
    width = 0
    for ch in plain:
        if unicodedata.combining(ch) or unicodedata.category(ch) in ("Mn", "Me", "Cf"):
            continue
        width += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return width


def fit_vis(text: str, width: int) -> str:
    """Fit text to terminal columns without cutting ANSI escape sequences."""
    out = []
    used = 0
    position = 0
    clipped = False
    for match in ANSI_RE.finditer(text):
        plain = text[position:match.start()]
        for ch in plain:
            ch_width = vis_width(ch)
            if used + ch_width > width:
                clipped = True
                break
            out.append(ch)
            used += ch_width
        if clipped:
            break
        out.append(match.group(0))
        position = match.end()
    if not clipped:
        for ch in text[position:]:
            ch_width = vis_width(ch)
            if used + ch_width > width:
                clipped = True
                break
            out.append(ch)
            used += ch_width
    if clipped:
        suffix = "..."
        if used + len(suffix) > width:
            suffix = "." * max(0, width - used)
        if ANSI_RE.search(text):
            out.append(RST)
        out.append(suffix)
    return "".join(out)


def logo_lines() -> list[str]:
    return [
        ("  " + "  ".join(LOGO_GLYPHS[ch][row] for ch in LOGO_WORD)).ljust(67)
        for row in range(6)
    ]


def rgb_at(column: int) -> tuple[int, int, int]:
    position = min(1.0, max(0.0, column / 64.0)) * (len(LOGO_COLORS) - 1)
    left = int(position)
    right = min(left + 1, len(LOGO_COLORS) - 1)
    fraction = position - left
    return tuple(
        round(LOGO_COLORS[left][channel] * (1 - fraction) + LOGO_COLORS[right][channel] * fraction)
        for channel in range(3)
    )


def gradient_text(text: str) -> str:
    last_column = max(1, vis_width(text) - 1)
    pieces = []
    column = 0
    for ch in text:
        if ch == " ":
            pieces.append(ch)
            column += 1
            continue
        r, g, b = rgb_at(round(column * 64 / last_column))
        pieces.append(f"\x1b[38;2;{r};{g};{b}m{ch}")
        column += vis_width(ch)
    return "".join(pieces) + RST


def draw_logo() -> None:
    for row in range(6):
        line = "  " + "  ".join(LOGO_GLYPHS[ch][row] for ch in LOGO_WORD)
        line = line.ljust(67)
        pieces = ["  "]
        for column, ch in enumerate(line[2:]):
            if ch == " ":
                pieces.append(ch)
            else:
                r, g, b = rgb_at(column)
                pieces.append(f"\x1b[38;2;{r};{g};{b}m{ch}")
        print("".join(pieces) + RST)


def draw_subtitle() -> None:
    print(f"  {GRAY}Qwen4-35B-A3B 异构双卡推理引擎启动控制台{RST}  {CYAN}·{RST}  {GRAY}Radeon 8060S + RX 7800 XT{RST}")


def set_console_title(title: str) -> None:
    try:
        ctypes.windll.kernel32.SetConsoleTitleW(title)
    except Exception:
        pass


def draw_brand_line(note: str) -> None:
    print(f"  {gradient_text('Fengine-Q')}  {CYAN}·{RST}  {WHITE}{note}{RST}")

def _hip_dll() -> Path | None:
    cands: list[Path] = []
    rb = hc.rocm_bin(CFG)
    if rb:
        cands += [rb / "amdhip64_7.dll", rb / "amdhip64.dll"]
    if STRATA_HOME is not None:
        cands.append(STRATA_HOME / "engine" / "amdhip64_7.dll")
    return next((p for p in cands if p.is_file()), None)


def detect_gpus() -> list[tuple[int, str, float]]:
    """Return list of (dev_id, name, total_gib) via HIP runtime."""
    dll = _hip_dll()
    out: list[tuple[int, str, float]] = []
    if dll is None:
        return out
    try:
        lib = ctypes.CDLL(str(dll))
        cnt = ctypes.c_int(0)
        if lib.hipGetDeviceCount(ctypes.byref(cnt)) != 0:
            return out
        for i in range(cnt.value):
            if lib.hipSetDevice(i) != 0:
                continue
            free = ctypes.c_size_t()
            total = ctypes.c_size_t()
            gib = 0.0
            if lib.hipMemGetInfo(ctypes.byref(free), ctypes.byref(total)) == 0:
                gib = total.value / (1024**3)
            if i == 0 and gib > 30:
                name = "AMD Radeon 8060S (gfx1151 UMA)"
            elif 14.0 <= gib <= 18.0:
                name = "AMD Radeon RX 7800 XT (gfx1101 eGPU)"
            else:
                name = f"HIP GPU #{i}"
            out.append((i, name, round(gib, 2)))
    except Exception:
        pass
    return out


def is_port_listening(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.25)
        return s.connect_ex(("127.0.0.1", port)) == 0


def stop_port_process(port: int) -> bool:
    try:
        cp = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             f"(Get-NetTCPConnection -LocalPort {port} -State Listen -ErrorAction SilentlyContinue).OwningProcess"],
            capture_output=True, text=True, timeout=5,
        )
        pids = [p.strip() for p in cp.stdout.splitlines() if p.strip().isdigit()]
        if not pids:
            return False
        for pid in set(pids):
            subprocess.run(["taskkill", "/F", "/T", "/PID", pid], capture_output=True)
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# RX 7800 XT (GPU 1) WDDM VRAM model, calibrated against four real Strata runs
# (see README.md):
#   K=19  128K x1 int8 -> 573 MiB free   (6 QSA layers on GPU1)
#   K=20  256K x1 int8 -> 415 MiB free   (5 QSA layers on GPU1)
#   K=22   64K x4 int8 -> 1214 MiB free  (5 QSA, slots+1 = 5 sessions)
#   K=22   32K x8 int8 -> 1279 MiB free  (5 QSA, slots+1 = 9 sessions)
# Only the 10 QSA trunk layers ((il+1)%4 == 0: 3,7,...,39) keep a growing KV;
# the 30 GDN layers hold a constant ~2 MiB state per slot per layer. Moving K
# up by one layer offloads ~515 MiB of weights onto the 8060S UMA (~85 GiB free).
# ---------------------------------------------------------------------------
WDDM_BUDGET_MIB = 15411       # 15.05 GiB WDDM-safe budget on the 7800 XT
BASE_FREE_MIB = 1612          # fitted free MiB at K=19 with zero KV
PER_LAYER_FREE_MIB = 515      # weights freed on GPU1 per +1 layer_split K
GDN_STATE_MIB = 2.0           # constant GDN state per slot per layer
SAFE_MIB = 480                # keep this much headroom inside the WDDM budget
KV_MIB_PER_K = {              # MiB per 1K tok per QSA layer
    "int8": 1.3145,
    "k8v4": 1.11,
    "q4_0": 0.84,
}


def qsa1(k: int) -> int:
    """QSA trunk layers (il where (il+1)%4 == 0) kept on GPU1 for split K."""
    return sum(1 for l in range(k, 40) if (l + 1) % 4 == 0)


def gdn1(k: int) -> int:
    """GDN trunk layers kept on GPU1 for split K (constant ~2 MiB state/slot)."""
    return (40 - k) - qsa1(k)


# ---------------------------------------------------------------------------
# Aether-Hetero (GPU 1) VRAM model, calibrated against real Aether runs:
#   K=18, 128K x1, INT8 pure GDDR6 leaves 1024 MiB free (14.98 / 15.98 GiB).
#   Each +1 layer split K offloads ~546 MiB of trunk weights to the 8060S UMA.
#   Pure GDDR6 QSA KV is 1.3145 MiB / 1K tok / QSA layer; GDN state is ~4.69 MiB
#   / GDN layer / slot.
#
# --kv-placement auto|gpu|uma:
#   auto -> ALWAYS prefers 100% pure GDDR6 KV by raising K in [18, 36] so the
#           USB4 RX 7800 XT never streams QSA KV over PCIe (~3.8 GB/s); only
#           falls back to UMA-Hybrid if no K in [18, 36] fits in 14.55 GiB.
#   gpu  -> pure GDDR6 KV, exact safe layer split K in [18, 36].
#   uma  -> experimental: maps GPU-1 k/v/raw_k to host UMA over USB4 (slow on
#           long prefill/decode due to ~3.8 GB/s USB4 bandwidth).
# ---------------------------------------------------------------------------
AETHER_BASE_FREE_MIB = 2115        # fitted free MiB at K=18 with zero KV (128K -> 1020 MiB free)
AETHER_PER_LAYER_FREE_MIB = 528    # avg weights freed on GPU1 per +1 split K
AETHER_GDN_STATE_MIB = 4.69        # GDN recurrent + verify buffers / layer / slot
AETHER_MTP_KV_MIB = 10.75          # blk.40 MTP 8K KV / slot
AETHER_SAFE_MIB = 980              # matches engine.hpp 14.55 GiB budget (~1 GiB free)
AETHER_UMA_IDX_MIB_PER_K = 0.064   # idx_pool_k only: MiB / 1K tok / QSA layer
AETHER_MIN_K = 18                  # engine hard floor for --split
AETHER_MAX_K = 36                  # engine hard ceiling for --split


def _estimate_aether_free_raw(k: int, slots: int, ctx_k: int, mode: str) -> float:
    q = qsa1(k)
    g = gdn1(k)
    base = AETHER_BASE_FREE_MIB + AETHER_PER_LAYER_FREE_MIB * (k - AETHER_MIN_K)
    if mode == "uma":
        kv = AETHER_UMA_IDX_MIB_PER_K * q * ctx_k * slots
    else:
        kv = KV_MIB_PER_K["int8"] * q * ctx_k * slots
    gdn = AETHER_GDN_STATE_MIB * g * slots
    mtp = AETHER_MTP_KV_MIB * slots
    return base - kv - gdn - mtp


def aether_kv_mode(kv_mode: str, slots: int, ctx_k: int) -> str:
    """Resolve an Aether placement choice to the storage model used for budgeting."""
    if kv_mode == "uma":
        return "uma"
    if kv_mode == "gpu":
        return "int8"
    # auto: prefer 100% pure GDDR6 whenever any K in [18, 36] fits safely!
    for k in range(AETHER_MIN_K, AETHER_MAX_K + 1):
        if _estimate_aether_free_raw(k, slots, ctx_k, "int8") >= AETHER_SAFE_MIB:
            return "int8"
    return "uma"


def estimate_aether_free_mib(k: int, slots: int, ctx_k: int,
                             kv_mode: str = "auto") -> float:
    """Estimated free MiB on the RX 7800 XT for an Aether layer split K."""
    mode = aether_kv_mode(kv_mode, slots, ctx_k)
    return _estimate_aether_free_raw(k, slots, ctx_k, mode)


def estimate_free_mib(k: int, sessions: int, ctx_k: int,
                      kv_mode: str = "int8", kv_resident_k: int = 0) -> float:
    """Estimated free MiB on the RX 7800 XT for a given layer split K."""
    factor = KV_MIB_PER_K.get(kv_mode, KV_MIB_PER_K["int8"])
    if kv_resident_k and kv_resident_k > 0:
        resident = min(kv_resident_k, ctx_k)
    else:
        resident = ctx_k
    kv = factor * qsa1(k) * resident * sessions
    gdn = GDN_STATE_MIB * gdn1(k) * sessions
    return BASE_FREE_MIB + PER_LAYER_FREE_MIB * (k - 19) - kv - gdn


def compute_safe_split_k(slots: int, ctx_k: int, kv_mode: str = "int8",
                         kv_resident_k: int = 0,
                         engine: str = "strata") -> tuple[int, int]:
    """Pick the smallest (fastest) K that keeps >= safe headroom free on GPU1."""
    if engine == "aether":
        for k in range(AETHER_MIN_K, AETHER_MAX_K + 1):
            free = estimate_aether_free_mib(k, slots, ctx_k, kv_mode)
            if free >= AETHER_SAFE_MIB:
                return k, int(round(free))
        free = estimate_aether_free_mib(AETHER_MAX_K, slots, ctx_k, kv_mode)
        return AETHER_MAX_K, int(round(free))
    sessions = 1 if slots <= 1 else slots + 1
    for k in range(17, 40):
        free = estimate_free_mib(k, sessions, ctx_k, kv_mode, kv_resident_k)
        if free >= SAFE_MIB:
            return k, int(round(free))
    k = 39
    return k, int(round(estimate_free_mib(k, sessions, ctx_k, kv_mode, kv_resident_k)))


def _set_arg(args: list[str], flag: str, value: str) -> None:
    if flag in args:
        args[args.index(flag) + 1] = value
    else:
        args.extend([flag, value])


def build_custom_config(slots: int, ctx_k: int, kv_mode: str, kv_resident_k: int,
                        port: int) -> tuple[Path, int, int]:
    """Generate a WDDM-safe custom dual-GPU Strata config in runtime/configs/custom_tui.json."""
    cfg_path = hc.materialize_strata_config(BASE_EGPU_CFG, CFG, overrides={"port": port})
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    k, est_free = compute_safe_split_k(slots, ctx_k, kv_mode, kv_resident_k)
    tag = f"{slots}x{ctx_k}k-{kv_mode}"
    if kv_resident_k:
        tag += f"-res{kv_resident_k // 1024}k"
    cfg["version"] = f"v3.1-egpu-tui-{tag}-k{k}"
    cfg["layer_split"] = str(k)
    cfg["port"] = port
    cfg["log"] = (hc.LOG_DIR / f"strata-qwen4-35b-egpu-custom-{tag}.log").as_posix()

    args = list(cfg["args"])
    _set_arg(args, "--max-context", str(ctx_k * 1024))
    _set_arg(args, "--kv", kv_mode)
    _set_arg(args, "--kv-resident", str(kv_resident_k))
    if slots > 1:
        _set_arg(args, "--batch", str(slots))
        _set_arg(args, "--batch-groups", "2")
        cfg.setdefault("env", {})["STRATA_PW_WITH_BATCH"] = "1"
    cfg["args"] = args

    out_dir = hc.RUNTIME_DIR / "configs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "custom_tui.json"
    out_path.write_text(json.dumps(cfg, indent=1, ensure_ascii=False), encoding="utf-8")
    return out_path, k, est_free


CONFIG_DIR = STRATA_TEMPLATE_DIR

PRESETS = [
    {
        "key": "1",
        "kind": "strata",
        "tag": "1 路 - 单人极速 128K",
        "badge": "单人推荐",
        "cfg": STRATA_TEMPLATE_DIR / "strata-qwen4-35b-egpu-128k.json",
        "ctx": "128K x 1",
        "split": "K=19",
        "perf": "单路 83-104 tok/s | 23K Prefill 3,510 tok/s | 7800XT 余量 573 MiB",
        "desc": "日常单人对话/代码/深度思考最高速，单会话上下文直达 128K。",
    },
    {
        "key": "2",
        "kind": "menu_long1",
        "tag": "1 路 - 超长上下文 512K / 1M",
        "badge": "百万上下文",
        "cfg": None,
        "ctx": "512K / 1M x 1",
        "split": "K=24 / K=27",
        "perf": "原生 1M 无 YaRN | 512K INT8 余量 1,471 MiB | 1M K8V4 全驻显存余量 1,167 MiB",
        "desc": "整仓代码/超长论文/百万 token 单会话；1M 用 K8V4 100% GDDR6 常驻零主机流式。",
    },
    {
        "key": "3",
        "kind": "strata",
        "tag": "4 路并发 - 64K / 路",
        "badge": "长文并发",
        "cfg": STRATA_TEMPLATE_DIR / "strata-qwen4-35b-egpu-batch4-64k.json",
        "ctx": "64K x 4 (256K)",
        "split": "K=22",
        "perf": "单路 101.9 tok/s | 4路聚合 137.8 tok/s (首字 1.1s) | 余量 1,214 MiB",
        "desc": "兼顾超快单路与 4 路真并行，适合同时开多个长上下文 IDE/对话窗口。",
    },
    {
        "key": "4",
        "kind": "strata",
        "tag": "4 路并发 - 长上下文 128K / 路",
        "badge": "IDE/多窗口",
        "cfg": CONFIG_DIR / "strata-qwen4-35b-egpu-batch4-128k.json",
        "ctx": "128K x 4 (512K)",
        "split": "K=25",
        "perf": "4路 128K 长文 | 512K 总 KV | INT8 | 7800XT 余量 1,227 MiB",
        "desc": "4 个长上下文窗口并行 (IDE + 浏览器 + 终端)，每路 128K 不裁剪。",
    },
    {
        "key": "5",
        "kind": "strata",
        "tag": "8 路并发 - 32K / 路",
        "badge": "高并发推荐",
        "cfg": STRATA_TEMPLATE_DIR / "strata-qwen4-35b-egpu-batch8-32k.json",
        "ctx": "32K x 8 (256K)",
        "split": "K=22",
        "perf": "单路 89.7 tok/s | 8路聚合 182.8 tok/s (首字 2.2s) | 余量 1,279 MiB",
        "desc": "多 Agent 并行 / 团队共享 API 主力，8 路同时流畅输出 ~25 tok/s/路。",
    },
    {
        "key": "6",
        "kind": "strata",
        "tag": "8 路并发 - 长上下文 64K / 路",
        "badge": "Agent 集群",
        "cfg": CONFIG_DIR / "strata-qwen4-35b-egpu-batch8-64k.json",
        "ctx": "64K x 8 (512K)",
        "split": "K=24",
        "perf": "8路 64K | 512K 总 KV | INT8 | 7800XT 余量 942 MiB",
        "desc": "8 个 Agent 各带 64K 记忆并行，512K 总 KV，适合工具链/评测集群。",
    },
    {
        "key": "7",
        "kind": "aether_menu",
        "tag": "Aether-Hetero 纯 GDDR6 引擎",
        "badge": "自研极速",
        "cfg": "AETHER",
        "ctx": "128K·256K·1M·多路",
        "split": "纯GDDR6 K",
        "perf": "单路 97-107 tok/s | 100% 纯 GDDR6 KV 零 USB4 瓶颈 + 多轮 Checkpoint 缓存",
        "desc": "C++/HIP 异构流水线；全部预设优先纯 GDDR6 安全切分 K，支持多轮 Agent 前缀复用。",
    },
    {
        "key": "8",
        "kind": "custom",
        "tag": "完全自定义 (引擎 / 并发 / 上下文 / KV精度)",
        "badge": "高级模式",
        "cfg": None,
        "ctx": "Strata/Aether · 1-8路 · 16K-1M",
        "split": "实时安全 K",
        "perf": "自动按 QSA/GDN 精确计算 7800XT WDDM 安全切分，实时显示剩余显存",
        "desc": "自由组合引擎、1/2/4/6/8 路、16K→1M 上下文、INT8/K8V4/Q4_0/INT8+KV驻留；Aether 可选 UMA 混合 KV / 纯 GDDR6。",
    },
]


# Aether KV placement choices surfaced in the custom wizard (--kv-placement).
AETHER_PLACEMENTS = [
    ("auto", "auto 自动纯GDDR6 (推荐)"),
    ("gpu", "纯 GDDR6 (精确 K)"),
    ("uma", "UMA 混合 (经USB4慢, 仅实验)"),
]

# Rich sub-presets under [7] Aether-Hetero. K and free MiB are computed live in
# aether_menu() so the numbers always match the VRAM model above.
AETHER_SUB_PRESETS = [
    {
        "key": "1",
        "tag": "1 路 · 128K 极速 (纯 GDDR6 INT8)",
        "slots": 1,
        "ctx": 131072,
        "placement": "gpu",
        "kv": "纯 GDDR6 INT8 + Checkpoint 缓存",
        "perf": "单路 97-107 tok/s (峰值 110) | 23K Prefill 3,052 tok/s | 启动 11 s",
        "desc": "KV 100% 驻 RX 7800 XT GDDR6 (466 GB/s)，单会话对话/代码/深度推理极速首选。",
    },
    {
        "key": "2",
        "tag": "1 路 · 256K 长文/Agent (纯 GDDR6 INT8)",
        "slots": 1,
        "ctx": 262144,
        "placement": "gpu",
        "kv": "纯 GDDR6 INT8 + Checkpoint 缓存",
        "perf": "原生 256K 训练长度 | 纯 GDDR6 零 USB4 KV | Hermes/代码 Agent 推荐",
        "desc": "匹配 Qwen4 原生 256K 上下文，KV 全驻 GDDR6 且自动多轮前缀复用。",
    },
    {
        "key": "3",
        "tag": "1 路 · 1M (1,048,576) 百万上下文 (纯 GDDR6)",
        "slots": 1,
        "ctx": 1048576,
        "placement": "gpu",
        "kv": "纯 GDDR6 INT8 + Checkpoint 缓存",
        "perf": "纯 GDDR6 零 USB4 读 KV | 自动切分 K=27 | 告别 UMA 167s 延迟",
        "desc": "整仓代码 / 百万 token 单会话；100% 驻 7800XT GDDR6 (466 GB/s)，零跨 USB4 KV 瓶颈。",
    },
    {
        "key": "4",
        "tag": "4 路 · 256K (1M 总 KV, 纯 GDDR6 真批处理)",
        "slots": 4,
        "ctx": 262144,
        "placement": "gpu",
        "kv": "纯 GDDR6 INT8 + 真批处理",
        "perf": "纯 GDDR6 零 USB4 KV | 4 路真批处理 (B=4 共享权重) | 1M 总 KV",
        "desc": "4 个长上下文窗口并行 (IDE + 浏览器 + 终端)，每路 256K 不裁剪。",
    },
    {
        "key": "5",
        "tag": "8 路 · 128K (1M 总 KV, 纯 GDDR6 真批处理)",
        "slots": 8,
        "ctx": 131072,
        "placement": "gpu",
        "kv": "纯 GDDR6 INT8 + 真批处理",
        "perf": "纯 GDDR6 零 USB4 KV | 8 路真批处理 (B=8 共享权重) | 1M 总 KV",
        "desc": "8 个 Agent 各带 128K 记忆并行，多 Agent / 团队共享 API 集群主力。",
    },
]


def clear_screen() -> None:
    sys.stdout.write("\x1b[2J\x1b[H")
    sys.stdout.flush()


def read_key() -> str:
    ch = msvcrt.getwch()
    if ch in ("\x00", "\xe0"):
        ch2 = msvcrt.getwch()
        if ch2 == "H":
            return "UP"
        if ch2 == "P":
            return "DOWN"
        if ch2 == "K":
            return "LEFT"
        if ch2 == "M":
            return "RIGHT"
        return ""
    if ch in ("\r", "\n"):
        return "ENTER"
    if ch == "\x1b":
        return "ESC"
    return ch.lower()


def box_line(text: str = "", inner_w: int = 84, style: str = "") -> str:
    text_width = inner_w - 2
    fitted = fit_vis(text, text_width)
    padded = f" {fitted}{' ' * (text_width - vis_width(fitted))} "
    if style:
        padded = f"{style}{padded}{RST}"
    return f"{BORDER}│{RST}{padded}{BORDER}│{RST}"


def box_top(inner_w: int = 84) -> str:
    return f"{BORDER}╭{'─' * inner_w}╮{RST}"


def box_separator(inner_w: int = 84) -> str:
    return f"{BORDER}├{'─' * inner_w}┤{RST}"


def box_bottom(inner_w: int = 84) -> str:
    return f"{BORDER}╰{'─' * inner_w}╯{RST}"


def preset_available(preset: dict) -> bool:
    kind = preset.get("kind", "strata")
    if kind == "aether_menu":
        return aether_available()
    if kind in ("strata", "menu_long1"):
        return strata_available()
    if kind == "custom":
        return aether_available() or strata_available()
    return True


def draw_main(sel: int, gpus: list[tuple[int, str, float]], port: int,
              open_web: bool, running: bool, status_msg: str,
              clear: bool = True) -> None:
    if clear:
        clear_screen()

    draw_logo()
    draw_subtitle()
    print(box_top())

    if len(gpus) >= 2:
        _, name0, total0 = gpus[0]
        _, name1, total1 = gpus[1]
        gpu0 = f"{GREEN}● 双卡就绪{RST}   {WHITE}GPU0: {name0} [{total0:.1f} GiB]{RST}"
        print(box_line(gpu0))
        print(box_line(f"             GPU1: {name1} [{total1:.1f} GiB]"))
    elif len(gpus) == 1:
        _, _, total0 = gpus[0]
        print(box_line(f"{YELLOW}▲ 仅检测到 GPU0 ({total0:.1f} GiB) — 未检测到 RX 7800 XT eGPU，按 [F] 单卡回退{RST}"))
    else:
        print(box_line(f"{RED}× 未检测到 HIP 设备，请检查显卡驱动与 USB4 连接{RST}"))

    web_note = "开启 (自动打开浏览器)" if open_web else "关闭 (纯 CLI 常驻)"
    service_state = "运行中" if running else "空闲"
    print(box_line(f"{CYAN}服务状态: 端口 {port} {service_state}   ·   Web 监控面板: {web_note}{RST}"))
    print(box_separator())
    print(box_line(f"请选择引擎 / 并发模式   (↑/↓ 选择 · Enter 或 1-{len(PRESETS)} 直接启动)", style=WHITE))
    print(box_separator())

    for idx, preset in enumerate(PRESETS):
        selected = idx == sel
        ready = preset_available(preset)
        note = "" if ready else "  [不可用]"
        if selected:
            summary = (f"▸ [{preset['key']}] {preset['tag']}{note}  ·  {preset['badge']}  "
                       f"[{preset['ctx']} | {preset['split']}]")
            print(box_line(summary, style=BG_SEL))
            print(box_line(f"      {preset['perf']}", style=CYAN))
            print(box_line(f"      {preset['desc']}", style=GRAY))
        else:
            summary = (f"  [{preset['key']}] {preset['tag']}{note}  "
                       f"({preset['badge']} | {preset['ctx']} | {preset['split']})")
            print(box_line(summary, style=WHITE))
            print(box_line(f"      {preset['perf']}", style=GRAY))

    print(box_separator())
    shortcuts = "[W] 切换Web面板  [P] 改端口"
    if running:
        shortcuts += "  [O] 打开WebUI  [S] 停止服务"
    if len(gpus) == 1:
        shortcuts += "  [F] 单卡8060S回退"
    shortcuts += "  [Q] 退出"
    print(box_line(shortcuts, style=WHITE))
    if status_msg:
        print(box_line(f"▸ {status_msg}", style=YELLOW))
    print(box_bottom())

KV_CHOICES = [
    ("int8", 0, "INT8 高精度"),
    ("k8v4", 0, "K8V4 均衡"),
    ("q4_0", 0, "Q4_0 极省"),
    ("int8", 65536, "INT8 + KV 驻留"),
]


def custom_wizard(port: int) -> dict | None:
    engines = [("strata", "Strata"), ("aether", "Aether-Hetero")]
    slot_choices = [1, 2, 4, 6, 8]
    ctx_choices = [16, 32, 64, 128, 256, 512, 1024]
    ei, si, ci, ki, pi = 0, 0, 3, 0, 0   # 默认: Strata / 1路 / 128K / INT8 / UMA-auto
    focus = 0
    rows = 4

    while True:
        engine_id, engine_name = engines[ei]
        slots = slot_choices[si]
        ctx_k = ctx_choices[ci]
        kv_mode, kv_res, kv_label = KV_CHOICES[ki]
        placement, placement_label = AETHER_PLACEMENTS[pi]
        if engine_id == "aether":
            k, est_free = compute_safe_split_k(slots, ctx_k, placement, 0, "aether")
            effective = aether_kv_mode(placement, slots, ctx_k)
        else:
            k, est_free = compute_safe_split_k(slots, ctx_k, kv_mode, kv_res, engine_id)
            effective = "int8"
        clear_screen()
        draw_logo()
        draw_subtitle()
        print(box_top())
        print(box_line("完全自定义 · 引擎 / 并发 / 上下文 / KV 布局 · 显存安全切分", style=WHITE))
        print(box_line("↑/↓ 切换项目 · ←/→ 调整选项 · 回车启动 · Esc 返回", style=GRAY))
        print(box_separator())

        def row(idx: int, label: str, options: list[str], active: int) -> str:
            mark = f"{CYAN}▸{RST}" if focus == idx else " "
            vals = "  ".join(
                f"{BG_SEL} {opt} {RST}" if j == active else f"{GRAY}[{opt}]{RST}"
                for j, opt in enumerate(options)
            )
            return box_line(f"{mark} {label}: {vals}")

        ctx_labels = ["1M" if v == 1024 else f"{v}K" for v in ctx_choices]
        print(row(0, "引擎  ", [name for _, name in engines], ei))
        print(row(1, "并发  ", [f"{v}路" for v in slot_choices], si))
        print(row(2, "上下文", ctx_labels, ci))
        if engine_id == "aether":
            print(row(3, "KV布局", [lbl for _, lbl in AETHER_PLACEMENTS], pi))
        else:
            print(row(3, "KV精度", [lbl for *_, lbl in KV_CHOICES], ki))
        print(box_separator())

        total_kv = slots * ctx_k
        if engine_id == "aether":
            if effective == "uma":
                mode_note = f"{slots} 路 × {ctx_k}K · UMA 混合 KV (经USB4慢, 仅实验)"
                split_note = (f"警告: UMA 混合 KV 经 USB4 读 KV (~3.8 GB/s)，长上下文 Prefill/Decode 会明显变慢")
            else:
                mode_note = f"{slots} 路 × {ctx_k}K · 纯 GDDR6 INT8 (零 USB4 KV)"
                split_note = f"Aether 纯 GDDR6 精确切分 K={k} (引擎自动校核 14.55 GiB 预算)"
        else:
            mode_note = ("单路 + PW=2" if slots == 1
                         else f"{slots} 路并发 + 并发组 2 + PW=2")
            split_note = f"安全切分 K={k} (GPU0 0-{k-1}, GPU1 {k}-39 + Head + MTP)"
        green_at = 1200 if engine_id == "aether" else 600
        free_color = GREEN if est_free >= green_at else (YELLOW if est_free >= SAFE_MIB else RED)
        print(box_line(split_note))
        print(box_line(f"总 KV: {total_kv}K  ·  模式: {CYAN}{mode_note}{RST}"))
        print(box_line(f"RX 7800 XT 预计剩余显存: {free_color}约 {est_free} MiB "
                       f"({est_free / 1024:.2f} GiB){RST} (WDDM 15.05 GiB)"))
        print(box_bottom())

        key = read_key()
        if key in ("ESC", "q"):
            return None
        elif key == "UP":
            focus = (focus - 1) % rows
        elif key in ("DOWN", "\t"):
            focus = (focus + 1) % rows
        elif key == "LEFT":
            if focus == 0: ei = (ei - 1) % len(engines)
            elif focus == 1: si = (si - 1) % len(slot_choices)
            elif focus == 2: ci = (ci - 1) % len(ctx_choices)
            elif engine_id == "aether": pi = (pi - 1) % len(AETHER_PLACEMENTS)
            else: ki = (ki - 1) % len(KV_CHOICES)
        elif key == "RIGHT":
            if focus == 0: ei = (ei + 1) % len(engines)
            elif focus == 1: si = (si + 1) % len(slot_choices)
            elif focus == 2: ci = (ci + 1) % len(ctx_choices)
            elif engine_id == "aether": pi = (pi + 1) % len(AETHER_PLACEMENTS)
            else: ki = (ki + 1) % len(KV_CHOICES)
        elif key == "ENTER":
            if engine_id == "aether":
                label = (f"Fengine-Q | Qwen4-35B-A3B Aether 自定义 {slots}路 x {ctx_k}K "
                         f"({placement_label}, K={k})")
                return {"engine": "aether", "slots": slots, "ctx": ctx_k * 1024,
                        "split": str(k), "kv_placement": placement, "label": label}
            cfg_path, k_final, _ = build_custom_config(slots, ctx_k, kv_mode, kv_res, port)
            label = (f"Fengine-Q | Qwen4-35B-A3B eGPU 自定义 "
                     f"{slots}路 x {ctx_k}K ({kv_label}, K={k_final})")
            return {"engine": "strata", "cfg": cfg_path, "label": label}


def long_context_menu(port: int) -> dict | None:
    options = [
        ("512K 单路 · INT8 · K=24 (余量 ~1,471 MiB)",
         CONFIG_DIR / "strata-qwen4-35b-egpu-512k.json", "512K x 1 (K=24, INT8)"),
        ("1M 单路 · K8V4 · K=27 (余量 ~1,167 MiB, 全驻显存)",
         CONFIG_DIR / "strata-qwen4-35b-egpu-1m.json", "1M x 1 (K=27, K8V4)"),
    ]
    sel = 0
    while True:
        clear_screen()
        draw_logo()
        draw_subtitle()
        print(box_top())
        print(box_line("Strata · 单路超长上下文 (原生 1M 无 YaRN)", style=WHITE))
        print(box_line("↑/↓ 选择 · 回车启动 · Esc 返回", style=GRAY))
        print(box_separator())
        for i, (label, _cfg, _ctx) in enumerate(options):
            if i == sel:
                print(box_line(f"▸ {label}", style=BG_SEL))
            else:
                print(box_line(f"  {label}", style=WHITE))
        print(box_bottom())
        key = read_key()
        if key in ("ESC", "q"):
            return None
        elif key == "UP":
            sel = (sel - 1) % len(options)
        elif key == "DOWN":
            sel = (sel + 1) % len(options)
        elif key == "ENTER":
            label, cfg_path, ctx = options[sel]
            return {"engine": "strata", "cfg": cfg_path,
                    "label": f"{label} ({ctx})"}


def aether_menu(port: int) -> dict | None:
    sel = 0
    while True:
        rows = []
        for preset in AETHER_SUB_PRESETS:
            slots = preset["slots"]
            ctx_k = preset["ctx"] // 1024
            k, est_free = compute_safe_split_k(slots, ctx_k, preset["placement"], 0, "aether")
            rows.append((preset, k, est_free))
        clear_screen()
        draw_logo()
        draw_subtitle()
        print(box_top())
        print(box_line("Aether-Hetero · 纯 GDDR6 异构流水线 + 多轮 Checkpoint 前缀缓存", style=WHITE))
        print(box_line("↑/↓ 选择 · Enter 或 1-5 直接启动 · Esc 返回 · K/余量按 GPU1 显存模型实时计算", style=GRAY))
        print(box_separator())
        for i, (preset, k, est_free) in enumerate(rows):
            ctx_label = "1M" if preset["ctx"] >= 1048576 else f"{preset['ctx'] // 1024}K"
            head = (f"[{preset['key']}] {preset['tag']}  ·  K={k}  ·  "
                    f"余量 {est_free} MiB ({est_free / 1024:.2f} GiB)")
            if i == sel:
                print(box_line(f"▸ {head}", style=BG_SEL))
                print(box_line(f"      {preset['kv']}  ·  {ctx_label} x {preset['slots']}", style=CYAN))
                print(box_line(f"      {preset['perf']}", style=CYAN))
                print(box_line(f"      {preset['desc']}", style=GRAY))
            else:
                print(box_line(f"  {head}", style=WHITE))
                print(box_line(f"      {preset['perf']}", style=GRAY))
        print(box_bottom())
        key = read_key()
        if key in ("ESC", "q"):
            return None
        elif key == "UP":
            sel = (sel - 1) % len(AETHER_SUB_PRESETS)
        elif key == "DOWN":
            sel = (sel + 1) % len(AETHER_SUB_PRESETS)
        elif key.isdigit() and 1 <= int(key) <= len(AETHER_SUB_PRESETS):
            sel = int(key) - 1
            key = "ENTER"
        if key == "ENTER":
            preset, k, _est = rows[sel]
            split_arg = "auto" if preset["placement"] != "uma" else str(k)
            return {"engine": "aether", "slots": preset["slots"], "ctx": preset["ctx"],
                    "split": split_arg, "kv_placement": preset["placement"],
                    "label": f"Fengine-Q | Aether {preset['tag']}"}

def launch_server(cfg_path: Path, label: str, port: int, open_web: bool) -> int:
    clear_screen()
    if not strata_available():
        print(f"\n{RED}[ERROR] 未配置 Strata 引擎包（strata_home）。请运行 setup.bat 或使用 Aether 模式。{RST}")
        input("按回车键返回...")
        return 1
    materialized = hc.materialize_strata_config(cfg_path, CFG, overrides={"port": port})
    hc.LOG_DIR.mkdir(parents=True, exist_ok=True)
    set_console_title(f"Fengine-Q | {label} | :{port}")
    draw_brand_line("推理服务启动")
    print(box_top())
    print(box_line(f"启动模式: {label}", style=GREEN))
    print(box_line(f"配置文件: {materialized}", style=GRAY))
    print(box_line(f"API 地址: http://127.0.0.1:{port}/v1", style=CYAN))
    web_note = "自动打开浏览器" if open_web else "后台常驻，可随时通过浏览器访问"
    print(box_line(f"Web 监控: http://127.0.0.1:{port}/  ({web_note})", style=CYAN))
    print(box_line("按 Ctrl+C 可安全停止服务。", style=GRAY))
    print(box_bottom())
    print()

    env = dict(os.environ)
    env["PYTHONPATH"] = str(STRATA_HOME)
    launch_args = [str(PY_EXE), str(SERVER_PY), "--engine", "strata", "--config", str(materialized), "--port", str(port)]
    if open_web:
        launch_args += ["--api-monitor", "--open"]

    proc = subprocess.Popen(launch_args, cwd=str(STRATA_HOME), env=env)
    try:
        return proc.wait()
    except KeyboardInterrupt:
        print(f"\n{YELLOW}[i] 正在停止引擎...{RST}")
        try:
            proc.terminate()
            proc.wait(timeout=8)
        except Exception:
            pass
        return 0


def launch_aether(port: int, slots: int = 1, ctx: int = 131072,
                  split: str = "18", kv_placement: str = "auto") -> int:
    clear_screen()
    set_console_title(f"Fengine-Q | Aether-Hetero | :{port}")
    draw_brand_line("Aether-Hetero 引擎启动")
    ctx_label = "1M" if ctx >= 1048576 else f"{ctx // 1024}K"
    placement_label = {
        "auto": "auto (优先纯 GDDR6 KV)",
        "uma": "UMA 混合 KV (经USB4, 仅实验)",
        "gpu": "纯 GDDR6 KV (466 GB/s 零USB4瓶颈)",
    }.get(kv_placement, kv_placement)
    _k, est_free = compute_safe_split_k(slots, ctx // 1024, kv_placement, 0, "aether")
    batch_note = f"真批处理 B={slots} (共享权重单次前向)" if slots > 1 else "单路"
    print(box_top())
    print(box_line("启动引擎: Aether-Hetero 异构双卡引擎", style=GREEN))
    print(box_line(f"执行文件: {AETHER_EXE}", style=GRAY))
    print(box_line(f"并发: {slots} 路  ·  每路上下文: {ctx_label}  ·  切分: {split}", style=CYAN))
    print(box_line(f"KV 布局: {placement_label}  ·  {batch_note}", style=CYAN))
    print(box_line(f"RX 7800 XT 预计余量: 约 {est_free} MiB ({est_free / 1024:.2f} GiB)", style=CYAN))
    print(box_line(f"API 地址: http://127.0.0.1:{port}/v1/chat/completions", style=CYAN))
    print(box_line(f"健康检查: http://127.0.0.1:{port}/health  ·  ZPO-1", style=CYAN))
    print(box_line("按 Ctrl+C 可安全停止服务。", style=GRAY))
    print(box_bottom())
    print()

    env = hc.aether_env(CFG)
    launch_args = [
        str(AETHER_EXE), "--serve",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--slots", str(slots),
        "--split", str(split),
        "--ctx", str(ctx),
        "--kv-placement", str(kv_placement),
        "--model", hc.MODEL_ID,
        "--shard1", CFG.get("shard1", ""),
        "--shard2", CFG.get("shard2", ""),
    ]
    proc = subprocess.Popen(launch_args, cwd=str(WORK_DIR), env=env)
    try:
        return proc.wait()
    except KeyboardInterrupt:
        print(f"\n{YELLOW}[i] 正在停止 Aether-Hetero...{RST}")
        try:
            proc.terminate()
            proc.wait(timeout=8)
        except Exception:
            pass
        return 0

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fengine-Q Qwen4-35B-A3B eGPU launcher")
    parser.add_argument("--preview", action="store_true", help="render the menu without entering the interactive loop")
    parser.add_argument("--sel", type=int, default=0, help=f"selected preset index (0-{len(PRESETS) - 1}) for preview")
    args = parser.parse_args(argv)
    if not 0 <= args.sel < len(PRESETS):
        parser.error(f"--sel must be between 0 and {len(PRESETS) - 1}")

    enable_ansi_console()

    if args.preview:
        preview_gpus = [
            (0, "AMD Radeon 8060S (预览)", 99.7),
            (1, "AMD Radeon RX 7800 XT (预览)", 16.0),
        ]
        draw_main(args.sel, preview_gpus, 8080, False, False, "", clear=False)
        return

    set_console_title("Fengine-Q | Qwen4-35B-A3B eGPU Launcher")
    gpus = detect_gpus()
    sel = 0
    port = 8080
    open_web = False
    status_msg = ""

    while True:
        running = is_port_listening(port)
        draw_main(sel, gpus, port, open_web, running, status_msg)
        status_msg = ""

        key = read_key()
        if key == "UP":
            sel = (sel - 1) % len(PRESETS)
        elif key == "DOWN":
            sel = (sel + 1) % len(PRESETS)
        elif key.isdigit() and 1 <= int(key) <= len(PRESETS):
            sel = int(key) - 1
            key = "ENTER"
        elif key == "w":
            open_web = not open_web
        elif key == "p":
            clear_screen()
            raw = input(f"{CYAN}请输入新的监听端口 (当前 {port}，回车取消): {RST}").strip()
            if raw.isdigit() and 1024 <= int(raw) <= 65535:
                port = int(raw)
                status_msg = f"端口已切换为 {port}"
            elif raw:
                status_msg = "端口无效（需在 1024~65535 之间）"
        elif key == "o" and running:
            webbrowser.open(f"http://127.0.0.1:{port}/")
            status_msg = f"已在浏览器打开 http://127.0.0.1:{port}/"
        elif key == "s" and running:
            if stop_port_process(port):
                status_msg = f"已停止端口 {port} 上的服务"
            else:
                status_msg = f"未能自动停止端口 {port}，请检查对应终端窗口"
        elif key == "f":
            if running:
                status_msg = f"端口 {port} 已被占用，请先按 [S] 停止或按 [P] 换端口"
                continue
            if not strata_available():
                status_msg = "未配置 Strata 引擎包（strata_home），单卡回退模式不可用；请运行 setup.bat"
                continue
            rc = launch_server(FALLBACK_SINGLE_CFG, "单卡 8060S 安全回退版 (256K)", port, open_web)
            if rc != 0:
                input("\n引擎异常退出，按回车返回菜单...")
            return
        elif key in ("q", "ESC"):
            clear_screen()
            return

        if key == "ENTER":
            if running:
                status_msg = f"端口 {port} 已在运行中！可按 [O] 打开 WebUI，或按 [S] 停止后再切换并发模式"
                continue
            if len(gpus) < 2:
                status_msg = "未检测到 RX 7800 XT eGPU！请先连接显卡，或按 [F] 启动单卡 8060S 回退版"
                continue

            preset = PRESETS[sel]
            if not preset_available(preset):
                if preset.get("kind") == "aether_menu":
                    status_msg = f"Aether 引擎不可用：{AETHER_EXE} 不存在（运行 setup.bat 下载或 aether\\build.bat 编译）"
                else:
                    status_msg = "Strata 引擎包未配置（strata_home）。运行 setup.bat 配置，或改用 [7] Aether 模式"
                continue
            if preset.get("kind") in ("aether_menu", "custom"):
                if not CFG.get("shard1") or not Path(CFG.get("shard1", "")).is_file():
                    status_msg = "未找到模型分片 1，请先运行 setup.bat 配置模型目录"
                    continue
            kind = preset.get("kind", "strata")
            launch = None
            if kind == "strata":
                launch = {"engine": "strata", "cfg": preset["cfg"],
                          "label": f"{preset['tag']} ({preset['ctx']}, {preset['split']})"}
            elif kind == "menu_long1":
                launch = long_context_menu(port)
            elif kind == "aether_menu":
                if not AETHER_EXE.exists():
                    status_msg = f"未找到引擎可执行文件: {AETHER_EXE}"
                    continue
                launch = aether_menu(port)
            elif kind == "custom":
                launch = custom_wizard(port)

            if launch is None:
                continue
            if launch["engine"] == "aether":
                if not AETHER_EXE.exists():
                    status_msg = f"未找到引擎可执行文件: {AETHER_EXE}"
                    continue
                rc = launch_aether(port, launch.get("slots", 1),
                                   launch.get("ctx", 131072), launch.get("split", "18"),
                                   launch.get("kv_placement", "auto"))
            else:
                rc = launch_server(launch["cfg"], launch["label"], port, open_web)

            if rc not in (0, -1073741510, 3221225786):
                print(f"\n{RED}[ERROR] 引擎退出码: {rc}{RST}")
                input("按回车键返回启动菜单...")
            else:
                return


if __name__ == "__main__":
    main()
