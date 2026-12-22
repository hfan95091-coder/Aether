#!/usr/bin/env python3
"""Portable build script for Aether-Hetero (aether.exe).

Finds the ROCm/HIP SDK (config.json rocm_home, ROCM_HOME env, or auto-detect) and
MSVC Build Tools (vswhere or common paths), then invokes clang++ with the same
flags as the original aether/build.bat. No drive letters are hardcoded.

Usage:
  python build_aether.py                 # -> aether/build/aether.exe
  python build_aether.py --prof          # -> aether/build/aether_prof.exe (with AETHER_PROF hooks)
  python build_aether.py --out PATH
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import aether_config as hc

ARCHS = ["gfx1151", "gfx1101"]


def find_vcvars() -> Path | None:
    env = os.environ.get("AETHER_VCVARS64") or os.environ.get("HFENGINE_VCVARS64")
    if env and Path(env).is_file():
        return Path(env)
    pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    vswhere = Path(pf86) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if vswhere.is_file():
        try:
            cp = subprocess.run(
                [str(vswhere), "-latest", "-products", "*",
                 "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                 "-property", "installationPath"],
                capture_output=True, text=True, timeout=30,
            )
            root = cp.stdout.strip().splitlines()[0].strip() if cp.stdout.strip() else ""
            if root:
                cand = Path(root) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
                if cand.is_file():
                    return cand
        except Exception:
            pass
    roots = [
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Professional"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise"),
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools"),
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2019\Community"),
    ]
    for r in roots:
        cand = r / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
        if cand.is_file():
            return cand
    return None


def msvc_env_from_vcvars(vcvars: Path) -> dict | None:
    """Construct INCLUDE/LIB/PATH from the MSVC + Windows SDK layout (no reg.exe needed)."""
    try:
        vs_root = vcvars.parents[3]
    except IndexError:
        return None
    tools = vs_root / "VC" / "Tools" / "MSVC"
    if not tools.is_dir():
        return None
    msvc_versions = sorted((p for p in tools.iterdir() if p.is_dir()), reverse=True)
    if not msvc_versions:
        return None
    msvc = msvc_versions[0]
    msvc_inc = msvc / "include"
    msvc_lib = msvc / "lib" / "x64"
    msvc_bin = msvc / "bin" / "Hostx64" / "x64"

    kits = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Windows Kits" / "10"
    inc_root = kits / "Include"
    lib_root = kits / "Lib"
    if not (inc_root.is_dir() and lib_root.is_dir()):
        return None
    sdk_versions = sorted((p for p in inc_root.iterdir() if p.is_dir()), reverse=True)
    if not sdk_versions:
        return None
    sdk_ver = sdk_versions[0].name
    sdk_inc = inc_root / sdk_ver
    sdk_lib = lib_root / sdk_ver
    needed = [msvc_inc, msvc_lib, msvc_bin, sdk_inc / "ucrt", sdk_inc / "shared",
              sdk_inc / "um", sdk_lib / "ucrt" / "x64", sdk_lib / "um" / "x64"]
    if not all(p.is_dir() for p in needed):
        return None
    env = dict(os.environ)
    env["INCLUDE"] = os.pathsep.join(str(p) for p in (
        msvc_inc, sdk_inc / "ucrt", sdk_inc / "shared", sdk_inc / "um", sdk_inc / "winrt"))
    env["LIB"] = os.pathsep.join(str(p) for p in (
        msvc_lib, sdk_lib / "ucrt" / "x64", sdk_lib / "um" / "x64"))
    env["PATH"] = os.pathsep.join([str(msvc_bin), str(sdk_lib.parent / sdk_ver / "bin" / "x64"),
                                   str(sdk_lib.parent / sdk_ver / "bin" / "x64" / "ucrt")]) + os.pathsep + env.get("PATH", "")
    return env


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Aether-Hetero from source")
    ap.add_argument("--prof", action="store_true", help="build aether_prof.exe")
    ap.add_argument("--out", default="", help="output executable path")
    ap.add_argument("--rocm", default="", help="override ROCm root")
    args = ap.parse_args()

    cfg = hc.load_config()
    rocm = Path(args.rocm or cfg.get("rocm_home") or "").resolve() if (args.rocm or cfg.get("rocm_home")) else None
    if rocm is None or not rocm.is_dir():
        print("[ERROR] 未找到 ROCm / HIP SDK。请在 config.json 设置 rocm_home，或设置环境变量 ROCM_HOME。")
        return 1

    clang = rocm / "lib" / "llvm" / "bin" / "clang++.exe"
    device_libs = rocm / "lib" / "llvm" / "amdgcn" / "bitcode"
    inc = rocm / "include"
    lib = rocm / "lib"
    hipblaslt_implib = lib / "libhipblaslt.dll.a"
    for p, label in ((clang, "clang++.exe"), (inc, "include"), (lib, "lib")):
        if not p.exists():
            print(f"[ERROR] ROCm 组件缺失: {label} -> {p}")
            return 1
    if not hipblaslt_implib.is_file():
        print(f"[ERROR] 缺少 {hipblaslt_implib}（需要完整 ROCm Windows SDK，包含 hipBLASLt 导入库）")
        return 1

    vcvars = find_vcvars()
    if vcvars is None:
        print("[ERROR] 未找到 MSVC vcvars64.bat。请安装 Visual Studio 2022 Build Tools（含 C++ 生成工具），")
        print("        或设置环境变量 AETHER_VCVARS64 指向 vcvars64.bat。")
        return 1

    src = hc.REPO_DIR / "aether" / "src"
    out = Path(args.out) if args.out else (hc.REPO_DIR / "aether" / "build" / ("aether_prof.exe" if args.prof else "aether.exe"))
    out.parent.mkdir(parents=True, exist_ok=True)

    def q(p: Path | str) -> str:
        return f'"{p}"'

    args_list = [
        str(clang), "-x", "hip", "-std=c++20", "-O3", "-ffast-math", "-D_CRT_SECURE_NO_WARNINGS",
        f"--rocm-path={rocm}", f"--rocm-device-lib-path={device_libs}",
        *[f"--offload-arch={a}" for a in ARCHS],
        f"-I{inc}", f"-I{src}",
        str(src / "main.cpp"),
        "-x", "none", f"-L{lib}", "-lamdhip64", "-lrocblas", str(hipblaslt_implib), "-lws2_32",
        "-o", str(out),
    ]
    print(f"[build] ROCm  : {rocm}")
    print(f"[build] vcvars: {vcvars}")
    print(f"[build] output: {out}")

    env = msvc_env_from_vcvars(vcvars)
    if env is not None:
        # Direct clang++ invocation with a manually composed MSVC/SDK environment
        # (works even when vcvars64.bat cannot run, e.g. restricted sandboxes).
        cp = subprocess.run(args_list, capture_output=True, text=True, errors="replace", env=env)
    else:
        bat = out.parent / "_build_aether_tmp.bat"
        bat.write_text(
            "@echo off\r\n"
            f'call "{vcvars}" >nul\r\n'
            + " ".join(q(a) for a in args_list) + "\r\n"
            + "exit /b %ERRORLEVEL%\r\n",
            encoding="ascii",
        )
        try:
            cp = subprocess.run(["cmd", "/c", str(bat)], capture_output=True, text=True, errors="replace")
        finally:
            try:
                bat.unlink()
            except OSError:
                pass
    if cp.stdout.strip():
        print(cp.stdout.rstrip())
    if cp.stderr.strip():
        print(cp.stderr.rstrip(), file=sys.stderr)
    ok = cp.returncode == 0 and out.is_file()
    print(f"[build] BUILD_EXIT={cp.returncode} {'OK' if ok else 'FAILED'}")
    return 0 if ok else cp.returncode or 1


if __name__ == "__main__":
    sys.exit(main())
