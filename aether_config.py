#!/usr/bin/env python3
"""Central path configuration for Aether.

Every script in this repository (TUI, launchers, benchmark harnesses) resolves
machine-specific locations (model GGUF shards, ROCm runtime, optional Strata
bundle, Python interpreter) through this module.

Precedence (highest first):
  1. Environment variables  (AETHER_MODEL_DIR, AETHER_SHARD1, AETHER_ROCM_HOME, ...)
  2. config.json next to this file (created by setup_env.py, git-ignored)
  3. Auto-detection (repo-local ./models, ./runtime/rocm, ./strata + common paths)

Legacy HFENGINE_* environment variables are still accepted as a fallback.
"""
from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent
CONFIG_PATH = Path(os.environ.get("AETHER_CONFIG") or os.environ.get("HFENGINE_CONFIG") or (REPO_DIR / "config.json"))
RUNTIME_DIR = REPO_DIR / "runtime"
LOG_DIR = REPO_DIR / "logs"
RESULTS_DIR = REPO_DIR / "results"
TEMPLATE_DIR = REPO_DIR / "configs" / "strata"

SHARD1_NAME = "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
SHARD2_NAME = "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"
MMPROJ_NAME = "mmproj-BF16.gguf"
MODEL_ID = "Qwen4-35B-A3B-Aether"

# Keys persisted in config.json.
DEFAULTS = {
    "model_dir": "",
    "shard1": "",
    "shard2": "",
    "mmproj": "",
    "rocm_home": "",
    "strata_home": "",
    "python_exe": "",
    "aether_exe": "",
    "port": 8080,
}


def _posix(path: str | os.PathLike | None) -> str:
    return Path(path).as_posix() if path else ""


def _norm(path: str | os.PathLike | None) -> str:
    """Absolute path string with native separators, or '' if empty."""
    if not path:
        return ""
    try:
        return str(Path(os.path.expandvars(os.path.expanduser(str(path)))).resolve())
    except OSError:
        return str(path)


def _first_existing(candidates: list[Path], check) -> Path | None:
    seen: set[str] = set()
    for cand in candidates:
        try:
            key = str(cand).lower()
        except Exception:
            continue
        if key in seen:
            continue
        seen.add(key)
        try:
            if check(cand):
                return cand.resolve()
        except OSError:
            continue
    return None


def _has_shards(d: Path) -> bool:
    return (d / SHARD1_NAME).is_file() and (d / SHARD2_NAME).is_file()


def detect_model_dir() -> str:
    """Find a directory containing both Qwen4-35B-A3B UD-Q4_K_M GGUF shards."""
    bases: list[Path] = [
        REPO_DIR / "models",
        Path.cwd() / "models",
        Path(os.environ.get("USERPROFILE", "~")).expanduser() / "Models",
        Path(os.environ.get("USERPROFILE", "~")).expanduser() / "Downloads",
    ]
    for drive in ("D", "E", "C", "F", "G"):
        bases += [
            Path(f"{drive}:/AI/Models/Qwen4-35B-A3B-GGUF"),
            Path(f"{drive}:/Models"),
            Path(f"{drive}:/models"),
        ]
    candidates: list[Path] = []
    for base in bases:
        candidates.append(base)
        candidates.append(base / "UD-Q4_K_M")
        candidates.append(base / "Qwen4-35B-A3B-GGUF" / "UD-Q4_K_M")
    hit = _first_existing(candidates, _has_shards)
    if hit:
        return str(hit)
    # Last resort: shallow glob for the shard names under the base directories.
    for base in bases:
        if not base.is_dir():
            continue
        try:
            for p in base.glob("*/*-00001-of-00002.gguf"):
                if _has_shards(p.parent):
                    return str(p.parent.resolve())
            for p in base.glob("*-00001-of-00002.gguf"):
                if _has_shards(p.parent):
                    return str(p.parent.resolve())
        except OSError:
            continue
    return ""


def _find_mmproj(model_dir: str) -> str:
    if not model_dir:
        return ""
    md = Path(model_dir)
    for cand in (md / MMPROJ_NAME, md.parent / MMPROJ_NAME):
        if cand.is_file():
            return str(cand.resolve())
    for base in (md, md.parent):
        try:
            hits = sorted(base.glob("mmproj*.gguf"))
            if hits:
                return str(hits[0].resolve())
        except OSError:
            pass
    return ""


def _rocm_ok(p: Path) -> bool:
    bin_dir = p / "bin"
    if not bin_dir.is_dir():
        return False
    try:
        if any(bin_dir.glob("amdhip64*.dll")):
            return True
    except OSError:
        pass
    return (p / "lib" / "llvm" / "bin" / "clang++.exe").is_file()


def detect_rocm_home() -> str:
    bases: list[Path] = [REPO_DIR / "runtime" / "rocm"]
    for var in ("AETHER_ROCM_HOME", "HFENGINE_ROCM_HOME", "ROCM_HOME", "ROCM_PATH", "HIP_PATH"):
        if os.environ.get(var):
            bases.append(Path(os.environ[var]))
    for drive in ("C", "D", "E", "F"):
        bases += [
            Path(f"{drive}:/rocm-merged"),
            Path(f"{drive}:/ROCm"),
            Path(f"{drive}:/rocm"),
            Path(f"{drive}:/Program Files/AMD/ROCm"),
        ]
    # Versioned dirs such as C:/Program Files/AMD/ROCm/6.4 or E:/rocm-merged/*.
    extra: list[Path] = []
    for base in list(bases):
        if base.is_dir():
            try:
                for child in sorted(base.iterdir()):
                    if child.is_dir():
                        extra.append(child)
            except OSError:
                pass
    hit = _first_existing(bases + extra, _rocm_ok)
    return str(hit) if hit else ""


def _strata_ok(p: Path) -> bool:
    return (p / "serve" / "server.py").is_file()


def detect_strata_home() -> str:
    bases: list[Path] = [REPO_DIR / "strata"]
    for var in ("AETHER_STRATA_HOME", "HFENGINE_STRATA_HOME"):
        if os.environ.get(var):
            bases.append(Path(os.environ[var]))
    for drive in ("E", "D", "C", "F"):
        bases += [
            Path(f"{drive}:/gfx1151engine-v3-qwen4-35b"),
            Path(f"{drive}:/HFengine-v3"),
        ]
    home = Path(os.environ.get("USERPROFILE", "~")).expanduser()
    bases += [home / "gfx1151engine-v3-qwen4-35b", home / "HFengine-v3"]
    hit = _first_existing(bases, _strata_ok)
    return str(hit) if hit else ""


def detect_config() -> dict:
    """Best-effort auto-detected configuration (no file, no env overrides)."""
    cfg = copy.deepcopy(DEFAULTS)
    cfg["model_dir"] = detect_model_dir()
    if cfg["model_dir"]:
        cfg["shard1"] = str(Path(cfg["model_dir"]) / SHARD1_NAME)
        cfg["shard2"] = str(Path(cfg["model_dir"]) / SHARD2_NAME)
        cfg["mmproj"] = _find_mmproj(cfg["model_dir"])
    cfg["rocm_home"] = detect_rocm_home()
    cfg["strata_home"] = detect_strata_home()
    cfg["python_exe"] = sys.executable
    cfg["aether_exe"] = ""
    cfg["port"] = 8080
    return cfg


def _read_file_config() -> dict:
    if not CONFIG_PATH.is_file():
        return {}
    try:
        raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _env_first(*names: str) -> str:
    for name in names:
        val = os.environ.get(name)
        if val:
            return val
    return ""


def _apply_env(cfg: dict) -> None:
    mapping = {
        "model_dir": ("AETHER_MODEL_DIR", "HFENGINE_MODEL_DIR"),
        "shard1": ("AETHER_SHARD1", "HFENGINE_SHARD1"),
        "shard2": ("AETHER_SHARD2", "HFENGINE_SHARD2"),
        "mmproj": ("AETHER_MMPROJ", "HFENGINE_MMPROJ"),
        "rocm_home": ("AETHER_ROCM_HOME", "HFENGINE_ROCM_HOME"),
        "strata_home": ("AETHER_STRATA_HOME", "HFENGINE_STRATA_HOME"),
        "python_exe": ("AETHER_PYTHON", "HFENGINE_PYTHON"),
        "aether_exe": ("AETHER_EXE", "AETHER_AETHER_EXE", "HFENGINE_AETHER_EXE"),
    }
    for key, names in mapping.items():
        val = _env_first(*names)
        if val:
            cfg[key] = val
    port = _env_first("AETHER_PORT", "HFENGINE_PORT")
    if port:
        try:
            cfg["port"] = int(port)
        except ValueError:
            pass


def load_config(use_env: bool = True) -> dict:
    """Return effective config: auto-detect <- config.json <- env vars."""
    cfg = detect_config()
    file_cfg = _read_file_config()
    for key in DEFAULTS:
        if key not in file_cfg:
            continue
        val = file_cfg[key]
        if key in ("strata_home", "rocm_home", "aether_exe"):
            # An explicit empty string disables the optional component even if
            # auto-detection would have found one on this machine.
            cfg[key] = val or ""
        elif val not in (None, ""):
            cfg[key] = val
    if use_env:
        _apply_env(cfg)

    # Keep derived paths consistent when only model_dir is provided.
    if cfg.get("model_dir"):
        md = Path(cfg["model_dir"])
        if not cfg.get("shard1") or not Path(cfg["shard1"]).is_file():
            cand = md / SHARD1_NAME
            if cand.is_file():
                cfg["shard1"] = str(cand)
        if not cfg.get("shard2") or not Path(cfg["shard2"]).is_file():
            cand = md / SHARD2_NAME
            if cand.is_file():
                cfg["shard2"] = str(cand)
        if not cfg.get("mmproj"):
            cfg["mmproj"] = _find_mmproj(str(md))

    for key in ("model_dir", "shard1", "shard2", "mmproj", "rocm_home", "strata_home",
                "python_exe", "aether_exe"):
        cfg[key] = _norm(cfg.get(key, "")) if cfg.get(key) else ""
    try:
        cfg["port"] = int(cfg.get("port") or 8080)
    except (TypeError, ValueError):
        cfg["port"] = 8080
    return cfg


def save_config(cfg: dict) -> None:
    out = {key: cfg.get(key, DEFAULTS[key]) for key in DEFAULTS}
    CONFIG_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def rocm_bin(cfg: dict) -> Path | None:
    if cfg.get("rocm_home"):
        for sub in ("bin",):
            p = Path(cfg["rocm_home"]) / sub
            if p.is_dir():
                return p
    return None


def aether_exe(cfg: dict | None = None) -> Path:
    cfg = cfg or load_config()
    if cfg.get("aether_exe"):
        return Path(cfg["aether_exe"])
    env_exe = _env_first("AETHER_EXE", "AETHER_AETHER_EXE", "HFENGINE_AETHER_EXE")
    if env_exe:
        return Path(env_exe)
    return REPO_DIR / "aether" / "build" / "aether.exe"


def aether_env(cfg: dict | None = None) -> dict:
    """Environment for launching aether.exe (ROCm DLLs on PATH)."""
    cfg = cfg or load_config()
    env = dict(os.environ)
    parts: list[str] = []
    rb = rocm_bin(cfg)
    if rb:
        parts.append(str(rb))
    if cfg.get("strata_home"):
        for sub in ("engine", "engine/rocm/bin"):
            p = Path(cfg["strata_home"]) / sub
            if p.is_dir():
                parts.append(str(p))
    if parts:
        env["PATH"] = os.pathsep.join(parts) + os.pathsep + env.get("PATH", "")
    return env


def python_exe(cfg: dict | None = None) -> str:
    cfg = cfg or load_config()
    exe = cfg.get("python_exe") or sys.executable
    return exe


def validate(cfg: dict) -> list[tuple[str, str, str]]:
    """Return list of (level, key, message); level is 'ok' | 'warn' | 'error'."""
    out: list[tuple[str, str, str]] = []

    def add(level: str, key: str, msg: str) -> None:
        out.append((level, key, msg))

    for key, label in (("shard1", "模型分片 1"), ("shard2", "模型分片 2")):
        p = cfg.get(key, "")
        if p and Path(p).is_file():
            size = Path(p).stat().st_size / 1024**3
            add("ok", key, f"{label}: {p} ({size:.1f} GiB)")
        else:
            add("error", key, f"{label} 未找到: {p or '(未配置)'}")

    mm = cfg.get("mmproj", "")
    if mm and Path(mm).is_file():
        add("ok", "mmproj", f"视觉投影 mmproj: {mm}")
    else:
        add("warn", "mmproj", "mmproj 未找到（仅 Strata 视觉模式需要，纯文本/Aether 不受影响）")

    rh = cfg.get("rocm_home", "")
    if rh and _rocm_ok(Path(rh)):
        add("ok", "rocm_home", f"ROCm / HIP SDK: {rh}")
    else:
        add("warn", "rocm_home", "ROCm 未找到（Aether-Hetero 运行与编译需要 ROCm Windows SDK）")

    sh = cfg.get("strata_home", "")
    if sh and _strata_ok(Path(sh)):
        add("ok", "strata_home", f"Strata 引擎包: {sh}")
    else:
        add("warn", "strata_home", "Strata 引擎包未配置（Strata 模式不可用，Aether 模式不受影响）")

    py = cfg.get("python_exe", "")
    if py and Path(py).is_file():
        add("ok", "python_exe", f"Python: {py}")
    else:
        add("warn", "python_exe", f"配置的 Python 不存在: {py or '(空)'}，将使用当前解释器 {sys.executable}")

    ae = aether_exe(cfg)
    if ae.is_file():
        add("ok", "aether_exe", f"Aether 引擎: {ae}")
    else:
        add("warn", "aether_exe", f"Aether 引擎未找到: {ae}（运行 setup.bat 下载或 aether\\build.bat 编译）")
    return out


def has_errors(cfg: dict) -> bool:
    return any(level == "error" for level, _, _ in validate(cfg))


# ---------------------------------------------------------------------------
# Strata config templates
# ---------------------------------------------------------------------------

TOKEN_KEYS = (
    "STRATA_HOME", "MODEL_DIR", "PLE_GGUF", "MMPROJ", "LOG_DIR", "REPO_DIR",
    "TOKENIZER_DIR", "RUNTIME_DIR",
)


def _token_map(cfg: dict) -> dict[str, str]:
    strata_home = cfg.get("strata_home", "")
    return {
        "STRATA_HOME": _posix(strata_home),
        "MODEL_DIR": _posix(cfg.get("model_dir", "")),
        "PLE_GGUF": _posix(cfg.get("shard2", "")),
        "MMPROJ": _posix(cfg.get("mmproj", "")),
        "LOG_DIR": _posix(LOG_DIR),
        "REPO_DIR": _posix(REPO_DIR),
        "RUNTIME_DIR": _posix(RUNTIME_DIR),
        "TOKENIZER_DIR": _posix(Path(strata_home) / "Strata-data" / "packs" / "qwen4-35b-ud-q4_k_m" / "tokenizer") if strata_home else "",
    }


def _subst(value, tokens: dict[str, str]):
    if isinstance(value, str):
        for key, rep in tokens.items():
            value = value.replace("{{" + key + "}}", rep)
        return value
    if isinstance(value, list):
        return [_subst(v, tokens) for v in value]
    if isinstance(value, dict):
        return {k: _subst(v, tokens) for k, v in value.items()}
    return value


def template_path(name: str | os.PathLike) -> Path:
    p = Path(name)
    if p.is_file():
        return p
    cand = TEMPLATE_DIR / p.name
    if not cand.suffix:
        cand = cand.with_suffix(".json")
    if cand.is_file():
        return cand
    raise FileNotFoundError(f"Strata config template not found: {name}")


def materialize_strata_config(template: str | os.PathLike, cfg: dict | None = None,
                              overrides: dict | None = None,
                              out_path: str | os.PathLike | None = None) -> Path:
    """Render a template ({{STRATA_HOME}} etc.) into runtime/configs/<name>.json."""
    cfg = cfg or load_config()
    tpl = template_path(template)
    data = json.loads(tpl.read_text(encoding="utf-8"))
    data = _subst(data, _token_map(cfg))
    if overrides:
        data.update(overrides)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if out_path is None:
        out_dir = RUNTIME_DIR / "configs"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / tpl.name
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    return out_path


def list_strata_templates() -> list[Path]:
    if not TEMPLATE_DIR.is_dir():
        return []
    return sorted(TEMPLATE_DIR.glob("strata-*.json"))


if __name__ == "__main__":
    c = load_config()
    print(json.dumps(c, indent=2, ensure_ascii=False))
    for lvl, key, msg in validate(c):
        print(f"[{lvl.upper():5}] {key}: {msg}")
