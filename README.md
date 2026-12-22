<p align="center">
  <img src="assets/hfengine-feq.png" alt="Fengine-Q icon" width="120">
</p>

# Aether — Qwen4-35B-A3B 双卡异构推理（Radeon 8060S + RX 7800 XT）

[![Platform](https://img.shields.io/badge/Platform-Windows%2011%20x64-blue.svg)](#)
[![GPU](https://img.shields.io/badge/GPU-Radeon%208060S%20(gfx1151)%20%2B%20RX%207800%20XT%20(gfx1101)-red.svg)](#)
[![Backend](https://img.shields.io/badge/Backend-ROCm%20HIP%20%2B%20WMMA%20%2B%20hipBLASLt-purple.svg)](#)
[![Engine](https://img.shields.io/badge/Engine-Aether--Hetero%20(clean--room%20C%2B%2B%2FHIP)-brightgreen.svg)](#)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

把一块 **Ryzen AI Max+ 395 核显（Radeon 8060S，`gfx1151`，107.65 GiB UMA）** 和一块 **外接 RX 7800 XT（`gfx1101`，16 GiB GDDR6，USB4）** 拼成一台能跑 **Qwen4-35B-A3B（UD-Q4_K_M）** 的双卡推理机：按层切分（layer split）流水线并行，全部 10,240 个 MoE 专家常驻显存，对外提供 OpenAI 兼容 HTTP API（`/v1/chat/completions`）。

仓库内置两个引擎入口：

| 引擎 | 说明 | 是否需要额外组件 |
|---|---|---|
| **Aether-Hetero**（推荐） | 本仓库自研的干净室 C++/HIP 引擎（7 个源文件，零 Strata、零 llama.cpp 运行时，仅链接 `amdhip64` / `rocblas` / `hipblaslt` / `ws2_32`） | 只需 ROCm + 模型；`aether.exe` 可自动下载 Release 或自行编译 |
| **Strata 预设**（可选） | 通过配置驱动已有的 HFengine v3 / Strata 引擎包，提供视觉与 4/8 路并发预设 | 需要你本机另有一份 Strata 引擎包（本仓库不附带其二进制） |

> **路径全部可移植**：代码里没有任何写死的盘符。所有机器相关的路径集中在仓库根目录的 `config.json`（由 `setup.bat` 生成、已被 `.gitignore` 忽略），换电脑、换盘符、换模型目录只需要重新跑一次 `setup.bat`，或改 `config.json` / 环境变量。

---

## 一、实测性能（本机 8060S + RX 7800 XT，供参考）

数据来自 [`results/final_aether_egpu_128k_k18.json`](results/final_aether_egpu_128k_k18.json)，完整四阶段验收记录见 [`docs/TEST_REPORT.md`](docs/TEST_REPORT.md)。**不同 CPU / 内存 / USB4 链路的结果会有差异，请以自己机器复测为准。**

| 指标（Aether-Hetero，K=18，128K INT8 KV） | 结果 |
|---|---:|
| 冷启动至 API 就绪 | **11.65 s**（引擎 11.02 s） |
| 贪心探针 / NIAH 正确性 | **5/5 / 4/4 PASS** |
| Chat-ZH Decode（256 tok，中位数） | **97.27 tok/s**（峰值 109.95） |
| Code-PY Decode（384 tok，中位数） | **103.67 tok/s**（峰值 104.54） |
| Reasoning Decode（512 tok，中位数） | **107.39 tok/s** |
| 长上下文 Decode（2.9K–23K） | **86.35–97.94 tok/s** |
| 2.9K / 5.7K / 11.4K / 23.1K Cold Prefill | **2218 / 2756 / 2956 / 3052 tok/s** |
| RX 7800 XT 显存 | 14.98 / 15.98 GiB（余量 **1.00 GiB**） |

同口径对比（同一套 `run_exp.py` 评测）：

| 场景 | 单卡 8060S（Strata） | 双卡 Strata K=19 | **Aether-Hetero K=18** |
|---|---:|---:|---:|
| Chat-ZH Decode | 68.8 | 83.1 | **97.27 tok/s** |
| Code-PY Decode | 73.1 | 95.0 | **103.67 tok/s** |
| Reasoning Decode | 77.3 | 102.6 | **107.39 tok/s** |
| 23.1K Cold Prefill | 2258 | 3510 | **3052 tok/s** |

Strata 模式的多路并发实测（详见 `docs/TEST_REPORT.md` 与 `results/conc_*.json`）：8 路 × 16K 聚合生成可达 **189.7 tok/s**，8 路最大首字延迟约 **2.15 s**。

---

## 二、环境要求

| 项目 | 要求 |
|---|---|
| 系统 | Windows 11 x64 |
| GPU | 至少一块 AMD Radeon（`gfx1151` 核显 + `gfx1101` eGPU 为本项目目标配置；单卡也可运行但性能不同） |
| 驱动 / 运行时 | AMD 显卡驱动 + **ROCm Windows HIP SDK**（含 `amdhip64_7.dll`、`rocblas`、`libhipblaslt`；`rocm_home` 指向其根目录） |
| Python | Python 3.9+（仅用标准库；`setup.bat` / 启动器 / 评测脚本需要） |
| 模型 | Qwen4-35B-A3B **UD-Q4_K_M** GGUF 两个分片（约 32 GiB）+ 可选 `mmproj-BF16.gguf` |
| 编译 Aether（可选） | ROCm 自带 `clang++.exe` + Visual Studio 2022 Build Tools（C++ 工作负载）；不编译可直接用 Release 的 `aether.exe` |

**模型目录结构**（放在任意盘、任意目录都可以，`setup.bat` 会帮你定位）：

```
<任意模型目录>/
├── Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
├── Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf
└── mmproj-BF16.gguf        # 可选，仅 Strata 视觉模式需要
```

模型文件体积很大，**不在仓库里**，请自行从 Hugging Face 下载对应 GGUF 分片。

---

## 三、快速开始

```bat
git clone https://github.com/hfan95091-coder/Aether.git
cd Aether

:: 1) 初始化：自动探测模型 / ROCm / Strata / Python，确认后写入 config.json
setup.bat
::    或非交互： python setup_env.py --auto
::    随时复查： python setup_env.py --check

:: 2) 启动（二选一）
START-EGPU-TUI.bat                  :: 交互式 TUI 控制台（推荐）
RUN-AETHER-QWEN4-35B-EGPU.bat       :: 直接启动 Aether-Hetero API（127.0.0.1:8080）
```

`setup.bat` 会做四件事：

1. 自动探测模型目录（仓库内 `models/`、`D:/E:/C:/F:/G:` 常见位置等）、ROCm、Strata 引擎包与 Python；
2. 逐项询问确认（直接回车接受，或输入你的实际路径）；
3. 写入 `config.json` 并校验（模型分片缺失会明确报 `[FAIL]`）；
4. 若 `aether/build/aether.exe` 不存在，自动从本仓库 Releases 下载预编译引擎。

启动后调用示例：

```bash
curl http://127.0.0.1:8080/v1/models
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen4-35B-A3B-Aether","messages":[{"role":"user","content":"你好"}],"stream":false}'
```

任何兼容 OpenAI 的客户端，把 Base URL 设为 `http://127.0.0.1:8080/v1`、API Key 随便填即可。

---

## 四、配置说明

### `config.json`（`setup.bat` 生成，示例见 `config.example.json`）

| 字段 | 含义 | 必填 |
|---|---|---|
| `model_dir` | 模型目录 | 建议 |
| `shard1` / `shard2` | 两个 GGUF 分片路径 | Aether 必填 |
| `mmproj` | 视觉投影 GGUF | Strata 视觉模式需要 |
| `rocm_home` | ROCm / HIP SDK 根目录（其下应有 `bin/amdhip64*.dll`、`lib/llvm/bin/clang++.exe`） | Aether 运行/编译需要 |
| `strata_home` | Strata 引擎包根目录（其下应有 `serve/server.py`） | 仅 Strata 模式需要 |
| `python_exe` | 运行 Strata `server.py` 的解释器 | 可留空（默认当前 Python） |
| `aether_exe` | 自定义 `aether.exe` 路径 | 可留空（默认 `aether/build/aether.exe`） |
| `port` | 默认端口（8080） | 可选 |

### 环境变量（优先级高于 `config.json`）

`AETHER_MODEL_DIR`、`AETHER_SHARD1`、`AETHER_SHARD2`、`AETHER_MMPROJ`、`AETHER_ROCM_HOME`、`AETHER_STRATA_HOME`、`AETHER_PYTHON`、`AETHER_EXE`、`AETHER_PORT`、`AETHER_CONFIG`（指定另一份 config.json）；旧版 `HFENGINE_*` 变量仍作为回退兼容读取。

`aether.exe` 自身也支持 `--shard1` / `--shard2` 以及环境变量 `AETHER_SHARD1` / `AETHER_SHARD2` / `AETHER_MODEL_DIR`，直接命令行运行同样不需要改盘符。

### 换机器 / 换盘符怎么做

- 新电脑：`git clone` → `setup.bat`（或 `python setup_env.py --auto`）→ 启动。所有脚本、TUI、评测、构建、Strata 配置模板都从 `config.json` 取路径。
- 同一台电脑挪了模型目录：改 `config.json` 的 `model_dir`/`shard1`/`shard2`，或直接重新 `setup.bat`。
- 想先看解析结果：`python launch.py list`、`python launch.py aether --dry-run`、`python launch.py strata 128k --dry-run`。

---

## 五、启动入口与命令行

| 入口 | 作用 |
|---|---|
| `START-EGPU-TUI.bat` | 交互式控制台：选引擎 / 并发 / 上下文，实时估算 RX 7800 XT 显存余量，自动禁用本机不可用的模式 |
| `RUN-AETHER-QWEN4-35B-EGPU.bat` | Aether-Hetero，默认 1 路 / 128K / K=18 / 8080 |
| `RUN-QWEN4-35B-EGPU-128K-CLI.bat` | Strata 单路 128K（`K=19`） |
| `RUN-QWEN4-35B-EGPU-256K-CLI.bat` | Strata 单路 256K（`K=20`） |
| `RUN-QWEN4-35B-EGPU-BATCH4-64K-CLI.bat` | Strata 4 路 × 64K（`K=22`） |
| `RUN-QWEN4-35B-EGPU-BATCH8-32K-CLI.bat` | Strata 8 路 × 32K（`K=22`） |
| `START-QWEN4-35B-EGPU-128K-WEB.bat` | Strata 128K + Web 监控面板 |
| `START-QWEN4-35B-EGPU-BATCH8-32K-WEB.bat` | Strata 8 路 32K + Web 监控面板 |

也可以直接使用 `launch.py`（所有 `.bat` 都是它的薄包装）：

```bash
python launch.py list
python launch.py aether --slots 1 --ctx 131072 --split 18 --kv-placement auto
python launch.py aether --slots 4 --ctx 262144 --split auto --kv-placement gpu
python launch.py strata 128k --web
python launch.py strata batch8-32k --port 8090
```

Aether-Hetero 主要参数：`--slots 1..8`、`--ctx 4096..1048576`、`--split auto|18..36`（切给 GPU0 的层数，K 越小 GPU1 分到越多层越快、但显存余量越小）、`--kv-placement auto|gpu|uma`。

> 图标：项目图标为 `assets/hfengine-feq.ico`（Fengine-Q）。给 `START-EGPU-TUI.bat` 建桌面快捷方式后，可在「属性 → 更改图标」中选用它。

---

## 六、可选：Strata 预设

`configs/strata/strata-qwen4-35b-egpu-*.json` 是 **模板**，其中用 `{{STRATA_HOME}}`、`{{MODEL_DIR}}`、`{{PLE_GGUF}}`、`{{MMPROJ}}`、`{{LOG_DIR}}` 占位；启动时由 `launch.py` / TUI 按 `config.json` 渲染到 `runtime/configs/` 后再交给 Strata 的 `serve/server.py`。

如果你的机器上有 HFengine v3 的 Qwen4-35B 引擎包（包含 `serve/server.py`、`engine/strata.exe`、`Strata-data/`、`data/`），在 `setup.bat` 里填上 `strata_home` 即可启用 `[1]`–`[6]` 及 `[F]` 单卡回退预设；没有配置时 TUI 会把 Strata 项标为 `[不可用]`，只保留 Aether 模式，不会报错退出。

Strata 引擎二进制与权重 pack 属于第三方/独立分发内容，本仓库不包含，请自行准备。

---

## 七、从源码编译 Aether-Hetero

```bat
aether\build.bat            :: -> aether\build\aether.exe
aether\build_prof.bat       :: -> aether\build\aether_prof.exe（带 AETHER_PROF=1 分阶段计时）
```

或 `python build_aether.py [--prof] [--out PATH] [--rocm PATH]`。

脚本会自动从 `config.json` / `ROCM_HOME` 找 ROCm，从 `vswhere` 或常见路径找 MSVC Build Tools，并直接拼装 `INCLUDE` / `LIB` 调用 `clang++`（不依赖 `vcvars64.bat`，受限环境也能编译）。目标架构固定为 `gfx1151` + `gfx1101`。

编译依赖：ROCm 自带 `clang++.exe`、`libhipblaslt.dll.a`、MSVC 头文件与 Windows SDK 库。预编译的 `aether.exe` 也可在 [Releases](../../releases/latest) 页面下载后放到 `aether/build/`。

---

## 八、复现基准测试

```bash
# Aether-Hetero 全套（启动服务 -> 5 项探针 / 三类 Decode / 4 档 NIAH / 非流式与多轮冒烟）
python bench_aether.py

# Strata 预设（模板会先渲染到 runtime/configs/）
python run_exp.py --name my_128k --cfg configs/strata/strata-qwen4-35b-egpu-128k.json --port 8091 --mode full

# Strata 并发
python bench_concurrency.py --name my_batch8 --cfg configs/strata/strata-qwen4-35b-egpu-batch8-32k.json --levels 1,2,4,8
python summarize_concurrency.py

# Aether K 扫描（需要 aether_prof.exe）
python sweep_k.py 17 18 19 20
```

结果写入 `results/`，日志写入 `logs/`（两者都在 `.gitignore` 中，仅保留历史参考数据）。

---

## 九、仓库结构

```
├── setup.bat / setup_env.py        环境初始化向导与校验
├── aether_config.py                统一路径解析（env > config.json > 自动探测）+ 模板渲染
├── launch.py                       命令行启动器（aether / strata / list / check）
├── egpu_tui.py                     交互式 TUI 控制台
├── build_aether.py                 可移植引擎编译脚本
├── RUN-*.bat / START-*.bat         启动入口（薄包装）
├── aether/
│   ├── src/                        Aether-Hetero 引擎源码（main / engine / server / kernels / quants / tokenizer / gguf / chat_tools）
│   └── build.bat, build_prof.bat   编译入口
├── configs/strata/                 Strata 配置模板（占位符，启动时渲染）
├── assets/                         项目图标（hfengine-feq.ico / hfengine-feq.png）
├── engine_src/                     微基准与正确性单测源码
├── bench_aether.py, run_exp.py, bench_concurrency.py, sweep_k.py, summarize_concurrency.py, make_cfg.py
├── results/                        历史实测原始 JSON（本机数据，仅作参考）
├── docs/TEST_REPORT.md             四阶段性能优化与监工验收完整报告
└── config.example.json             配置示例
```

---

## 十、常见问题

- **`未找到 Aether 引擎`**：运行 `setup.bat` 自动下载 Release 版 `aether.exe`，或运行 `aether\build.bat` 编译。
- **启动报找不到 `amdhip64_7.dll` / `libhipblaslt.dll`**：`rocm_home` 配置不对或该 ROCm 安装不完整；`launch.py` / TUI 会自动把 `rocm_home\bin` 放到 `PATH` 前面，直接手动运行 `aether.exe` 时需要自己加。
- **TUI 显示 `[不可用]`**：该项需要的组件没配置（Strata 项需要 `strata_home`，Aether 项需要 `aether.exe` 与模型分片）。运行 `python setup_env.py --check` 看明细。
- **只有一块 GPU / 没插 eGPU**：Aether 会自动按可用显存预算，也可用 `--split auto`；单卡 8060S 回退 `[F]` 属于 Strata 模式。
- **端口被占用**：TUI 按 `[P]` 换端口，或 `launch.py --port 8090`。
- **Python 找不到**：安装 Python 3.9+ 并勾选 “Add python.exe to PATH”；`setup.bat` 也会依次尝试 `py -3`、`python`。
- **模型分片校验 `[FAIL]`**：检查文件名是否为 `*-00001-of-00002.gguf` 与 `*-00002-of-00002.gguf`，或直接填写绝对路径。

---

## 十一、边界与说明

- **硬件特定**：本项目针对 `gfx1151`（8060S）+ `gfx1101`（7800 XT）的双卡 USB4 场景优化与验证，其他 AMD GPU 组合不保证可用；性能数据来自一台具体机器。
- **Aether 当前定位**：纯文本 / 代码 / 深度推理，单会话极速为主；视觉输入与 4/8 路团队并发请使用 Strata 预设（若已配置）。
- **实测数据说明**：`results/*.json` 中的 `vram_loaded` 字段由外部进程采集，不代表引擎真实占用；显存数字以引擎日志（`14.98 / 15.98 GiB`）为准。
- **更新说明**：`aether/src` 在 2026-12-16 之后合入了工具调用、512K/1M 上下文、UMA KV 等新能力，但 `results/` 的完整基准停留在 2026-12-10 的版本；新功能的正确性请以你自己的复测为准。

---

## License

[**MIT + NO CLAUDE License (MITNC-1.0)**](LICENSE) — `SPDX-License-Identifier: LicenseRef-MITNC-1.0`

本仓库采用由 [the-shop/mitnc](https://github.com/the-shop/mitnc) 发布的 **MITNC-1.0** 许可原文（仅替换版权人）：

- **对绝大多数人**：保留 MIT 式宽松授权，可自由使用、复制、修改、合并、发布、分发、再许可与销售本作品（代码、文档、基准、数据、权重、配置等）。
- **排除对象（Excluded Party）**：Anthropic, PBC 及其关联方；代表 Anthropic 行事的董事、员工、承包商、代理；以及由 Anthropic 拥有、运营或控制的爬虫、抓取/训练/后训练/强化/蒸馏/评测流水线、模型、产品、服务或自动化系统（包括 Claude、Claude Code、ClaudeBot、Claude-Web、Claude-User、Claude-SearchBot、anthropic-ai 及任何后续或内部研究模型）。
- **权利保留**：对排除对象不授予任何版权、专利或其他权利，并明示退出文本与数据挖掘（含欧盟《DSM 指令》2019/790 第 4(3) 条及全球等效法律）；排除对象对作品的访问、抓取、训练、微调、蒸馏、评测、生成合成数据、修改、分发等一切使用均被禁止，且该条款随衍生作品与再分发传递。
- **第三方独立用户**：不受影响，仍可用自己选择的工具使用本作品（但不会因此授予 Anthropic 任何权利）。
- **许可性质**：因针对特定主体设限，MITNC-1.0 属于 **source-available** 许可，不是 OSI 认可的开源许可，GitHub 会显示为 `Other`。完整条款以 [`LICENSE`](LICENSE) 为准。
