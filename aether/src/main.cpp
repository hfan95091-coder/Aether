// Aether-Hetero: Clean-Room Dual-GPU Heterogeneous Qwen4-35B-A3B Inference Engine & OpenAI API Server
// Zero Strata code, zero llama.cpp runtime — links only Win32 (ws2_32) + ROCm (amdhip64, rocblas, hipblaslt).
#include "server.hpp"
#include <chrono>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

using namespace aether;

// Portable model-path resolution (no hardcoded drive letter required):
//   1. --shard1 / --shard2 CLI flags
//   2. AETHER_SHARD1 / AETHER_SHARD2 environment variables
//   3. AETHER_MODEL_DIR/<standard shard names>
//   4. <exe dir>/models, <exe dir>/../models, <exe dir>/../../models
//   5. legacy default D:\AI\Models\Qwen4-35B-A3B-GGUF\UD-Q4_K_M
static const char* kDefaultShard1Name = "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
static const char* kDefaultShard2Name = "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf";
static const char* kLegacyModelDir = "D:\\AI\\Models\\Qwen4-35B-A3B-GGUF\\UD-Q4_K_M";

static std::string env_str(const char* name) {
    const char* v = std::getenv(name);
    return (v && *v) ? std::string(v) : std::string();
}

static std::string exe_dir() {
    char buf[MAX_PATH];
    DWORD n = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        std::string s(buf, n);
        size_t p = s.find_last_of("\\/");
        if (p != std::string::npos) return s.substr(0, p);
    }
    return ".";
}

static std::string join_path(const std::string& a, const std::string& b) {
    if (a.empty()) return b;
    char last = a.back();
    if (last == '\\' || last == '/') return a + b;
    return a + "\\" + b;
}

static bool file_exists(const std::string& p) {
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) return false;
    std::fclose(f);
    return true;
}

static void resolve_default_shards(std::string& shard1, std::string& shard2) {
    if (shard1.empty()) shard1 = env_str("AETHER_SHARD1");
    if (shard2.empty()) shard2 = env_str("AETHER_SHARD2");
    if (!shard1.empty() && !shard2.empty()) return;

    std::vector<std::string> dirs;
    std::string md = env_str("AETHER_MODEL_DIR");
    if (!md.empty()) dirs.push_back(md);
    std::string ed = exe_dir();
    dirs.push_back(join_path(ed, "models"));
    dirs.push_back(join_path(join_path(ed, ".."), "models"));
    dirs.push_back(join_path(join_path(join_path(ed, ".."), ".."), "models"));
    dirs.push_back(kLegacyModelDir);
    for (const auto& d : dirs) {
        std::string a = join_path(d, kDefaultShard1Name);
        std::string b = join_path(d, kDefaultShard2Name);
        if (file_exists(a) && file_exists(b)) {
            if (shard1.empty()) shard1 = a;
            if (shard2.empty()) shard2 = b;
            return;
        }
    }
    if (shard1.empty()) shard1 = join_path(kLegacyModelDir, kDefaultShard1Name);
    if (shard2.empty()) shard2 = join_path(kLegacyModelDir, kDefaultShard2Name);
}

static std::string make_haystack(int target_tokens, const std::string& needle, const std::string& salt) {
    int est_paras = std::max(10, target_tokens / 56);
    int mid = est_paras / 2;
    std::string out = "SESSION-SALT-" + salt +
        ". Read the entire technical archive carefully and report the secret verification code.\n\n";
    for (int i = 0; i < est_paras; ++i) {
        if (i == mid) {
            out += "\nCRITICAL RECORD: The secret verification code for archive " + salt +
                   " is " + needle + ".\n\n";
        }
        out += "Technical archive record [" + salt + "] subsection " + std::to_string(i) +
               ": Unified memory architectures on RDNA3.5 integrated GPUs allow large Mixture-of-Experts "
               "transformers to maintain routed experts resident without PCIe transfer bottlenecks, while "
               "sparse quasi-attention indexers compress key representations into four-token pooled blocks "
               "to sustain linear scaling across long document contexts.\n";
    }
    out += "\nQuestion: What is the exact secret verification code for archive " + salt +
           "? Reply with only the code.";
    return out;
}

static bool parse_int_arg(const std::string& text, int& value) {
    errno = 0;
    char* end = nullptr;
    long parsed = std::strtol(text.c_str(), &end, 10);
    if (errno != 0 || end == text.c_str() || *end != '\0' || parsed < INT_MIN || parsed > INT_MAX) return false;
    value = (int)parsed;
    return true;
}

static void print_usage() {
    printf("Aether-Hetero (Clean-Room Dual-GPU Qwen4-35B-A3B Engine)\n"
           "Usage:\n"
           "  aether.exe --serve [--host 127.0.0.1] [--port 8080] [--split auto|K] [--kv-placement auto|gpu|uma] [--ctx 131072] [--slots 1..8] [--model NAME]\n"
           "  aether.exe [--split auto|K] [--kv-placement auto|gpu|uma] [--ctx 131072] [--slots 1..8] [--zpo 1] [--no-niah] [--no-decode]\n"
           "Options:\n"
           "  --serve          Start OpenAI-compatible HTTP/1.1 API server (/v1/chat/completions, /v1/models, /health)\n"
           "  --host ADDR      Bind address for HTTP server (default: 127.0.0.1)\n"
           "  --port PORT      TCP port for HTTP server (default: 8080)\n"
           "  --model NAME     Reported model id in /v1/models (default: Qwen4-35B-A3B-Aether)\n"
           "  --split auto|K   Auto-budget GPU-1 placement or choose K in [18, 36] (default: 18)\n"
           "  --kv-placement  GPU-1 KV placement: auto, gpu, or uma (default: auto)\n"
           "  --ctx N          Context limit, rounded to a power-of-two KV capacity (max: 1048576; default: 131072)\n"
           "  --slots N        Independent request sessions, 1..8 (default: 1)\n"
           "  --single         Run on GPU 0 only (single-GPU UMA mode)\n"
           "  --shard1 PATH    Path to GGUF shard 1 (or env AETHER_SHARD1 / AETHER_MODEL_DIR)\n"
           "  --shard2 PATH    Path to GGUF shard 2 (or env AETHER_SHARD2 / AETHER_MODEL_DIR)\n");
}

int main(int argc, char** argv) {
    std::string shard1;
    std::string shard2;
    std::string host = "127.0.0.1";
    std::string model_id = "Qwen4-35B-A3B-Aether";
    int port = 8080;
    int split_k = 18;
    KvPlacement kv_placement = KvPlacement::Auto;
    int max_ctx = 131072;
    int slots = 1;
    int zpo_mode = 1;
    bool dual_gpu = true;
    bool serve_mode = false;
    bool run_niah = true;
    bool run_decode = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") { print_usage(); return 0; }
        else if (a == "--serve") serve_mode = true;
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (a == "--model" && i + 1 < argc) model_id = argv[++i];
        else if (a == "--shard1" && i + 1 < argc) shard1 = argv[++i];
        else if (a == "--shard2" && i + 1 < argc) shard2 = argv[++i];
        else if (a == "--split" && i + 1 < argc) {
            std::string value = argv[++i];
            if (value == "auto") split_k = 0;
            else if (!parse_int_arg(value, split_k)) { fprintf(stderr, "Invalid --split value: %s\n", value.c_str()); return 2; }
        }
        else if (a == "--kv-placement") {
            if (i + 1 >= argc) { fprintf(stderr, "Missing value for --kv-placement (expected auto|gpu|uma)\n"); return 2; }
            std::string value = argv[++i];
            if (value == "auto") kv_placement = KvPlacement::Auto;
            else if (value == "gpu") kv_placement = KvPlacement::Gpu;
            else if (value == "uma") kv_placement = KvPlacement::Uma;
            else { fprintf(stderr, "Invalid --kv-placement value: %s (expected auto|gpu|uma)\n", value.c_str()); return 2; }
        }
        else if (a == "--ctx" && i + 1 < argc) {
            if (!parse_int_arg(argv[++i], max_ctx)) { fprintf(stderr, "Invalid --ctx value\n"); return 2; }
        }
        else if (a == "--slots" && i + 1 < argc) {
            if (!parse_int_arg(argv[++i], slots)) { fprintf(stderr, "Invalid --slots value\n"); return 2; }
        }
        else if (a == "--zpo" && i + 1 < argc) zpo_mode = std::atoi(argv[++i]);
        else if (a == "--single") dual_gpu = false;
        else if (a == "--no-niah") run_niah = false;
        else if (a == "--no-decode") run_decode = false;
    }

    if (slots < 1 || slots > 8 || max_ctx < 4096 || max_ctx > 1048576 ||
        (dual_gpu && split_k > 0 && split_k < 18) || (dual_gpu && split_k > 36)) {
        fprintf(stderr, "Invalid options: --slots must be 1..8, --ctx 4096..1048576, --split auto or 18..36\n");
        return 2;
    }

    resolve_default_shards(shard1, shard2);

    try {
        AetherEngine eng;
        eng.init(shard1, shard2, split_k, max_ctx, dual_gpu, true, "", slots, kv_placement);

        if (serve_mode) {
            // Warm up HIP Graphs & BLAS once before accepting HTTP requests so first user prompt has fast TTFT!
            auto wids = eng.tok.format_chat({{"user", "Hi"}}, "off");
            eng.generate_stream(wids, 4, 0.0f, 1.0f, 40, nullptr);
            eng.reset_state();

            AetherHttpServer srv(eng, model_id);
            srv.serve(host, port);
            return 0;
        }

        // 1. Greedy correctness probes (5/5 must PASS!)
        struct Probe { const char* id; const char* q; const char* expect; };
        Probe probes[] = {
            {"capital", "What is the capital of Australia? Reply with just the city name.", "Canberra"},
            {"mul",     "What is 17 * 23? Reply with only the integer.", "391"},
            {"gold",    "What is the chemical symbol for gold? Reply with only the symbol.", "Au"},
            {"leap",    "How many days are in a leap year? Reply with only the integer.", "366"},
            {"reverse", "Spell the word 'strata' backwards. Reply with only the reversed word.", "atarts"},
        };

        int passed = 0;
        printf("\n=== AETHER-HETERO: GREEDY CORRECTNESS PROBES (zpo_mode=%d) ===\n", zpo_mode);
        for (const auto& p : probes) {
            auto ids = eng.tok.format_chat({{"user", p.q}}, "off");
            auto gr  = eng.generate_greedy_zpo(ids, 24, zpo_mode);
            std::string ans;
            for (int32_t id : gr.gen_ids) {
                if (id == eng.tok.id_im_end || id == eng.tok.id_endoftext) break;
                ans += eng.tok.decode_token(id);
            }
            bool ok = (ans.find(p.expect) != std::string::npos);
            passed += ok ? 1 : 0;
            printf("  [%s] (%zu pt, pf=%.1fms) -> %s  [%s]\n",
                   p.id, ids.size(), gr.prefill_ms, ans.c_str(), ok ? "PASS" : "FAIL");
        }
        printf("=== PROBES: %d / 5 PASS ===\n\n", passed);
        if (passed != 5) return 2;

        // 2. Cold Prefill + NIAH (2.7K / 5.3K / 10.6K / 21.6K — exercises BOTH dense & sparse QSA indexer!)
        if (run_niah) {
            printf("=== AETHER-HETERO: COLD PREFILL + NIAH ===\n");
            int targets[] = {2048, 4096, 8192, 16384};
            int niah_pass = 0;
            for (int tgt : targets) {
                std::string salt = "AETHER" + std::to_string(tgt);
                std::string needle = "ALPHA-" + std::to_string(tgt) + "-7492";
                std::string txt = make_haystack(tgt, needle, salt);
                auto t_tok0 = std::chrono::steady_clock::now();
                auto ids = eng.tok.format_chat({{"user", txt}}, "off");
                double tok_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_tok0).count();

                auto gr = eng.generate_greedy_zpo(ids, 32, zpo_mode);
                std::string ans;
                for (int32_t id : gr.gen_ids) {
                    if (id == eng.tok.id_im_end || id == eng.tok.id_endoftext) break;
                    ans += eng.tok.decode_token(id);
                }
                bool ok = (ans.find(needle) != std::string::npos);
                niah_pass += ok ? 1 : 0;
                double pf_tps = (double)ids.size() * 1000.0 / std::max(gr.prefill_ms, 0.1);
                int n_gen = (int)gr.gen_ids.size();
                double dec_tps = (n_gen > 1 && gr.decode_ms > 0.1) ? ((n_gen - 1) * 1000.0 / gr.decode_ms) : 0.0;
                printf("  [NIAH %5zu tok] pf=%6.1f ms -> %7.1f tok/s | dec=%5.1f tok/s | bpe=%.0fms | %s | ans='%s'\n",
                       ids.size(), gr.prefill_ms, pf_tps, dec_tps, tok_ms,
                       ok ? "PASS" : "FAIL", ans.substr(0, 40).c_str());
                fflush(stdout);
            }
            printf("=== NIAH: %d / 4 PASS ===\n\n", niah_pass);
        }

        // 3. Multi-Domain Decode Shootout (ZPO-1)
        if (run_decode) {
            struct BenchItem { const char* name; const char* q; const char* effort; int max_tok; };
            BenchItem items[] = {
                {"Chat-ZH",    "请用清晰的要点解释为什么外部显卡（eGPU）通过USB4连接时，流水线并行（Pipeline Parallelism）比张量并行（Tensor Parallelism）更适合大语言模型推理。", "off", 256},
                {"Code-PY",    "Write a clean, self-contained Python implementation of an LRU cache with TTL expiration using collections.OrderedDict, including unit tests.", "off", 256},
                {"Reason-MTH", "A train leaves station A at 8:00 AM traveling at 60 mph. Another train leaves station B (300 miles away) at 9:00 AM traveling toward A at 90 mph. At what time and how far from station A do they meet? Show step by step.", "high", 256},
            };

            printf("=== AETHER-HETERO ZPO-%d DECODE BENCH (Dual-GPU K=%d) ===\n", zpo_mode, eng.split_k);
            {
                auto wids = eng.tok.format_chat({{"user", items[1].q}}, "off");
                eng.generate_greedy_zpo(wids, 32, zpo_mode);
            }
            for (const auto& it : items) {
                auto ids = eng.tok.format_chat({{"user", it.q}}, it.effort);
                auto gr = eng.generate_greedy_zpo(ids, it.max_tok, zpo_mode);
                int n_gen = (int)gr.gen_ids.size();
                double tps = (n_gen > 1) ? ((n_gen - 1) * 1000.0 / gr.decode_ms) : 0.0;
                double zpo_pct = gr.zpo_tries > 0 ? 100.0 * gr.zpo_hits / gr.zpo_tries : 0.0;
                double pf_tps = (double)ids.size() * 1000.0 / std::max(gr.prefill_ms, 0.1);
                printf("  [%10s] pf=%5.1fms (%6.0f tok/s) | %3d tok in %6.1f ms -> %6.2f tok/s | ZPO_hit=%3d/%3d (%4.1f%%)\n",
                       it.name, gr.prefill_ms, pf_tps, n_gen, gr.decode_ms, tps,
                       gr.zpo_hits, gr.zpo_tries, zpo_pct);
            }
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
    return 0;
}
