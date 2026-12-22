#pragma once
// Aether-Hetero: Clean-room Win32 mmap multi-shard GGUF v3 reader
// Zero Strata / zero llama.cpp runtime dependencies.

#define NOMINMAX
#include <windows.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace aether {

enum class GgmlType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ4_NL  = 20,
    IQ4_XS  = 23,
    BF16    = 30,
};

inline size_t ggml_block_elems(GgmlType t) {
    switch (t) {
        case GgmlType::F32:    return 1;
        case GgmlType::F16:    return 1;
        case GgmlType::BF16:   return 1;
        case GgmlType::Q4_0:   return 32;
        case GgmlType::Q8_0:   return 32;
        case GgmlType::Q8_1:   return 32;
        case GgmlType::IQ4_NL: return 32;
        case GgmlType::Q4_K:   return 256;
        case GgmlType::Q5_K:   return 256;
        case GgmlType::Q6_K:   return 256;
        case GgmlType::IQ4_XS: return 256;
        default: throw std::runtime_error("Unsupported GGML type: " + std::to_string((uint32_t)t));
    }
}

inline size_t ggml_block_bytes(GgmlType t) {
    switch (t) {
        case GgmlType::F32:    return 4;
        case GgmlType::F16:    return 2;
        case GgmlType::BF16:   return 2;
        case GgmlType::Q4_0:   return 18;
        case GgmlType::Q8_0:   return 34;
        case GgmlType::Q8_1:   return 36;
        case GgmlType::IQ4_NL: return 18;
        case GgmlType::Q4_K:   return 144;
        case GgmlType::Q5_K:   return 176;
        case GgmlType::Q6_K:   return 210;
        case GgmlType::IQ4_XS: return 136;
        default: throw std::runtime_error("Unsupported GGML type: " + std::to_string((uint32_t)t));
    }
}

inline size_t ggml_row_bytes(GgmlType t, int64_t ne0) {
    size_t bs = ggml_block_elems(t);
    size_t bb = ggml_block_bytes(t);
    return (size_t(ne0) / bs) * bb;
}

inline const char* ggml_type_name(GgmlType t) {
    switch (t) {
        case GgmlType::F32:    return "F32";
        case GgmlType::F16:    return "F16";
        case GgmlType::BF16:   return "BF16";
        case GgmlType::Q4_0:   return "Q4_0";
        case GgmlType::Q8_0:   return "Q8_0";
        case GgmlType::Q8_1:   return "Q8_1";
        case GgmlType::Q4_K:   return "Q4_K";
        case GgmlType::Q5_K:   return "Q5_K";
        case GgmlType::Q6_K:   return "Q6_K";
        case GgmlType::IQ4_XS: return "IQ4_XS";
        case GgmlType::IQ4_NL: return "IQ4_NL";
        default:               return "UNK";
    }
}

struct TensorInfo {
    std::string name;
    int32_t     n_dims = 0;
    int64_t     ne[4]  = {1, 1, 1, 1};
    GgmlType    type   = GgmlType::F32;
    uint64_t    offset = 0; // relative to data_base of its shard
    int         shard  = 0;
    const uint8_t* host_ptr = nullptr;
    size_t      nbytes = 0;

    int64_t nrows() const { return ne[1] * ne[2] * ne[3]; }
};

struct MappedFile {
    HANDLE hFile = INVALID_HANDLE_VALUE;
    HANDLE hMap  = nullptr;
    const uint8_t* data = nullptr;
    size_t size = 0;

    bool open(const std::string& path) {
        hFile = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hFile == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER sz{};
        if (!GetFileSizeEx(hFile, &sz)) return false;
        size = (size_t)sz.QuadPart;
        hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hMap) return false;
        data = (const uint8_t*)MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
        return data != nullptr;
    }

    void close() {
        if (data)  { UnmapViewOfFile(data); data = nullptr; }
        if (hMap)  { CloseHandle(hMap); hMap = nullptr; }
        if (hFile != INVALID_HANDLE_VALUE) { CloseHandle(hFile); hFile = INVALID_HANDLE_VALUE; }
    }

    ~MappedFile() { close(); }
    MappedFile() = default;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& o) noexcept {
        hFile = o.hFile; hMap = o.hMap; data = o.data; size = o.size;
        o.hFile = INVALID_HANDLE_VALUE; o.hMap = nullptr; o.data = nullptr; o.size = 0;
    }
};

struct ModelMeta {
    uint32_t block_count = 41;       // 40 trunk + 1 MTP
    uint32_t n_trunk = 40;
    uint32_t n_embd = 2048;
    uint32_t n_head = 16;
    uint32_t n_head_kv = 2;
    uint32_t head_dim = 256;
    uint32_t rope_dim = 64;
    float    rope_freq_base = 10000000.0f;
    float    rms_eps = 1e-6f;
    uint32_t n_experts = 256;
    uint32_t n_experts_used = 8;
    uint32_t n_ff_exp = 512;
    uint32_t n_ff_shexp = 512;
    uint32_t ssm_conv_kernel = 4;
    uint32_t ssm_state_size = 128;
    uint32_t ssm_group_count = 16;
    uint32_t ssm_dt_rank = 32;
    uint32_t ssm_inner_size = 4096;
    uint32_t hc_count = 4;
    uint32_t hc_low_rank = 256;
    uint32_t idx_n_head = 4;
    uint32_t idx_head_dim = 128;
    uint32_t idx_top_k = 2048;
    uint32_t idx_kpool = 4;

    // PLE (blk.1)
    uint32_t ple_layer = 1;
    uint32_t ple_ngram_size = 3;
    uint32_t ple_heads_per_ngram = 8;
    uint32_t ple_n_heads = 16;
    uint32_t ple_head_dim = 128;
    uint32_t ple_conv_kernel = 4;
    int32_t  ple_eos_token_id = 248044;
    int32_t  eos_token_id = 248046;
    std::vector<uint64_t> ple_multipliers;
    std::vector<uint32_t> ple_head_offsets;
    std::vector<uint32_t> ple_head_vocab_sizes;

    // Tokenizer metadata
    std::vector<std::string> vocab_tokens;
    std::vector<std::string> vocab_merges;
    std::vector<int32_t>     vocab_types;
};

class GgufArchive {
public:
    std::vector<MappedFile> shards;
    std::unordered_map<std::string, TensorInfo> tensors;
    ModelMeta meta;

    void load_shards(const std::vector<std::string>& paths, bool load_vocab = true) {
        shards.reserve(paths.size());
        for (int s = 0; s < (int)paths.size(); ++s) {
            MappedFile mf;
            if (!mf.open(paths[s])) {
                throw std::runtime_error("Failed to mmap GGUF shard: " + paths[s]);
            }
            shards.push_back(std::move(mf));
            parse_shard(s, load_vocab && (s == 0));
        }
    }

    const TensorInfo& req(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            throw std::runtime_error("Missing required GGUF tensor: " + name);
        }
        return it->second;
    }

    const TensorInfo* opt(const std::string& name) const {
        auto it = tensors.find(name);
        return (it == tensors.end()) ? nullptr : &it->second;
    }

private:
    struct Cursor {
        const uint8_t* p;
        const uint8_t* end;
        template<typename T> T read() {
            if (p + sizeof(T) > end) throw std::runtime_error("GGUF unexpected EOF");
            T v;
            std::memcpy(&v, p, sizeof(T));
            p += sizeof(T);
            return v;
        }
        std::string read_str() {
            uint64_t n = read<uint64_t>();
            if (p + n > end) throw std::runtime_error("GGUF string EOF");
            std::string s((const char*)p, (size_t)n);
            p += n;
            return s;
        }
    };

    static void skip_val(Cursor& c, uint32_t vt) {
        switch (vt) {
            case 0: case 1: case 7: c.p += 1; break;
            case 2: case 3:         c.p += 2; break;
            case 4: case 5: case 6: c.p += 4; break;
            case 10: case 11: case 12: c.p += 8; break;
            case 8: { uint64_t n = c.read<uint64_t>(); c.p += n; break; }
            case 9: {
                uint32_t et = c.read<uint32_t>();
                uint64_t ln = c.read<uint64_t>();
                if (et == 0 || et == 1 || et == 7) c.p += ln;
                else if (et == 2 || et == 3) c.p += ln * 2;
                else if (et == 4 || et == 5 || et == 6) c.p += ln * 4;
                else if (et == 10 || et == 11 || et == 12) c.p += ln * 8;
                else {
                    for (uint64_t i = 0; i < ln; ++i) skip_val(c, et);
                }
                break;
            }
            default: throw std::runtime_error("Unknown GGUF kv type " + std::to_string(vt));
        }
    }

    static uint64_t read_u64_any(Cursor& c, uint32_t vt) {
        switch (vt) {
            case 0: return c.read<uint8_t>();
            case 1: return (uint64_t)c.read<int8_t>();
            case 2: return c.read<uint16_t>();
            case 3: return (uint64_t)c.read<int16_t>();
            case 4: return c.read<uint32_t>();
            case 5: return (uint64_t)c.read<int32_t>();
            case 10: return c.read<uint64_t>();
            case 11: return (uint64_t)c.read<int64_t>();
            default: skip_val(c, vt); return 0;
        }
    }

    void parse_shard(int shard_idx, bool read_vocab) {
        const auto& mf = shards[shard_idx];
        Cursor c{mf.data, mf.data + mf.size};
        if (std::memcmp(c.p, "GGUF", 4) != 0) throw std::runtime_error("Invalid GGUF magic");
        c.p += 4;
        uint32_t ver = c.read<uint32_t>();
        if (ver < 2 || ver > 3) throw std::runtime_error("Unsupported GGUF version");
        uint64_t n_tensors = c.read<uint64_t>();
        uint64_t n_kv = c.read<uint64_t>();
        uint64_t alignment = 32;

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string k = c.read_str();
            uint32_t vt = c.read<uint32_t>();
            if (k == "general.alignment") {
                alignment = read_u64_any(c, vt);
            } else if (shard_idx == 0 && k == "qwen4exp.block_count") {
                meta.block_count = (uint32_t)read_u64_any(c, vt);
            } else if (shard_idx == 0 && k == "qwen4exp.nextn_predict_layers") {
                uint32_t nextn = (uint32_t)read_u64_any(c, vt);
                meta.n_trunk = meta.block_count - nextn;
            } else if (shard_idx == 0 && k == "qwen4exp.embedding_length") {
                meta.n_embd = (uint32_t)read_u64_any(c, vt);
            } else if (shard_idx == 0 && k == "qwen4exp.rope.freq_base" && vt == 6) {
                meta.rope_freq_base = c.read<float>();
            } else if (shard_idx == 0 && k == "qwen4exp.attention.layer_norm_rms_epsilon" && vt == 6) {
                meta.rms_eps = c.read<float>();
            } else if (shard_idx == 0 && k == "qwen4exp.ple.eos_token_id") {
                meta.ple_eos_token_id = (int32_t)read_u64_any(c, vt);
            } else if (shard_idx == 0 && k == "tokenizer.ggml.eos_token_id") {
                meta.eos_token_id = (int32_t)read_u64_any(c, vt);
            } else if (shard_idx == 0 && k == "qwen4exp.ple.layer_multipliers" && vt == 9) {
                uint32_t et = c.read<uint32_t>(); uint64_t ln = c.read<uint64_t>();
                meta.ple_multipliers.resize((size_t)ln);
                for (uint64_t j = 0; j < ln; ++j) meta.ple_multipliers[j] = read_u64_any(c, et);
            } else if (shard_idx == 0 && k == "qwen4exp.ple.head_offsets" && vt == 9) {
                uint32_t et = c.read<uint32_t>(); uint64_t ln = c.read<uint64_t>();
                meta.ple_head_offsets.resize((size_t)ln);
                for (uint64_t j = 0; j < ln; ++j) meta.ple_head_offsets[j] = (uint32_t)read_u64_any(c, et);
            } else if (shard_idx == 0 && k == "qwen4exp.ple.head_vocab_sizes" && vt == 9) {
                uint32_t et = c.read<uint32_t>(); uint64_t ln = c.read<uint64_t>();
                meta.ple_head_vocab_sizes.resize((size_t)ln);
                for (uint64_t j = 0; j < ln; ++j) meta.ple_head_vocab_sizes[j] = (uint32_t)read_u64_any(c, et);
            } else if (read_vocab && k == "tokenizer.ggml.tokens" && vt == 9) {
                uint32_t et = c.read<uint32_t>(); uint64_t ln = c.read<uint64_t>();
                (void)et;
                meta.vocab_tokens.resize((size_t)ln);
                for (uint64_t j = 0; j < ln; ++j) meta.vocab_tokens[j] = c.read_str();
            } else if (read_vocab && k == "tokenizer.ggml.merges" && vt == 9) {
                uint32_t et = c.read<uint32_t>(); uint64_t ln = c.read<uint64_t>();
                (void)et;
                meta.vocab_merges.resize((size_t)ln);
                for (uint64_t j = 0; j < ln; ++j) meta.vocab_merges[j] = c.read_str();
            } else if (read_vocab && k == "tokenizer.ggml.token_type" && vt == 9) {
                uint32_t et = c.read<uint32_t>(); uint64_t ln = c.read<uint64_t>();
                meta.vocab_types.resize((size_t)ln);
                for (uint64_t j = 0; j < ln; ++j) meta.vocab_types[j] = (int32_t)read_u64_any(c, et);
            } else {
                skip_val(c, vt);
            }
        }

        std::vector<TensorInfo> local;
        local.reserve((size_t)n_tensors);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorInfo ti;
            ti.name = c.read_str();
            ti.n_dims = (int32_t)c.read<uint32_t>();
            for (int d = 0; d < ti.n_dims; ++d) ti.ne[d] = (int64_t)c.read<uint64_t>();
            ti.type = (GgmlType)c.read<uint32_t>();
            ti.offset = c.read<uint64_t>();
            ti.shard = shard_idx;
            ti.nbytes = ggml_row_bytes(ti.type, ti.ne[0]) * (size_t)ti.nrows();
            local.push_back(std::move(ti));
        }

        size_t pos = (size_t)(c.p - mf.data);
        size_t data_base = (pos + alignment - 1) & ~(alignment - 1);
        for (auto& ti : local) {
            ti.host_ptr = mf.data + data_base + ti.offset;
            tensors[ti.name] = std::move(ti);
        }
    }
};

} // namespace aether
