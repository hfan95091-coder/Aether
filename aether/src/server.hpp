#pragma once
// Aether-Hetero: Milestone 4B — Clean-Room WinSock2 OpenAI-Compatible HTTP/1.1 Server
// Endpoints: GET /health, GET /v1/models, OPTIONS *, POST /v1/chat/completions (SSE streaming + non-streaming)
// Zero third-party libraries (links only ws2_32).

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>

#include "engine.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace aether {

// ============================================================================
// Minimal Clean-Room Recursive-Descent JSON Parser & Escaper (Full UTF-8 + \uXXXX)
// ============================================================================
struct JsonVal {
    enum Type { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } type = J_NULL;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    bool is_obj() const { return type == J_OBJ; }
    bool is_arr() const { return type == J_ARR; }
    bool is_str() const { return type == J_STR; }
    bool is_num() const { return type == J_NUM; }
    bool is_bool() const { return type == J_BOOL; }

    const JsonVal* get(const std::string& k) const {
        if (type != J_OBJ) return nullptr;
        auto it = obj.find(k);
        return (it != obj.end()) ? &it->second : nullptr;
    }
    std::string get_str(const std::string& k, const std::string& def = "") const {
        const JsonVal* v = get(k);
        return (v && v->is_str()) ? v->str : def;
    }
    double get_num(const std::string& k, double def = 0.0) const {
        const JsonVal* v = get(k);
        return (v && v->is_num()) ? v->num : def;
    }
    bool get_bool(const std::string& k, bool def = false) const {
        const JsonVal* v = get(k);
        return (v && v->is_bool()) ? v->b : def;
    }
};

class JsonParser {
    const std::string& s_;
    size_t i_ = 0;

    void skip_ws() {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\r' || s_[i_] == '\n')) ++i_;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back((char)cp);
        } else if (cp <= 0x7FF) {
            out.push_back((char)(0xC0 | (cp >> 6)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back((char)(0xE0 | (cp >> 12)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp <= 0x10FFFF) {
            out.push_back((char)(0xF0 | (cp >> 18)));
            out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }

    uint32_t parse_hex4() {
        uint32_t v = 0;
        for (int k = 0; k < 4 && i_ < s_.size(); ++k) {
            char c = s_[i_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
        }
        return v;
    }

    std::string parse_string() {
        std::string out;
        if (i_ >= s_.size() || s_[i_] != '"') return out;
        ++i_;
        while (i_ < s_.size()) {
            char c = s_[i_++];
            if (c == '"') break;
            if (c == '\\' && i_ < s_.size()) {
                char e = s_[i_++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800 && cp <= 0xDBFF && i_ + 6 <= s_.size() && s_[i_] == '\\' && s_[i_ + 1] == 'u') {
                            i_ += 2;
                            uint32_t lo = parse_hex4();
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return out;
    }

public:
    explicit JsonParser(const std::string& s) : s_(s) {}

    bool at_end() {
        skip_ws();
        return i_ >= s_.size();
    }

    JsonVal parse() {
        skip_ws();
        JsonVal v;
        if (i_ >= s_.size()) return v;
        char c = s_[i_];
        if (c == '"') {
            v.type = JsonVal::J_STR;
            v.str = parse_string();
            return v;
        }
        if (c == '{') {
            v.type = JsonVal::J_OBJ;
            ++i_;
            skip_ws();
            if (i_ < s_.size() && s_[i_] == '}') { ++i_; return v; }
            while (i_ < s_.size()) {
                skip_ws();
                if (i_ >= s_.size() || s_[i_] != '"') break;
                std::string key = parse_string();
                skip_ws();
                if (i_ < s_.size() && s_[i_] == ':') ++i_;
                v.obj[key] = parse();
                skip_ws();
                if (i_ < s_.size() && s_[i_] == ',') { ++i_; continue; }
                if (i_ < s_.size() && s_[i_] == '}') { ++i_; break; }
                break;
            }
            return v;
        }
        if (c == '[') {
            v.type = JsonVal::J_ARR;
            ++i_;
            skip_ws();
            if (i_ < s_.size() && s_[i_] == ']') { ++i_; return v; }
            while (i_ < s_.size()) {
                v.arr.push_back(parse());
                skip_ws();
                if (i_ < s_.size() && s_[i_] == ',') { ++i_; continue; }
                if (i_ < s_.size() && s_[i_] == ']') { ++i_; break; }
                break;
            }
            return v;
        }
        if (s_.compare(i_, 4, "true") == 0)  { v.type = JsonVal::J_BOOL; v.b = true;  i_ += 4; return v; }
        if (s_.compare(i_, 5, "false") == 0) { v.type = JsonVal::J_BOOL; v.b = false; i_ += 5; return v; }
        if (s_.compare(i_, 4, "null") == 0)  { v.type = JsonVal::J_NULL; i_ += 4; return v; }
        // Number
        size_t start = i_;
        if (s_[i_] == '-') ++i_;
        while (i_ < s_.size() && (std::isdigit((unsigned char)s_[i_]) || s_[i_] == '.' ||
                                  s_[i_] == 'e' || s_[i_] == 'E' || s_[i_] == '+' || s_[i_] == '-')) ++i_;
        if (i_ > start) {
            v.type = JsonVal::J_NUM;
            v.num = std::strtod(s_.c_str() + start, nullptr);
        }
        return v;
    }
};

inline std::string json_escape(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 16);
    for (unsigned char c : in) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

// Extract longest valid UTF-8 prefix from pending buffer (never splits multi-byte CJK/emoji mid-stream!)
inline std::string pop_valid_utf8(std::string& pending) {
    size_t n = pending.size();
    size_t ok = 0;
    while (ok < n) {
        unsigned char c = (unsigned char)pending[ok];
        size_t need = 1;
        if ((c & 0x80) == 0) need = 1;
        else if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        else { ok++; continue; } // stray continuation byte -> advance safely
        if (ok + need > n) break; // incomplete trailing multi-byte sequence -> keep in pending!
        ok += need;
    }
    std::string out = pending.substr(0, ok);
    pending.erase(0, ok);
    return out;
}

// ============================================================================
// OpenAI-Compatible HTTP/1.1 Server (WinSock2)
// ============================================================================
#include "chat_tools.hpp"

class AetherHttpServer {
    AetherEngine& eng_;
    std::string   model_id_;
    std::mutex    infer_mtx_;
    std::atomic<uint64_t> req_seq_{1};

    struct ScheduledJob {
        std::vector<int32_t> prompt;
        std::vector<int> ckpt_boundaries;
        int pin_ckpt_pos = -1;
        int max_new = 0;
        float temperature = 0.0f;
        float top_p = 1.0f;
        int top_k = 0;
        std::mutex mtx;
        std::condition_variable cv;
        std::deque<int32_t> events;
        bool handler_busy = false;
        std::atomic<bool> cancelled{false};
        bool done = false;
        std::string error;
        AetherEngine::StreamResult result;
        std::vector<int32_t> generated;
        size_t prefill_offset = 0;
        int session = -1;
        int mtp_pos = 0;
        int32_t last_token = -1;
        bool prefill_done = false;
    };
    std::mutex scheduler_mtx_;
    std::condition_variable scheduler_cv_;
    std::deque<std::shared_ptr<ScheduledJob>> pending_jobs_;
    std::thread gpu_worker_;
    std::atomic<int> active_slots_{0};
    bool worker_started_ = false;

    static bool send_all(SOCKET s, const char* data, size_t len) {
        size_t sent = 0;
        while (sent < len) {
            int n = ::send(s, data + sent, (int)std::min(len - sent, (size_t)65536), 0);
            if (n <= 0) return false;
            sent += (size_t)n;
        }
        return true;
    }
    static bool send_str(SOCKET s, const std::string& str) {
        return send_all(s, str.data(), str.size());
    }

    static void send_json(SOCKET s, int code, const char* status, const std::string& body) {
        std::ostringstream oss;
        oss << "HTTP/1.1 " << code << " " << status << "\r\n"
            << "Content-Type: application/json; charset=utf-8\r\n"
            << "Access-Control-Allow-Origin: *\r\n"
            << "Access-Control-Allow-Headers: *\r\n"
            << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            << "Content-Length: " << body.size() << "\r\n"
            << "Connection: close\r\n\r\n";
        std::string hdr = oss.str();
        send_str(s, hdr);
        send_str(s, body);
    }

    static bool read_http_request(SOCKET cli, std::string& method, std::string& path, std::string& body) {
        std::string raw;
        raw.reserve(4096);
        char buf[8192];
        size_t hdr_end = std::string::npos;

        while (hdr_end == std::string::npos) {
            int n = ::recv(cli, buf, sizeof(buf), 0);
            if (n <= 0) return false;
            raw.append(buf, (size_t)n);
            hdr_end = raw.find("\r\n\r\n");
            if (raw.size() > 128 * 1024 && hdr_end == std::string::npos) return false;
        }

        std::string hdr = raw.substr(0, hdr_end);
        body = raw.substr(hdr_end + 4);

        size_t rl_end = hdr.find("\r\n");
        std::string req_line = (rl_end == std::string::npos) ? hdr : hdr.substr(0, rl_end);
        {
            std::istringstream iss(req_line);
            iss >> method >> path;
        }
        size_t qpos = path.find('?');
        if (qpos != std::string::npos) path.resize(qpos);

        // Parse Content-Length & Expect: 100-continue (case-insensitive)
        size_t content_len = 0;
        bool expect_100 = false;
        size_t pos = (rl_end == std::string::npos) ? hdr.size() : rl_end + 2;
        while (pos < hdr.size()) {
            size_t next = hdr.find("\r\n", pos);
            std::string line = (next == std::string::npos) ? hdr.substr(pos) : hdr.substr(pos, next - pos);
            pos = (next == std::string::npos) ? hdr.size() : next + 2;
            size_t col = line.find(':');
            if (col == std::string::npos) continue;
            std::string k = line.substr(0, col);
            for (char& ch : k) ch = (char)std::tolower((unsigned char)ch);
            std::string v = line.substr(col + 1);
            size_t vs = v.find_first_not_of(" \t");
            if (vs != std::string::npos) v = v.substr(vs);
            if (k == "content-length") {
                content_len = (size_t)std::strtoull(v.c_str(), nullptr, 10);
            } else if (k == "expect") {
                std::string vl = v;
                for (char& ch : vl) ch = (char)std::tolower((unsigned char)ch);
                if (vl.find("100-continue") != std::string::npos) expect_100 = true;
            }
        }

        if (expect_100 && body.size() < content_len) {
            send_str(cli, "HTTP/1.1 100 Continue\r\n\r\n");
        }
        if (content_len > 32 * 1024 * 1024) return false; // 32 MB safety cap
        body.reserve(content_len);
        while (body.size() < content_len) {
            int n = ::recv(cli, buf, sizeof(buf), 0);
            if (n <= 0) break;
            body.append(buf, (size_t)n);
        }
        if (body.size() > content_len) body.resize(content_len);
        return true;
    }

    bool has_pending_jobs() {
        std::lock_guard<std::mutex> lk(scheduler_mtx_);
        return !pending_jobs_.empty();
    }

    size_t event_queue_size(const std::shared_ptr<ScheduledJob>& job) {
        std::lock_guard<std::mutex> lk(job->mtx);
        return job->events.size() + (job->handler_busy ? 1 : 0);
    }

    bool emit_job_token(const std::shared_ptr<ScheduledJob>& job, int32_t token) {
        if (job->cancelled.load()) return false;
        size_t queued = 0;
        {
            std::lock_guard<std::mutex> lk(job->mtx);
            job->events.push_back(token);
            queued = job->events.size();
        }
        job->cv.notify_one();
        return !job->cancelled.load() && queued <= 16 && !has_pending_jobs();
    }

    void finish_job(const std::shared_ptr<ScheduledJob>& job, const std::string& error = "") {
        if (job->session >= 0) {
            eng_.release_session(job->session);
            job->session = -1;
        }
        {
            std::lock_guard<std::mutex> lk(job->mtx);
            job->error = error;
            job->done = true;
        }
        job->cv.notify_all();
    }

    void admit_pending(std::vector<std::shared_ptr<ScheduledJob>>& active) {
        while ((int)active.size() < eng_.num_slots) {
            std::shared_ptr<ScheduledJob> job;
            {
                std::lock_guard<std::mutex> lk(scheduler_mtx_);
                if (pending_jobs_.empty()) break;
                job = pending_jobs_.front();
                pending_jobs_.pop_front();
            }
            if (job->cancelled.load()) {
                finish_job(job);
                continue;
            }
            int session = eng_.acquire_session(job->prompt);
            if (session < 0) {
                std::lock_guard<std::mutex> lk(scheduler_mtx_);
                pending_jobs_.push_front(job);
                break;
            }
            job->session = session;
            job->result.prompt_tokens = (int)job->prompt.size();
            job->prefill_offset = (size_t)eng_.restore_prefix_from_cache(job->prompt);
            job->result.cached_tokens = (int)job->prefill_offset;
            job->result.eval_tokens = (int)(job->prompt.size() - job->prefill_offset);
            active.push_back(std::move(job));
        }
        active_slots_.store((int)active.size());
    }

    bool process_fast_job(const std::shared_ptr<ScheduledJob>& job) {
        eng_.activate_session(job->session);
        bool was_prefill_done = job->prefill_done;
        std::vector<int32_t> prompt = job->prompt;
        prompt.insert(prompt.end(), job->generated.begin(), job->generated.end());
        int remaining = job->max_new - (int)job->generated.size();
        auto part = eng_.generate_stream(prompt, remaining, job->temperature, job->top_p, job->top_k,
            [&](int32_t token) {
                job->generated.push_back(token);
                job->result.gen_ids.push_back(token);
                return emit_job_token(job, token);
            },
            &job->ckpt_boundaries, job->pin_ckpt_pos);
        if (was_prefill_done) job->result.decode_ms += part.prefill_ms;
        else                  job->result.prefill_ms += part.prefill_ms;
        job->result.decode_ms += part.decode_ms;
        job->result.zpo_hits += part.zpo_hits;
        job->result.zpo_tries += part.zpo_tries;
        if (!job->generated.empty()) {
            job->prefill_done = true;
            job->prefill_offset = job->prompt.size();
            job->last_token = job->generated.back();
        }
        bool terminal = job->cancelled.load() || (int)job->generated.size() >= job->max_new;
        if (!job->generated.empty()) {
            int32_t last = job->generated.back();
            terminal = terminal || last == eng_.tok.id_im_end || last == eng_.tok.id_endoftext;
        }
        return terminal;
    }

    bool process_chunk_job(const std::shared_ptr<ScheduledJob>& job) {
        eng_.activate_session(job->session);
        if (job->cancelled.load()) return true;
        if (!job->prefill_done) {
            size_t remaining = job->prompt.size() - job->prefill_offset;
            if (remaining == 0) {
                eng_.reset_state();
                job->prefill_offset = 0;
                remaining = job->prompt.size();
            }
            int n = (int)std::min((size_t)512, remaining);
            auto t0 = std::chrono::steady_clock::now();
            int32_t next = eng_.prefill_tokens(job->prompt.data() + job->prefill_offset, n, false, job->mtp_pos,
                                               &job->ckpt_boundaries, job->pin_ckpt_pos, /*enable_periodic_ckpts=*/true);
            job->result.prefill_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            job->prefill_offset += (size_t)n;
            if (job->prefill_offset == job->prompt.size()) {
                job->prefill_done = true;
                if (job->temperature > 1e-5f) next = eng_.sample_logits_gpu(job->temperature, job->top_p, job->top_k);
                job->last_token = next;
                job->generated.push_back(next);
                job->result.gen_ids.push_back(next);
                emit_job_token(job, next);
                return job->cancelled.load() || next == eng_.tok.id_im_end || next == eng_.tok.id_endoftext ||
                       (int)job->generated.size() >= job->max_new;
            }
            return false;
        }

        auto t0 = std::chrono::steady_clock::now();
        eng_.forward_batch(&job->last_token, 1, false, true, false);
        int32_t next = (job->temperature > 1e-5f)
            ? eng_.sample_logits_gpu(job->temperature, job->top_p, job->top_k)
            : eng_.h_argmax_pin[0];
        job->result.decode_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        job->last_token = next;
        job->generated.push_back(next);
        job->result.gen_ids.push_back(next);
        emit_job_token(job, next);
        return job->cancelled.load() || next == eng_.tok.id_im_end || next == eng_.tok.id_endoftext ||
               (int)job->generated.size() >= job->max_new;
    }

    void scheduler_worker() {
        std::vector<std::shared_ptr<ScheduledJob>> active;
        size_t cursor = 0;
        bool decode_turn = false;
        while (true) {
            admit_pending(active);
            if (active.empty()) {
                std::unique_lock<std::mutex> lk(scheduler_mtx_);
                scheduler_cv_.wait(lk, [&]() { return !pending_jobs_.empty(); });
                continue;
            }
            for (size_t i = active.size(); i-- > 0;) {
                if (active[i]->cancelled.load()) {
                    if (active[i]->session >= 0) finish_job(active[i]);
                    active.erase(active.begin() + (ptrdiff_t)i);
                }
            }
            active_slots_.store((int)active.size());
            if (active.empty()) continue;
            if (cursor >= active.size()) cursor = 0;

            if (active.size() == 1) {
                auto job = active[0];
                if (event_queue_size(job) >= 1) {
                    std::unique_lock<std::mutex> lk(scheduler_mtx_);
                    scheduler_cv_.wait_for(lk, std::chrono::milliseconds(50));
                    continue;
                }
                bool done = job->cancelled.load();
                try {
                    if (!done) {
                        bool solo_fast = !has_pending_jobs() &&
                            (job->prefill_done || job->prompt.size() <= 512) &&
                            job->prompt.size() + job->generated.size() <= (size_t)eng_.context_limit;
                        done = solo_fast ? process_fast_job(job) : process_chunk_job(job);
                    }
                } catch (const std::exception& e) {
                    finish_job(job, e.what());
                    done = true;
                }
                if (done) {
                    if (job->session >= 0) finish_job(job);
                    active.clear();
                    active_slots_.store(0);
                }
                continue;
            }

            std::vector<size_t> prefill_ready;
            std::vector<size_t> decode_ready;
            bool all_blocked = true;
            for (size_t i = 0; i < active.size(); ++i) {
                const auto& job = active[i];
                if (job->cancelled.load()) continue;
                if (event_queue_size(job) >= 1) continue;
                all_blocked = false;
                if (!job->prefill_done) prefill_ready.push_back(i);
                else decode_ready.push_back(i);
            }
            if (all_blocked) {
                std::unique_lock<std::mutex> lk(scheduler_mtx_);
                scheduler_cv_.wait_for(lk, std::chrono::milliseconds(50));
                continue;
            }

            bool do_prefill = !prefill_ready.empty() && (decode_ready.empty() || !decode_turn);
            if (do_prefill) {
                size_t selected = prefill_ready[0];
                for (size_t i : prefill_ready) {
                    if (i >= cursor) { selected = i; break; }
                }
                auto job = active[selected];
                bool done = false;
                try {
                    done = process_chunk_job(job);
                } catch (const std::exception& e) {
                    finish_job(job, e.what());
                    done = true;
                }
                decode_turn = true;
                if (done) {
                    if (job->session >= 0) finish_job(job);
                    active.erase(active.begin() + (ptrdiff_t)selected);
                    active_slots_.store((int)active.size());
                } else if (!active.empty()) {
                    cursor = (selected + 1) % active.size();
                }
                continue;
            }

            if (decode_ready.size() >= 2) {
                if (decode_ready.size() > 8) decode_ready.resize(8);
                std::vector<int> slot_ids;
                std::vector<int32_t> tokens;
                std::vector<float> temps, top_ps;
                std::vector<int> top_ks;
                std::vector<std::shared_ptr<ScheduledJob>> batch;
                for (size_t i : decode_ready) {
                    const auto& job = active[i];
                    slot_ids.push_back(job->session);
                    tokens.push_back(job->last_token);
                    temps.push_back(job->temperature);
                    top_ps.push_back(job->top_p);
                    top_ks.push_back(job->top_k);
                    batch.push_back(job);
                }
                auto t0 = std::chrono::steady_clock::now();
                std::vector<int32_t> next;
                try {
                    next = eng_.forward_decode_multi_slot(slot_ids, tokens, temps, top_ps, top_ks);
                } catch (const std::exception& e) {
                    for (const auto& job : batch) finish_job(job, e.what());
                    for (size_t i = active.size(); i-- > 0;) {
                        if (std::find(batch.begin(), batch.end(), active[i]) != batch.end()) {
                            active.erase(active.begin() + (ptrdiff_t)i);
                        }
                    }
                    active_slots_.store((int)active.size());
                    continue;
                }
                double elapsed = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
                std::vector<size_t> completed;
                for (size_t b = 0; b < batch.size(); ++b) {
                    auto& job = batch[b];
                    int32_t token = next[b];
                    job->result.decode_ms += elapsed;
                    job->last_token = token;
                    job->generated.push_back(token);
                    job->result.gen_ids.push_back(token);
                    emit_job_token(job, token);
                    if (job->cancelled.load() || token == eng_.tok.id_im_end ||
                        token == eng_.tok.id_endoftext || (int)job->generated.size() >= job->max_new) {
                        completed.push_back((size_t)decode_ready[b]);
                    }
                }
                for (size_t i = completed.size(); i-- > 0;) {
                    size_t index = completed[i];
                    auto job = active[index];
                    if (job->session >= 0) finish_job(job);
                    active.erase(active.begin() + (ptrdiff_t)index);
                }
                active_slots_.store((int)active.size());
                decode_turn = false;
                if (!active.empty()) cursor = (cursor + 1) % active.size();
                continue;
            }

            if (!decode_ready.empty()) {
                size_t selected = decode_ready[0];
                auto job = active[selected];
                bool done = false;
                try {
                    done = process_chunk_job(job);
                } catch (const std::exception& e) {
                    finish_job(job, e.what());
                    done = true;
                }
                decode_turn = false;
                if (done) {
                    if (job->session >= 0) finish_job(job);
                    active.erase(active.begin() + (ptrdiff_t)selected);
                    active_slots_.store((int)active.size());
                } else if (!active.empty()) {
                    cursor = (selected + 1) % active.size();
                }
            }
        }
    }

    void start_scheduler() {
        if (eng_.num_slots <= 1 || worker_started_) return;
        worker_started_ = true;
        gpu_worker_ = std::thread([this]() { scheduler_worker(); });
    }

    AetherEngine::StreamResult generate_request(
        SOCKET cli, const std::vector<int32_t>& prompt, int max_new, float temperature, float top_p, int top_k,
        const std::function<bool(int32_t)>& on_token,
        const std::vector<int>& ckpt_boundaries, int pin_ckpt_pos) {
        if (eng_.num_slots <= 1) {
            active_slots_.store(1);
            try {
                auto result = eng_.generate_stream(prompt, max_new, temperature, top_p, top_k, on_token,
                                                   &ckpt_boundaries, pin_ckpt_pos);
                active_slots_.store(0);
                return result;
            } catch (...) {
                active_slots_.store(0);
                throw;
            }
        }
        eng_.validate_context_length(prompt.size(), max_new);
        auto job = std::make_shared<ScheduledJob>();
        job->prompt = prompt;
        job->ckpt_boundaries = ckpt_boundaries;
        job->pin_ckpt_pos = pin_ckpt_pos;
        job->max_new = max_new;
        job->temperature = temperature;
        job->top_p = top_p;
        job->top_k = top_k;
        {
            std::lock_guard<std::mutex> lk(scheduler_mtx_);
            if (pending_jobs_.size() >= 64) throw std::runtime_error("Inference queue is full");
            pending_jobs_.push_back(job);
        }
        scheduler_cv_.notify_one();

        bool consume = true;
        for (;;) {
            int32_t token = -1;
            bool have_token = false;
            bool done = false;
            std::string error;
            {
                std::unique_lock<std::mutex> lk(job->mtx);
                if (job->events.empty() && !job->done) job->cv.wait_for(lk, std::chrono::milliseconds(50));
                if (!job->events.empty()) {
                    token = job->events.front();
                    job->events.pop_front();
                    job->handler_busy = true;
                    have_token = true;
                }
                done = job->done && job->events.empty();
                error = job->error;
            }
            if (have_token) {
                if (consume && (!on_token || !on_token(token))) {
                    consume = false;
                    job->cancelled.store(true);
                }
                {
                    std::lock_guard<std::mutex> lk(job->mtx);
                    job->handler_busy = false;
                }
                scheduler_cv_.notify_one();
            }
            if (!peer_connected(cli)) {
                consume = false;
                job->cancelled.store(true);
                scheduler_cv_.notify_one();
            }
            if (done) {
                if (!error.empty()) throw std::runtime_error(error);
                return job->result;
            }
        }
    }

    static bool peer_connected(SOCKET s) {
        fd_set read_set;
        FD_ZERO(&read_set);
        FD_SET(s, &read_set);
        timeval tv{};
        int ready = select(0, &read_set, nullptr, nullptr, &tv);
        if (ready <= 0) return true;
        char probe = 0;
        int n = recv(s, &probe, 1, MSG_PEEK);
        return n != 0;
    }

    void handle_chat_completions(SOCKET cli, const std::string& body) {
        JsonParser jp(body);
        JsonVal req = jp.parse();
        if (!req.is_obj()) {
            send_json(cli, 400, "Bad Request", R"({"error":{"message":"Invalid JSON body"}})");
            return;
        }

        const JsonVal* jmsgs = req.get("messages");
        if (!jmsgs || !jmsgs->is_arr() || jmsgs->arr.empty()) {
            send_json(cli, 400, "Bad Request", R"({"error":{"message":"Missing messages array"}})");
            return;
        }

        ChatTools tools;
        if (!tools.prepare(req)) {
            send_json(cli, 400, "Bad Request", R"({"error":{"message":"Invalid tool schema or tool_choice"}})");
            return;
        }

        auto extract_text_field = [](const JsonVal* v) -> std::string {
            std::string out;
            if (!v) return out;
            if (v->is_str()) return v->str;
            if (v->is_arr()) {
                for (const auto& part : v->arr) {
                    if (part.is_str()) {
                        out += part.str;
                    } else if (part.is_obj()) {
                        std::string ty = part.get_str("type");
                        if (ty.empty() || ty == "text") out += part.get_str("text");
                    }
                }
            }
            return out;
        };

        std::vector<ChatTurn> turns;
        turns.reserve(jmsgs->arr.size());
        for (const auto& m : jmsgs->arr) {
            if (!m.is_obj()) continue;
            ChatTurn turn;
            turn.role = m.get_str("role", "user");
            turn.content = extract_text_field(m.get("content"));
            if (turn.role == "assistant") {
                std::string rc = extract_text_field(m.get("reasoning_content"));
                if (Qwen4Tokenizer::trim_ws(rc).empty()) {
                    std::string r = extract_text_field(m.get("reasoning"));
                    if (!Qwen4Tokenizer::trim_ws(r).empty()) rc = std::move(r);
                }
                turn.reasoning = std::move(rc);
                turn.tool_calls = parse_tool_history(m);
            } else if (turn.role == "tool") {
                turn.tool_call_id = m.get_str("tool_call_id");
            }
            turns.push_back(std::move(turn));
        }

        double requested_max = req.get_num("max_tokens", 0);
        if (requested_max <= 0) requested_max = req.get_num("max_completion_tokens", 32768);
        if (requested_max != requested_max || requested_max <= 0) requested_max = 32768;
        if (requested_max > eng_.context_limit) requested_max = (double)eng_.context_limit;
        int max_tokens = (int)requested_max;
        bool stream = req.get_bool("stream", false);

        // Official Qwen4 reasoning_effort / enable_thinking / preserve_thinking resolution
        // (matching chat_template.jinja + qwen4_dialect.py: levels off/low/high/xhigh, default high)
        auto normalize_effort = [](std::string s) -> std::string {
            s = Qwen4Tokenizer::trim_ws(s);
            for (char& ch : s) ch = (char)std::tolower((unsigned char)ch);
            if (s.empty()) return {};
            if (s == "off" || s == "none" || s == "minimal" || s == "disabled" || s == "false") return "off";
            if (s == "low") return "low";
            if (s == "medium" || s == "high") return "high";
            if (s == "xhigh" || s == "max" || s == "maximum" || s == "ultra") return "xhigh";
            return "high";
        };

        const JsonVal* ctk = req.get("chat_template_kwargs");
        const JsonVal* r_obj = req.get("reasoning");
        bool preserve_thinking = true;
        if (ctk && ctk->is_obj() && ctk->get("preserve_thinking") && ctk->get("preserve_thinking")->is_bool()) {
            preserve_thinking = ctk->get("preserve_thinking")->b;
        } else if (const JsonVal* pt = req.get("preserve_thinking"); pt && pt->is_bool()) {
            preserve_thinking = pt->b;
        }

        int enable_thinking = -1; // -1 unset, 0 false, 1 true
        if (ctk && ctk->is_obj()) {
            if (const JsonVal* et = ctk->get("enable_thinking"); et && et->is_bool()) {
                enable_thinking = et->b ? 1 : 0;
            }
        }
        if (enable_thinking < 0) {
            if (const JsonVal* et = req.get("enable_thinking"); et && et->is_bool()) {
                enable_thinking = et->b ? 1 : 0;
            } else if (r_obj && r_obj->is_obj()) {
                if (const JsonVal* en = r_obj->get("enabled"); en && en->is_bool()) {
                    enable_thinking = en->b ? 1 : 0;
                }
            }
        }

        std::string effort_raw;
        if (ctk && ctk->is_obj()) effort_raw = ctk->get_str("reasoning_effort", "");
        if (effort_raw.empty()) effort_raw = req.get_str("reasoning_effort", "");
        if (effort_raw.empty() && r_obj && r_obj->is_obj()) effort_raw = r_obj->get_str("effort", "");

        std::string effort = normalize_effort(effort_raw);
        if (enable_thinking == 0) {
            effort = "off";
        } else if (effort.empty()) {
            effort = "high";
        }

        // Official Qwen4 sampling defaults when omitted (thinking: 1.0/0.95/20; non-thinking: 0.7/0.8/20),
        // while strictly honoring explicit client values (including temperature=0 for greedy ZPO-1).
        const bool think_on = (effort != "off");
        float temperature = (req.get("temperature") && req.get("temperature")->is_num())
            ? (float)req.get("temperature")->num
            : (think_on ? 1.0f : 0.7f);
        float top_p = (req.get("top_p") && req.get("top_p")->is_num())
            ? (float)req.get("top_p")->num
            : (think_on ? 0.95f : 0.80f);
        int top_k = (req.get("top_k") && req.get("top_k")->is_num())
            ? (int)req.get("top_k")->num
            : 20;

        std::vector<std::string> stops;
        if (const JsonVal* jst = req.get("stop")) {
            if (jst->is_str() && !jst->str.empty()) stops.push_back(jst->str);
            else if (jst->is_arr()) {
                for (const auto& x : jst->arr) if (x.is_str() && !x.str.empty()) stops.push_back(x.str);
            }
        }

        std::string req_model = req.get_str("model", model_id_);
        if (req_model.empty()) req_model = model_id_;
        uint64_t cid_num = req_seq_.fetch_add(1);
        long long created = (long long)std::time(nullptr);
        char cid_buf[64];
        snprintf(cid_buf, sizeof(cid_buf), "chatcmpl-aether-%llu", (unsigned long long)cid_num);
        std::string cid = cid_buf;

        // The solo path retains the original per-request inference lock.
        std::unique_lock<std::mutex> infer_lock(infer_mtx_, std::defer_lock);
        if (eng_.num_slots == 1) infer_lock.lock();

        std::vector<int> ckpt_boundaries;
        int sys_boundary_pos = -1;
        auto prompt_ids = eng_.tok.format_chat_qwen4(
            turns, effort, tools.tool_jsons, tools.required, tools.parallel,
            preserve_thinking, ckpt_boundaries, sys_boundary_pos);
        // Constrain required calls only. Keep the model responsible for every argument.
        std::string call_prefix;
        if (tools.required && effort == "off" && !tools.schemas.empty()) {
            call_prefix = "<tool_call>\n";
            if (tools.schemas.size() == 1)
                call_prefix += "<function=" + tools.schemas.begin()->first + ">\n";
            auto prefix_ids = eng_.tok.encode(call_prefix, true);
            prompt_ids.insert(prompt_ids.end(), prefix_ids.begin(), prefix_ids.end());
        }
        if (prompt_ids.size() >= (size_t)eng_.context_limit) {
            std::string msg = "Prompt length (" + std::to_string(prompt_ids.size()) +
                              " tokens) exceeds configured context window (" +
                              std::to_string(eng_.context_limit) + " tokens)";
            send_json(cli, 400, "Bad Request", std::string("{\"error\":{\"message\":\"") + json_escape(msg) + "\"}}");
            return;
        }
        int avail_tokens = eng_.context_limit - (int)prompt_ids.size();
        if (max_tokens > avail_tokens) {
            max_tokens = avail_tokens;
        }
        bool in_think = (effort != "off");

        if (stream) {
            std::string hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Headers: *\r\n"
                "Connection: close\r\n\r\n";
            if (!send_str(cli, hdr)) return;

            std::string utf8_pend;
            std::string content_accum = call_prefix;
            std::string finish_reason = "length";
            bool sock_ok = true;

            auto emit_delta = [&](const std::string& txt, bool is_reason) {
                if (txt.empty() || !sock_ok) return;
                std::string chunk = "data: {\"id\":\"" + cid +
                    "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                    ",\"model\":\"" + json_escape(req_model) +
                    "\",\"choices\":[{\"index\":0,\"delta\":{\"" +
                    (is_reason ? "reasoning_content" : "content") + "\":\"" + json_escape(txt) +
                    "\"},\"finish_reason\":null}]}\n\n";
                sock_ok = send_str(cli, chunk);
            };

            auto sr = generate_request(cli, prompt_ids, max_tokens, temperature, top_p, top_k,
                [&](int32_t tid) -> bool {
                    if (tid == eng_.tok.id_im_end || tid == eng_.tok.id_endoftext) {
                        finish_reason = "stop";
                        return false;
                    }
                    if (tid == eng_.tok.id_think) {
                        if (!utf8_pend.empty()) {
                            if (!in_think) content_accum += utf8_pend;
                            if (in_think || tools.schemas.empty()) emit_delta(utf8_pend, in_think);
                            utf8_pend.clear();
                        }
                        in_think = true;
                        return sock_ok;
                    }
                    if (tid == eng_.tok.id_end_think) {
                        if (!utf8_pend.empty()) {
                            if (!in_think) content_accum += utf8_pend;
                            if (in_think || tools.schemas.empty()) emit_delta(utf8_pend, in_think);
                            utf8_pend.clear();
                        }
                        in_think = false;
                        return sock_ok;
                    }
                    utf8_pend += eng_.tok.decode_token(tid);
                    std::string ready = pop_valid_utf8(utf8_pend);
                    if (!ready.empty()) {
                        if (!in_think) {
                            content_accum += ready;
                            if (!stops.empty()) {
                                for (const auto& stp : stops) {
                                    if (content_accum.size() >= stp.size() &&
                                        content_accum.compare(content_accum.size() - stp.size(), stp.size(), stp) == 0) {
                                        content_accum.resize(content_accum.size() - stp.size());
                                        if (tools.schemas.empty() && ready.size() > stp.size()) {
                                            emit_delta(ready.substr(0, ready.size() - stp.size()), false);
                                        }
                                        finish_reason = "stop";
                                        return false;
                                    }
                                }
                            }
                        }
                        if (in_think || tools.schemas.empty()) emit_delta(ready, in_think);
                    }
                    return sock_ok;
                }, ckpt_boundaries, sys_boundary_pos);

            if (!utf8_pend.empty()) {
                if (!in_think) content_accum += utf8_pend;
                if (sock_ok && (in_think || tools.schemas.empty())) emit_delta(utf8_pend, in_think);
                utf8_pend.clear();
            }

            int comp_n = (int)sr.gen_ids.size();
            if (comp_n > 0 && (sr.gen_ids.back() == eng_.tok.id_im_end || sr.gen_ids.back() == eng_.tok.id_endoftext)) {
                finish_reason = "stop";
            }
            double pf_tps  = (sr.eval_tokens > 0 && sr.prefill_ms > 0.05) ? (sr.eval_tokens * 1000.0 / sr.prefill_ms) : 0.0;
            double dec_tps = (comp_n > 1 && sr.decode_ms > 0.05) ? ((comp_n - 1) * 1000.0 / sr.decode_ms) : 0.0;
            double zpo_pct = (sr.zpo_tries > 0) ? (100.0 * sr.zpo_hits / sr.zpo_tries) : 0.0;

            if (!tools.schemas.empty() && sock_ok) {
                std::vector<ToolCall> calls;
                if (!extract_tool_calls(content_accum, tools, calls)) {
                    send_str(cli, "data: {\"error\":{\"message\":\"Model produced a missing or invalid tool call\",\"type\":\"invalid_tool_call\"}}\n\ndata: [DONE]\n\n");
                    return;
                }
                if (calls.empty() && (content_accum.find("<tool_call") != std::string::npos ||
                                      content_accum.find("<function=") != std::string::npos)) {
                    printf("[HTTP] WARN unparsed tool markup in stream content (%zu B): %.200s\n",
                           content_accum.size(), content_accum.c_str());
                    fflush(stdout);
                }
                emit_delta(content_accum, false);
                if (!calls.empty() && sock_ok) {
                    sock_ok = send_str(cli, "data: {\"id\":\"" + cid +
                        "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                        ",\"model\":\"" + json_escape(req_model) +
                        "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":" +
                        openai_tool_calls(calls, cid, true) + "},\"finish_reason\":null}]}\n\n");
                    finish_reason = "tool_calls";
                }
            }
            char fin_buf[1536];
            snprintf(fin_buf, sizeof(fin_buf),
                "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":\"%s\","
                "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
                "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,"
                "\"prompt_tokens_details\":{\"cached_tokens\":%d}},"
                "\"timings\":{\"prompt_n\":%d,\"prompt_ms\":%.2f,\"prompt_per_second\":%.2f,"
                "\"predicted_n\":%d,\"predicted_ms\":%.2f,\"predicted_per_second\":%.2f,"
                "\"cache_n\":%d,\"zpo_hit_rate\":%.1f}}\n\ndata: [DONE]\n\n",
                cid.c_str(), created, json_escape(req_model).c_str(), finish_reason.c_str(),
                sr.prompt_tokens, comp_n, sr.prompt_tokens + comp_n,
                sr.cached_tokens,
                sr.eval_tokens, sr.prefill_ms, pf_tps,
                comp_n, sr.decode_ms, dec_tps,
                sr.cached_tokens, zpo_pct);
            if (sock_ok) send_str(cli, fin_buf);

            printf("[HTTP] POST /v1/chat/completions (stream) pt=%d(cached=%d) pf=%.1fms(%.0f t/s) gen=%d dec=%.1fms(%.1f t/s) zpo=%.0f%%\n",
                   sr.prompt_tokens, sr.cached_tokens, sr.prefill_ms, pf_tps, comp_n, sr.decode_ms, dec_tps, zpo_pct);
            fflush(stdout);
        } else {
            // Non-streaming JSON response
            std::string reasoning, content = call_prefix;
            std::string finish_reason = "length";

            auto sr = generate_request(cli, prompt_ids, max_tokens, temperature, top_p, top_k,
                [&](int32_t tid) -> bool {
                    if (tid == eng_.tok.id_im_end || tid == eng_.tok.id_endoftext) {
                        finish_reason = "stop";
                        return false;
                    }
                    if (tid == eng_.tok.id_think) { in_think = true; return true; }
                    if (tid == eng_.tok.id_end_think) { in_think = false; return true; }
                    std::string piece = eng_.tok.decode_token(tid);
                    if (in_think) {
                        reasoning += piece;
                    } else {
                        content += piece;
                        for (const auto& stp : stops) {
                            if (content.size() >= stp.size() &&
                                content.compare(content.size() - stp.size(), stp.size(), stp) == 0) {
                                content.resize(content.size() - stp.size());
                                finish_reason = "stop";
                                return false;
                            }
                        }
                    }
                    return true;
                }, ckpt_boundaries, sys_boundary_pos);

            int comp_n = (int)sr.gen_ids.size();
            double pf_tps  = (sr.eval_tokens > 0 && sr.prefill_ms > 0.05) ? (sr.eval_tokens * 1000.0 / sr.prefill_ms) : 0.0;
            double dec_tps = (comp_n > 1 && sr.decode_ms > 0.05) ? ((comp_n - 1) * 1000.0 / sr.decode_ms) : 0.0;
            double zpo_pct = (sr.zpo_tries > 0) ? (100.0 * sr.zpo_hits / sr.zpo_tries) : 0.0;

            std::vector<ToolCall> calls;
            if (!extract_tool_calls(content, tools, calls)) {
                send_json(cli, 422, "Unprocessable Entity", R"({"error":{"message":"Model produced a missing or invalid tool call","type":"invalid_tool_call"}})");
                return;
            }
            if (calls.empty() && !tools.schemas.empty() &&
                (content.find("<tool_call") != std::string::npos || content.find("<function=") != std::string::npos)) {
                printf("[HTTP] WARN unparsed tool markup in content (%zu B): %.200s\n",
                       content.size(), content.c_str());
                fflush(stdout);
            }
            if (!calls.empty()) finish_reason = "tool_calls";
            std::ostringstream oss;
            oss << "{\"id\":\"" << cid << "\",\"object\":\"chat.completion\",\"created\":" << created
                << ",\"model\":\"" << json_escape(req_model) << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                << json_escape(content) << "\"";
            if (!reasoning.empty()) oss << ",\"reasoning_content\":\"" << json_escape(reasoning) << "\"";
            if (!calls.empty()) oss << ",\"tool_calls\":" << openai_tool_calls(calls, cid, false);
            oss << "},\"finish_reason\":\"" << finish_reason << "\"}],\"usage\":{\"prompt_tokens\":"
                << sr.prompt_tokens << ",\"completion_tokens\":" << comp_n << ",\"total_tokens\":" << (sr.prompt_tokens + comp_n)
                << ",\"prompt_tokens_details\":{\"cached_tokens\":" << sr.cached_tokens
                << "}},\"timings\":{\"prompt_n\":" << sr.eval_tokens << ",\"prompt_ms\":" << sr.prefill_ms
                << ",\"prompt_per_second\":" << pf_tps << ",\"predicted_n\":" << comp_n
                << ",\"predicted_ms\":" << sr.decode_ms << ",\"predicted_per_second\":" << dec_tps
                << ",\"cache_n\":" << sr.cached_tokens << ",\"zpo_hit_rate\":" << zpo_pct << "}}";
            send_json(cli, 200, "OK", oss.str());

            printf("[HTTP] POST /v1/chat/completions pt=%d(cached=%d) pf=%.1fms(%.0f t/s) gen=%d dec=%.1fms(%.1f t/s) zpo=%.0f%%\n",
                   sr.prompt_tokens, sr.cached_tokens, sr.prefill_ms, pf_tps, comp_n, sr.decode_ms, dec_tps, zpo_pct);
            fflush(stdout);
        }
    }

    void handle_client(SOCKET cli) {
        int flag = 1;
        setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, (const char*)&flag, sizeof(flag));
        DWORD rcv_to = 30000;
        setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, (const char*)&rcv_to, sizeof(rcv_to));

        std::string method, path, body;
        if (!read_http_request(cli, method, path, body)) {
            closesocket(cli);
            return;
        }

        if (method == "OPTIONS") {
            send_str(cli,
                "HTTP/1.1 204 No Content\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Headers: *\r\n"
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                "Connection: close\r\n\r\n");
        } else if (method == "GET" && (path == "/health" || path == "/")) {
            std::string health = "{\"status\":\"ok\",\"engine\":\"aether-hetero\",\"dual_gpu\":" +
                std::string(eng_.use_dual_gpu ? "true" : "false") +
                ",\"slots\":" + std::to_string(eng_.num_slots) +
                ",\"max_ctx\":" + std::to_string(eng_.max_ctx) +
                ",\"max_context\":" + std::to_string(eng_.max_ctx) +
                ",\"split_k\":" + std::to_string(eng_.split_k) +
                ",\"kv_placement\":\"" + eng_.kv_placement_effective + "\"" +
                ",\"active_slots\":" + std::to_string(active_slots_.load()) + "}";
            send_json(cli, 200, "OK", health);
        } else if (method == "GET" && (path == "/v1/models" || path == "/models")) {
            std::string j = "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(model_id_) +
                            "\",\"object\":\"model\",\"owned_by\":\"aether-hetero\"" +
                            ",\"n_ctx\":" + std::to_string(eng_.context_limit) +
                            ",\"context_length\":" + std::to_string(eng_.context_limit) +
                            ",\"max_model_len\":" + std::to_string(eng_.context_limit) +
                            ",\"max_context\":" + std::to_string(eng_.context_limit) +
                            ",\"meta\":{\"n_ctx\":" + std::to_string(eng_.context_limit) + "}" +
                            ",\"slots\":" + std::to_string(eng_.num_slots) +
                            ",\"kv_placement\":\"" + eng_.kv_placement_effective + "\"}]}";
            send_json(cli, 200, "OK", j);
        } else if (method == "GET" && path == "/props") {
            std::string j = "{\"default_generation_settings\":{\"n_ctx\":" + std::to_string(eng_.context_limit) +
                            "},\"total_slots\":" + std::to_string(eng_.num_slots) +
                            ",\"model_alias\":\"" + json_escape(model_id_) + "\"}";
            send_json(cli, 200, "OK", j);
        } else if (method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions")) {
            try {
                handle_chat_completions(cli, body);
            } catch (const std::exception& e) {
                send_json(cli, 500, "Internal Server Error",
                          std::string("{\"error\":{\"message\":\"") + json_escape(e.what()) + "\"}}");
            }
        } else {
            send_json(cli, 404, "Not Found", R"({"error":{"message":"Endpoint not found"}})");
        }
        closesocket(cli);
    }

public:
    AetherHttpServer(AetherEngine& eng, std::string model_id = "Qwen4-35B-A3B-Aether")
        : eng_(eng), model_id_(std::move(model_id)) {}

    void serve(const std::string& host, int port) {
        WSADATA wsa;
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
            throw std::runtime_error("WSAStartup failed");
        }

        SOCKET srv = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (srv == INVALID_SOCKET) {
            WSACleanup();
            throw std::runtime_error("socket() failed");
        }
        int opt = 1;
        setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, (const char*)&opt, sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons((uint16_t)port);
        if (host == "0.0.0.0" || host.empty()) {
            addr.sin_addr.s_addr = INADDR_ANY;
        } else {
            inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
        }

        if (::bind(srv, (sockaddr*)&addr, sizeof(addr)) == SOCKET_ERROR) {
            closesocket(srv);
            WSACleanup();
            throw std::runtime_error("bind() failed on " + host + ":" + std::to_string(port));
        }
        if (::listen(srv, 16) == SOCKET_ERROR) {
            closesocket(srv);
            WSACleanup();
            throw std::runtime_error("listen() failed");
        }

        start_scheduler();
        printf("\n================================================================\n");
        printf("  Aether-Hetero OpenAI API Server READY!\n");
        printf("  Endpoint : http://%s:%d/v1/chat/completions\n", host.c_str(), port);
        printf("  Model ID : %s\n", model_id_.c_str());
        printf("  Context  : %d (capacity %d) | Split K=%d | Slots=%d | ZPO-1 Active\n",
               eng_.context_limit, eng_.max_ctx, eng_.split_k, eng_.num_slots);
        printf("================================================================\n");
        fflush(stdout);

        while (true) {
            SOCKET cli = ::accept(srv, nullptr, nullptr);
            if (cli == INVALID_SOCKET) continue;
            std::thread([this, cli]() { handle_client(cli); }).detach();
        }
    }
};

} // namespace aether
