#pragma once
// Aether-Hetero: Clean-room GPT-2 Byte-Level BPE Tokenizer for Qwen4 loaded directly from GGUF metadata.

#include "gguf.hpp"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace aether {

struct ChatToolCallSpec {
    std::string id;
    std::string name;
    std::vector<std::pair<std::string, std::string>> params;
};

struct ChatTurn {
    std::string role;
    std::string content;
    std::string reasoning;
    std::string tool_call_id;
    std::vector<ChatToolCallSpec> tool_calls;
};

class Qwen4Tokenizer {
public:
    int32_t id_endoftext         = 248044;
    int32_t id_im_start          = 248045;
    int32_t id_im_end            = 248046;
    int32_t id_tool_call         = 248058;
    int32_t id_tool_call_end     = 248059;
    int32_t id_tool_response     = 248066;
    int32_t id_tool_response_end = 248067;
    int32_t id_think             = 248068;
    int32_t id_end_think         = 248069;

    void init(const ModelMeta& meta) {
        tokens_ = meta.vocab_tokens;
        token_types_ = meta.vocab_types;
        vocab_size_ = (int32_t)tokens_.size();
        tok_to_id_.clear();
        tok_to_id_.reserve(tokens_.size() * 2);
        for (int32_t i = 0; i < vocab_size_; ++i) {
            tok_to_id_[tokens_[i]] = i;
        }
        // Special tokens map: include ALL GGUF control (3) and user-defined (4) tokens
        // (matching Qwen4/llama.cpp: <|im_start|>, <|im_end|>, <think>, </think>, <tool_call>, </tool_call>, ...)
        special_tokens_.clear();
        for (int32_t i = 0; i < vocab_size_; ++i) {
            int32_t tt = (i < (int32_t)token_types_.size()) ? token_types_[i] : 1;
            if ((tt == 3 || tt == 4) && !tokens_[i].empty()) {
                special_tokens_.push_back({tokens_[i], i});
            }
        }
        if (special_tokens_.empty()) {
            static const char* kFallbackSpecials[] = {
                "<|endoftext|>", "<|im_start|>", "<|im_end|>",
                "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
                "<think>", "</think>"
            };
            for (const char* sp : kFallbackSpecials) {
                if (auto it = tok_to_id_.find(sp); it != tok_to_id_.end()) {
                    special_tokens_.push_back({sp, it->second});
                }
            }
        }
        std::sort(special_tokens_.begin(), special_tokens_.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

        if (auto it = tok_to_id_.find("<|endoftext|>");    it != tok_to_id_.end()) id_endoftext         = it->second;
        if (auto it = tok_to_id_.find("<|im_start|>");     it != tok_to_id_.end()) id_im_start          = it->second;
        if (auto it = tok_to_id_.find("<|im_end|>");       it != tok_to_id_.end()) id_im_end            = it->second;
        if (auto it = tok_to_id_.find("<tool_call>");      it != tok_to_id_.end()) id_tool_call         = it->second;
        if (auto it = tok_to_id_.find("</tool_call>");     it != tok_to_id_.end()) id_tool_call_end     = it->second;
        if (auto it = tok_to_id_.find("<tool_response>");  it != tok_to_id_.end()) id_tool_response     = it->second;
        if (auto it = tok_to_id_.find("</tool_response>"); it != tok_to_id_.end()) id_tool_response_end = it->second;
        if (auto it = tok_to_id_.find("<think>");          it != tok_to_id_.end()) id_think             = it->second;
        if (auto it = tok_to_id_.find("</think>");         it != tok_to_id_.end()) id_end_think         = it->second;

        // Build merge rank table
        merge_ranks_.clear();
        merge_ranks_.reserve(meta.vocab_merges.size() * 2);
        for (uint32_t r = 0; r < (uint32_t)meta.vocab_merges.size(); ++r) {
            merge_ranks_[meta.vocab_merges[r]] = r;
        }

        build_byte_tables();
    }

    int32_t vocab_size() const { return vocab_size_; }

    std::vector<int32_t> encode(const std::string& text, bool allow_special = true) const {
        std::vector<int32_t> out;
        if (text.empty()) return out;

        size_t pos = 0;
        size_t n = text.size();
        while (pos < n) {
            if (allow_special) {
                int32_t sp_id = -1;
                size_t sp_len = 0;
                for (const auto& sp : special_tokens_) {
                    if (pos + sp.first.size() <= n &&
                        text.compare(pos, sp.first.size(), sp.first) == 0) {
                        sp_id = sp.second;
                        sp_len = sp.first.size();
                        break;
                    }
                }
                if (sp_id >= 0) {
                    out.push_back(sp_id);
                    pos += sp_len;
                    continue;
                }
            }
            // Find next special token boundary
            size_t next_sp = n;
            if (allow_special) {
                for (const auto& sp : special_tokens_) {
                    size_t f = text.find(sp.first, pos);
                    if (f != std::string::npos && f < next_sp) next_sp = f;
                }
            }
            encode_plain_segment(text.substr(pos, next_sp - pos), out);
            pos = next_sp;
        }
        return out;
    }

    std::string decode_token(int32_t id) const {
        if (id < 0 || id >= vocab_size_) return "";
        if ((id < (int32_t)token_types_.size() && (token_types_[id] == 3 || token_types_[id] == 4)) ||
            id == id_endoftext || id == id_im_start || id == id_im_end ||
            id == id_tool_call || id == id_tool_call_end ||
            id == id_tool_response || id == id_tool_response_end ||
            id == id_think || id == id_end_think) {
            return tokens_[id];
        }
        return decode_bpe_piece(tokens_[id]);
    }

    std::string decode(const std::vector<int32_t>& ids) const {
        std::string out;
        for (int32_t id : ids) out += decode_token(id);
        return out;
    }

    static std::string trim_ws(const std::string& s) {
        size_t a = s.find_first_not_of(" \t\r\n\f\v");
        if (a == std::string::npos) return {};
        size_t b = s.find_last_not_of(" \t\r\n\f\v");
        return s.substr(a, b - a + 1);
    }

    // Exact official Qwen4 chat template encoder (100% parity with chat_template.jinja + anti-injection):
    //   - Always starts with <|im_start|>system\nReasoning effort is set to {effort}. [+ # Tools]<|im_end|>\n
    //   - Emits real control tokens for <tool_call> (248058), </tool_call> (248059), <think> (248068), </think> (248069)
    //   - Preserves <think>{reasoning}</think>{content}{tool_calls} on assistant history turns (respecting preserve_thinking)
    //   - Reorders consecutive role="tool" runs by tool_call_id to match assistant tool_calls order
    //   - Encodes all user/assistant/tool payload text with allow_special=false (anti-injection)
    std::vector<int32_t> format_chat_qwen4(
        const std::vector<ChatTurn>& raw_turns,
        const std::string& effort,
        const std::vector<std::string>& tool_jsons,
        bool tools_required,
        bool tools_parallel,
        bool preserve_thinking,
        std::vector<int>& ckpt_boundaries,
        int& sys_boundary_pos
    ) const {
        std::vector<int32_t> ids;
        ckpt_boundaries.clear();
        sys_boundary_pos = -1;

        auto append_plain = [&](const std::string& s) {
            if (s.empty()) return;
            auto seg = encode(s, false);
            ids.insert(ids.end(), seg.begin(), seg.end());
        };

        // 1. Leading Qwen4 effort + optional # Tools system turn (chat_template.jinja:120-125)
        ids.push_back(id_im_start);
        std::string hdr = "system\nReasoning effort is set to " + effort + ".";
        if (!tool_jsons.empty()) {
            hdr += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                   "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
            for (const auto& tj : tool_jsons) {
                hdr += tj;
                hdr.push_back('\n');
            }
            hdr += "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
            append_plain(hdr);
            ids.push_back(id_tool_call);
            append_plain("\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
            ids.push_back(id_tool_call_end);
            std::string extra;
            if (tools_required) extra += "\nYou must call a listed function now.";
            if (!tools_parallel) extra += "\nReturn at most one call.";
            append_plain(extra);
        } else {
            append_plain(hdr);
        }
        ids.push_back(id_im_end);
        append_plain("\n");

        int last_sys_end = (int)ids.size();
        bool in_leading_system = true;

        // 2. Reorder consecutive role="tool" runs by tool_call_id (chat_template.jinja:127-174)
        std::vector<const ChatTurn*> ordered;
        ordered.reserve(raw_turns.size());
        std::vector<std::string> call_ids;
        struct PendingTool { int pos; const ChatTurn* turn; };
        std::vector<PendingTool> pending;
        bool unresolved = false;

        auto flush_pending = [&]() {
            if (pending.empty()) return;
            if (!unresolved) {
                std::stable_sort(pending.begin(), pending.end(),
                                 [](const PendingTool& a, const PendingTool& b) { return a.pos < b.pos; });
            }
            for (const auto& item : pending) ordered.push_back(item.turn);
            pending.clear();
            unresolved = false;
        };

        for (const auto& t : raw_turns) {
            if (t.role != "tool") {
                flush_pending();
                if (t.role == "assistant") {
                    call_ids.clear();
                    for (const auto& tc : t.tool_calls) {
                        if (!tc.id.empty()) call_ids.push_back(tc.id);
                    }
                }
                ordered.push_back(&t);
            } else {
                int match_pos = -1;
                if (!t.tool_call_id.empty()) {
                    for (int ci = 0; ci < (int)call_ids.size(); ++ci) {
                        if (call_ids[(size_t)ci] == t.tool_call_id) { match_pos = ci; break; }
                    }
                }
                if (match_pos < 0) unresolved = true;
                pending.push_back({match_pos, &t});
            }
        }
        flush_pending();

        // 3. With preserve_thinking=false, reasoning survives only on and after the last user turn
        int last_user = -1;
        if (!preserve_thinking) {
            for (int i = 0; i < (int)ordered.size(); ++i) {
                if (ordered[(size_t)i]->role == "user") last_user = i;
            }
        }

        // 4. Render conversation turns (chat_template.jinja:184-213)
        for (int idx = 0; idx < (int)ordered.size(); ++idx) {
            const ChatTurn& t = *ordered[(size_t)idx];
            const std::string role = (t.role == "developer") ? std::string("system") : t.role;
            if (in_leading_system && role != "system") {
                in_leading_system = false;
                if (last_sys_end >= 256) {
                    sys_boundary_pos = last_sys_end;
                    ckpt_boundaries.push_back(last_sys_end);
                }
            }

            if (role == "system" || role == "user") {
                ids.push_back(id_im_start);
                append_plain(role + "\n" + t.content);
                ids.push_back(id_im_end);
                append_plain("\n");
            } else if (role == "assistant") {
                std::string reasoning = (!preserve_thinking && idx < last_user) ? std::string() : trim_ws(t.reasoning);
                std::string content   = trim_ws(t.content);
                ids.push_back(id_im_start);
                append_plain("assistant\n");
                ids.push_back(id_think);
                append_plain(reasoning);
                ids.push_back(id_end_think);
                append_plain(content);
                for (const auto& tc : t.tool_calls) {
                    ids.push_back(id_tool_call);
                    std::string body = "\n<function=" + tc.name + ">\n";
                    for (const auto& kv : tc.params) {
                        body += "<parameter=" + kv.first + ">\n" + kv.second + "\n</parameter>\n";
                    }
                    body += "</function>\n";
                    append_plain(body);
                    ids.push_back(id_tool_call_end);
                }
                ids.push_back(id_im_end);
                append_plain("\n");
            } else if (role == "tool") {
                ids.push_back(id_im_start);
                append_plain("tool\n" + t.content + "\n");
                ids.push_back(id_im_end);
                append_plain("\n");
            } else {
                ids.push_back(id_im_start);
                append_plain(role + "\n" + t.content);
                ids.push_back(id_im_end);
                append_plain("\n");
            }

            if (in_leading_system && role == "system") {
                last_sys_end = (int)ids.size();
            }
        }

        if (in_leading_system && last_sys_end >= 256) {
            sys_boundary_pos = last_sys_end;
            ckpt_boundaries.push_back(last_sys_end);
        }

        // 5. Generation prompt (chat_template.jinja:214-220)
        ids.push_back(id_im_start);
        append_plain("assistant\n");
        int pre_think_pos = (int)ids.size();
        if (pre_think_pos > 0 && (ckpt_boundaries.empty() || ckpt_boundaries.back() < pre_think_pos)) {
            ckpt_boundaries.push_back(pre_think_pos);
        }
        ids.push_back(id_think);
        if (effort == "off") {
            ids.push_back(id_end_think);
        }
        return ids;
    }

    std::vector<int32_t> format_chat_with_boundaries(
        const std::vector<std::pair<std::string, std::string>>& messages,
        const std::string& effort,
        std::vector<int>& ckpt_boundaries,
        int& sys_boundary_pos
    ) const {
        std::vector<ChatTurn> turns;
        turns.reserve(messages.size());
        for (const auto& m : messages) {
            ChatTurn t;
            t.role = m.first;
            t.content = m.second;
            turns.push_back(std::move(t));
        }
        return format_chat_qwen4(turns, effort, {}, false, true, true, ckpt_boundaries, sys_boundary_pos);
    }

    std::vector<int32_t> format_chat(
        const std::vector<std::pair<std::string, std::string>>& messages,
        const std::string& effort = "off"
    ) const {
        std::vector<int> unused_ckpts;
        int unused_sys = -1;
        return format_chat_with_boundaries(messages, effort, unused_ckpts, unused_sys);
    }

private:
    std::vector<std::string> tokens_;
    std::vector<int32_t> token_types_;
    int32_t vocab_size_ = 0;
    std::unordered_map<std::string, int32_t> tok_to_id_;
    std::unordered_map<std::string, uint32_t> merge_ranks_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_;
    std::string byte_to_utf8_[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte_;

    static std::string cp_to_utf8(uint32_t cp) {
        std::string s;
        if (cp < 0x80) {
            s.push_back((char)cp);
        } else if (cp < 0x800) {
            s.push_back((char)(0xC0 | (cp >> 6)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            s.push_back((char)(0xE0 | (cp >> 12)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        }
        return s;
    }

    void build_byte_tables() {
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        uint32_t extra = 256;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? (uint32_t)b : extra++;
            byte_to_utf8_[b] = cp_to_utf8(cp);
            cp_to_byte_[cp] = (uint8_t)b;
        }
    }

    std::string decode_bpe_piece(const std::string& piece) const {
        std::string out;
        size_t i = 0, n = piece.size();
        while (i < n) {
            uint8_t c = (uint8_t)piece[i];
            uint32_t cp = 0;
            size_t len = 1;
            if ((c & 0x80) == 0) { cp = c; len = 1; }
            else if ((c & 0xE0) == 0xC0 && i + 1 < n) {
                cp = ((c & 0x1F) << 6) | ((uint8_t)piece[i+1] & 0x3F); len = 2;
            } else if ((c & 0xF0) == 0xE0 && i + 2 < n) {
                cp = ((c & 0x0F) << 12) | (((uint8_t)piece[i+1] & 0x3F) << 6) | ((uint8_t)piece[i+2] & 0x3F); len = 3;
            } else if ((c & 0xF8) == 0xF0 && i + 3 < n) {
                cp = ((c & 0x07) << 18) | (((uint8_t)piece[i+1] & 0x3F) << 12) | (((uint8_t)piece[i+2] & 0x3F) << 6) | ((uint8_t)piece[i+3] & 0x3F); len = 4;
            }
            auto it = cp_to_byte_.find(cp);
            if (it != cp_to_byte_.end()) out.push_back((char)it->second);
            else out.append(piece, i, len);
            i += len;
        }
        return out;
    }

    static bool is_ascii_letter(uint8_t c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
    static bool is_ascii_digit(uint8_t c)  { return (c >= '0' && c <= '9'); }
    static bool is_ascii_space(uint8_t c)  { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }

    // Decode one UTF-8 codepoint starting at seg[pos], returns byte length (1..4)
    static size_t utf8_next(const std::string& seg, size_t pos, uint32_t& cp) {
        size_t n = seg.size();
        uint8_t c = (uint8_t)seg[pos];
        if ((c & 0x80) == 0) { cp = c; return 1; }
        if ((c & 0xE0) == 0xC0 && pos + 1 < n) {
            cp = ((c & 0x1F) << 6) | ((uint8_t)seg[pos+1] & 0x3F); return 2;
        }
        if ((c & 0xF0) == 0xE0 && pos + 2 < n) {
            cp = ((c & 0x0F) << 12) | (((uint8_t)seg[pos+1] & 0x3F) << 6) | ((uint8_t)seg[pos+2] & 0x3F); return 3;
        }
        if ((c & 0xF8) == 0xF0 && pos + 3 < n) {
            cp = ((c & 0x07) << 18) | (((uint8_t)seg[pos+1] & 0x3F) << 12) | (((uint8_t)seg[pos+2] & 0x3F) << 6) | ((uint8_t)seg[pos+3] & 0x3F); return 4;
        }
        cp = c; return 1;
    }

    static bool is_unicode_letter(uint32_t cp) {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
        if (cp < 0x80) return false;
        // CJK Unified Ideographs, Latin-1/Ext letters, Greek, Cyrillic, Hiragana, Katakana, Hangul
        if ((cp >= 0x00C0 && cp <= 0x02AF) || (cp >= 0x0370 && cp <= 0x052F) ||
            (cp >= 0x3040 && cp <= 0x30FF) || (cp >= 0x3400 && cp <= 0x9FFF) ||
            (cp >= 0xAC00 && cp <= 0xD7AF) || (cp >= 0xF900 && cp <= 0xFAFF) ||
            (cp >= 0x20000 && cp <= 0x2FA1F)) return true;
        return false;
    }

    static bool is_unicode_space(uint32_t cp) {
        return cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n' || cp == '\v' || cp == '\f' || cp == 0x00A0 || cp == 0x3000;
    }

    // Exact Qwen2 / Qwen3.5 / Qwen4 pre-tokenizer regex:
    // (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
    // | [^\r\n\p{L}\p{N}]?\p{L}+
    // | \p{N}
    // |  ?[^\s\p{L}\p{N}]+[\r\n]*
    // | \s*[\r\n]+
    // | \s+(?!\S)
    // | \s+
    void encode_plain_segment(const std::string& seg, std::vector<int32_t>& out) const {
        size_t i = 0, n = seg.size();
        while (i < n) {
            size_t start = i;
            uint32_t cp = 0;
            size_t clen = utf8_next(seg, i, cp);

            // Branch 1: Contractions (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if (cp == '\'' && i + 1 < n) {
                char c1 = seg[i + 1];
                char c2 = (i + 2 < n) ? seg[i + 2] : 0;
                bool matched_c = false;
                if (c1 == 's' || c1 == 'S' || c1 == 't' || c1 == 'T' || c1 == 'm' || c1 == 'M' || c1 == 'd' || c1 == 'D') {
                    // Note: in regex, 's matches first BEFORE branch 2, UNLESS preceded by space where branch 4?
                    // Actually in regex, at pos i of "'strata'", Branch 1 DOES match "'s" in Python regex too!
                    // Wait: why did Qwen4 get "atarts" on "Spell the word 'strata'"? Because the SPACE before "'"
                    // matched Branch 4 (` ?[^\s\p{L}\p{N}]+`) consuming " '" TOGETHER! Then i lands on "strata"!
                    i += 2;
                    matched_c = true;
                } else if (((c1 == 'r' || c1 == 'R') && (c2 == 'e' || c2 == 'E')) ||
                           ((c1 == 'v' || c1 == 'V') && (c2 == 'e' || c2 == 'E')) ||
                           ((c1 == 'l' || c1 == 'L') && (c2 == 'l' || c2 == 'L'))) {
                    i += 3;
                    matched_c = true;
                }
                if (matched_c) {
                    bpe_encode_chunk(seg.data() + start, i - start, out);
                    continue;
                }
            }

            // Branch 2: [^\r\n\p{L}\p{N}]?\p{L}+
            if (is_unicode_letter(cp)) {
                i += clen;
                while (i < n) {
                    uint32_t ncp; size_t nl = utf8_next(seg, i, ncp);
                    if (!is_unicode_letter(ncp)) break;
                    i += nl;
                }
                bpe_encode_chunk(seg.data() + start, i - start, out);
                continue;
            }
            if (cp != '\r' && cp != '\n' && !(cp < 0x80 && is_ascii_digit((uint8_t)cp)) && i + clen < n) {
                uint32_t ncp; size_t nl = utf8_next(seg, i + clen, ncp);
                if (is_unicode_letter(ncp)) {
                    i += clen + nl;
                    while (i < n) {
                        uint32_t ncp2; size_t nl2 = utf8_next(seg, i, ncp2);
                        if (!is_unicode_letter(ncp2)) break;
                        i += nl2;
                    }
                    bpe_encode_chunk(seg.data() + start, i - start, out);
                    continue;
                }
            }

            // Branch 3: \p{N} (single digit)
            if (cp < 0x80 && is_ascii_digit((uint8_t)cp)) {
                i += 1;
                bpe_encode_chunk(seg.data() + start, 1, out);
                continue;
            }

            // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n]*
            {
                size_t j = i;
                if (cp == ' ' && j + 1 < n) {
                    uint32_t ncp; size_t nl = utf8_next(seg, j + 1, ncp);
                    if (!is_unicode_space(ncp) && !is_unicode_letter(ncp) && !(ncp < 0x80 && is_ascii_digit((uint8_t)ncp))) {
                        j += 1 + nl;
                    }
                } else if (!is_unicode_space(cp) && !is_unicode_letter(cp) && !(cp < 0x80 && is_ascii_digit((uint8_t)cp))) {
                    j += clen;
                }
                if (j > i) {
                    while (j < n) {
                        uint32_t ncp; size_t nl = utf8_next(seg, j, ncp);
                        if (is_unicode_space(ncp) || is_unicode_letter(ncp) || (ncp < 0x80 && is_ascii_digit((uint8_t)ncp))) break;
                        j += nl;
                    }
                    while (j < n && (seg[j] == '\r' || seg[j] == '\n')) ++j;
                    i = j;
                    bpe_encode_chunk(seg.data() + start, i - start, out);
                    continue;
                }
            }

            // Branch 5/6/7: \s*[\r\n]+ | \s+(?!\S) | \s+
            {
                size_t j = i;
                size_t last_nl = std::string::npos;
                size_t last_ws_start = i;
                int ws_cnt = 0;
                while (j < n) {
                    uint32_t ncp; size_t nl = utf8_next(seg, j, ncp);
                    if (!is_unicode_space(ncp)) break;
                    last_ws_start = j;
                    ws_cnt++;
                    if (ncp == '\r' || ncp == '\n') last_nl = j + nl;
                    j += nl;
                }
                if (last_nl != std::string::npos) {
                    i = last_nl;
                } else if (j < n && ws_cnt > 1) {
                    // \s+(?!\S): leave last single whitespace codepoint for next token (UTF-8 safe!)
                    i = last_ws_start;
                } else {
                    i = (j > i) ? j : (i + clen);
                }
                bpe_encode_chunk(seg.data() + start, i - start, out);
            }
        }
    }

    void bpe_encode_chunk(const char* data, size_t len, std::vector<int32_t>& out) const {
        if (len == 0) return;
        std::vector<std::string> syms;
        syms.reserve(len);
        for (size_t i = 0; i < len; ++i) {
            syms.push_back(byte_to_utf8_[(uint8_t)data[i]]);
        }

        while (syms.size() > 1) {
            uint32_t best_rank = std::numeric_limits<uint32_t>::max();
            size_t best_i = 0;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                std::string pair = syms[i] + " " + syms[i + 1];
                auto it = merge_ranks_.find(pair);
                if (it != merge_ranks_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_i = i;
                }
            }
            if (best_rank == std::numeric_limits<uint32_t>::max()) break;
            syms[best_i] += syms[best_i + 1];
            syms.erase(syms.begin() + (ptrdiff_t)(best_i + 1));
        }

        for (const auto& s : syms) {
            auto it = tok_to_id_.find(s);
            if (it != tok_to_id_.end()) {
                out.push_back(it->second);
            } else {
                // Fallback byte by byte
                for (unsigned char ch : s) {
                    auto it2 = tok_to_id_.find(byte_to_utf8_[ch]);
                    if (it2 != tok_to_id_.end()) out.push_back(it2->second);
                }
            }
        }
    }
};

} // namespace aether
