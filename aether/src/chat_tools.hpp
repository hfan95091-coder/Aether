#pragma once
// Included inside namespace aether after the server's JSON helpers.

inline std::string tool_json(const JsonVal& v) {
    if (v.is_str()) return "\"" + json_escape(v.str) + "\"";
    if (v.is_bool()) return v.b ? "true" : "false";
    if (v.is_num()) {
        char n[48];
        snprintf(n, sizeof(n), "%.17g", v.num);
        return n;
    }
    if (v.is_obj()) {
        std::string out = "{";
        for (const auto& [key, value] : v.obj) {
            if (out.size() > 1) out += ',';
            out += "\"" + json_escape(key) + "\":" + tool_json(value);
        }
        return out + "}";
    }
    if (v.is_arr()) {
        std::string out = "[";
        for (const auto& value : v.arr) {
            if (out.size() > 1) out += ',';
            out += tool_json(value);
        }
        return out + "]";
    }
    return "null";
}

inline std::string tool_trim(const std::string& text) {
    auto first = text.find_first_not_of(" \r\n\t");
    return first == std::string::npos ? "" :
        text.substr(first, text.find_last_not_of(" \r\n\t") - first + 1);
}

inline std::string tool_lower(std::string s) {
    for (char& ch : s) ch = (char)std::tolower((unsigned char)ch);
    return s;
}

inline bool valid_tool_name(const std::string& name) {
    return !name.empty() && name.size() <= 128 && std::all_of(name.begin(), name.end(),
        [](unsigned char ch) { return std::isalnum(ch) || ch == '_' || ch == '-' || ch == '.' || ch == ':'; });
}

struct ChatTools {
    std::map<std::string, const JsonVal*> schemas;
    std::vector<std::string> tool_jsons;
    bool required = false;
    bool parallel = true;

    bool prepare(const JsonVal& req) {
        const auto* choice = req.get("tool_choice");
        if (choice && choice->is_str() && choice->str == "none") return true;
        std::string selected;
        if (choice && choice->is_obj()) {
            const auto* fn = choice->get("function");
            selected = fn ? fn->get_str("name") : choice->get_str("name");
            if (!valid_tool_name(selected)) return false;
        }
        required = !selected.empty() || (choice && choice->is_str() && choice->str == "required");
        parallel = req.get_bool("parallel_tool_calls", true);
        const auto* tools = req.get("tools");
        if (!tools || !tools->is_arr() || tools->arr.empty()) return !required;
        tool_jsons.clear();
        tool_jsons.reserve(tools->arr.size());
        for (const auto& tool : tools->arr) {
            if (!tool.is_obj()) return false;
            const auto* fn = tool.get("function");
            if (!fn && !tool.get_str("name").empty()) fn = &tool;
            if (!fn || !fn->is_obj()) return false;
            const auto name = fn->get_str("name");
            if (!valid_tool_name(name)) return false;
            if (!selected.empty() && selected != name) continue;
            schemas.emplace(name, fn->get("parameters"));
            if (tool.get_str("type") == "function" && tool.get("function")) {
                tool_jsons.push_back(tool_json(tool));
            } else {
                tool_jsons.push_back("{\"type\":\"function\",\"function\":" + tool_json(*fn) + "}");
            }
        }
        return !schemas.empty();
    }
};

inline std::vector<ChatToolCallSpec> parse_tool_history(const JsonVal& message) {
    std::vector<ChatToolCallSpec> out;
    const auto* calls = message.get("tool_calls");
    if (!calls || !calls->is_arr()) return out;
    out.reserve(calls->arr.size());
    for (const auto& call : calls->arr) {
        if (!call.is_obj()) continue;
        const auto* fn = call.get("function");
        std::string name = (fn && fn->is_obj()) ? fn->get_str("name") : call.get_str("name");
        if (!valid_tool_name(name)) continue;
        const auto* raw = (fn && fn->is_obj()) ? fn->get("arguments") : call.get("arguments");
        JsonVal args;
        if (raw) {
            if (raw->is_str()) {
                if (!tool_trim(raw->str).empty()) args = JsonParser(raw->str).parse();
            } else if (raw->is_obj()) {
                args = *raw;
            }
        }
        ChatToolCallSpec spec;
        spec.id = call.get_str("id");
        if (spec.id.empty()) spec.id = call.get_str("call_id");
        spec.name = std::move(name);
        if (args.is_obj()) {
            for (const auto& [key, value] : args.obj) {
                spec.params.push_back({key, value.is_str() ? value.str : tool_json(value)});
            }
        }
        out.push_back(std::move(spec));
    }
    return out;
}

struct ToolCall {
    std::string name;
    JsonVal args;
};

struct SchemaTypeFlags {
    bool any = true;
    bool t_string = false;
    bool t_bool = false;
    bool t_int = false;
    bool t_num = false;
    bool t_obj = false;
    bool t_arr = false;
    bool t_null = false;
};

inline void collect_schema_types(const JsonVal* schema, SchemaTypeFlags& f) {
    if (!schema || !schema->is_obj()) return;
    auto mark = [&](const std::string& s) {
        f.any = false;
        if (s == "string") f.t_string = true;
        else if (s == "boolean") f.t_bool = true;
        else if (s == "integer") f.t_int = true;
        else if (s == "number") f.t_num = true;
        else if (s == "object") f.t_obj = true;
        else if (s == "array") f.t_arr = true;
        else if (s == "null") f.t_null = true;
    };
    if (const auto* t = schema->get("type")) {
        if (t->is_str() && !t->str.empty()) mark(t->str);
        else if (t->is_arr()) {
            for (const auto& el : t->arr) if (el.is_str()) mark(el.str);
        }
    }
    for (const char* ukey : {"anyOf", "oneOf"}) {
        if (const auto* u = schema->get(ukey); u && u->is_arr()) {
            for (const auto& sub : u->arr) collect_schema_types(&sub, f);
        }
    }
}

// Resolve a model-written function name against declared schemas (handles namespace prefixes like
// `tools.terminal`, `functions.terminal`, `default_api.terminal`, `tools terminal`, or stray quotes).
inline std::string resolve_declared_tool_name(std::string raw, const ChatTools& tools) {
    raw = tool_trim(raw);
    if (raw.size() >= 2 && ((raw.front() == '"' && raw.back() == '"') || (raw.front() == '\'' && raw.back() == '\''))) {
        raw = tool_trim(raw.substr(1, raw.size() - 2));
    }
    if (tools.schemas.count(raw)) return raw;
    static const char* kPrefixes[] = {
        "tools.", "functions.", "default_api.", "tool.", "function.",
        "tools:", "functions:", "default_api:",
        "tools ", "functions ", "default_api "
    };
    for (const char* pfx : kPrefixes) {
        size_t plen = std::strlen(pfx);
        if (raw.size() > plen && raw.compare(0, plen, pfx) == 0) {
            std::string stripped = tool_trim(raw.substr(plen));
            if (tools.schemas.count(stripped)) return stripped;
        }
    }
    return {};
}

// Parse Python-style single-quoted string list `['a', 'b']` into a JSON array when standard JSON fails.
inline bool parse_python_str_array(const std::string& s, JsonVal& out) {
    if (s.size() < 2 || s.front() != '[' || s.back() != ']') return false;
    out.type = JsonVal::J_ARR;
    out.arr.clear();
    size_t i = 1, n = s.size() - 1;
    auto skip_ws = [&]() {
        while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
    };
    skip_ws();
    if (i >= n) return true;
    while (i < n) {
        skip_ws();
        if (i >= n) break;
        char q = s[i];
        if (q != '\'' && q != '"') return false;
        ++i;
        std::string item;
        bool closed = false;
        while (i < n) {
            char c = s[i++];
            if (c == '\\' && i < n) {
                char e = s[i++];
                if (e == 'n') item.push_back('\n');
                else if (e == 't') item.push_back('\t');
                else if (e == 'r') item.push_back('\r');
                else item.push_back(e);
            } else if (c == q) {
                closed = true;
                break;
            } else {
                item.push_back(c);
            }
        }
        if (!closed) return false;
        JsonVal elem;
        elem.type = JsonVal::J_STR;
        elem.str = std::move(item);
        out.arr.push_back(std::move(elem));
        skip_ws();
        if (i < n && s[i] == ',') { ++i; continue; }
        if (i == n) break;
        return false;
    }
    return true;
}

inline JsonVal coerce_param_value(const std::string& raw, const JsonVal* prop) {
    SchemaTypeFlags tf;
    collect_schema_types(prop, tf);

    const bool pure_string = (!tf.any && tf.t_string && !tf.t_bool && !tf.t_int &&
                              !tf.t_num && !tf.t_obj && !tf.t_arr && !tf.t_null);
    if (pure_string) {
        JsonVal v;
        v.type = JsonVal::J_STR;
        v.str = raw;
        return v;
    }

    std::string encoded = tool_trim(raw);
    if (!encoded.empty()) {
        std::string unquoted = encoded;
        if (unquoted.size() >= 2 &&
            ((unquoted.front() == '"' && unquoted.back() == '"') ||
             (unquoted.front() == '\'' && unquoted.back() == '\''))) {
            unquoted = tool_trim(unquoted.substr(1, unquoted.size() - 2));
        }
        std::string low = tool_lower(unquoted);

        if ((tf.t_null || tf.any) && (low == "null" || low == "none")) {
            JsonVal v;
            v.type = JsonVal::J_NULL;
            return v;
        }
        if ((tf.t_bool || tf.any) && (low == "true" || low == "false")) {
            JsonVal v;
            v.type = JsonVal::J_BOOL;
            v.b = (low == "true");
            return v;
        }
        if ((tf.t_int || tf.t_num || tf.any) &&
            !unquoted.empty() &&
            unquoted.find_first_not_of("0123456789+-.eE") == std::string::npos &&
            unquoted.find_first_of("0123456789") != std::string::npos) {
            JsonVal cand = JsonParser(unquoted).parse();
            if (cand.is_num()) return cand;
        }
        if ((tf.t_obj || tf.any) && encoded.starts_with('{') && encoded.ends_with('}')) {
            JsonParser jp(encoded);
            JsonVal cand = jp.parse();
            if (cand.is_obj() && jp.at_end()) return cand;
        }
        if ((tf.t_arr || tf.any) && encoded.starts_with('[') && encoded.ends_with(']')) {
            JsonParser jp(encoded);
            JsonVal cand = jp.parse();
            if (cand.is_arr() && jp.at_end()) return cand;
            JsonVal py_arr;
            if (parse_python_str_array(encoded, py_arr)) return py_arr;
        }
    }
    // Always fall back to string rather than aborting the whole tool call:
    // clients like Hermes validate/coerce arguments and return recoverable tool_errors.
    JsonVal v;
    v.type = JsonVal::J_STR;
    v.str = raw;
    return v;
}

// Find closing `</parameter>` while skipping balanced nested `<parameter=...>`/`</parameter>` inside string payloads.
inline size_t find_balanced_param_end(const std::string& text, size_t start_pos) {
    int depth = 1;
    size_t pos = start_pos;
    while (pos < text.size()) {
        size_t next_open  = text.find("<parameter=", pos);
        size_t next_close = text.find("</parameter>", pos);
        if (next_close == std::string::npos) return std::string::npos;
        if (next_open != std::string::npos && next_open < next_close) {
            size_t gt = text.find('>', next_open + 11);
            size_t nl = text.find('\n', next_open + 11);
            // Count as a nested tag only if its opener closes cleanly on the same line
            if (gt != std::string::npos && (nl == std::string::npos || gt < nl)) {
                ++depth;
                pos = gt + 1;
                continue;
            }
            pos = next_open + 11;
            continue;
        }
        --depth;
        if (depth == 0) return next_close;
        pos = next_close + 12;
    }
    return std::string::npos;
}

inline bool parse_tool_block(std::string text, const ChatTools& tools, ToolCall& call) {
    text = tool_trim(text);
    if (text.empty()) return false;

    // Format A: Qwen3 / Hermes JSON object directly inside <tool_call>...</tool_call>
    // e.g. {"name": "terminal", "arguments": {"command": "...", "background": true}}
    if (text.front() == '{') {
        JsonParser jp(text);
        JsonVal obj = jp.parse();
        if (!obj.is_obj() || !jp.at_end()) return false;
        std::string resolved = resolve_declared_tool_name(obj.get_str("name"), tools);
        if (resolved.empty()) return false;
        call.name = std::move(resolved);
        call.args.type = JsonVal::J_OBJ;
        call.args.obj.clear();
        const auto* raw_args = obj.get("arguments");
        if (!raw_args) raw_args = obj.get("parameters");
        if (raw_args) {
            JsonVal parsed = raw_args->is_str() ? JsonParser(raw_args->str).parse() : *raw_args;
            if (parsed.is_obj()) call.args = std::move(parsed);
        }
        return true;
    }

    // Format B/C: Qwen4 XML `<function=NAME>...</function>` (tolerant of missing `</function>`)
    size_t fn_pos = text.find("<function=");
    if (fn_pos == std::string::npos) return false;
    text = text.substr(fn_pos);
    const size_t fn_gt = text.find('>');
    const size_t fn_nl = text.find('\n');
    size_t name_end = fn_gt;
    size_t body_start = (fn_gt != std::string::npos) ? (fn_gt + 1) : std::string::npos;
    // Recover `#6032 R6`: `<function=NAME\n` missing `>`
    if (fn_nl != std::string::npos && (fn_gt == std::string::npos || fn_nl < fn_gt)) {
        name_end = fn_nl;
        body_start = fn_nl + 1;
    }
    if (name_end == std::string::npos || body_start > text.size()) return false;

    std::string resolved = resolve_declared_tool_name(text.substr(10, name_end - 10), tools);
    if (resolved.empty()) return false;
    call.name = std::move(resolved);

    auto it = tools.schemas.find(call.name);
    const auto* schema = (it != tools.schemas.end()) ? it->second : nullptr;
    const auto* props = (schema && schema->is_obj()) ? schema->get("properties") : nullptr;
    const auto* add_props = (schema && schema->is_obj()) ? schema->get("additionalProperties") : nullptr;
    const bool forbid_additional = (add_props && add_props->is_bool() && !add_props->b);

    size_t fn_close = text.rfind("</function>");
    std::string body = (fn_close != std::string::npos && fn_close >= body_start)
        ? text.substr(body_start, fn_close - body_start)
        : text.substr(body_start);
    body = tool_trim(body);

    call.args.type = JsonVal::J_OBJ;
    call.args.obj.clear();

    // Format B (`#6022`): `<function=NAME>{"command": "..."}</function>`
    if (!body.empty() && body.front() == '{') {
        JsonParser jp(body);
        JsonVal parsed = jp.parse();
        if (parsed.is_obj() && jp.at_end()) {
            call.args = std::move(parsed);
            return true;
        }
    }

    // Format C (native Qwen4 XML parameters): `<parameter=KEY>\nVAL\n</parameter>`
    // Also tolerates `<parameter name="KEY">`, colon form `<parameter=KEY: VAL\n`,
    // duplicate keys (later wins), stray whitespace/text, and missing `</parameter>` at EOF.
    size_t pos = 0;
    while (pos < body.size()) {
        size_t p_eq = body.find("<parameter=", pos);
        size_t p_attr = body.find("<parameter ", pos);
        size_t p_start = std::min(p_eq, p_attr);
        if (p_start == std::string::npos) break;

        std::string key;
        size_t val_start = std::string::npos;
        bool inline_val = false;
        std::string inline_raw;

        if (p_start == p_eq) {
            size_t gt = body.find('>', p_start + 11);
            size_t nl = body.find('\n', p_start + 11);
            if (nl != std::string::npos && (gt == std::string::npos || nl < gt)) {
                // Check colon form `<parameter=KEY: value\n`
                std::string line = body.substr(p_start + 11, nl - (p_start + 11));
                size_t col = line.find(':');
                if (col != std::string::npos) {
                    key = tool_trim(line.substr(0, col));
                    inline_raw = tool_trim(line.substr(col + 1));
                    inline_val = true;
                    val_start = nl + 1;
                } else {
                    pos = nl + 1;
                    continue;
                }
            } else if (gt != std::string::npos) {
                key = tool_trim(body.substr(p_start + 11, gt - (p_start + 11)));
                val_start = gt + 1;
            } else {
                break;
            }
        } else {
            // `<parameter name="KEY">`
            size_t gt = body.find('>', p_start + 11);
            if (gt == std::string::npos) break;
            std::string attrs = body.substr(p_start + 11, gt - (p_start + 11));
            size_t nm = attrs.find("name");
            size_t eq = (nm != std::string::npos) ? attrs.find('=', nm + 4) : std::string::npos;
            if (eq == std::string::npos) { pos = gt + 1; continue; }
            key = tool_trim(attrs.substr(eq + 1));
            if (key.size() >= 2 && ((key.front() == '"' && key.back() == '"') || (key.front() == '\'' && key.back() == '\''))) {
                key = tool_trim(key.substr(1, key.size() - 2));
            }
            val_start = gt + 1;
        }

        if (key.size() >= 2 && ((key.front() == '"' && key.back() == '"') || (key.front() == '\'' && key.back() == '\''))) {
            key = tool_trim(key.substr(1, key.size() - 2));
        }

        std::string raw;
        if (inline_val) {
            raw = inline_raw;
            pos = val_start;
        } else {
            size_t val_end = find_balanced_param_end(body, val_start);
            if (val_end != std::string::npos) {
                raw = body.substr(val_start, val_end - val_start);
                pos = val_end + 12;
            } else {
                // Missing `</parameter>`: terminate at next `<parameter=` / `<parameter ` or end of body
                size_t nxt = std::min(body.find("<parameter=", val_start), body.find("<parameter ", val_start));
                if (nxt != std::string::npos) {
                    raw = body.substr(val_start, nxt - val_start);
                    pos = nxt;
                } else {
                    raw = body.substr(val_start);
                    pos = body.size();
                }
            }
            if (raw.starts_with("\r\n")) raw.erase(0, 2);
            else if (raw.starts_with('\n')) raw.erase(0, 1);
            if (raw.ends_with("\r\n")) raw.resize(raw.size() - 2);
            else if (raw.ends_with('\n')) raw.pop_back();
        }

        if (key.empty()) continue;
        const auto* prop = (props && props->is_obj()) ? props->get(key) : nullptr;
        if (props && !prop && forbid_additional) return false;
        call.args.obj[key] = coerce_param_value(raw, prop);
    }

    // `#5804` recovery: lone `<parameter=arguments>{...}</parameter>` when tool has no `arguments` param
    if (call.args.obj.size() == 1 && call.args.obj.count("arguments") &&
        (!props || !props->is_obj() || !props->get("arguments"))) {
        const auto& av = call.args.obj["arguments"];
        if (av.is_obj()) {
            JsonVal unwrapped = av;
            call.args = std::move(unwrapped);
        } else if (av.is_str()) {
            std::string trimmed = tool_trim(av.str);
            if (trimmed.starts_with('{') && trimmed.ends_with('}')) {
                JsonParser jp(trimmed);
                JsonVal parsed = jp.parse();
                if (parsed.is_obj() && jp.at_end()) call.args = std::move(parsed);
            }
        }
    }
    return true;
}

inline bool is_inside_code_fence(const std::string& text, size_t offset) {
    size_t fences = 0;
    size_t p = 0;
    const std::string tick3(3, char(96));
    while (p < offset) {
        size_t f = text.find(tick3, p);
        if (f == std::string::npos || f >= offset) break;
        ++fences;
        p = f + 3;
    }
    return (fences & 1u) != 0;
}

inline bool find_next_tool_opener(const std::string& s, size_t from, size_t& pos_out, size_t& len_out, std::string& close_tag_out) {
    static const std::pair<const char*, const char*> kTags[] = {
        {"<tool_call>", "</tool_call>"},
        {"<toolcall>",  "</toolcall>"},
        {"<tool-call>", "</tool-call>"},
    };
    size_t best = std::string::npos;
    size_t best_len = 0;
    const char* best_close = "";
    for (const auto& [op, cl] : kTags) {
        size_t f = s.find(op, from);
        if (f != std::string::npos && f < best) {
            best = f;
            best_len = std::strlen(op);
            best_close = cl;
        }
    }
    if (best == std::string::npos) return false;
    pos_out = best;
    len_out = best_len;
    close_tag_out = best_close;
    return true;
}

inline bool extract_tool_calls(std::string& content, const ChatTools& tools, std::vector<ToolCall>& calls) {
    calls.clear();
    if (tools.schemas.empty()) return true;

    // Pass 1: Extract `<tool_call>...</tool_call>` (including `<toolcall>`, `<tool-call>`, and unclosed tail at EOS)
    std::string prose;
    prose.reserve(content.size());
    size_t cursor = 0;
    while (cursor < content.size()) {
        size_t begin = 0, open_len = 0;
        std::string close_tag;
        if (!find_next_tool_opener(content, cursor, begin, open_len, close_tag)) {
            prose.append(content, cursor, content.size() - cursor);
            break;
        }
        if (is_inside_code_fence(content, begin)) {
            prose.append(content, cursor, begin + open_len - cursor);
            cursor = begin + open_len;
            continue;
        }
        const size_t body_start = begin + open_len;
        size_t end = content.find(close_tag, body_start);
        size_t next_cursor = std::string::npos;
        std::string block;
        if (end != std::string::npos) {
            block = content.substr(body_start, end - body_start);
            next_cursor = end + close_tag.size();
        } else {
            // Unclosed `<tool_call>` (e.g. model ended with `</function><|im_end|>`):
            // bound by next `<tool_call>` opener or `</function>` or end of content.
            size_t nxt_op = 0, nxt_len = 0;
            std::string nxt_cl;
            size_t limit = find_next_tool_opener(content, body_start, nxt_op, nxt_len, nxt_cl) ? nxt_op : content.size();
            size_t fn_cl = content.find("</function>", body_start);
            if (fn_cl != std::string::npos && fn_cl + 11 <= limit) {
                block = content.substr(body_start, fn_cl + 11 - body_start);
                next_cursor = fn_cl + 11;
            } else {
                block = content.substr(body_start, limit - body_start);
                next_cursor = limit;
            }
        }
        ToolCall call;
        if (parse_tool_block(block, tools, call) && (tools.parallel || calls.empty())) {
            prose.append(content, cursor, begin - cursor);
            calls.push_back(std::move(call));
            cursor = next_cursor;
        } else {
            prose.append(content, cursor, next_cursor - cursor);
            cursor = next_cursor;
        }
    }

    // Pass 2 (`#5804` recovery): Extract bare `<function=DECLARED_NAME>...</function>` outside code fences
    // when the model omitted the outer `<tool_call>` wrapper.
    if (prose.find("<function=") != std::string::npos) {
        std::string prose2;
        prose2.reserve(prose.size());
        size_t c2 = 0;
        while (c2 < prose.size()) {
            size_t fn_pos = prose.find("<function=", c2);
            if (fn_pos == std::string::npos) {
                prose2.append(prose, c2, prose.size() - c2);
                break;
            }
            if (is_inside_code_fence(prose, fn_pos)) {
                prose2.append(prose, c2, fn_pos + 10 - c2);
                c2 = fn_pos + 10;
                continue;
            }
            size_t fn_end = prose.find("</function>", fn_pos + 10);
            size_t span_end = (fn_end != std::string::npos) ? (fn_end + 11) : prose.size();
            ToolCall call;
            if (parse_tool_block(prose.substr(fn_pos, span_end - fn_pos), tools, call) &&
                (tools.parallel || calls.empty())) {
                prose2.append(prose, c2, fn_pos - c2);
                calls.push_back(std::move(call));
                c2 = span_end;
            } else {
                prose2.append(prose, c2, span_end - c2);
                c2 = span_end;
            }
        }
        prose = std::move(prose2);
    }

    if (!calls.empty()) {
        content = tool_trim(prose);
    }
    return !tools.required || !calls.empty();
}

inline std::string openai_tool_calls(const std::vector<ToolCall>& calls, const std::string& cid, bool stream) {
    std::string out = "[";
    for (size_t i = 0; i < calls.size(); ++i) {
        if (i) out += ',';
        out += '{';
        if (stream) out += "\"index\":" + std::to_string(i) + ",";
        out += "\"id\":\"call_" + cid + "_" + std::to_string(i)
             + "\",\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(calls[i].name)
             + "\",\"arguments\":\"" + json_escape(tool_json(calls[i].args)) + "\"}}";
    }
    return out + "]";
}
