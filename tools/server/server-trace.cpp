#include "server-trace.h"

#include "common.h"
#include "ggml.h"
#include "log.h"

#include <cpp-httplib/httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <mutex>
#include <random>
#include <thread>

#if !defined(_WIN32)
#include <sys/resource.h>
#endif

using json = nlohmann::ordered_json;

// a phase gets a span per this long
static constexpr int64_t STEP_US = 5*1000*1000;

static constexpr int64_t MIN_PHASE_US = 1000;

// a request that came at most this long after the load ended is taken for the one that caused it
static constexpr int64_t LOAD_CLAIM_US = 5*1000*1000;

static constexpr size_t MAX_TEXT    = 64*1024;
static constexpr size_t MAX_PENDING = 4096; // spans

static std::string env_str(const char * name, const char * def = "") {
    const char * v = std::getenv(name);
    return v && *v ? v : def;
}

static std::string random_hex(size_t n_bytes) {
    std::random_device rng;
    static const char * digits = "0123456789abcdef";
    std::string res;
    for (size_t i = 0; i < 2*n_bytes; i++) {
        res += digits[rng() & 15];
    }
    return res;
}

//
// exporter
//

struct server_trace_exporter {
    std::string    host; // http://host:port
    std::string    path;
    std::string    service;
    httplib::Headers headers;

    // ggml_time_us() is monotonic, spans are in Unix time
    const int64_t t_offset_us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count() - ggml_time_us();

    std::mutex                    mutex;
    std::condition_variable       cv;
    std::deque<server_trace_span> pending;
    bool                          stop = false;
    std::thread                   thread;

    server_trace_exporter() {
        const std::string url = env_str("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT");
        if (url.empty()) {
            return;
        }
        const bool is_https = url.rfind("https://", 0) == 0;
        const size_t pos = url.find('/', is_https ? 8 : 7);
        if ((url.rfind("http://", 0) != 0 && !is_https) || pos == std::string::npos) {
            LOG_ERR("%s: OTEL_EXPORTER_OTLP_TRACES_ENDPOINT must be http(s)://host:port/path, no traces\n", __func__);
            return;
        }
#ifndef CPPHTTPLIB_OPENSSL_SUPPORT
        if (is_https) {
            LOG_ERR("%s: sending traces over https needs a build with LLAMA_OPENSSL, no traces\n", __func__);
            return;
        }
#endif
        host    = url.substr(0, pos);
        path    = url.substr(pos);
        service = env_str("OTEL_SERVICE_NAME", "llama-server");
        for (const auto & kv : string_split<std::string>(env_str("OTEL_EXPORTER_OTLP_HEADERS"), ',')) {
            const size_t eq = kv.find('=');
            if (eq != std::string::npos) {
                // the values are percent-encoded, as in a baggage header
                headers.emplace(string_strip(kv.substr(0, eq)), httplib::decode_uri_component(string_strip(kv.substr(eq + 1))));
            }
        }
        thread = std::thread([this] { run(); });
    }

    ~server_trace_exporter() {
        if (thread.joinable()) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                stop = true;
            }
            cv.notify_all();
            thread.join();
        }
    }

    bool enabled() const { return !host.empty(); }

    void push(std::vector<server_trace_span> && spans) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (pending.size() + spans.size() > MAX_PENDING) {
                return;
            }
            std::move(spans.begin(), spans.end(), std::back_inserter(pending));
        }
        cv.notify_all();
    }

    json to_json(const server_trace_span & s) const {
        const auto ns = [&](int64_t t_us) { return std::to_string((t_us + t_offset_us)*1000); };
        json attrs = json::array();
        for (const auto & [k, v] : s.attr_str) {
            attrs.push_back({{"key", k}, {"value", {{"stringValue", v}}}});
        }
        for (const auto & [k, v] : s.attr_int) {
            attrs.push_back({{"key", k}, {"value", {{"intValue", std::to_string(v)}}}});
        }
        for (const auto & [k, v] : s.attr_num) {
            attrs.push_back({{"key", k}, {"value", {{"doubleValue", v}}}});
        }
        json res = {
            {"traceId",           s.trace_id},
            {"spanId",            s.span_id},
            {"name",              s.name},
            {"kind",              s.is_server ? 2 : 1},
            {"startTimeUnixNano", ns(s.t_start)},
            {"endTimeUnixNano",   ns(std::max(s.t_start, s.t_end))},
            {"attributes",        attrs},
            {"status",            {{"code", s.is_error ? 2 : 0}}},
        };
        if (!s.parent_id.empty()) {
            res["parentSpanId"] = s.parent_id;
        }
        return res;
    }

    void run() {
        bool failing = false;
        while (true) {
            std::deque<server_trace_span> batch;
            {
                std::unique_lock<std::mutex> lock(mutex);
                cv.wait(lock, [&] { return stop || !pending.empty(); });
                if (pending.empty()) {
                    return;
                }
                batch.swap(pending);
            }
            json spans = json::array();
            for (const auto & s : batch) {
                spans.push_back(to_json(s));
            }
            const json body = {{"resourceSpans", json::array({{
                {"resource", {{"attributes", json::array({
                    {{"key", "service.name"}, {"value", {{"stringValue", service}}}},
                })}}},
                {"scopeSpans", json::array({{
                    {"scope", {{"name", "llama-server"}}},
                    {"spans", spans},
                }})},
            }})}};

            httplib::Client cli(host, env_str("OTEL_EXPORTER_OTLP_CLIENT_CERTIFICATE"), env_str("OTEL_EXPORTER_OTLP_CLIENT_KEY"));
#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
            const std::string ca = env_str("OTEL_EXPORTER_OTLP_CERTIFICATE");
            if (!ca.empty()) {
                cli.set_ca_cert_path(ca);
            }
#endif
            cli.set_connection_timeout(2);
            cli.set_read_timeout(5);
            cli.set_write_timeout(5);
            const auto res = cli.Post(path, headers, body.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
            const bool ok = res && res->status/100 == 2;
            if (!ok && !failing) { // once, not for every request
                LOG_WRN("%s: sending traces to %s failed: %s\n", __func__, host.c_str(),
                        res ? std::to_string(res->status).c_str() : httplib::to_string(res.error()).c_str());
            }
            failing = !ok;
        }
    }
};

static server_trace_exporter & exporter() {
    static server_trace_exporter inst;
    return inst;
}

bool server_trace_enabled() {
    return exporter().enabled();
}

bool server_trace_content() {
    static const bool res = env_str("LLAMA_TRACE_CONTENT") == "1";
    return res;
}

void server_trace_emit(std::vector<server_trace_span> && spans) {
    if (server_trace_enabled()) {
        exporter().push(std::move(spans));
    }
}

std::string server_trace_clip(const std::string & text) {
    if (text.size() <= MAX_TEXT) {
        return text;
    }
    const auto is_cont = [&](size_t i) { return i < text.size() && ((unsigned char) text[i] & 0xC0) == 0x80; };
    size_t head = MAX_TEXT/2;
    size_t tail = text.size() - MAX_TEXT/2;
    while (is_cont(head)) {
        head--;
    }
    while (is_cont(tail)) {
        tail++;
    }
    return text.substr(0, head) + "\n[... " + std::to_string(tail - head) + " bytes ...]\n" + text.substr(tail);
}

//
// disk
//

server_trace_io server_trace_io::now() {
    server_trace_io res;
    res.t_us = ggml_time_us();
#if defined(__linux__)
    std::string line;
    for (std::ifstream f("/proc/self/io"); std::getline(f, line); ) {
        if (line.rfind("read_bytes: ", 0) == 0) {
            res.read_bytes = std::atoll(line.c_str() + 12);
        }
    }
    std::ifstream f("/sys/fs/cgroup/io.pressure");
    if (std::getline(f, line) && line.rfind("some ", 0) == 0) {
        const size_t pos = line.find("total=");
        if (pos != std::string::npos) {
            res.stall_us = std::atoll(line.c_str() + pos + 6);
        }
    }
#endif
#if !defined(_WIN32)
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        res.majflt = ru.ru_majflt;
    }
#endif
    return res;
}

void server_trace_span::set_io(const server_trace_io & start, const server_trace_io & end) {
    // of the whole process: requests at the same time share it
    attr_int["llama.disk.read_bytes"]         = end.read_bytes - start.read_bytes;
    attr_num["llama.disk.wait_seconds"]       = (end.stall_us - start.stall_us)/1e6;
    attr_int["llama.disk.major_page_faults"]  = end.majflt - start.majflt;
}

//
// load
//

static std::mutex                     g_load_mutex;
static std::vector<server_trace_span> g_load; // the last load, until a request claims it

void server_trace_load::begin() {
    if (!server_trace_enabled()) {
        return;
    }
    *this = server_trace_load();
    io_root = server_trace_io::now();
    root.trace_id = random_hex(16);
    root.span_id  = random_hex(8);
    root.name     = "load model";
    root.t_start  = io_root.t_us;
}

void server_trace_load::close(int64_t t_us) {
    if (spans.empty() || spans.back().t_end != 0) {
        return;
    }
    spans.back().t_end = t_us;
    spans.back().set_io(io_cur, server_trace_io::now());
}

void server_trace_load::phase(const std::string & name) {
    if (root.span_id.empty()) {
        return;
    }
    const auto io = server_trace_io::now();
    close(io.t_us);
    server_trace_span s;
    s.trace_id  = root.trace_id;
    s.span_id   = random_hex(8);
    s.parent_id = root.span_id;
    s.name      = name;
    s.t_start   = io.t_us;
    spans.push_back(std::move(s));
    io_cur = io;
}

void server_trace_load::end(const std::string & model) {
    if (root.span_id.empty()) {
        return;
    }
    const auto io = server_trace_io::now();
    close(io.t_us);
    root.t_end = io.t_us;
    root.attr_str["gen_ai.request.model"] = model;
    root.set_io(io_root, io);
    spans.insert(spans.begin(), root);
    {
        std::lock_guard<std::mutex> lock(g_load_mutex);
        g_load = spans;
    }
    server_trace_emit(std::move(spans));
    root = {};
}

//
// requests
//

// 00-<32 hex>-<16 hex>-<2 hex>
static bool parse_traceparent(const std::string & v, server_trace_parent & res) {
    if (v.size() < 55 || v[2] != '-' || v[35] != '-' || v[52] != '-') {
        return false;
    }
    const std::string trace_id = v.substr(3, 32);
    const std::string span_id  = v.substr(36, 16);
    const auto is_id = [](const std::string & s) {
        return s.find_first_not_of("0123456789abcdef") == std::string::npos && s.find_first_not_of('0') != std::string::npos;
    };
    if (!is_id(trace_id) || !is_id(span_id)) {
        return false;
    }
    res.trace_id = trace_id;
    res.span_id  = span_id;
    return true;
}

server_trace_parent server_trace_receive(const std::map<std::string, std::string> & headers) {
    server_trace_parent res;
    if (!server_trace_enabled()) {
        return res;
    }
    res.t_recv = ggml_time_us();
    for (const auto & [k, v] : headers) {
        std::string key = k;
        std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) { return std::tolower(c); });
        if (key == "traceparent" && parse_traceparent(v, res)) {
            return res;
        }
    }
    res.trace_id = random_hex(16);
    return res;
}

void server_trace_request::begin(const server_trace_parent & parent, const std::string & model) {
    *this = server_trace_request();
    if (parent.t_recv == 0) {
        return;
    }
    io_root = server_trace_io::now();

    root.trace_id  = parent.trace_id;
    root.span_id   = random_hex(8);
    root.parent_id = parent.span_id;
    root.name      = "llama-server";
    root.is_server = true;
    root.t_start   = parent.t_recv;
    root.attr_str["gen_ai.operation.name"] = "chat";
    root.attr_str["gen_ai.request.model"]  = model;

    {
        std::lock_guard<std::mutex> lock(g_load_mutex);
        if (!g_load.empty() && !parent.span_id.empty() && parent.t_recv - g_load.front().t_end < LOAD_CLAIM_US) {
            // copies with ids of their own, beside this request in the caller's span
            std::map<std::string, std::string> ids;
            for (auto & s : g_load) {
                ids[s.span_id] = random_hex(8);
                s.span_id   = ids[s.span_id];
                s.parent_id = s.parent_id.empty() ? parent.span_id : ids[s.parent_id];
                s.trace_id  = parent.trace_id;
                spans.push_back(s);
            }
        }
        g_load.clear();
    }

    if (parent.t_post > 0) {
        phase("tokenize prompt", parent.t_recv);
        phase("wait for a slot", parent.t_post);
    }
}

void server_trace_request::step(const server_trace_io & io) {
    server_trace_span s;
    s.trace_id  = cur.trace_id;
    s.span_id   = random_hex(8);
    s.parent_id = cur.span_id;
    s.name      = cur.name + " (part)";
    s.t_start   = io_step.t_us;
    s.t_end     = io.t_us;
    s.attr_int["llama.tokens"]            = n_cur - n_step;
    s.attr_num["llama.tokens_per_second"] = 1e6*(n_cur - n_step)/std::max<int64_t>(1, io.t_us - io_step.t_us);
    s.set_io(io_step, io);
    spans.push_back(std::move(s));
    io_step = io;
    n_step  = n_cur;
}

void server_trace_request::close(const server_trace_io & io, int64_t t_us) {
    if (cur.span_id.empty()) {
        return;
    }
    if (n_step > n_start && n_cur > n_step) {
        step(io);
    }
    cur.t_end = t_us;
    if (n_cur > n_start) {
        cur.attr_int["llama.tokens"]            = n_cur - n_start;
        cur.attr_num["llama.tokens_per_second"] = 1e6*(n_cur - n_start)/std::max<int64_t>(1, cur.t_end - cur.t_start);
    }
    // most requests pass through the short phases in no time
    if (cur.t_end - cur.t_start >= MIN_PHASE_US || n_cur > n_start) {
        cur.set_io(io_cur, io);
        spans.push_back(std::move(cur));
    }
    cur = {};
}

void server_trace_request::phase(const std::string & name, int64_t t_us, int64_t n_tokens) {
    if (!active()) {
        return;
    }
    const auto io = server_trace_io::now();
    t_us = t_us > 0 ? t_us : io.t_us;
    close(io, t_us);
    cur.trace_id  = root.trace_id;
    cur.span_id   = random_hex(8);
    cur.parent_id = root.span_id;
    cur.name      = name;
    cur.t_start   = t_us;
    io_cur  = io;
    io_step = io;
    n_start = n_tokens;
    n_step  = n_tokens;
    n_cur   = n_tokens;
}

void server_trace_request::progress(int64_t n_tokens) {
    if (!active()) {
        return;
    }
    n_cur = n_tokens;
    if (n_cur > n_step && ggml_time_us() - io_step.t_us >= STEP_US) {
        step(server_trace_io::now());
    }
}

void server_trace_request::end() {
    if (!active()) {
        return;
    }
    const auto io = server_trace_io::now();
    close(io, io.t_us);
    root.t_end = io.t_us;
    root.set_io(io_root, io);
    spans.push_back(std::move(root));
    server_trace_emit(std::move(spans));
    *this = server_trace_request();
}
