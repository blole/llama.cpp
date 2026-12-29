#pragma once

// OpenTelemetry traces of what the server spends its time on: waiting for a slot, reading the prompt,
// writing the answer, and loading the model.
//
// on if OTEL_EXPORTER_OTLP_TRACES_ENDPOINT is set, to the whole URL that takes OTLP/HTTP (as JSON)
//   OTEL_EXPORTER_OTLP_HEADERS  headers for it, as key=value,key=value
//   OTEL_EXPORTER_OTLP_CERTIFICATE         for https://, the file of the CA to trust for it, default: the system's
//   OTEL_EXPORTER_OTLP_CLIENT_CERTIFICATE  the file of a certificate to log in with
//   OTEL_EXPORTER_OTLP_CLIENT_KEY          and of its key; all three are read anew for each batch
//   OTEL_SERVICE_NAME           default: llama-server
//   LLAMA_TRACE_CONTENT=1       also the text: the part of the prompt that was not in the cache, and the answer
//
// a request with a traceparent header (W3C Trace Context) becomes a part of the caller's trace

#include <cstdint>
#include <map>
#include <string>
#include <vector>

// where a request belongs, travels with its task
struct server_trace_parent {
    std::string trace_id;
    std::string span_id; // of the caller, empty if none
    int64_t     t_recv = 0; // ggml_time_us(), 0 if traces are off
    int64_t     t_post = 0; // tokenized and queued
};

// what the process has read from disk so far, weights paged in by mmap included
struct server_trace_io {
    int64_t t_us       = 0;
    int64_t read_bytes = 0;
    int64_t stall_us   = 0; // time some thread waited for the disk (cgroup v2 io.pressure), 0 if unknown
    int64_t majflt     = 0;

    static server_trace_io now();
};

struct server_trace_span {
    std::string trace_id;
    std::string span_id;
    std::string parent_id;
    std::string name;
    int64_t     t_start = 0; // ggml_time_us()
    int64_t     t_end   = 0;
    bool        is_error  = false;
    bool        is_server = false;

    std::map<std::string, std::string> attr_str;
    std::map<std::string, int64_t>     attr_int;
    std::map<std::string, double>      attr_num;

    void set_io(const server_trace_io & start, const server_trace_io & end);
};

bool server_trace_enabled();
bool server_trace_content();

// cuts at a UTF-8 boundary, keeps the start and the end
std::string server_trace_clip(const std::string & text);

server_trace_parent server_trace_receive(const std::map<std::string, std::string> & headers);

// never blocks: spans are sent from a thread of their own, and dropped if the receiver doesn't keep up
void server_trace_emit(std::vector<server_trace_span> && spans);

// the load of the model, a trace of its own, and a part of the first request's too if that waited for it
struct server_trace_load {
    void begin();
    void phase(const std::string & name);
    void end(const std::string & model);

private:
    server_trace_span              root;
    server_trace_io                io_root;
    server_trace_io                io_cur;
    std::vector<server_trace_span> spans;

    void close(int64_t t_us);
};

// the life of one request in a slot, as phases that follow each other
struct server_trace_request {
    void begin(const server_trace_parent & parent, const std::string & model);
    bool active() const { return !root.span_id.empty(); }

    // ends the current phase and starts the next, at t_us (default: now)
    // n_tokens: what progress() counts from in the new phase
    void phase(const std::string & name, int64_t t_us = 0, int64_t n_tokens = 0);

    // the current phase
    void rename(const std::string & name) { cur.name = name; }

    // tokens done so far: a phase that takes long gets a span per few seconds, which show how its speed changed
    void progress(int64_t n_tokens);

    void end();

    server_trace_span root; // for attributes

private:
    server_trace_span              cur;
    server_trace_io                io_root;
    server_trace_io                io_cur;
    server_trace_io                io_step;
    int64_t                        n_start = 0; // tokens at the start of the phase
    int64_t                        n_step  = 0; // tokens at io_step
    int64_t                        n_cur   = 0;
    std::vector<server_trace_span> spans;

    void step(const server_trace_io & io);
    void close(const server_trace_io & io, int64_t t_us);
};
