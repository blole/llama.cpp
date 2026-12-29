#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

struct socket_t;
typedef std::shared_ptr<socket_t> socket_ptr;

static constexpr size_t MAX_CHUNK_SIZE = 1024ull * 1024ull * 1024ull; // 1 GiB
static constexpr size_t RPC_CONN_CAPS_SIZE = 24;

struct socket_t {
    ~socket_t();

    bool send_data(const void * data, size_t size);
    bool recv_data(void * data, size_t size);
    // Sends and receives size bytes at the same time, which one side sending first would not. send_first
    // breaks the tie where the transport can only do one of them at a time; it must differ between the sides.
    bool exchange_data(const void * send_buf, void * recv_buf, size_t size, bool send_first);
    // Must be called at every message boundary: the RDMA transport coalesces
    // writes into fixed-size frames and posts the trailing partial frame only
    // here. No-op on TCP.
    bool flush();

    socket_ptr accept(int timeout_ms = -1);

    // spin for data for a while before sleeping, as waking up takes longer than a small message
    void set_busy_poll(bool on);

    void get_caps(uint8_t * local_caps);
    void update_caps(const uint8_t * remote_caps);
    const char * transport_name() const;

    static socket_ptr create_server(const char * host, int port);
    static socket_ptr connect(const char * host, int port);

private:
    friend struct dgram_link_t;
    struct impl;
    explicit socket_t(std::unique_ptr<impl> p);
    std::unique_ptr<impl> pimpl;
};

// Swaps small messages with the peer of a connected socket as datagrams, which the network card and the kernel
// pass on faster than a TCP stream. The messages are numbered, and a lost datagram is asked for again.
struct dgram_link_t {
    static constexpr size_t MAX_SIZE = 64*1464;

    ~dgram_link_t();

    // both sides must create one, over the same connection; nullptr if it does not work
    static std::unique_ptr<dgram_link_t> create(socket_t & sock, bool first);

    // sends one message of size bytes and receives the peer's message of the same number, which grows by one per call;
    // one of the buffers can be null on both sides, where a message only goes one way
    bool exchange_data(const void * send_buf, void * recv_buf, size_t size);
    // answers the peer's requests for lost datagrams; to be called often while there is nothing to exchange
    void serve();

private:
    struct impl;
    explicit dgram_link_t(std::unique_ptr<impl> p);
    std::unique_ptr<impl> pimpl;
};

bool rpc_transport_init();
void rpc_transport_shutdown();
