#pragma once

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>

// A reduction (sum) over the devices of one process and what a CPU thread adds, e.g. the sum of the devices
// of another machine. The devices never wait for the thread that launches their work:
//
//   1. each device writes its contribution to host memory and signals it, then waits for the result
//   2. a CPU thread waits for the signals, computes the result and signals it
//   3. each device stores the result and signals that it has read it, which frees the slot
//
// Every signal is the reduction's token, a number that grows by one with each reduction.
struct ggml_backend_hub {
    int    n_devices;
    int    n_slots;
    int    n_blocks;     // each device signals once per block
    size_t slot_bytes;   // room for the numbers of one reduction

    // host memory that the devices access directly
    uint8_t      * contrib[GGML_MAX_SRC*2]; // [device] + slot*slot_bytes
    uint8_t      * result;                  // + slot*slot_bytes
    volatile int * arrival;  // see ggml_backend_hub_signal
    volatile int * consumed; // see ggml_backend_hub_signal
    volatile int * ready;    // + slot*GGML_BACKEND_HUB_STRIDE

    void * priv;
};

// ints between two signals, so that each has a cache line of its own
static constexpr int GGML_BACKEND_HUB_STRIDE = 16;

static inline size_t ggml_backend_hub_signal(const ggml_backend_hub * hub, int slot, int dev, int block) {
    return (((size_t) slot*hub->n_devices + dev)*hub->n_blocks + block)*GGML_BACKEND_HUB_STRIDE;
}

// Obtained from the registry of the devices with ggml_backend_reg_get_proc_address
// "ggml_backend_hub_init"
typedef ggml_backend_hub * (*ggml_backend_hub_init_t)(ggml_backend_t * backends, size_t n_backends, size_t slot_bytes, int n_slots);
// "ggml_backend_hub_free", once every reduction has its result
typedef void (*ggml_backend_hub_free_t)(ggml_backend_hub * hub);
// "ggml_backend_hub_launch": queues steps 1 and 3 for `count` floats from element `offset` of each device's tensor.
// With only one of them the devices can do other work in between, step 3 has to be queued later with the same arguments.
// The contributions and the result are in wire_type (F32 or BF16). A tensor without the compute flag contributes zeros.
typedef void (*ggml_backend_hub_launch_t)(ggml_backend_hub * hub, ggml_backend_t * backends, ggml_tensor ** tensors,
                                          int64_t offset, int64_t count, enum ggml_type wire_type, int slot, int token,
                                          bool contribute, bool store);
