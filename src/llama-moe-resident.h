#pragma once

#include "ggml-cpp.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

struct llama_model;

// with a tensor split: whole experts of the layers in host memory that some of the devices keep for good, each expert on one of them
// these devices have no part of the other experts, so none is ever copied to them: this is for devices behind a slow link, such as a network
// the other devices compute the other experts as without this, in slices and through the MoE cache if there is one
// every device gives zero for the experts that it does not compute, and the sum over the devices that ends a MoE layer adds them up
class llama_moe_resident {
public:
    struct layer {
        // whole experts, other ones on each device [n_embd, n_ff, n_slots + 1], shared by all layers of the same shape
        // nullptr if the layer does not have this projection
        ggml_tensor * gate_up = nullptr;
        ggml_tensor * gate    = nullptr;
        ggml_tensor * up      = nullptr;
        ggml_tensor * down    = nullptr;

        ggml_tensor * slots = nullptr; // [1, n_expert] the slot of each expert that the device keeps, else -1
        ggml_tensor * rest  = nullptr; // [1, n_expert] the same on all devices: the expert, or -1 if a device keeps it

        std::vector<uint8_t> is_resident; // [n_expert]

        ggml_tensor * get(const llama_model & model, int32_t il, const ggml_tensor * w) const;
    };

    // size is what each device keeps in bytes, for all the devices of the model, 0 = none
    // trace is the path of a trace of the MoE cache, the experts that it uses most are kept, nullptr = the same number of each layer
    // returns nullptr if nothing can be kept
    static std::unique_ptr<llama_moe_resident> create(const llama_model & model, const size_t * size, const char * trace);

    // true for the tensors that only the devices with resident experts have
    static bool is_bank(const ggml_tensor * t);

    bool has_device(size_t id) const { return devices[id]; }

    const layer * get_layer(int32_t il) const {
        return il >= 0 && il < (int32_t) layers.size() && layers[il].slots != nullptr ? &layers[il] : nullptr;
    }

    // allocate and fill the experts, the split of the tensors of model must already come from this
    void load(const llama_model & model);

    ggml_backend_buffer_t get_buffer() const { return buf.get(); }

    // of all the devices together
    size_t n_experts() const;

    // the size of the largest part of a device
    size_t size() const { return buf_size; }

private:
    struct group {
        std::vector<int32_t>       layers; // the layers that share the banks
        std::vector<ggml_tensor *> ref;    // the experts of the first layer
        std::vector<ggml_tensor *> banks;
        int32_t n_slots = 0;

        // [n_devices][n_slots] the experts in the slots, as index in layers * n_expert + expert
        std::vector<std::vector<int32_t>> slots;
    };

    void select(const llama_model & model, size_t size, const char * trace);

    std::vector<bool>  devices;
    std::vector<layer> layers;
    std::vector<group> groups;

    ggml_backend_buffer_type_t buft = nullptr;

    size_t buf_size = 0;

    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buf;
};
