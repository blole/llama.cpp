#include "llama-moe-resident.h"

#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"

#include "../ggml/src/ggml-backend-impl.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>

static constexpr const char * LLAMA_MOE_RESIDENT_BANK = "moe_resident.bank.";

bool llama_moe_resident::is_bank(const ggml_tensor * t) {
    return strncmp(t->name, LLAMA_MOE_RESIDENT_BANK, strlen(LLAMA_MOE_RESIDENT_BANK)) == 0;
}

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_resident_experts(const llama_layer & layer) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
        }
    }
    return res;
}

static bool llama_moe_resident_supports(const llama_model & model, const llama_layer & layer, const std::vector<ggml_tensor *> & experts) {
    if (experts.empty() || layer.ffn_down_exps == nullptr) {
        return false;
    }
    if (layer.ffn_gate_exps_b != nullptr || layer.ffn_up_exps_b != nullptr || layer.ffn_gate_up_exps_b != nullptr || layer.ffn_down_exps_b != nullptr) {
        return false;
    }
    return std::all_of(experts.begin(), experts.end(), [&](const ggml_tensor * t) {
        return t->buffer != nullptr && ggml_backend_buffer_is_host(t->buffer) && ggml_is_contiguous(t) &&
            model.w_scales.get(t) == nullptr && model.w_scales.get_input(t) == nullptr;
    });
}

// how often each expert was selected, [n_layer][n_expert], from a trace of llama_moe_cache
static std::vector<std::vector<uint64_t>> llama_moe_resident_read_trace(const char * path, size_t n_layer) {
    std::unique_ptr<FILE, int (*)(FILE *)> file(fopen(path, "rb"), fclose);
    if (!file) {
        throw std::runtime_error(format("failed to open the MoE cache trace %s", path));
    }
    auto read = [&](void * dst, size_t size) {
        return fread(dst, 1, size, file.get()) == size;
    };
    auto fail = [&]() {
        throw std::runtime_error(format("%s is not a MoE cache trace of this model", path));
    };
    auto u32 = [&]() {
        uint32_t v = 0;
        if (!read(&v, sizeof(v))) {
            fail();
        }
        return v;
    };
    auto skip = [&](size_t n) {
        if (fseek(file.get(), (long) n, SEEK_CUR) != 0) {
            fail();
        }
    };

    // see llama_moe_cache::impl::write_trace_header
    char magic[4];
    if (!read(magic, sizeof(magic)) || memcmp(magic, "MCT1", sizeof(magic)) != 0 || u32() != n_layer) {
        fail();
    }
    std::vector<std::vector<uint64_t>> res(n_layer);
    u32(); // n_expert_used
    for (uint32_t n_groups = u32(); n_groups > 0; n_groups--) {
        u32(); // device
        const uint32_t n_expert = u32();
        for (uint32_t n = u32(); n > 0; n--) {
            const uint32_t il = u32();
            if (il >= n_layer) {
                fail();
            }
            res[il].resize(n_expert, 0);
        }
        skip(2*sizeof(double) + 3*sizeof(uint64_t));
        skip(u32()*sizeof(uint64_t));
    }

    int32_t rec[3]; // layer, experts per token, number of ids
    std::vector<int32_t> ids;
    while (read(rec, sizeof(rec))) {
        if (rec[0] < 0 || rec[0] >= (int32_t) n_layer || rec[2] < 0) {
            fail();
        }
        ids.resize(rec[2]);
        if (!read(ids.data(), ids.size()*sizeof(int32_t))) {
            break; // the program that wrote it was stopped
        }
        for (int32_t id : ids) {
            if (id < 0 || id >= (int32_t) res[rec[0]].size()) {
                fail();
            }
            res[rec[0]][id]++;
        }
    }
    return res;
}

ggml_tensor * llama_moe_resident::layer::get(const llama_model & model, int32_t il, const ggml_tensor * w) const {
    const llama_layer & l = model.layers[il];
    return w == l.ffn_gate_up_exps ? gate_up : w == l.ffn_gate_exps ? gate : w == l.ffn_up_exps ? up : w == l.ffn_down_exps ? down : nullptr;
}

std::unique_ptr<llama_moe_resident> llama_moe_resident::create(const llama_model & model, const size_t * size, const char * trace) {
    const size_t n_devices = model.get_split_state_ud.n_devices;
    if (std::all_of(size, size + llama_max_devices(), [](size_t s) { return s == 0; })) {
        return nullptr;
    }
    if (model.split_mode() != LLAMA_SPLIT_MODE_TENSOR) {
        throw std::runtime_error("GPUs can only keep experts with split mode tensor");
    }
    if (model.hparams.n_expert == 0 || model.arch == LLM_ARCH_LLAMA4 || !model.hdmd.rot.empty()) {
        throw std::runtime_error("GPUs cannot keep experts of this model");
    }

    std::unique_ptr<llama_moe_resident> res(new llama_moe_resident());
    size_t size_min = SIZE_MAX;
    size_t size_max = 0;
    float  rest     = 0.0f; // the share of the GPUs that keep none
    const float * tensor_split = model.tensor_split();
    const bool even = tensor_split == nullptr || std::all_of(tensor_split, tensor_split + n_devices, [](float x) { return x == 0.0f; });
    for (size_t j = 0; j < n_devices; ++j) {
        res->devices.push_back(size[j] > 0);
        if (size[j] > 0) {
            size_min = std::min(size_min, size[j]);
            size_max = std::max(size_max, size[j]);
        } else {
            rest += even ? 1.0f : tensor_split[j];
        }
    }
    if (size_max == 0) {
        return nullptr;
    }
    if (rest <= 0.0f) {
        throw std::runtime_error("at least one GPU must keep no experts, it computes the experts that no GPU keeps");
    }
    if (size_min < size_max) {
        LLAMA_LOG_WARN("%s: every GPU that keeps experts keeps the same number, %.2f MiB\n", __func__, size_min/1024.0/1024.0);
    }

    res->select(model, size_min, trace);
    if (res->groups.empty()) {
        LLAMA_LOG_WARN("%s: no GPU keeps experts: none are in host memory, or they do not fit in %.2f MiB\n", __func__, size_min/1024.0/1024.0);
        return nullptr;
    }
    return res;
}

void llama_moe_resident::select(const llama_model & model, size_t size, const char * trace) {
    const size_t n_layer = model.layers.size();
    layers.resize(n_layer);

    for (size_t il = 0; il < n_layer; ++il) {
        const auto experts = llama_moe_resident_experts(model.layers[il]);
        ggml_backend_dev_t dev = model.dev_layer(il);
        if (!llama_moe_resident_supports(model, model.layers[il], experts) || dev == nullptr || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_META) {
            continue;
        }
        // layers that share their experts with another one are left as they are
        if (std::any_of(groups.begin(), groups.end(), [&](const group & g) {
                    return std::any_of(g.layers.begin(), g.layers.end(), [&](int32_t i) { return model.layers[i].ffn_down_exps == experts.back(); });
                })) {
            continue;
        }
        buft = ggml_backend_dev_buffer_type(dev);

        auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) {
            return g.ref.size() == experts.size() && std::equal(experts.begin(), experts.end(), g.ref.begin(), [](const ggml_tensor * a, const ggml_tensor * b) {
                return a->type == b->type && ggml_are_same_shape(a, b);
            });
        });
        if (it == groups.end()) {
            groups.emplace_back();
            it = groups.end() - 1;
            it->ref = experts;
        }
        it->layers.push_back((int32_t) il);
    }

    auto expert_size = [](const group & g) {
        return std::accumulate(g.ref.begin(), g.ref.end(), (size_t) 0, [](size_t s, const ggml_tensor * t) { return s + t->nb[2]; });
    };
    size_t size_all = 0;
    for (const group & g : groups) {
        size_all += g.layers.size()*g.ref[0]->ne[2]*expert_size(g);
    }

    const auto   used      = trace != nullptr ? llama_moe_resident_read_trace(trace, n_layer) : std::vector<std::vector<uint64_t>>(n_layer);
    const size_t n_holders = std::count(devices.begin(), devices.end(), true);

    uint64_t n_used_all  = 0;
    uint64_t n_used_kept = 0;

    for (group & g : groups) {
        const int64_t n_expert = g.ref[0]->ne[2];
        const int64_t n_all    = g.layers.size()*n_expert;

        // the groups share the size like their experts, one slot of each is padding
        const double share = (double) (n_all*expert_size(g))/size_all;
        const int64_t n_fit = (int64_t) (size*share/expert_size(g)) - 1;
        g.n_slots = (int32_t) std::min<int64_t>(n_fit, (n_all + n_holders - 1)/n_holders);
        if (g.n_slots <= 0) {
            g.n_slots = 0;
            continue;
        }

        // the most used experts first, without a trace expert 0 of every layer, then expert 1 and so on
        struct candidate {
            uint64_t n_used;
            int32_t  e;
            int32_t  i; // in g.layers
        };
        std::vector<candidate> experts;
        experts.reserve(n_all);
        for (size_t i = 0; i < g.layers.size(); ++i) {
            const auto & n = used[g.layers[i]];
            for (int32_t e = 0; e < (int32_t) n_expert; ++e) {
                experts.push_back({ e < (int32_t) n.size() ? n[e] : 0, e, (int32_t) i });
                n_used_all += experts.back().n_used;
            }
        }
        std::sort(experts.begin(), experts.end(), [](const candidate & a, const candidate & b) {
            return a.n_used != b.n_used ? a.n_used > b.n_used : a.e != b.e ? a.e < b.e : a.i < b.i;
        });
        experts.resize(std::min<size_t>(experts.size(), g.n_slots*n_holders));

        // each to the device that is used least in its layer so far: the layer waits for the slowest device
        g.slots.resize(devices.size());
        std::vector<std::vector<uint64_t>> load(g.layers.size(), std::vector<uint64_t>(devices.size(), 0));
        for (const candidate & c : experts) {
            size_t best = devices.size();
            for (size_t k = 0; k < devices.size(); ++k) {
                const size_t j = (k + c.i) % devices.size();
                if (devices[j] && g.slots[j].size() < (size_t) g.n_slots && (best == devices.size() || load[c.i][j] < load[c.i][best])) {
                    best = j;
                }
            }
            GGML_ASSERT(best < devices.size());
            load[c.i][best] += c.n_used + 1;
            g.slots[best].push_back(c.i*(int32_t) n_expert + c.e);
            n_used_kept += c.n_used;
        }
        // neighbours are uploaded together
        for (auto & s : g.slots) {
            std::sort(s.begin(), s.end());
        }
    }
    groups.erase(std::remove_if(groups.begin(), groups.end(), [](const group & g) { return g.n_slots == 0; }), groups.end());

    if (n_used_all > 0) {
        LLAMA_LOG_INFO("%s: %.1f%% of the experts selected in the trace are kept\n", __func__, 100.0*n_used_kept/n_used_all);
    }
}

void llama_moe_resident::load(const llama_model & model) {
    size_t n_tensors = 0;
    for (const group & g : groups) {
        n_tensors += g.ref.size() + 2*g.layers.size();
    }
    const ggml_init_params params = {
        /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx.reset(ggml_init(params));
    GGML_ASSERT(ctx);

    for (size_t ig = 0; ig < groups.size(); ++ig) {
        group & g = groups[ig];
        for (const ggml_tensor * t : g.ref) {
            // CUDA MMQ can read past the last expert
            g.banks.push_back(ggml_new_tensor_3d(ctx.get(), t->type, t->ne[0], t->ne[1], g.n_slots + 1));
            ggml_format_name(g.banks.back(), "%s%zu.%zu", LLAMA_MOE_RESIDENT_BANK, ig, g.banks.size() - 1);
            buf_size += ggml_nbytes(g.banks.back());
        }
        for (int32_t il : g.layers) {
            layer & l = layers[il];
            size_t ip = 0;
            for (auto [w, bank] : { std::make_pair(model.layers[il].ffn_gate_up_exps, &l.gate_up), std::make_pair(model.layers[il].ffn_gate_exps, &l.gate),
                    std::make_pair(model.layers[il].ffn_up_exps, &l.up), std::make_pair(model.layers[il].ffn_down_exps, &l.down) }) {
                if (w != nullptr) {
                    *bank = g.banks[ip++];
                }
            }
            l.slots = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
            l.rest  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
            ggml_format_name(l.slots, "%sslots-%d", LLAMA_MOE_RESIDENT_BANK, il);
            ggml_format_name(l.rest,  "moe_resident.rest-%d", il);
            l.is_resident.assign(g.ref[0]->ne[2], 0);
        }
        const int32_t n_expert = (int32_t) g.ref[0]->ne[2];
        for (const auto & slots : g.slots) {
            for (int32_t key : slots) {
                layers[g.layers[key/n_expert]].is_resident[key%n_expert] = 1;
            }
        }
    }

    buf = llama_memory_bufs::alloc_buf(ctx.get(), buft, model.no_alloc(), "resident experts");
    ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    const size_t n_holders = std::count(devices.begin(), devices.end(), true);
    for (const group & g : groups) {
        LLAMA_LOG_INFO("%s: %zu layers, %s: %zu GPUs keep %d experts each, %.1f%% of all\n", __func__, g.layers.size(), ggml_type_name(g.ref.back()->type),
            n_holders, g.n_slots, 100.0*std::min<double>(1.0, (double) n_holders*g.n_slots/(g.layers.size()*g.ref[0]->ne[2])));
    }
    LLAMA_LOG_INFO("%s: experts kept by each of these GPUs = %8.2f MiB\n", __func__, buf_size/1024.0/1024.0);

    if (model.no_alloc()) {
        return;
    }

    const int64_t t_start = ggml_time_us();
    ggml_backend_buffer_clear(buf.get(), 0);

    for (const group & g : groups) {
        const int32_t n_expert = (int32_t) g.ref[0]->ne[2];
        std::vector<int32_t> map(n_expert);
        for (size_t i = 0; i < g.layers.size(); ++i) {
            const layer & l = layers[g.layers[i]];
            for (int32_t e = 0; e < n_expert; ++e) {
                map[e] = l.is_resident[e] ? -1 : e;
            }
            ggml_backend_tensor_set(l.rest, map.data(), 0, ggml_nbytes(l.rest));

            for (size_t j = 0; j < devices.size(); ++j) {
                if (!devices[j]) {
                    continue;
                }
                std::fill(map.begin(), map.end(), -1);
                for (size_t s = 0; s < g.slots[j].size(); ++s) {
                    if (g.slots[j][s]/n_expert == (int32_t) i) {
                        map[g.slots[j][s]%n_expert] = (int32_t) s;
                    }
                }
                ggml_backend_tensor_set(ggml_backend_meta_get_simple_tensor(l.slots, j), map.data(), 0, ggml_nbytes(l.slots));
            }
        }

        for (size_t j = 0; j < devices.size(); ++j) {
            const auto & slots = g.slots[j];
            for (size_t s = 0; s < slots.size();) {
                const int32_t i = slots[s]/n_expert;
                size_t n = 1;
                while (s + n < slots.size() && slots[s + n] == slots[s] + (int32_t) n && slots[s + n]/n_expert == i) {
                    n++;
                }
                const auto experts = llama_moe_resident_experts(model.layers[g.layers[i]]);
                for (size_t ip = 0; ip < experts.size(); ++ip) {
                    const size_t size = experts[ip]->nb[2];
                    ggml_backend_tensor_set(ggml_backend_meta_get_simple_tensor(g.banks[ip], j),
                        (const uint8_t *) experts[ip]->data + slots[s]%n_expert*size, s*size, n*size);
                }
                s += n;
            }
        }
    }
    LLAMA_LOG_INFO("%s: loaded in %.2f s\n", __func__, (ggml_time_us() - t_start)/1e6);
}

size_t llama_moe_resident::n_experts() const {
    size_t res = 0;
    for (const group & g : groups) {
        for (const auto & slots : g.slots) {
            res += slots.size();
        }
    }
    return res;
}
