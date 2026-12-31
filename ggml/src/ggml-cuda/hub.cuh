#pragma once

#include "common.cuh"
#include "ggml-backend-hub.h"

// see ggml-backend-hub.h
ggml_backend_hub * ggml_backend_cuda_hub_init(ggml_backend_t * backends, size_t n_backends, size_t slot_bytes, int n_slots);
void ggml_backend_cuda_hub_free(ggml_backend_hub * hub);
void ggml_backend_cuda_hub_launch(ggml_backend_hub * hub, ggml_backend_t * backends, ggml_tensor ** tensors,
                                  int64_t offset, int64_t count, enum ggml_type wire_type, int slot, int token,
                                  bool contribute, bool store);
