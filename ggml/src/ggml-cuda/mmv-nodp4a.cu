#include "mmv-nodp4a.cuh"
#include "mmvq.cuh"

#include <climits>
#include <cstdint>
#include <cstdlib>

bool ggml_cuda_mul_mat_vec_fp32(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    // the most vectors at once: with two the int8 kernel is about as fast, with more it is faster
    static const int max_vectors = [] {
        const char * env = getenv("GGML_CUDA_MMV_FP32");
        return env == nullptr ? 1 : atoi(env);
    }();

    const int cc      = ggml_cuda_info().devices[ctx.device].cc;
    const int type_id = src0->type == GGML_TYPE_Q4_K ? 0 : src0->type == GGML_TYPE_Q5_K ? 1 : src0->type == GGML_TYPE_Q6_K ? 2 : -1;

    if (src1->ne[1] > max_vectors || !GGML_CUDA_CC_IS_NVIDIA(cc) || cc >= GGML_CUDA_CC_DP4A || type_id < 0 ||
            src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    GGML_TENSOR_BINARY_OP_LOCALS;

    const float * x = (const float *) src1->data;
    float       * y = (float       *) dst->data;

    if (nb00 != ggml_type_size(src0->type) || nb10 != sizeof(float) || nb0 != sizeof(float) ||
            ne00 % mmv_nodp4a::QK != 0 || ne00 > INT_MAX || ne01 > INT_MAX ||
            (uintptr_t) x % 16 != 0 || nb11 % 16 != 0 || ne03 != 1 || ne13 != 1) {
        return false;
    }

    if (ne02 != 1 || ne12 != 1) {
        return false;
    }
    if (ne11 == 1) {
        mmv_nodp4a::launch(type_id, src0->data, x, y, (int) ne01, (int) ne00, nb01, ctx.stream());
        return true;
    }
    return mmv_nodp4a::launch_n(type_id, (int) ne11, src0->data, x, y, (int) ne01, (int) ne00, nb01,
        nb11 / sizeof(float), nb1 / sizeof(float), ctx.stream());
}
