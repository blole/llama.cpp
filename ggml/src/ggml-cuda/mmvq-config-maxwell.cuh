// Loading src1 through the texture units limits Maxwell with several columns, and the rows of a block share those loads.
static constexpr __host__ __device__ ggml_cuda_mmvq_config ggml_cuda_mmvq_get_config_maxwell(ggml_type type, int J, ggml_cuda_mmvq_k_mode k_mode) {
    // tuned on Tesla M60
    CASE(GGML_TYPE_Q4_K,     32, 1, 4, 2, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_K,     32, 1, 4, 3, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_K,     32, 1, 4, 4, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_K,     32, 1, 4, 5, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_K,     32, 1, 4, 6, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_K,     32, 1, 4, 7, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);
    CASE(GGML_TYPE_Q4_K,     32, 1, 4, 8, 2, 0, GGML_CUDA_MMVQ_K_DEFAULT);

    return ggml_cuda_mmvq_get_config_pascal_older(type, J, k_mode);
}
