#pragma once

#include <cuda_runtime.h>
#include <cuda_fp8.h>

template <typename T>
void invoke_quant_and_save_cache(
    const T* q_ptr,
    const T* k_ptr,
    const int* loc_ptr,
    __nv_fp8_e4m3* q_nope_ptr,
    float* q_nope_scale_ptr,
    T* q_rope_ptr,
    __nv_fp8_e4m3* k_lora_ptr,
    float* k_lora_scale_ptr,
    T* k_rope_ptr,
    const int q_dim_num,
    const int k_dim_num,
    const int k_lora_cache_block_stride,
    const int k_lora_scale_cache_block_stride,
    const int k_rope_cache_block_stride,
    const int head_dim,
    const int head_dim_v,
    cudaStream_t stream);

