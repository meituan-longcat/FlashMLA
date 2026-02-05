#pragma once

#include <cuda_runtime.h>
#include <cuda_fp8.h>

template <typename T>
void invoke_quantize_single(
    const T* input_ptr,
    __nv_fp8_e4m3* nope_ptr,
    float* scale_ptr,
    T* rope_ptr,
    const int dim_num,
    const int head_dim,
    const int head_dim_v,
    cudaStream_t stream);

template <typename T>
void invoke_quantize_and_cache_k(
    const T* k_ptr,
    const int* loc_ptr,
    __nv_fp8_e4m3* k_lora_ptr,
    float* k_lora_scale_ptr,
    T* k_rope_ptr,
    const int k_dim_num,
    const int k_lora_cache_block_stride,
    const int k_lora_scale_cache_block_stride,
    const int k_rope_cache_block_stride,
    const int head_dim,
    const int head_dim_v,
    cudaStream_t stream);

template <typename T>
void invoke_dequantize_fused_indexed(
    const __nv_fp8_e4m3* k_lora_cache_ptr,
    const T* k_rope_cache_ptr,
    const float* k_scale_cache_ptr,
    const int* indices_ptr,
    T* k_lora_deq_ptr,
    T* k_rope_deq_ptr,
    const int num_queries,
    const int num_tokens_for_block_num,  // 用于计算 block_num（用于 CUDA graph）
    const int k_lora_cache_stride,
    const int k_scale_cache_stride,
    const int k_rope_cache_stride,
    const int dim_lora,
    const int dim_rope,
    cudaStream_t stream);

