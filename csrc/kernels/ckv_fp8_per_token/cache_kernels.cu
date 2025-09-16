#include <cstdio>
#include "cache_kernels.h"

static constexpr int WARP_SIZE = 32;
static constexpr float FP8_MAX = 448.0f;

template <typename Tout, typename Tin>
__forceinline__ __device__ Tout cuda_cast(Tin val) {
    return Tout(val);
}

template<>
__forceinline__ __device__ __nv_bfloat16 cuda_cast<__nv_bfloat16, float>(float val) {
    return __float2bfloat16_rn(val);
}

template <typename T>
__forceinline__ __device__ T warpReduceMax(T val) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = __hmax(val, __shfl_xor_sync(0xffffffff, val, mask, 32));
    }
    return val;
}

template <typename T>
__global__ void quant_and_save_cache_kernel(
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
    const int head_dim_v)
{
    static constexpr int DIM_V = 512;
    static constexpr int DIM_ROPE = 64;
    static constexpr int VEC_SIZE = sizeof(uint4) / sizeof(T);
    static constexpr int ROPE_VEC_SIZE = DIM_ROPE / WARP_SIZE;
    static constexpr int ITER_PER_WARP = DIM_V / (WARP_SIZE * VEC_SIZE);
    const int warp_num = blockDim.x / WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int dim_id = blockIdx.x * warp_num + warp_id;
    if (!(dim_id < (q_dim_num + k_dim_num))) return;
    const bool is_q = dim_id < q_dim_num;
    const bool is_k = !is_q && dim_id < (q_dim_num + k_dim_num);

    const T* input_ptr;
    __nv_fp8_e4m3* output_ptr;
    float* scale_ptr;
    T* rope_ptr;
    if (is_q) {
        input_ptr = q_ptr + dim_id * head_dim;
        output_ptr = q_nope_ptr + dim_id * head_dim_v;
        scale_ptr = q_nope_scale_ptr + dim_id;
        rope_ptr = q_rope_ptr + dim_id * (head_dim - head_dim_v);
    } else if (is_k) {
        const int k_dim_id = dim_id - q_dim_num;
        const int k_output_dim_offset = loc_ptr[k_dim_id];
        input_ptr = k_ptr + k_dim_id * head_dim;
        output_ptr = k_lora_ptr + k_output_dim_offset * k_lora_cache_block_stride;
        scale_ptr = k_lora_scale_ptr + k_output_dim_offset * k_lora_scale_cache_block_stride;
        rope_ptr = k_rope_ptr + k_output_dim_offset * k_rope_cache_block_stride;
    }

    T amax{};
    T nope_vec[ITER_PER_WARP][VEC_SIZE];
    __nv_fp8_e4m3 nope_vec_fp8[ITER_PER_WARP][VEC_SIZE];
    T rope_vec[ROPE_VEC_SIZE];
    #pragma unroll
    for (int i = 0; i < ITER_PER_WARP; ++i) {
        *reinterpret_cast<uint4*>(nope_vec[i]) = *reinterpret_cast<const uint4*>(input_ptr + i * WARP_SIZE * VEC_SIZE + lane_id * VEC_SIZE);
    }
    *reinterpret_cast<int*>(rope_vec) = *reinterpret_cast<const int*>(input_ptr + head_dim_v + lane_id * ROPE_VEC_SIZE);
    #pragma unroll
    for (int i = 0; i < ITER_PER_WARP; ++i) {
        #pragma unroll
        for (int vi = 0; vi < VEC_SIZE; ++vi) {
            amax = __hmax(amax, __habs(nope_vec[i][vi]));
        }
    }
    float scale = float(warpReduceMax(amax)) / FP8_MAX;
    scale_ptr[0] = scale;
    #pragma unroll
    for (int i = 0; i < ITER_PER_WARP; ++i) {
        #pragma unroll
        for (int vi = 0; vi < VEC_SIZE; ++vi) {
            nope_vec_fp8[i][vi] = __nv_fp8_e4m3(float(nope_vec[i][vi]) / scale);
        }
    }
    #pragma unroll
    for (int i = 0; i < ITER_PER_WARP; ++i) {
        *reinterpret_cast<uint2*>(output_ptr + i * WARP_SIZE * VEC_SIZE + lane_id * VEC_SIZE) = *reinterpret_cast<uint2*>(nope_vec_fp8[i]);
    }
    #pragma unroll
    for (int vi = 0; vi < ROPE_VEC_SIZE; ++vi) {
        rope_vec[vi] = cuda_cast<T>(float(rope_vec[vi]) / scale);
    }
    *reinterpret_cast<int*>(rope_ptr + lane_id * ROPE_VEC_SIZE) = *reinterpret_cast<int*>(rope_vec);
}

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
    cudaStream_t stream)
{
    const int warp_num = 4;
    const int thread_num = warp_num * WARP_SIZE;
    const int total_dim_num = q_dim_num + k_dim_num;
    const int block_num = (total_dim_num + warp_num - 1) / warp_num;
    quant_and_save_cache_kernel<<<block_num, thread_num, 0, stream>>>(
        q_ptr,
        k_ptr,
        loc_ptr,
        q_nope_ptr,
        q_nope_scale_ptr,
        q_rope_ptr,
        k_lora_ptr,
        k_lora_scale_ptr,
        k_rope_ptr,
        q_dim_num,
        k_dim_num,
        k_lora_cache_block_stride,
        k_lora_scale_cache_block_stride,
        k_rope_cache_block_stride,
        head_dim,
        head_dim_v);
}
#define INSTANTIATE_INVOKE_AND_SAVE_CACHE(T)    \
template void invoke_quant_and_save_cache<T>(   \
    const T* q_ptr,                             \
    const T* k_ptr,                             \
    const int* loc_ptr,                         \
    __nv_fp8_e4m3* q_nope_ptr,                  \
    float* q_nope_scale_ptr,                    \
    T* q_rope_ptr,                              \
    __nv_fp8_e4m3* k_lora_ptr,                  \
    float* k_lora_scale_ptr,                    \
    T* k_rope_ptr,                              \
    const int q_dim_num,                        \
    const int k_dim_num,                        \
    const int k_lora_cache_block_stride,        \
    const int k_lora_scale_cache_block_stride,  \
    const int k_rope_cache_block_stride,        \
    const int head_dim,                         \
    const int head_dim_v,                       \
    cudaStream_t stream)
INSTANTIATE_INVOKE_AND_SAVE_CACHE(__nv_bfloat16);
#ifndef FLASH_MLA_DISABLE_FP16
INSTANTIATE_INVOKE_AND_SAVE_CACHE(half);
#endif
#undef INSTANTIATE_INVOKE_AND_SAVE_CACHE

__global__ void index_fp8_kernel(
    const __nv_fp8_e4m3* fp8_ptr,
    const int* indices_ptr,
    __nv_fp8_e4m3* output_ptr,
    const int num,
    const int dim,
    const int stride)
{
    static constexpr int VEC_SIZE = sizeof(uint4);
    const size_t offset = blockIdx.x * blockDim.x * VEC_SIZE + threadIdx.x * VEC_SIZE;
    const int dim_id = offset / dim;
    const int di = offset % dim;
    const bool is_valid = dim_id < num && di < dim;
    if (!is_valid) return;

    const int index = indices_ptr[dim_id];
    const size_t input_offset = index * stride + di;
    *reinterpret_cast<uint4*>(output_ptr + offset) = *reinterpret_cast<const uint4*>(fp8_ptr + input_offset);
}

