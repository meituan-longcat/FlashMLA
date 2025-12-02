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
__global__ void quantize_single_kernel(
    const T* input_base_ptr,
    __nv_fp8_e4m3* nope_base_ptr,
    float* scale_base_ptr,
    T* rope_base_ptr,
    const int dim_num,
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
    if (!(dim_id < dim_num)) return;

    const size_t input_base_offset = static_cast<size_t>(dim_id) * head_dim;
    const size_t output_base_offset = static_cast<size_t>(dim_id) * head_dim_v;
    const size_t rope_output_offset = static_cast<size_t>(dim_id) * (head_dim - head_dim_v);
    
    const T* input_ptr = input_base_ptr + input_base_offset;
    __nv_fp8_e4m3* output_ptr = nope_base_ptr + output_base_offset;
    float* scale_ptr = scale_base_ptr + dim_id;
    T* rope_ptr = rope_base_ptr + rope_output_offset;

    T amax{};
    T nope_vec[ITER_PER_WARP][VEC_SIZE];
    __nv_fp8_e4m3 nope_vec_fp8[ITER_PER_WARP][VEC_SIZE];
    T rope_vec[ROPE_VEC_SIZE];
    #pragma unroll
    for (int i = 0; i < ITER_PER_WARP; ++i) {
        const int offset = i * WARP_SIZE * VEC_SIZE + lane_id * VEC_SIZE;
        const uint4* src = reinterpret_cast<const uint4*>(input_ptr + offset);
        *reinterpret_cast<uint4*>(nope_vec[i]) = __ldg(src);
    }
    const int rope_offset = head_dim_v + lane_id * ROPE_VEC_SIZE;
    const int* rope_src = reinterpret_cast<const int*>(input_ptr + rope_offset);
    *reinterpret_cast<int*>(rope_vec) = __ldg(rope_src);
    #pragma unroll
    for (int i = 0; i < ITER_PER_WARP; ++i) {
        #pragma unroll
        for (int vi = 0; vi < VEC_SIZE; ++vi) {
            amax = __hmax(amax, __habs(nope_vec[i][vi]));
        }
    }
    float scale = float(warpReduceMax(amax)) / FP8_MAX;

    scale = __fmaf_rn(scale, 1.0f, 1e-12f);
    float inv_scale = 1.0f / scale;
    scale_ptr[0] = scale;
    #pragma unroll
    for (int i = 0; i < ITER_PER_WARP; ++i) {
        #pragma unroll
        for (int vi = 0; vi < VEC_SIZE; ++vi) {
            nope_vec_fp8[i][vi] = __nv_fp8_e4m3(float(nope_vec[i][vi]) * inv_scale);
        }
    }
    #pragma unroll
    for (int i = 0; i < ITER_PER_WARP; ++i) {
        const int offset = i * WARP_SIZE * VEC_SIZE + lane_id * VEC_SIZE;
        *reinterpret_cast<uint2*>(output_ptr + offset) = *reinterpret_cast<uint2*>(nope_vec_fp8[i]);
    }
    #pragma unroll
    for (int vi = 0; vi < ROPE_VEC_SIZE; ++vi) {
        rope_vec[vi] = cuda_cast<T>(float(rope_vec[vi]) * inv_scale);
    }
    *reinterpret_cast<int*>(rope_ptr + lane_id * ROPE_VEC_SIZE) = *reinterpret_cast<int*>(rope_vec);
}

template <typename T>
void invoke_quantize_single(
    const T* input_ptr,
    __nv_fp8_e4m3* nope_ptr,
    float* scale_ptr,
    T* rope_ptr,
    const int dim_num,
    const int head_dim,
    const int head_dim_v,
    cudaStream_t stream)
{
    const int warp_num = 4;
    const int thread_num = warp_num * WARP_SIZE;
    const int block_num = (dim_num + warp_num - 1) / warp_num;
    quantize_single_kernel<<<block_num, thread_num, 0, stream>>>(
        input_ptr,
        nope_ptr,
        scale_ptr,
        rope_ptr,
        dim_num,
        head_dim,
        head_dim_v);
}
#define INSTANTIATE_INVOKE_QUANTIZE_SINGLE(T)    \
template void invoke_quantize_single<T>(   \
    const T* input_ptr,                             \
    __nv_fp8_e4m3* nope_ptr,                        \
    float* scale_ptr,                               \
    T* rope_ptr,                                    \
    const int dim_num,                              \
    const int head_dim,                             \
    const int head_dim_v,                           \
    cudaStream_t stream)
INSTANTIATE_INVOKE_QUANTIZE_SINGLE(__nv_bfloat16);
#ifndef FLASH_MLA_DISABLE_FP16
INSTANTIATE_INVOKE_QUANTIZE_SINGLE(half);
#endif
#undef INSTANTIATE_INVOKE_QUANTIZE_SINGLE

template <typename T>
__global__ void quant_and_save_cache_k_kernel(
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
    if (!(dim_id < k_dim_num)) return;

    // 获取索引 - 使用 __ldg 优化只读访问
    const int k_output_dim_offset = __ldg(&loc_ptr[dim_id]);
    
    const size_t input_base_offset = static_cast<size_t>(dim_id) * head_dim;
    const size_t k_output_offset = static_cast<size_t>(k_output_dim_offset) * k_lora_cache_block_stride;
    const size_t k_scale_offset = static_cast<size_t>(k_output_dim_offset) * k_lora_scale_cache_block_stride;
    const size_t k_rope_offset = static_cast<size_t>(k_output_dim_offset) * k_rope_cache_block_stride;
    
    const T* input_ptr = k_ptr + input_base_offset;
    __nv_fp8_e4m3* output_ptr = k_lora_ptr + k_output_offset;
    float* scale_ptr = k_lora_scale_ptr + k_scale_offset;
    T* rope_ptr = k_rope_ptr + k_rope_offset;

    T amax{};
    T nope_vec[ITER_PER_WARP][VEC_SIZE];
    __nv_fp8_e4m3 nope_vec_fp8[ITER_PER_WARP][VEC_SIZE];
    T rope_vec[ROPE_VEC_SIZE];
    #pragma unroll
    for (int i = 0; i < ITER_PER_WARP; ++i) {
        const int offset = i * WARP_SIZE * VEC_SIZE + lane_id * VEC_SIZE;
        const uint4* src = reinterpret_cast<const uint4*>(input_ptr + offset);
        *reinterpret_cast<uint4*>(nope_vec[i]) = __ldg(src);
    }
    const int rope_offset = head_dim_v + lane_id * ROPE_VEC_SIZE;
    const int* rope_src = reinterpret_cast<const int*>(input_ptr + rope_offset);
    *reinterpret_cast<int*>(rope_vec) = __ldg(rope_src);
    #pragma unroll
    for (int i = 0; i < ITER_PER_WARP; ++i) {
        #pragma unroll
        for (int vi = 0; vi < VEC_SIZE; ++vi) {
            amax = __hmax(amax, __habs(nope_vec[i][vi]));
        }
    }
    float scale = float(warpReduceMax(amax)) / FP8_MAX;
    scale = __fmaf_rn(scale, 1.0f, 1e-12f);
    float inv_scale = 1.0f / scale;
    scale_ptr[0] = scale;
    #pragma unroll
    for (int i = 0; i < ITER_PER_WARP; ++i) {
        #pragma unroll
        for (int vi = 0; vi < VEC_SIZE; ++vi) {
            nope_vec_fp8[i][vi] = __nv_fp8_e4m3(float(nope_vec[i][vi]) * inv_scale);
        }
    }
    #pragma unroll
    for (int i = 0; i < ITER_PER_WARP; ++i) {
        const int offset = i * WARP_SIZE * VEC_SIZE + lane_id * VEC_SIZE;
        *reinterpret_cast<uint2*>(output_ptr + offset) = *reinterpret_cast<uint2*>(nope_vec_fp8[i]);
    }
    #pragma unroll
    for (int vi = 0; vi < ROPE_VEC_SIZE; ++vi) {
        rope_vec[vi] = cuda_cast<T>(float(rope_vec[vi]) * inv_scale);
    }
    *reinterpret_cast<int*>(rope_ptr + lane_id * ROPE_VEC_SIZE) = *reinterpret_cast<int*>(rope_vec);
}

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
    cudaStream_t stream)
{
    const int warp_num = 4;
    const int thread_num = warp_num * WARP_SIZE;
    const int block_num = (k_dim_num + warp_num - 1) / warp_num;
    quant_and_save_cache_k_kernel<<<block_num, thread_num, 0, stream>>>(
        k_ptr,
        loc_ptr,
        k_lora_ptr,
        k_lora_scale_ptr,
        k_rope_ptr,
        k_dim_num,
        k_lora_cache_block_stride,
        k_lora_scale_cache_block_stride,
        k_rope_cache_block_stride,
        head_dim,
        head_dim_v);
}

#define INSTANTIATE_INVOKE_QUANTIZE_AND_CACHE_K(T)    \
template void invoke_quantize_and_cache_k<T>(   \
    const T* k_ptr,                                      \
    const int* loc_ptr,                                  \
    __nv_fp8_e4m3* k_lora_ptr,                          \
    float* k_lora_scale_ptr,                            \
    T* k_rope_ptr,                                      \
    const int k_dim_num,                                \
    const int k_lora_cache_block_stride,                \
    const int k_lora_scale_cache_block_stride,          \
    const int k_rope_cache_block_stride,                \
    const int head_dim,                                 \
    const int head_dim_v,                               \
    cudaStream_t stream)
INSTANTIATE_INVOKE_QUANTIZE_AND_CACHE_K(__nv_bfloat16);
#ifndef FLASH_MLA_DISABLE_FP16
INSTANTIATE_INVOKE_QUANTIZE_AND_CACHE_K(half);
#endif
#undef INSTANTIATE_INVOKE_QUANTIZE_AND_CACHE_K


template <typename T>
__global__ void dequantize_fused_indexed_kernel(
    const __nv_fp8_e4m3* k_lora_cache_ptr,
    const T* k_rope_cache_ptr,
    const float* k_scale_cache_ptr,
    const int* indices_ptr,
    T* k_lora_deq_ptr,
    T* k_rope_deq_ptr,
    const int num_queries,
    const int k_lora_cache_stride,
    const int k_scale_cache_stride,
    const int k_rope_cache_stride,
    const int dim_lora,
    const int dim_rope,
    const int queries_per_block)
{
    static constexpr int DIM_LORA = 512;
    static constexpr int DIM_ROPE = 64;
    static constexpr int WARP_NUM = 4;
    static constexpr int VEC_SIZE_FP8 = 4;  // Process 4 FP8 elements at once using uint
    static constexpr int VEC_SIZE_T = 2;     // Process 2 T elements at once using uint
    
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int base_query_id = blockIdx.x * queries_per_block;
    
    // 使用 shared memory 存储索引，block 内所有线程共享
    __shared__ int cache_idx;
    
    // 处理该 block 负责的所有查询
    for (int q_offset = 0; q_offset < queries_per_block; ++q_offset) {
        const int query_id = base_query_id + q_offset;
        if (query_id >= num_queries) break;
        
        // 读取当前查询的索引
        if (threadIdx.x == 0) {
            cache_idx = __ldg(&indices_ptr[query_id]);
        }
        __syncthreads();
        
        // 读取 scale，使用 __ldg 优化只读访问
        float scale;
        if (lane_id == 0) {
            scale = __ldg(&k_scale_cache_ptr[cache_idx * k_scale_cache_stride]);
        }
        scale = __shfl_sync(0xffffffff, scale, 0);  // Broadcast within warp
        
        // 计算输入地址（从 cache 中根据索引读取）
        const __nv_fp8_e4m3* lora_input_ptr = k_lora_cache_ptr + cache_idx * k_lora_cache_stride;
        T* lora_output_ptr = k_lora_deq_ptr + query_id * DIM_LORA;
        
        // 处理 k_lora 部分
        const int lora_base = warp_id * (DIM_LORA / WARP_NUM);
        const int lora_offset = lane_id * VEC_SIZE_FP8;
        const int lora_idx = lora_base + lora_offset;
        
        // 使用 __ldg 向量化读取 FP8 数据
        uint fp8_vec = __ldg(reinterpret_cast<const uint*>(lora_input_ptr + lora_idx));
        __nv_fp8_e4m3* fp8_arr = reinterpret_cast<__nv_fp8_e4m3*>(&fp8_vec);
        
        T output_vec[VEC_SIZE_FP8];
        #pragma unroll
        for (int i = 0; i < VEC_SIZE_FP8; ++i) {
            float val = float(fp8_arr[i]);
            output_vec[i] = cuda_cast<T>(val * scale);
        }
        
        *reinterpret_cast<uint2*>(lora_output_ptr + lora_idx) = 
            *reinterpret_cast<uint2*>(output_vec);
        
        // 处理 k_rope 部分
        const T* rope_input_ptr = k_rope_cache_ptr + cache_idx * k_rope_cache_stride;
        T* rope_output_ptr = k_rope_deq_ptr + query_id * DIM_ROPE;
        
        const int rope_base = warp_id * (DIM_ROPE / WARP_NUM);
        const int rope_offset = lane_id * VEC_SIZE_T;
        const int rope_idx = rope_base + rope_offset;
        
        if (lane_id < (DIM_ROPE / WARP_NUM / VEC_SIZE_T)) {
            // 使用 __ldg 向量化读取 rope 数据
            uint rope_vec = __ldg(reinterpret_cast<const uint*>(rope_input_ptr + rope_idx));
            T* rope_arr = reinterpret_cast<T*>(&rope_vec);
            
            T rope_output[VEC_SIZE_T];
            #pragma unroll
            for (int i = 0; i < VEC_SIZE_T; ++i) {
                float val = float(rope_arr[i]);
                rope_output[i] = cuda_cast<T>(val * scale);
            }
            
            *reinterpret_cast<uint*>(rope_output_ptr + rope_idx) = 
                *reinterpret_cast<uint*>(rope_output);
        }
        
        __syncthreads();  // 确保当前查询处理完成后再处理下一个
    }
}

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
    cudaStream_t stream)
{
    const int warp_num = 4;
    const int thread_num = warp_num * WARP_SIZE;
    // 限制 block_num 的最大值，避免在多模态任务中启动过多 block 导致非法内存访问
    // CUDA 对 block 数量有限制，通常最大为 65535 (2^16 - 1)
    const int MAX_BLOCK_NUM = 65535;
    int block_num, queries_per_block;
    
    // 首先基于 num_queries 计算需要的 block_num（确保能处理所有查询）
    int required_block_num = (num_queries <= MAX_BLOCK_NUM) ? num_queries : MAX_BLOCK_NUM;
    
    // 如果提供了 num_tokens_for_block_num，使用它作为上限（用于 CUDA graph 兼容性）
    // 但需要确保能处理所有 num_queries 个查询
    if (num_tokens_for_block_num > 0 && num_tokens_for_block_num < required_block_num) {
        // 使用 num_tokens_for_block_num 作为 block_num 上限，每个 block 需要处理多个查询
        block_num = num_tokens_for_block_num;
        queries_per_block = (num_queries + num_tokens_for_block_num - 1) / num_tokens_for_block_num;  // 向上取整
    } else {
        // 使用基于 num_queries 的计算结果
        block_num = required_block_num;
        queries_per_block = (num_queries <= MAX_BLOCK_NUM) ? 1 : (num_queries + MAX_BLOCK_NUM - 1) / MAX_BLOCK_NUM;  // 向上取整
    }
    dequantize_fused_indexed_kernel<<<block_num, thread_num, 0, stream>>>(
        k_lora_cache_ptr,
        k_rope_cache_ptr,
        k_scale_cache_ptr,
        indices_ptr,
        k_lora_deq_ptr,
        k_rope_deq_ptr,
        num_queries,
        k_lora_cache_stride,
        k_scale_cache_stride,
        k_rope_cache_stride,
        dim_lora,
        dim_rope,
        queries_per_block);
}

#define INSTANTIATE_INVOKE_DEQUANTIZE_FUSED_INDEXED(T)    \
template void invoke_dequantize_fused_indexed<T>(   \
    const __nv_fp8_e4m3* k_lora_cache_ptr,                             \
    const T* k_rope_cache_ptr,                        \
    const float* k_scale_cache_ptr,               \
    const int* indices_ptr,                       \
    T* k_lora_deq_ptr,                    \
    T* k_rope_deq_ptr,                    \
    const int num_queries,                              \
    const int num_tokens_for_block_num,                           \
    const int k_lora_cache_stride,                             \
    const int k_scale_cache_stride,                           \
    const int k_rope_cache_stride,                           \
    const int dim_lora,                           \
    const int dim_rope,                           \
    cudaStream_t stream)
INSTANTIATE_INVOKE_DEQUANTIZE_FUSED_INDEXED(__nv_bfloat16);
#ifndef FLASH_MLA_DISABLE_FP16
INSTANTIATE_INVOKE_DEQUANTIZE_FUSED_INDEXED(half);
#endif
#undef INSTANTIATE_INVOKE_DEQUANTIZE_FUSED_INDEXED


