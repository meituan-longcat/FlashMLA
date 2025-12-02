// Adapted from https://github.com/Dao-AILab/flash-attention/blob/main/csrc/flash_attn/flash_api.cpp
/******************************************************************************
 * Copyright (c) 2024, Tri Dao.
 ******************************************************************************/

#include <torch/python.h>
#include <torch/nn/functional.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cutlass/fast_math.h>

#include "kernels/config.h"
#include "kernels/get_mla_metadata.h"
#include "kernels/mla_combine.h"
#include "kernels/params.h"
#include "kernels/splitkv_mla.h"
#include "kernels/ckv_fp8_per_token/params.h"
#include "kernels/ckv_fp8_per_token/mla_combine.h"
#include "kernels/ckv_fp8_per_token/splitkv_mla.h"
#include "kernels/ckv_fp8_per_token/cache_kernels.h"

#define CHECK_DEVICE(x) TORCH_CHECK(x.is_cuda(), #x " must be on CUDA")
#define CHECK_SHAPE(x, ...) TORCH_CHECK(x.sizes() == torch::IntArrayRef({__VA_ARGS__}), #x " must have shape (" #__VA_ARGS__ ")")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")

std::vector<at::Tensor>
get_mla_metadata(
    at::Tensor &seqlens_k,
    const int num_heads_per_head_k,
    const int num_heads_k
) {
    CHECK_DEVICE(seqlens_k);
    TORCH_CHECK(seqlens_k.is_contiguous());
    TORCH_CHECK(seqlens_k.dtype() == torch::kInt32);

    int batch_size = seqlens_k.size(0);
    int *seqlens_k_ptr = seqlens_k.data_ptr<int>();
    auto options = seqlens_k.options();

    auto dprops = at::cuda::getCurrentDeviceProperties();
    int sm_count = dprops->multiProcessorCount;
    int num_sm_parts = sm_count / num_heads_k / cutlass::ceil_div(num_heads_per_head_k, Config::BLOCK_SIZE_M);

    auto tile_scheduler_metadata = torch::empty({num_sm_parts, TileSchedulerMetaDataSize}, options);
    auto num_splits = torch::empty({batch_size + 1}, options);
    int *tile_scheduler_metadata_ptr = tile_scheduler_metadata.data_ptr<int>();
    int *num_splits_ptr = num_splits.data_ptr<int>();

    at::cuda::CUDAGuard device_guard{(char)seqlens_k.get_device()};
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    Mla_metadata_params params = {};
    params.seqlens_k_ptr = seqlens_k_ptr;
    params.tile_scheduler_metadata_ptr = tile_scheduler_metadata_ptr;
    params.num_splits_ptr = num_splits_ptr;
    params.batch_size = batch_size;
    params.block_size_n = Config::PAGE_BLOCK_SIZE;
    params.fixed_overhead_num_blocks = Config::FIXED_OVERHEAD_NUM_BLOCKS;
    params.num_sm_parts = num_sm_parts;
    run_get_mla_metadata_kernel(params, stream);

    return {tile_scheduler_metadata, num_splits};
}

std::vector<at::Tensor>
mha_fwd_kvcache_mla(
    at::Tensor &q,                               // batch_size x seqlen_q x num_heads x head_size
    const at::Tensor &kcache,                    // num_blocks x page_block_size x num_heads_k x head_size
    const int head_size_v,
    const at::Tensor &seqlens_k,                 // batch_size
    const at::Tensor &block_table,               // batch_size x max_num_blocks_per_seq
    const float softmax_scale,
    bool is_causal,
    const at::Tensor &tile_scheduler_metadata,   // num_sm_parts x TileSchedulerMetaDataSize
    const at::Tensor &num_splits                 // batch_size + 1
) {
    // Check the architecture
    auto dprops = at::cuda::getCurrentDeviceProperties();
    bool is_sm90 = dprops->major == 9 && dprops->minor == 0;
    TORCH_CHECK(is_sm90);

    // Check data types
    auto q_dtype = q.dtype();
    TORCH_CHECK(q_dtype == torch::kBFloat16 || q_dtype == torch::kHalf);
    TORCH_CHECK(kcache.dtype() == q_dtype, "query and key must have the same dtype");
    TORCH_CHECK(seqlens_k.dtype() == torch::kInt32, "seqlens_k must have dtype int32");
    TORCH_CHECK(block_table.dtype() == torch::kInt32, "block_table must have dtype torch.int32");
    TORCH_CHECK(tile_scheduler_metadata.dtype() == torch::kInt32, "tile_scheduler_metadata must have dtype int32");
    TORCH_CHECK(num_splits.dtype() == torch::kInt32, "num_splits must have dtype int32");

    // Check device
    CHECK_DEVICE(q);
    CHECK_DEVICE(kcache);
    CHECK_DEVICE(seqlens_k);
    CHECK_DEVICE(block_table);
    CHECK_DEVICE(tile_scheduler_metadata);
    CHECK_DEVICE(num_splits);

    // Check layout
    TORCH_CHECK(q.stride(-1) == 1, "Input tensor must have contiguous last dimension");
    TORCH_CHECK(kcache.stride(-1) == 1, "Input tensor must have contiguous last dimension");
    CHECK_CONTIGUOUS(seqlens_k);
    TORCH_CHECK(block_table.stride(-1) == 1, "block_table must have contiguous last dimension");
    CHECK_CONTIGUOUS(tile_scheduler_metadata);
    CHECK_CONTIGUOUS(num_splits);

    const auto sizes = q.sizes();
    const int batch_size = sizes[0];
    const int seqlen_q_ori = sizes[1];
    const int num_heads_q = sizes[2];
    const int head_size_k = sizes[3];
    TORCH_CHECK(head_size_k == 576, "Only head_size_k == 576 is supported");
    TORCH_CHECK(head_size_v == 512, "Only head_size_v == 576 is supported");

    const int max_num_blocks_per_seq = block_table.size(1);
    const int num_blocks = kcache.size(0);
    const int page_block_size = kcache.size(1);
    const int num_heads_k = kcache.size(2);
    TORCH_CHECK(batch_size > 0, "batch size must be postive");
    TORCH_CHECK(num_heads_q % num_heads_k == 0, "Number of heads in key/value must divide number of heads in query");

    if (seqlen_q_ori == 1) { is_causal = false; }

    const int num_q_heads_per_hk = num_heads_q / num_heads_k;
    const int q_seq_per_hk = seqlen_q_ori * num_q_heads_per_hk;
    const int num_heads = num_heads_k;
    q = q.view({batch_size, seqlen_q_ori, num_heads_k, num_q_heads_per_hk, head_size_k}).transpose(2, 3)
            .reshape({batch_size, q_seq_per_hk, num_heads, head_size_k});

    CHECK_SHAPE(q, batch_size, q_seq_per_hk, num_heads, head_size_k);
    CHECK_SHAPE(kcache, num_blocks, page_block_size, num_heads_k, head_size_k);
    CHECK_SHAPE(seqlens_k, batch_size);
    CHECK_SHAPE(block_table, batch_size, max_num_blocks_per_seq);
    TORCH_CHECK(tile_scheduler_metadata.size(1) == TileSchedulerMetaDataSize);
    CHECK_SHAPE(num_splits, batch_size+1);

    at::cuda::CUDAGuard device_guard{(char)q.get_device()};

    auto opts = q.options();
    at::Tensor out = torch::empty({batch_size, q_seq_per_hk, num_heads, head_size_v}, opts);
    at::Tensor softmax_lse = torch::empty({batch_size, num_heads, q_seq_per_hk}, opts.dtype(at::kFloat));
    CHECK_CONTIGUOUS(softmax_lse);

    Flash_fwd_mla_params params = {};
    // Set the sizes.
    params.b = batch_size;
    params.s_q = seqlen_q_ori;
    params.q_seq_per_hk = q_seq_per_hk;
    params.seqlens_k_ptr = seqlens_k.data_ptr<int>();
    params.h_q = num_heads_q;
    params.h_k = num_heads_k;
    params.num_blocks = num_blocks;
    params.q_head_per_hk = num_q_heads_per_hk;
    params.is_causal = is_causal;
    params.d = head_size_k;
    params.d_v = head_size_v;
    params.scale_softmax = softmax_scale;
    params.scale_softmax_log2 = float(softmax_scale * M_LOG2E);
    // Set the pointers and strides.
    params.q_ptr = q.data_ptr();
    params.k_ptr = kcache.data_ptr();
    params.o_ptr = out.data_ptr();
    params.softmax_lse_ptr = softmax_lse.data_ptr();
    // All stride are in elements, not bytes.
    params.q_batch_stride = q.stride(0);
    params.k_batch_stride = kcache.stride(0);
    params.o_batch_stride = out.stride(0);
    params.q_row_stride = q.stride(-3);
    params.k_row_stride = kcache.stride(-3);
    params.o_row_stride = out.stride(-3);
    params.q_head_stride = q.stride(-2);
    params.k_head_stride = kcache.stride(-2);
    params.o_head_stride = out.stride(-2);

    params.block_table = block_table.data_ptr<int>();
    params.block_table_batch_stride = block_table.stride(0);
    params.page_block_size = page_block_size;

    params.tile_scheduler_metadata_ptr = tile_scheduler_metadata.data_ptr<int>();
    params.num_sm_parts = tile_scheduler_metadata.size(0);
    params.num_splits_ptr = num_splits.data_ptr<int>();

    const int total_num_splits = batch_size + params.num_sm_parts;
    at::Tensor softmax_lse_accum = torch::empty({total_num_splits, num_heads, q_seq_per_hk}, opts.dtype(at::kFloat));
    at::Tensor out_accum = torch::empty({total_num_splits, num_heads, q_seq_per_hk, head_size_v}, opts.dtype(at::kFloat));
    CHECK_CONTIGUOUS(softmax_lse_accum);
    CHECK_CONTIGUOUS(out_accum);
    params.total_num_splits = total_num_splits;
    params.softmax_lseaccum_ptr = softmax_lse_accum.data_ptr();
    params.oaccum_ptr = out_accum.data_ptr();

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(head_size_k == 576);
    if (q_dtype == torch::kBFloat16) {
        run_flash_splitkv_mla_kernel<cutlass::bfloat16_t>(params, stream);
        run_flash_mla_combine_kernel<cutlass::bfloat16_t>(params, stream);
    } else if (q_dtype == torch::kHalf) {
#ifdef FLASH_MLA_DISABLE_FP16
        TORCH_CHECK(false, "FlashMLA is compiled with -DFLASH_MLA_DISABLE_FP16. Please remove this flag from your environment and re-compile FlashMLA.");
#else
        run_flash_splitkv_mla_kernel<cutlass::half_t>(params, stream);
        run_flash_mla_combine_kernel<cutlass::half_t>(params, stream);
#endif
    } else {
        TORCH_CHECK(false, "Unsupported tensor dtype for query");
    }

    out = out.view({batch_size, seqlen_q_ori, num_q_heads_per_hk, num_heads_k, head_size_v}).transpose(2, 3)
            .reshape({batch_size, seqlen_q_ori, num_heads_q, head_size_v});
    softmax_lse = softmax_lse.view({batch_size, num_heads_k, seqlen_q_ori, num_q_heads_per_hk}).transpose(2, 3)
            .reshape({batch_size, num_heads_q, seqlen_q_ori});

    return {out, softmax_lse};
}

std::vector<at::Tensor>
mha_fwd_mla_ckv_fp8_per_token(
    at::Tensor &q_nope,                               // batch_size x seqlen_q x num_heads x q_nope_dim
    at::Tensor &q_rope,                               // batch_size x seqlen_q x num_heads x q_rope_dim
    const at::Tensor &kcache_lora,                    // num_blocks x page_block_size x num_heads_k x kv_lora_rank
    const at::Tensor &kcache_rope,                    // num_blocks x page_block_size x num_heads_k x k_rope_dim
    at::Tensor &q_scale,
    const at::Tensor &k_scale,
    const int head_size_v,
    const at::Tensor &seqlens_k,                 // batch_size
    const at::Tensor &block_table,               // batch_size x max_num_blocks_per_seq
    const float softmax_scale,
    bool is_causal,
    const at::Tensor &tile_scheduler_metadata,   // num_sm_parts x TileSchedulerMetaDataSize
    const at::Tensor &num_splits                 // batch_size + 1
) {
    // Check the architecture
    auto dprops = at::cuda::getCurrentDeviceProperties();
    bool is_sm90 = dprops->major == 9 && dprops->minor == 0;
    TORCH_CHECK(is_sm90);

    // Check data types
    auto base_dtype = q_rope.dtype();
    TORCH_CHECK(base_dtype == torch::kBFloat16 || base_dtype == torch::kHalf);
    TORCH_CHECK(kcache_rope.dtype() == base_dtype, "query rope and key rope must have the same dtype");
    TORCH_CHECK(seqlens_k.dtype() == torch::kInt32, "seqlens_k must have dtype int32");
    TORCH_CHECK(block_table.dtype() == torch::kInt32, "block_table must have dtype torch.int32");
    TORCH_CHECK(tile_scheduler_metadata.dtype() == torch::kInt32, "tile_scheduler_metadata must have dtype int32");
    TORCH_CHECK(num_splits.dtype() == torch::kInt32, "num_splits must have dtype int32");

    // Check device
    CHECK_DEVICE(q_nope);
    CHECK_DEVICE(q_rope);
    CHECK_DEVICE(kcache_lora);
    CHECK_DEVICE(kcache_rope);
    CHECK_DEVICE(seqlens_k);
    CHECK_DEVICE(block_table);
    CHECK_DEVICE(tile_scheduler_metadata);
    CHECK_DEVICE(num_splits);

    // Check layout
    TORCH_CHECK(q_nope.stride(-1) == 1, "Input tensor must have contiguous last dimension");
    TORCH_CHECK(q_rope.stride(-1) == 1, "Input tensor must have contiguous last dimension");
    TORCH_CHECK(kcache_lora.stride(-1) == 1, "Input tensor must have contiguous last dimension");
    TORCH_CHECK(kcache_rope.stride(-1) == 1, "Input tensor must have contiguous last dimension");
    CHECK_CONTIGUOUS(seqlens_k);
    TORCH_CHECK(block_table.stride(-1) == 1, "block_table must have contiguous last dimension");
    CHECK_CONTIGUOUS(tile_scheduler_metadata);
    CHECK_CONTIGUOUS(num_splits);

    const auto sizes = q_rope.sizes();
    const int batch_size = sizes[0];
    const int seqlen_q_ori = sizes[1];
    const int num_heads_q = sizes[2];
    const int head_size_rope = sizes[3];
    TORCH_CHECK(head_size_rope == 64, "Only head_size_rope == 64 is supported");
    TORCH_CHECK(head_size_v == 512, "Only head_size_v == 576 is supported");

    const int max_num_blocks_per_seq = block_table.size(1);
    const int num_blocks = kcache_lora.size(0);
    const int page_block_size = kcache_lora.size(1);
    const int num_heads_k = kcache_lora.size(2);
    const int head_size_ckv = kcache_lora.size(3);
    TORCH_CHECK(batch_size > 0, "batch size must be postive");
    TORCH_CHECK(num_heads_q % num_heads_k == 0, "Number of heads in key/value must divide number of heads in query");
    const int head_size_k = head_size_ckv + head_size_rope;

    if (seqlen_q_ori == 1) { is_causal = false; }

    const int num_q_heads_per_hk = num_heads_q / num_heads_k;
    const int q_seq_per_hk = seqlen_q_ori * num_q_heads_per_hk;
    const int num_heads = num_heads_k;
    q_nope = q_nope.view({batch_size, seqlen_q_ori, num_heads_k, num_q_heads_per_hk, head_size_ckv}).transpose(2, 3)
            .reshape({batch_size, q_seq_per_hk, num_heads, head_size_ckv});
    q_rope = q_rope.view({batch_size, seqlen_q_ori, num_heads_k, num_q_heads_per_hk, head_size_rope}).transpose(2, 3)
            .reshape({batch_size, q_seq_per_hk, num_heads, head_size_rope});
    q_scale = q_scale.reshape({batch_size, q_seq_per_hk});

    CHECK_SHAPE(q_nope, batch_size, q_seq_per_hk, num_heads, head_size_ckv);
    CHECK_SHAPE(q_rope, batch_size, q_seq_per_hk, num_heads, head_size_rope);
    CHECK_SHAPE(kcache_lora, num_blocks, page_block_size, num_heads_k, head_size_ckv);
    CHECK_SHAPE(kcache_rope, num_blocks, page_block_size, num_heads_k, head_size_rope);
    CHECK_SHAPE(seqlens_k, batch_size);
    CHECK_SHAPE(block_table, batch_size, max_num_blocks_per_seq);
    TORCH_CHECK(tile_scheduler_metadata.size(1) == TileSchedulerMetaDataSize);
    CHECK_SHAPE(num_splits, batch_size+1);

    at::cuda::CUDAGuard device_guard{(char)q_rope.get_device()};

    auto opts = q_rope.options();
    at::Tensor out = torch::empty({batch_size, q_seq_per_hk, num_heads, head_size_v}, opts);
    at::Tensor softmax_lse = torch::empty({batch_size, num_heads, q_seq_per_hk}, opts.dtype(at::kFloat));
    CHECK_CONTIGUOUS(softmax_lse);

    ckv_fp8_per_token::Flash_fwd_mla_params params = {};
    // Set the sizes.
    params.b = batch_size;
    params.s_q = seqlen_q_ori;
    params.q_seq_per_hk = q_seq_per_hk;
    params.seqlens_k_ptr = seqlens_k.data_ptr<int>();
    params.h_q = num_heads_q;
    params.h_k = num_heads_k;
    params.num_blocks = num_blocks;
    params.q_head_per_hk = num_q_heads_per_hk;
    params.is_causal = is_causal;
    params.d = head_size_k;
    params.d_v = head_size_v;
    params.scale_softmax = softmax_scale;
    params.scale_softmax_log2 = float(softmax_scale * M_LOG2E);
    // Set the pointers and strides.
    params.q_ckv_ptr = q_nope.data_ptr();
    params.k_ckv_ptr = kcache_lora.data_ptr();
    params.q_rope_ptr = q_rope.data_ptr();
    params.k_rope_ptr = kcache_rope.data_ptr();
    params.o_ptr = out.data_ptr();
    params.softmax_lse_ptr = softmax_lse.data_ptr();
    params.q_scale_ptr = q_scale.data_ptr();
    params.k_scale_ptr = k_scale.data_ptr();
    // All stride are in elements, not bytes.
    params.q_ckv_batch_stride = q_nope.stride(0);
    params.k_ckv_batch_stride = kcache_lora.stride(0);
    params.q_ckv_row_stride = q_nope.stride(-3);
    params.k_ckv_row_stride = kcache_lora.stride(-3);
    params.q_ckv_head_stride = q_nope.stride(-2);
    params.k_ckv_head_stride = kcache_lora.stride(-2);

    params.q_ckv_scale_batch_stride = q_scale.stride(0);
    params.k_ckv_scale_batch_stride = k_scale.stride(0);
    params.k_ckv_scale_row_stride = k_scale.stride(1);
    params.k_ckv_scale_head_stride = k_scale.stride(2);

    params.q_rope_batch_stride = q_rope.stride(0);
    params.k_rope_batch_stride = kcache_rope.stride(0);
    params.q_rope_row_stride = q_rope.stride(-3);
    params.k_rope_row_stride = kcache_rope.stride(-3);
    params.q_rope_head_stride = q_rope.stride(-2);
    params.k_rope_head_stride = kcache_rope.stride(-2);

    params.o_batch_stride = out.stride(0);
    params.o_row_stride = out.stride(-3);
    params.o_head_stride = out.stride(-2);

    params.block_table = block_table.data_ptr<int>();
    params.block_table_batch_stride = block_table.stride(0);
    params.page_block_size = page_block_size;

    params.tile_scheduler_metadata_ptr = tile_scheduler_metadata.data_ptr<int>();
    params.num_sm_parts = tile_scheduler_metadata.size(0);
    params.num_splits_ptr = num_splits.data_ptr<int>();

    const int total_num_splits = batch_size + params.num_sm_parts;
    at::Tensor softmax_lse_accum = torch::empty({total_num_splits, num_heads, q_seq_per_hk}, opts.dtype(at::kFloat));
    at::Tensor out_accum = torch::empty({total_num_splits, num_heads, q_seq_per_hk, head_size_v}, opts.dtype(at::kFloat));
    CHECK_CONTIGUOUS(softmax_lse_accum);
    CHECK_CONTIGUOUS(out_accum);
    params.total_num_splits = total_num_splits;
    params.softmax_lseaccum_ptr = softmax_lse_accum.data_ptr();
    params.oaccum_ptr = out_accum.data_ptr();

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(head_size_k == 576);
    if (base_dtype == torch::kBFloat16) {
        ckv_fp8_per_token::run_flash_splitkv_mla_kernel<cutlass::bfloat16_t, cutlass::float_e4m3_t>(params, stream);
        ckv_fp8_per_token::run_flash_mla_combine_kernel<cutlass::bfloat16_t>(params, stream);
    } else if (base_dtype == torch::kHalf) {
#ifdef FLASH_MLA_DISABLE_FP16
        TORCH_CHECK(false, "FlashMLA is compiled with -DFLASH_MLA_DISABLE_FP16. Please remove this flag from your environment and re-compile FlashMLA.");
#else
        ckv_fp8_per_token::run_flash_splitkv_mla_kernel<cutlass::half_t, cutlass::float_e4m3_t>(params, stream);
        ckv_fp8_per_token::run_flash_mla_combine_kernel<cutlass::half_t>(params, stream);
#endif
    } else {
        TORCH_CHECK(false, "Unsupported tensor dtype for query");
    }

    out = out.view({batch_size, seqlen_q_ori, num_q_heads_per_hk, num_heads_k, head_size_v}).transpose(2, 3)
            .reshape({batch_size, seqlen_q_ori, num_heads_q, head_size_v});
    softmax_lse = softmax_lse.view({batch_size, num_heads_k, seqlen_q_ori, num_q_heads_per_hk}).transpose(2, 3)
            .reshape({batch_size, num_heads_q, seqlen_q_ori});

    return {out, softmax_lse};
}

std::vector<at::Tensor>
quantize_ckv_per_token_head(
    torch::Tensor& tensor,                   // [..., D]
    const int head_dim_v)
{
    auto base_dtype = tensor.dtype();
    const int64_t ndim = tensor.dim();
    TORCH_CHECK(ndim >= 2);
    const int64_t head_dim = tensor.sizes()[ndim - 1];
    auto opts = tensor.options();
    auto opts_fp8 = torch::TensorOptions().dtype(torch::kUInt8).device(tensor.device());

    CHECK_CONTIGUOUS(tensor);

    // 展平到 [N, D]
    const int64_t N = tensor.numel() / head_dim;
    at::Tensor flat = tensor.view({N, head_dim});

    // 构造输出形状
    std::vector<int64_t> base_shape(tensor.sizes().begin(), tensor.sizes().end() - 1);
    std::vector<int64_t> nope_sizes = base_shape; nope_sizes.push_back(head_dim_v);
    std::vector<int64_t> scale_sizes = base_shape; scale_sizes.push_back(1);
    std::vector<int64_t> rope_sizes = base_shape; rope_sizes.push_back(head_dim - head_dim_v);
    at::Tensor nope = torch::empty(nope_sizes, opts_fp8);
    at::Tensor scale = torch::empty(scale_sizes, opts.dtype(at::kFloat));
    at::Tensor rope = torch::empty(rope_sizes, opts);

    at::Tensor nope_flat = nope.view({N, head_dim_v});
    at::Tensor scale_flat = scale.view({N});
    at::Tensor rope_flat = rope.view({N, head_dim - head_dim_v});

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (base_dtype == torch::kBFloat16) {
        invoke_quantize_single(
            (const __nv_bfloat16*)flat.data_ptr(),
            (__nv_fp8_e4m3*)nope_flat.data_ptr(),
            (float*)scale_flat.data_ptr(),
            (__nv_bfloat16*)rope_flat.data_ptr(),
            (int)N,
            (int)head_dim,
            head_dim_v,
            stream);
    } else if (base_dtype == torch::kHalf) {
#ifdef FLASH_MLA_DISABLE_FP16
        TORCH_CHECK(false, "FlashMLA is compiled with -DFLASH_MLA_DISABLE_FP16. Please remove this flag from your environment and re-compile FlashMLA.");
#else
        invoke_quantize_single(
            (const half*)flat.data_ptr(),
            (__nv_fp8_e4m3*)nope_flat.data_ptr(),
            (float*)scale_flat.data_ptr(),
            (half*)rope_flat.data_ptr(),
            (int)N,
            (int)head_dim,
            head_dim_v,
            stream);
#endif
    } else {
        TORCH_CHECK(false, "Unsupported tensor dtype");
    }

    return {nope, scale, rope};
}

std::vector<at::Tensor>
quantize_and_cache_k(
    torch::Tensor& key,                    // [B, S, 1, D]
    torch::Tensor& k_lora_cache,          // [cache_size, 1, dv]
    torch::Tensor& k_lora_scale_cache,    // [cache_size, 1, 1]
    torch::Tensor& k_rope_cache,          // [cache_size, 1, d-dv]
    torch::Tensor& indices,               // [B*S] 索引数组
    const int head_dim_v)
{
    auto base_dtype = key.dtype();
    const int64_t ndim = key.dim();
    TORCH_CHECK(ndim >= 2);
    const int64_t head_dim = key.sizes()[ndim - 1];
    
    CHECK_CONTIGUOUS(key);
    CHECK_CONTIGUOUS(k_lora_cache);
    CHECK_CONTIGUOUS(k_lora_scale_cache);
    CHECK_CONTIGUOUS(k_rope_cache);
    CHECK_CONTIGUOUS(indices);
    TORCH_CHECK(indices.dtype() == torch::kInt32, "indices must have dtype int32");

    // 展平 key 到 [N, D]
    const int64_t N = key.numel() / head_dim;
    at::Tensor flat_key = key.view({N, head_dim});
    
    TORCH_CHECK(indices.numel() == N, "indices size must match key batch size");

    // 计算步长
    const int k_lora_cache_block_stride = k_lora_cache.stride(0);
    const int k_lora_scale_cache_block_stride = k_lora_scale_cache.stride(0);
    const int k_rope_cache_block_stride = k_rope_cache.stride(0);

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (base_dtype == torch::kBFloat16) {
        invoke_quantize_and_cache_k(
            (const __nv_bfloat16*)flat_key.data_ptr(),
            (const int*)indices.data_ptr(),
            (__nv_fp8_e4m3*)k_lora_cache.data_ptr(),
            (float*)k_lora_scale_cache.data_ptr(),
            (__nv_bfloat16*)k_rope_cache.data_ptr(),
            (int)N,
            k_lora_cache_block_stride,
            k_lora_scale_cache_block_stride,
            k_rope_cache_block_stride,
            (int)head_dim,
            head_dim_v,
            stream);
    } else if (base_dtype == torch::kHalf) {
#ifdef FLASH_MLA_DISABLE_FP16
        TORCH_CHECK(false, "FlashMLA is compiled with -DFLASH_MLA_DISABLE_FP16. Please remove this flag from your environment and re-compile FlashMLA.");
#else
        invoke_quantize_and_cache_k(
            (const half*)flat_key.data_ptr(),
            (const int*)indices.data_ptr(),
            (__nv_fp8_e4m3*)k_lora_cache.data_ptr(),
            (float*)k_lora_scale_cache.data_ptr(),
            (half*)k_rope_cache.data_ptr(),
            (int)N,
            k_lora_cache_block_stride,
            k_lora_scale_cache_block_stride,
            k_rope_cache_block_stride,
            (int)head_dim,
            head_dim_v,
            stream);
#endif
    } else {
        TORCH_CHECK(false, "Unsupported tensor dtype");
    }

    return {k_lora_cache, k_lora_scale_cache, k_rope_cache};
}

std::vector<at::Tensor>
dequantize_ckv_fused_indexed(
    torch::Tensor& k_lora_cache,        // [cache_size, 1, dim_lora], dtype=torch.float8_e4m3fn
    torch::Tensor& k_rope_cache,        // [cache_size, 1, dim_rope], dtype=torch.bfloat16/half
    torch::Tensor& k_scale_cache,       // [cache_size, 1, 1], dtype=torch.float32
    torch::Tensor& indices,             // [num_queries], dtype=torch.int32
    int max_num_tokens)                 // 用于 CUDA graph 的最大 token 数，-1 表示不使用
{
    auto base_dtype = k_rope_cache.dtype();
    TORCH_CHECK(base_dtype == torch::kBFloat16 || base_dtype == torch::kHalf);
    TORCH_CHECK(k_lora_cache.dtype() == torch::kFloat8_e4m3fn, "k_lora_cache must be float8_e4m3fn");
    TORCH_CHECK(k_scale_cache.dtype() == torch::kFloat32, "k_scale_cache must be float32");
    TORCH_CHECK(indices.dtype() == torch::kInt32, "indices must be int32");
    
    CHECK_DEVICE(k_lora_cache);
    CHECK_DEVICE(k_rope_cache);
    CHECK_DEVICE(k_scale_cache);
    CHECK_DEVICE(indices);
    CHECK_CONTIGUOUS(k_lora_cache);
    CHECK_CONTIGUOUS(k_rope_cache);
    CHECK_CONTIGUOUS(k_scale_cache);
    CHECK_CONTIGUOUS(indices);
    
    const int cache_size = k_lora_cache.size(0);
    const int dim_lora = k_lora_cache.size(2);
    const int dim_rope = k_rope_cache.size(2);
    const int num_queries = indices.size(0);
    
    TORCH_CHECK(k_lora_cache.size(1) == 1, "k_lora_cache must have shape [cache_size, 1, dim_lora]");
    TORCH_CHECK(k_rope_cache.size(1) == 1, "k_rope_cache must have shape [cache_size, 1, dim_rope]");
    TORCH_CHECK(k_scale_cache.size(1) == 1 && k_scale_cache.size(2) == 1, "k_scale_cache must have shape [cache_size, 1, 1]");
    TORCH_CHECK(k_rope_cache.size(0) == cache_size, "cache size mismatch");
    TORCH_CHECK(k_scale_cache.size(0) == cache_size, "cache size mismatch");
    
    auto opts = k_rope_cache.options();
    at::Tensor k_lora_deq = torch::empty({num_queries, 1, dim_lora}, opts);
    at::Tensor k_rope_deq = torch::empty({num_queries, 1, dim_rope}, opts);
    
    at::cuda::CUDAGuard device_guard{(char)k_rope_cache.get_device()};
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    
    // Flatten caches to [cache_size, dim]
    auto k_lora_cache_flat = k_lora_cache.view({cache_size, dim_lora});
    auto k_rope_cache_flat = k_rope_cache.view({cache_size, dim_rope});
    auto k_scale_cache_flat = k_scale_cache.view({cache_size});
    auto k_lora_deq_flat = k_lora_deq.view({num_queries, dim_lora});
    auto k_rope_deq_flat = k_rope_deq.view({num_queries, dim_rope});
    
    // Strides for cache access
    const int k_lora_stride = dim_lora;
    const int k_rope_stride = dim_rope;
    const int k_scale_stride = 1;
    
    // 如果提供了 max_num_tokens，使用它来计算 block_num（用于 CUDA graph）
    // 否则使用实际的 num_queries
    const int num_tokens_for_block_num = (max_num_tokens > 0) ? max_num_tokens : num_queries;
    
    if (base_dtype == torch::kBFloat16) {
        invoke_dequantize_fused_indexed(
            (const __nv_fp8_e4m3*)k_lora_cache_flat.data_ptr(),
            (const __nv_bfloat16*)k_rope_cache_flat.data_ptr(),
            (const float*)k_scale_cache_flat.data_ptr(),
            (const int*)indices.data_ptr(),
            (__nv_bfloat16*)k_lora_deq_flat.data_ptr(),
            (__nv_bfloat16*)k_rope_deq_flat.data_ptr(),
            num_queries,
            num_tokens_for_block_num,  // 用于计算 block_num
            k_lora_stride,
            k_scale_stride,
            k_rope_stride,
            dim_lora,
            dim_rope,
            stream);
    } else if (base_dtype == torch::kHalf) {
#ifdef FLASH_MLA_DISABLE_FP16
        TORCH_CHECK(false, "FlashMLA is compiled with -DFLASH_MLA_DISABLE_FP16. Please remove this flag from your environment and re-compile FlashMLA.");
#else
        invoke_dequantize_fused_indexed(
            (const __nv_fp8_e4m3*)k_lora_cache_flat.data_ptr(),
            (const half*)k_rope_cache_flat.data_ptr(),
            (const float*)k_scale_cache_flat.data_ptr(),
            (const int*)indices.data_ptr(),
            (half*)k_lora_deq_flat.data_ptr(),
            (half*)k_rope_deq_flat.data_ptr(),
            num_queries,
            num_tokens_for_block_num,  // 用于计算 block_num
            k_lora_stride,
            k_scale_stride,
            k_rope_stride,
            dim_lora,
            dim_rope,
            stream);
#endif
    } else {
        TORCH_CHECK(false, "Unsupported tensor dtype");
    }
    
    return {k_lora_deq, k_rope_deq};
}


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "FlashMLA";
    m.def("get_mla_metadata", &get_mla_metadata);
    m.def("fwd_kvcache_mla", &mha_fwd_kvcache_mla);
    m.def("fwd_mla_ckv_fp8_per_token", &mha_fwd_mla_ckv_fp8_per_token);
    m.def("quantize_ckv_per_token_head", &quantize_ckv_per_token_head);
    m.def("quantize_and_cache_k", &quantize_and_cache_k);
    m.def("dequantize_ckv_fused_indexed", &dequantize_ckv_fused_indexed, 
          py::arg("k_lora_cache"), py::arg("k_rope_cache"), py::arg("k_scale_cache"), 
          py::arg("indices"), py::arg("max_num_tokens") = -1);
}
