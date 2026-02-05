from typing import Optional, Tuple

import torch

import flash_mla_fp8_cuda


def get_mla_metadata(
    cache_seqlens: torch.Tensor,
    num_heads_per_head_k: int,
    num_heads_k: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Arguments:
        cache_seqlens: (batch_size), dtype torch.int32.
        num_heads_per_head_k: Equals to seq_len_q * num_heads_q // num_heads_k.
        num_heads_k: num_heads_k.

    Returns:
        tile_scheduler_metadata: (num_sm_parts, TileSchedulerMetaDataSize), dtype torch.int32.
        num_splits: (batch_size + 1), dtype torch.int32.
    """
    return flash_mla_fp8_cuda.get_mla_metadata(cache_seqlens, num_heads_per_head_k, num_heads_k)


def flash_mla_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    head_dim_v: int,
    tile_scheduler_metadata: torch.Tensor,
    num_splits: torch.Tensor,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Arguments:
        q: (batch_size, seq_len_q, num_heads_q, head_dim).
        k_cache: (num_blocks, page_block_size, num_heads_k, head_dim).
        block_table: (batch_size, max_num_blocks_per_seq), torch.int32.
        cache_seqlens: (batch_size), torch.int32.
        head_dim_v: Head dimension of v.
        tile_scheduler_metadata: (num_sm_parts, TileSchedulerMetaDataSize), torch.int32, returned by get_mla_metadata.
        num_splits: (batch_size + 1), torch.int32, returned by get_mla_metadata.
        softmax_scale: float. The scale of QK^T before applying softmax. Default to 1 / sqrt(head_dim).
        causal: bool. Whether to apply causal attention mask.

    Returns:
        out: (batch_size, seq_len_q, num_heads_q, head_dim_v).
        softmax_lse: (batch_size, num_heads_q, seq_len_q), torch.float32.
    """
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** (-0.5)
    out, softmax_lse = flash_mla_fp8_cuda.fwd_kvcache_mla(
        q,
        k_cache,
        head_dim_v,
        cache_seqlens,
        block_table,
        softmax_scale,
        causal,
        tile_scheduler_metadata,
        num_splits,
    )
    return out, softmax_lse

def flash_mla_ckv_fp8_per_token(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_cache_lora: torch.Tensor,
    k_cache_rope: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    head_dim_v: int,
    tile_scheduler_metadata: torch.Tensor,
    num_splits: torch.Tensor,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Arguments:
        q_nope: (batch_size, seq_len_q, num_heads_q, head_dim_v), fp8.
        q_rope: (batch_size, seq_len_q, num_heads_q, head_dim_rope), T.
        k_cache_lora: (num_blocks, page_block_size, num_heads_k, head_dim_v), fp8.
        k_cache_rope: (num_blocks, page_block_size, num_heads_k, head_dim_rope), T.
        q_scale: (batch_size, seq_len_q, num_heads_q, 1), fp32.
        k_scale: (num_blocks, page_block_size, num_heads_k, 1), fp32.
        block_table: (batch_size, max_num_blocks_per_seq), torch.int32.
        cache_seqlens: (batch_size), torch.int32.
        head_dim_v: Head dimension of v.
        tile_scheduler_metadata: (num_sm_parts, TileSchedulerMetaDataSize), torch.int32, returned by get_mla_metadata.
        num_splits: (batch_size + 1), torch.int32, returned by get_mla_metadata.
        softmax_scale: float. The scale of QK^T before applying softmax. Default to 1 / sqrt(head_dim).
        causal: bool. Whether to apply causal attention mask.

    Returns:
        out: (batch_size, seq_len_q, num_heads_q, head_dim_v).
        softmax_lse: (batch_size, num_heads_q, seq_len_q), torch.float32.
    """
    if softmax_scale is None:
        softmax_scale = (q_nope.shape[-1] + q_rope.shape[-1]) ** (-0.5)
    out, softmax_lse = flash_mla_fp8_cuda.fwd_mla_ckv_fp8_per_token(
        q_nope,
        q_rope,
        k_cache_lora,
        k_cache_rope,
        q_scale,
        k_scale,
        head_dim_v,
        cache_seqlens,
        block_table,
        softmax_scale,
        causal,
        tile_scheduler_metadata,
        num_splits,
    )
    return out, softmax_lse

def quantize_ckv_per_token_head(
    tensor: torch.Tensor,
    head_dim_v: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return flash_mla_fp8_cuda.quantize_ckv_per_token_head(tensor, head_dim_v)

def quantize_and_cache_k(
    key: torch.Tensor,
    k_lora_cache: torch.Tensor,
    k_lora_scale_cache: torch.Tensor,
    k_rope_cache: torch.Tensor,
    indices: torch.Tensor,
    head_dim_v: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Quantize key tensor and write to cache at specified indices.
    
    Arguments:
        key: (batch_size, seq_len, 1, head_dim), input key tensor
        k_lora_cache: (cache_size, 1, head_dim_v), cache for quantized key lora part
        k_lora_scale_cache: (cache_size, 1, 1), cache for quantization scales
        k_rope_cache: (cache_size, 1, head_dim_rope), cache for key rope part
        indices: (batch_size * seq_len), indices where to write in cache
        head_dim_v: dimension of the quantized part
        
    Returns:
        k_lora_cache: updated cache for quantized key lora part
        k_lora_scale_cache: updated cache for quantization scales  
        k_rope_cache: updated cache for key rope part
    """
    return flash_mla_fp8_cuda.quantize_and_cache_k(
        key, k_lora_cache, k_lora_scale_cache, k_rope_cache, indices, head_dim_v
    )

def dequantize_ckv_fused_indexed(
    k_lora_cache: torch.Tensor,
    k_rope_cache: torch.Tensor,
    k_scale_cache: torch.Tensor,
    indices: torch.Tensor,
    max_num_tokens: int = -1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Arguments:
        k_lora_cache: (cache_size, 1, dim_lora), dtype=torch.float8_e4m3fn.
            完整的k_lora缓存
        k_rope_cache: (cache_size, 1, dim_rope), dtype=torch.bfloat16 or torch.float16.
            完整的k_rope缓存
        k_scale_cache: (cache_size, 1, 1), dtype=torch.float32.
            完整的scale缓存
        indices: (num_queries,), dtype=torch.int32.
            要读取的缓存索引位置
        max_num_tokens: int, 可选，默认为 -1。
            用于 CUDA graph 的最大 token 数。如果 > 0，将使用此值来计算 block_num，
            而不是使用实际的 num_queries。这确保了 CUDA graph 在捕获和重放时使用相同的 block_num。
    
    Returns:
        k_lora_deq: (num_queries, 1, dim_lora), dtype=torch.bfloat16 or torch.float16.
            反量化后的k_lora
        k_rope_deq: (num_queries, 1, dim_rope), dtype=torch.bfloat16 or torch.float16.
            反量化后的k_rope
    """
    return flash_mla_fp8_cuda.dequantize_ckv_fused_indexed(
        k_lora_cache, k_rope_cache, k_scale_cache, indices, max_num_tokens
    )
