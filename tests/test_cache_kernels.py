import argparse
import math
import random

import torch
import triton
import pdb

from flash_mla_fp8 import quantize_ckv_per_token_head, quantize_and_cache_k

def generate_random_tensor_with_varying_ranges(
    num_vectors: int = 33,
    vector_length: int = 64,
    min_range: float = 5.0,  # 最小范围大小
    max_range: float = 30.0, # 最大范围大小
    min_offset: float = -15.0, # 最小位置偏移
    max_offset: float = 15.0,  # 最大位置偏移
    seed: int = 42
) -> torch.Tensor:
    """
    生成一个形状为 [num_vectors, vector_length] 的张量，
    其中每个向量具有不同的随机分布范围
    
    参数:
        num_vectors: 向量数量 (默认 33)
        vector_length: 每个向量的长度 (默认 64)
        min_range: 最小范围大小 (默认 5.0)
        max_range: 最大范围大小 (默认 30.0)
        min_offset: 最小位置偏移 (默认 -15.0)
        max_offset: 最大位置偏移 (默认 15.0)
        seed: 随机种子 (默认 None)
    
    返回:
        torch.Tensor: 形状为 [num_vectors, vector_length] 的张量
    """
    # 设置随机种子
    if seed is not None:
        torch.manual_seed(seed)
    
    # 1. 为每个向量生成随机范围大小
    ranges = torch.rand(num_vectors) * (max_range - min_range) + min_range
    
    # 2. 为每个向量生成随机位置偏移
    offsets = torch.rand(num_vectors) * (max_offset - min_offset) + min_offset
    
    # 3. 计算每个向量的最小值和最大值
    min_vals = offsets - ranges / 2
    max_vals = offsets + ranges / 2
    
    # 4. 向量化生成随机张量
    # 生成 [0,1] 范围内的随机数
    random_values = torch.rand(num_vectors, vector_length)
    
    # 缩放到每个向量的特定范围
    result = random_values * (max_vals - min_vals).unsqueeze(1) + min_vals.unsqueeze(1)
    
    return result

def cal_diff(x: torch.Tensor, y: torch.Tensor, name: str) -> None:
    x, y = x.double(), y.double()
    RMSE = ((x - y) * (x - y)).mean().sqrt().item()
    cos_diff = 1 - 2 * (x * y).sum().item() / max((x * x + y * y).sum().item(), 1e-12)
    amax_diff = (x - y).abs().max().item()
    relative_L1 = (torch.norm(x - y) / torch.norm(y)).item()
    # print(f"{name}: {relative_L1=:.6e}, {cos_diff=:.6e}, {RMSE=:.6e}, {amax_diff=:.6e}")
    assert relative_L1 < 1e-3

@torch.inference_mode()
def test_quant_and_cache(b, s_q, h_q, h_kv, d, dv):
    print(
        f"{b=}, {s_q=} {h_q=}, {h_kv=}, {d=}, {dv=}"
    )
    block_size = 64
    block_num = b*s_q*4

    query = generate_random_tensor_with_varying_ranges(num_vectors=b*s_q*h_q, vector_length=d)
    query = query.reshape(b, s_q, h_q, d)
    key = generate_random_tensor_with_varying_ranges(num_vectors=b*s_q, vector_length=d)
    key = key.reshape(b, s_q, 1, d)
    k_lora_cache = torch.empty([block_num*block_size, 1, dv], dtype=torch.uint8)
    k_lora_scale_cache = torch.empty([block_num*block_size, 1, 1], dtype=torch.float32)
    k_rope_cache = torch.empty([block_num*block_size, 1, d-dv])
    k_lora_cache_copy = k_lora_cache.clone()
    k_lora_scale_cache_copy = k_lora_scale_cache.clone()
    k_rope_cache_copy = k_rope_cache.clone()
    loc = torch.randperm(block_num*block_size, dtype=torch.int32)[:b*s_q]

    def ref_quant_and_cache():
        q_nope = query[..., :dv].clone()
        q_rope = query[..., dv:].clone()
        q_nope_scale = q_nope.float().abs().amax(dim=-1, keepdim=True) / 448.0
        q_nope = (q_nope.float() / q_nope_scale).to(torch.float8_e4m3fn).view(torch.uint8)
        q_rope = (q_rope.float() / q_nope_scale).to(query.dtype)
        k_lora = key[..., :dv]
        k_rope = key[..., dv:]
        k_lora_scale = k_lora.float().abs().amax(dim=-1, keepdim=True) / 448.0
        k_lora = (k_lora.float() / k_lora_scale).to(torch.float8_e4m3fn).view(torch.uint8)
        k_rope = (k_rope.float() / k_lora_scale).to(query.dtype)
        k_lora_cache[loc] = k_lora.reshape(-1, 1, dv)
        k_lora_scale_cache[loc] = k_lora_scale.reshape(-1, 1, 1)
        k_rope_cache[loc] = k_rope.reshape(-1, 1, d-dv)
        return q_nope, q_nope_scale, q_rope
    q_nope_ref, q_nope_scale_ref, q_rope_ref = ref_quant_and_cache()
    k_lora_ref = k_lora_cache[loc]
    k_lora_scale_ref = k_lora_scale_cache[loc]
    k_rope_ref = k_rope_cache[loc]

    def quant_and_cache():
        # 对 q 使用统一的量化算子
        q_nope, q_nope_scale, q_rope = quantize_ckv_per_token_head(query, dv)
        
        # 对 k 使用新的量化+缓存算子
        quantize_and_cache_k(
            key, 
            k_lora_cache_copy, 
            k_lora_scale_cache_copy, 
            k_rope_cache_copy, 
            loc, 
            dv
        )
        
        return q_nope, q_nope_scale, q_rope
    
    # 测试函数
    q_nope_flash, q_nope_scale_flash, q_rope_flash = quant_and_cache()
    k_lora_flash = k_lora_cache_copy[loc]
    k_lora_scale_flash = k_lora_scale_cache_copy[loc]
    k_rope_flash = k_rope_cache_copy[loc]

    # 验证结果
    cal_diff(q_nope_flash.view(torch.float8_e4m3fn), q_nope_ref.view(torch.float8_e4m3fn), "q_nope")
    cal_diff(q_nope_scale_flash, q_nope_scale_ref, "q_nope_scale")
    cal_diff(q_rope_flash, q_rope_ref, "q_rope")
    cal_diff(k_lora_flash, k_lora_ref, "k_lora")
    cal_diff(k_lora_scale_flash, k_lora_scale_ref, "k_lora_scale")
    cal_diff(k_rope_flash, k_rope_ref, "k_rope")

    # 性能测试
    t = triton.testing.do_bench(quant_and_cache)
    bytes = (
        b * s_q * h_q * d * 2 +         # query
        b * s_q * h_q * dv * 1 +        # q_nope
        b * s_q * h_q * 1 * 4 +         # q_nope_scale
        b * s_q * h_q * (d-dv) * 2 +    # q_rope
        b * s_q * 1 * d * 2 +           # key
        b * s_q * 1 * dv * 1 +          # k_lora
        b * s_q * 1 * 1 * 4 +           # k_lora_scale
        b * s_q * 1 * (d-dv) * 2        # k_rope
    )
    print(f"{t:.3f} ms, {bytes / 10 ** 6 / t:.0f} GB/s")


def main(torch_dtype):
    device = torch.device("cuda:0")
    torch.set_default_dtype(torch_dtype)
    torch.set_default_device(device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    random.seed(0)

    h_kv = 1
    d, dv = 576, 512

    for b in [128]:
        for h_q in [16, 32, 64, 128]:  # TP = 8, 4, 2, 1
            for s_q in [1, 2]:  # MTP = 1, 2
                test_quant_and_cache(b, s_q, h_q, h_kv, d, dv)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["bf16", "fp16"],
        default="bf16",
        help="Data type to use for testing (bf16 or fp16)",
    )

    args = parser.parse_args()

    torch_dtype = torch.bfloat16
    if args.dtype == "fp16":
        torch_dtype = torch.float16

    main(torch_dtype)
