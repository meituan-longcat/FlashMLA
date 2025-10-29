#!/usr/bin/env python3
"""测试融合索引反量化kernel的正确性和性能"""

import argparse
import random
import torch
import triton

from flash_mla import dequantize_ckv_fused_indexed


def generate_random_tensor_with_varying_ranges(
    num_vectors: int = 33,
    vector_length: int = 64,
    min_range: float = 5.0,
    max_range: float = 30.0,
    min_offset: float = -15.0,
    max_offset: float = 15.0,
    seed: int = 42
) -> torch.Tensor:
    """
    生成一个形状为 [num_vectors, vector_length] 的张量，
    其中每个向量具有不同的随机分布范围
    """
    if seed is not None:
        torch.manual_seed(seed)
    
    ranges = torch.rand(num_vectors) * (max_range - min_range) + min_range
    offsets = torch.rand(num_vectors) * (max_offset - min_offset) + min_offset
    
    min_vals = offsets - ranges / 2
    max_vals = offsets + ranges / 2
    
    random_values = torch.rand(num_vectors, vector_length)
    result = random_values * (max_vals - min_vals).unsqueeze(1) + min_vals.unsqueeze(1)
    
    return result


def cal_diff(x: torch.Tensor, y: torch.Tensor, name: str) -> None:
    """计算两个张量之间的差异并验证"""
    x, y = x.double(), y.double()
    RMSE = ((x - y) * (x - y)).mean().sqrt().item()
    cos_diff = 1 - 2 * (x * y).sum().item() / max((x * x + y * y).sum().item(), 1e-12)
    amax_diff = (x - y).abs().max().item()
    relative_L1 = (torch.norm(x - y) / torch.norm(y)).item()
    print(f"{name}: {relative_L1=:.6e}, {cos_diff=:.6e}, {RMSE=:.6e}, {amax_diff=:.6e}")
    assert relative_L1 < 1e-3, f"{name} relative_L1={relative_L1:.6e} exceeds threshold"


@torch.inference_mode()
def test_dequantize_fused_indexed(
    cache_size=4096,
    num_queries=128,
    dim_lora=512,
    dim_rope=64,
    torch_dtype=torch.bfloat16
):
    """测试融合索引反量化kernel"""
    print(f"{cache_size=}, {num_queries=}, {dim_lora=}, {dim_rope=}, dtype={torch_dtype}")
    
    # 生成随机cache数据
    k_lora_cache_fp32 = generate_random_tensor_with_varying_ranges(
        num_vectors=cache_size,
        vector_length=dim_lora,
        seed=42
    ).reshape(cache_size, 1, dim_lora)
    
    k_rope_cache_fp32 = generate_random_tensor_with_varying_ranges(
        num_vectors=cache_size,
        vector_length=dim_rope,
        seed=43
    ).reshape(cache_size, 1, dim_rope)
    
    # 生成不同的scale值
    k_scale_cache = torch.rand(cache_size, 1, 1) * 0.1 + 0.01
    
    # 转换为目标数据类型
    k_lora_fp8_cache = k_lora_cache_fp32.to(torch.float8_e4m3fn)
    k_rope_cache = k_rope_cache_fp32.to(torch_dtype)
    k_scale_cache = k_scale_cache.to(torch.float32)
    
    # 生成随机索引
    indices = torch.randint(0, cache_size, (num_queries,), dtype=torch.int32)
    
    # PyTorch参考实现：模拟索引后再反量化
    def ref_indexed_dequantize():
        # 模拟索引操作（在cache的FP32版本上）
        indices_long = indices.long()
        k_lora_indexed = k_lora_cache_fp32[indices_long].to(torch.float8_e4m3fn)
        k_rope_indexed = k_rope_cache_fp32[indices_long].to(torch_dtype)
        k_scale_indexed = k_scale_cache[indices_long]
        
        # 反量化
        k_lora_ref = k_lora_indexed.view(torch.uint8).view(torch.float8_e4m3fn).float()
        k_rope_ref = k_rope_indexed.float()
        k_lora_deq_ref = (k_lora_ref * k_scale_indexed).to(torch_dtype).contiguous()
        k_rope_deq_ref = (k_rope_ref * k_scale_indexed).to(torch_dtype).contiguous()
        return k_lora_deq_ref, k_rope_deq_ref
    
    k_lora_deq_ref, k_rope_deq_ref = ref_indexed_dequantize()
    
    # CUDA融合kernel实现
    def cuda_indexed_dequantize():
        return dequantize_ckv_fused_indexed(
            k_lora_fp8_cache, k_rope_cache, k_scale_cache, indices
        )
    
    k_lora_deq_cuda, k_rope_deq_cuda = cuda_indexed_dequantize()
    
    # 验证正确性
    cal_diff(k_lora_deq_cuda, k_lora_deq_ref, "k_lora_deq")
    cal_diff(k_rope_deq_cuda, k_rope_deq_ref, "k_rope_deq")
    
    # 性能测试
    t = triton.testing.do_bench(cuda_indexed_dequantize)
    bytes_total = (
        num_queries * dim_lora * 1 +      # k_lora_fp8读取 (FP8)
        num_queries * dim_rope * 2 +      # k_rope读取 (BF16/FP16)
        num_queries * 4 +                 # k_scale读取 (FP32)
        num_queries * 4 +                 # indices读取 (INT32)
        num_queries * dim_lora * 2 +      # k_lora_deq写入 (BF16/FP16)
        num_queries * dim_rope * 2        # k_rope_deq写入 (BF16/FP16)
    )
    print(f"{t:.3f} ms, {bytes_total / 10 ** 6 / t:.0f} GB/s")


@torch.inference_mode()
def test_edge_cases(torch_dtype=torch.bfloat16):
    """测试边界情况"""
    print("\n" + "=" * 80)
    print("测试边界情况")
    print("=" * 80)
    
    dim_lora = 512
    dim_rope = 64
    
    test_cases = [
        ("单个query", 100, 1),
        ("小batch", 1024, 8),
        ("小cache", 128, 32),
        ("中batch", 4096, 64),
        ("大batch", 4096, 256),
        ("超大batch", 8192, 1024),
        ("顺序索引", 2048, 128),
    ]
    
    for name, cache_size, num_queries in test_cases:
        print(f"\n{name}:")
        # 最后一个测试用顺序索引
        if name == "顺序索引":
            old_randint = torch.randint
            torch.randint = lambda l, h, size, **kw: torch.arange(size[0], dtype=kw['dtype'])
            test_dequantize_fused_indexed(cache_size, num_queries, dim_lora, dim_rope, torch_dtype)
            torch.randint = old_randint
        else:
            test_dequantize_fused_indexed(cache_size, num_queries, dim_lora, dim_rope, torch_dtype)


@torch.inference_mode()
def test_different_index_patterns(torch_dtype=torch.bfloat16):
    """测试不同的索引模式"""
    print("\n" + "=" * 80)
    print("测试不同索引模式")
    print("=" * 80)
    
    cache_size = 2048
    num_queries = 256
    dim_lora = 512
    dim_rope = 64
    
    # 准备cache
    k_lora_cache_fp32 = torch.randn(cache_size, 1, dim_lora)
    k_rope_cache_fp32 = torch.randn(cache_size, 1, dim_rope)
    k_scale_cache = (torch.rand(cache_size, 1, 1) * 0.1 + 0.01).to(torch.float32)
    
    k_lora_fp8_cache = k_lora_cache_fp32.to(torch.float8_e4m3fn)
    k_rope_cache = k_rope_cache_fp32.to(torch_dtype)
    
    index_patterns = [
        ("随机索引", lambda: torch.randint(0, cache_size, (num_queries,), dtype=torch.int32)),
        ("顺序索引", lambda: torch.arange(num_queries, dtype=torch.int32)),
        ("逆序索引", lambda: torch.arange(num_queries-1, -1, -1, dtype=torch.int32)),
        ("重复索引", lambda: torch.tensor([42] * num_queries, dtype=torch.int32)),
        ("局部索引", lambda: torch.randint(100, 200, (num_queries,), dtype=torch.int32)),
    ]
    
    for name, index_fn in index_patterns:
        print(f"\n{name}:")
        indices = index_fn()
        
        # PyTorch参考
        indices_long = indices.long()
        k_lora_indexed = k_lora_cache_fp32[indices_long].to(torch.float8_e4m3fn)
        k_rope_indexed = k_rope_cache_fp32[indices_long].to(torch_dtype)
        k_scale_indexed = k_scale_cache[indices_long]
        
        k_lora_ref = k_lora_indexed.view(torch.uint8).view(torch.float8_e4m3fn).float()
        k_rope_ref = k_rope_indexed.float()
        k_lora_deq_ref = (k_lora_ref * k_scale_indexed).to(torch_dtype).contiguous()
        k_rope_deq_ref = (k_rope_ref * k_scale_indexed).to(torch_dtype).contiguous()
        
        # CUDA实现
        k_lora_deq_cuda, k_rope_deq_cuda = dequantize_ckv_fused_indexed(
            k_lora_fp8_cache, k_rope_cache, k_scale_cache, indices
        )
        
        # 验证
        cal_diff(k_lora_deq_cuda, k_lora_deq_ref, f"  k_lora_deq")
        cal_diff(k_rope_deq_cuda, k_rope_deq_ref, f"  k_rope_deq")


@torch.inference_mode()
def benchmark_vs_pytorch(torch_dtype=torch.bfloat16):
    """与PyTorch实现对比性能"""
    print("\n" + "=" * 80)
    print("性能对比: 融合索引Kernel vs PyTorch索引+反量化")
    print("=" * 80)
    print("注意: PyTorch不支持FP8索引，这里对比的是在FP32上索引后量化再反量化")
    
    cache_size = 4096
    test_configs = [
        (8, "小batch"),
        (32, "中batch"),
        (64, ""),
        (128, "大batch"),
        (256, ""),
        (512, "超大batch"),
        (1024, ""),
    ]
    dim_lora = 512
    dim_rope = 64
    
    print(f"\n{'Queries':<10} {'PyTorch(ms)':<14} {'CUDA(ms)':<12} {'Speedup':<10} {'Bandwidth(GB/s)':<18}")
    print("-" * 72)
    
    for num_queries, label in test_configs:
        # 准备cache
        k_lora_cache_fp32 = torch.randn(cache_size, 1, dim_lora)
        k_rope_cache_fp32 = torch.randn(cache_size, 1, dim_rope)
        k_scale_cache = (torch.rand(cache_size, 1, 1) * 0.1 + 0.01).to(torch.float32)
        
        k_lora_fp8_cache = k_lora_cache_fp32.to(torch.float8_e4m3fn)
        k_rope_cache = k_rope_cache_fp32.to(torch_dtype)
        
        indices = torch.randint(0, cache_size, (num_queries,), dtype=torch.int32)
        
        # PyTorch实现（模拟索引+量化+反量化的完整流程）
        def pytorch_impl():
            indices_long = indices.long()
            k_lora_indexed = k_lora_cache_fp32[indices_long].to(torch.float8_e4m3fn)
            k_rope_indexed = k_rope_cache_fp32[indices_long].to(torch_dtype)
            k_scale_indexed = k_scale_cache[indices_long]
            
            k_lora_ref = k_lora_indexed.view(torch.uint8).view(torch.float8_e4m3fn).float()
            k_rope_ref = k_rope_indexed.float()
            k_lora_deq_ref = (k_lora_ref * k_scale_indexed).to(torch_dtype).contiguous()
            k_rope_deq_ref = (k_rope_ref * k_scale_indexed).to(torch_dtype).contiguous()
            return k_lora_deq_ref, k_rope_deq_ref
        
        # CUDA融合实现
        def cuda_impl():
            return dequantize_ckv_fused_indexed(
                k_lora_fp8_cache, k_rope_cache, k_scale_cache, indices
            )
        
        pytorch_time = triton.testing.do_bench(pytorch_impl)
        cuda_time = triton.testing.do_bench(cuda_impl)
        
        speedup = pytorch_time / cuda_time
        
        bytes_total = (
            num_queries * dim_lora * 1 +
            num_queries * dim_rope * 2 +
            num_queries * 4 +
            num_queries * 4 +
            num_queries * dim_lora * 2 +
            num_queries * dim_rope * 2
        )
        bandwidth = bytes_total / 10 ** 6 / cuda_time
        
        label_str = f" ({label})" if label else ""
        print(f"{num_queries:<10}{label_str:<4} {pytorch_time:<14.3f} {cuda_time:<12.3f} {speedup:<10.2f}x {bandwidth:<18.0f}")


@torch.inference_mode()
def test_fp16_support():
    """测试FP16数据类型支持"""
    print("\n" + "=" * 80)
    print("测试FP16数据类型")
    print("=" * 80)
    
    cache_size = 1024
    num_queries = 64
    dim_lora = 512
    dim_rope = 64
    torch_dtype = torch.float16
    
    k_lora_cache_fp32 = torch.randn(cache_size, 1, dim_lora)
    k_rope_cache_fp32 = torch.randn(cache_size, 1, dim_rope)
    k_scale_cache = (torch.rand(cache_size, 1, 1) * 0.1 + 0.01).to(torch.float32)
    
    k_lora_fp8_cache = k_lora_cache_fp32.to(torch.float8_e4m3fn)
    k_rope_cache = k_rope_cache_fp32.to(torch_dtype)
    
    indices = torch.randint(0, cache_size, (num_queries,), dtype=torch.int32)
    
    # 参考实现
    indices_long = indices.long()
    k_lora_indexed = k_lora_cache_fp32[indices_long].to(torch.float8_e4m3fn)
    k_rope_indexed = k_rope_cache_fp32[indices_long].to(torch_dtype)
    k_scale_indexed = k_scale_cache[indices_long]
    
    k_lora_ref = k_lora_indexed.view(torch.uint8).view(torch.float8_e4m3fn).float()
    k_rope_ref = k_rope_indexed.float()
    k_lora_deq_ref = (k_lora_ref * k_scale_indexed).to(torch_dtype).contiguous()
    k_rope_deq_ref = (k_rope_ref * k_scale_indexed).to(torch_dtype).contiguous()
    
    # CUDA实现
    k_lora_deq_cuda, k_rope_deq_cuda = dequantize_ckv_fused_indexed(
        k_lora_fp8_cache, k_rope_cache, k_scale_cache, indices
    )
    
    # 验证类型
    assert k_lora_deq_cuda.dtype == torch.float16, f"Expected FP16, got {k_lora_deq_cuda.dtype}"
    assert k_rope_deq_cuda.dtype == torch.float16, f"Expected FP16, got {k_rope_deq_cuda.dtype}"
    
    print(f"输出dtype: {k_lora_deq_cuda.dtype}")
    
    # 验证精度
    cal_diff(k_lora_deq_cuda, k_lora_deq_ref, "k_lora_deq")
    cal_diff(k_rope_deq_cuda, k_rope_deq_ref, "k_rope_deq")
    
    print("✅ FP16支持测试通过")


def main(torch_dtype):
    """主测试函数"""
    device = torch.device("cuda:0")
    torch.set_default_dtype(torch_dtype)
    torch.set_default_device(device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    random.seed(0)
    
    print("\n" + "=" * 80)
    print("融合索引反量化Kernel测试")
    print("=" * 80)
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA版本: {torch.version.cuda}")
    print(f"数据类型: {torch_dtype}")
    print("=" * 80)
    
    # 基础功能测试
    print("\n" + "=" * 80)
    print("基础功能测试")
    print("=" * 80)
    
    dim_lora = 512
    dim_rope = 64
    
    for cache_size in [1024, 2048, 4096]:
        for num_queries in [32, 128]:
            print(f"\n测试配置: cache_size={cache_size}, num_queries={num_queries}")
            test_dequantize_fused_indexed(cache_size, num_queries, dim_lora, dim_rope, torch_dtype)
    
    # 边界情况测试
    test_edge_cases(torch_dtype)
    
    # 不同索引模式测试
    test_different_index_patterns(torch_dtype)
    
    # 性能对比测试
    benchmark_vs_pytorch(torch_dtype)
    
    # FP16支持测试
    if torch_dtype == torch.bfloat16:
        test_fp16_support()
    
    print("\n" + "=" * 80)
    print("✅ 所有测试通过!")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="测试融合索引反量化kernel的正确性和性能"
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["bf16", "fp16"],
        default="bf16",
        help="数据类型 (bf16 或 fp16)",
    )
    
    args = parser.parse_args()
    
    torch_dtype = torch.bfloat16
    if args.dtype == "fp16":
        torch_dtype = torch.float16
    
    main(torch_dtype)
