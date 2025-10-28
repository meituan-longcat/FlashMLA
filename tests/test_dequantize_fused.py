#!/usr/bin/env python3
"""测试反量化融合kernel的正确性和性能"""

import argparse
import random
import torch
import triton

from flash_mla import dequantize_ckv_fused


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
    
    参数:
        num_vectors: 向量数量 (默认 33)
        vector_length: 每个向量的长度 (默认 64)
        min_range: 最小范围大小 (默认 5.0)
        max_range: 最大范围大小 (默认 30.0)
        min_offset: 最小位置偏移 (默认 -15.0)
        max_offset: 最大位置偏移 (默认 15.0)
        seed: 随机种子 (默认 42)
    
    返回:
        torch.Tensor: 形状为 [num_vectors, vector_length] 的张量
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
def test_dequantize_fused(b, s_q, dim_lora=512, dim_rope=64, torch_dtype=torch.bfloat16):
    """测试反量化融合kernel"""
    print(f"{b=}, {s_q=}, {dim_lora=}, {dim_rope=}, dtype={torch_dtype}")
    
    batch_size = b * s_q
    
    # 生成随机测试数据（使用varying ranges以测试不同scale的情况）
    k_lora_fp32 = generate_random_tensor_with_varying_ranges(
        num_vectors=batch_size,
        vector_length=dim_lora,
        seed=42
    ).reshape(batch_size, 1, dim_lora)
    
    k_rope_fp32 = generate_random_tensor_with_varying_ranges(
        num_vectors=batch_size,
        vector_length=dim_rope,
        seed=43
    ).reshape(batch_size, 1, dim_rope)
    
    # 生成不同的scale值（模拟真实的per-token quantization）
    k_scale = torch.rand(batch_size, 1, 1) * 0.1 + 0.01
    
    # 转换为目标数据类型
    k_lora_fp8 = k_lora_fp32.to(torch.float8_e4m3fn)
    k_rope = k_rope_fp32.to(torch_dtype)
    k_scale = k_scale.to(torch.float32)
    
    # PyTorch参考实现
    def ref_dequantize():
        k_lora_ref = k_lora_fp8.view(torch.uint8).view(torch.float8_e4m3fn).float()
        k_rope_ref = k_rope.float()
        k_lora_deq_ref = (k_lora_ref * k_scale).to(torch_dtype).contiguous()
        k_rope_deq_ref = (k_rope_ref * k_scale).to(torch_dtype).contiguous()
        return k_lora_deq_ref, k_rope_deq_ref
    
    k_lora_deq_ref, k_rope_deq_ref = ref_dequantize()
    
    # CUDA kernel实现
    def cuda_dequantize():
        return dequantize_ckv_fused(k_lora_fp8, k_rope, k_scale)
    
    k_lora_deq_cuda, k_rope_deq_cuda = cuda_dequantize()
    
    # 验证正确性
    cal_diff(k_lora_deq_cuda, k_lora_deq_ref, "k_lora_deq")
    cal_diff(k_rope_deq_cuda, k_rope_deq_ref, "k_rope_deq")
    
    # 性能测试
    t = triton.testing.do_bench(cuda_dequantize)
    bytes_total = (
        batch_size * dim_lora * 1 +      # k_lora_fp8读取 (FP8)
        batch_size * dim_rope * 2 +      # k_rope读取 (BF16/FP16)
        batch_size * 4 +                 # k_scale读取 (FP32)
        batch_size * dim_lora * 2 +      # k_lora_deq写入 (BF16/FP16)
        batch_size * dim_rope * 2        # k_rope_deq写入 (BF16/FP16)
    )
    print(f"{t:.3f} ms, {bytes_total / 10 ** 6 / t:.0f} GB/s")


@torch.inference_mode()
def test_edge_cases(torch_dtype=torch.bfloat16):
    """测试边界情况"""
    print("\n" + "=" * 60)
    print("测试边界情况")
    print("=" * 60)
    
    dim_lora = 512
    dim_rope = 64
    
    test_cases = [
        ("单个batch", 1, 1),
        ("小batch", 16, 1),
        ("中batch", 128, 1),
        ("大batch", 1024, 1),
        ("超大batch", 4096, 1),
        ("多seq", 128, 2),
    ]
    
    for name, b, s_q in test_cases:
        print(f"\n{name}:")
        test_dequantize_fused(b, s_q, dim_lora, dim_rope, torch_dtype)


@torch.inference_mode()
def test_different_scales(torch_dtype=torch.bfloat16):
    """测试不同的scale值范围"""
    print("\n" + "=" * 60)
    print("测试不同Scale范围")
    print("=" * 60)
    
    batch_size = 1280
    dim_lora = 512
    dim_rope = 64
    
    scale_configs = [
        ("极小scale", 1e-4, 1e-3),
        ("小scale", 0.001, 0.01),
        ("正常scale", 0.01, 0.1),
        ("大scale", 0.1, 1.0),
        ("极大scale", 1.0, 10.0),
    ]
    
    for name, scale_min, scale_max in scale_configs:
        print(f"\n{name} [{scale_min}, {scale_max}]:")
        
        k_lora_fp32 = torch.randn(batch_size, 1, dim_lora)
        k_rope_fp32 = torch.randn(batch_size, 1, dim_rope)
        k_scale = (torch.rand(batch_size, 1, 1) * (scale_max - scale_min) + scale_min).to(torch.float32)
        
        k_lora_fp8 = k_lora_fp32.to(torch.float8_e4m3fn)
        k_rope = k_rope_fp32.to(torch_dtype)
        
        # 参考实现
        k_lora_ref = k_lora_fp8.view(torch.uint8).view(torch.float8_e4m3fn).float()
        k_rope_ref = k_rope.float()
        k_lora_deq_ref = (k_lora_ref * k_scale).to(torch_dtype).contiguous()
        k_rope_deq_ref = (k_rope_ref * k_scale).to(torch_dtype).contiguous()
        
        # CUDA实现
        k_lora_deq_cuda, k_rope_deq_cuda = dequantize_ckv_fused(
            k_lora_fp8, k_rope, k_scale
        )
        
        # 验证
        cal_diff(k_lora_deq_cuda, k_lora_deq_ref, f"  k_lora_deq")
        cal_diff(k_rope_deq_cuda, k_rope_deq_ref, f"  k_rope_deq")


@torch.inference_mode()
def benchmark_vs_pytorch(torch_dtype=torch.bfloat16):
    """与PyTorch实现对比性能"""
    print("\n" + "=" * 60)
    print("性能对比: CUDA Kernel vs PyTorch")
    print("=" * 60)
    
    batch_sizes = [128, 256, 512, 1024, 1280, 2048, 4096]
    dim_lora = 512
    dim_rope = 64
    
    print(f"\n{'Batch':<8} {'PyTorch(ms)':<14} {'CUDA(ms)':<12} {'Speedup':<10} {'Bandwidth(GB/s)':<18}")
    print("-" * 72)
    
    for batch_size in batch_sizes:
        k_lora_fp32 = torch.randn(batch_size, 1, dim_lora)
        k_rope_fp32 = torch.randn(batch_size, 1, dim_rope)
        k_scale = (torch.rand(batch_size, 1, 1) * 0.1 + 0.01).to(torch.float32)
        
        k_lora_fp8 = k_lora_fp32.to(torch.float8_e4m3fn)
        k_rope = k_rope_fp32.to(torch_dtype)
        
        # PyTorch实现
        def pytorch_impl():
            k_lora_ref = k_lora_fp8.view(torch.uint8).view(torch.float8_e4m3fn).float()
            k_rope_ref = k_rope.float()
            k_lora_deq_ref = (k_lora_ref * k_scale).to(torch_dtype).contiguous()
            k_rope_deq_ref = (k_rope_ref * k_scale).to(torch_dtype).contiguous()
            return k_lora_deq_ref, k_rope_deq_ref
        
        # CUDA实现
        def cuda_impl():
            return dequantize_ckv_fused(k_lora_fp8, k_rope, k_scale)
        
        pytorch_time = triton.testing.do_bench(pytorch_impl)
        cuda_time = triton.testing.do_bench(cuda_impl)
        
        speedup = pytorch_time / cuda_time
        
        bytes_total = (
            batch_size * dim_lora * 1 +
            batch_size * dim_rope * 2 +
            batch_size * 4 +
            batch_size * dim_lora * 2 +
            batch_size * dim_rope * 2
        )
        bandwidth = bytes_total / 10 ** 6 / cuda_time
        
        print(f"{batch_size:<8} {pytorch_time:<14.3f} {cuda_time:<12.3f} {speedup:<10.2f}x {bandwidth:<18.0f}")


def main(torch_dtype):
    """主测试函数"""
    device = torch.device("cuda:0")
    torch.set_default_dtype(torch_dtype)
    torch.set_default_device(device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    random.seed(0)
    
    print("\n" + "=" * 60)
    print("反量化融合Kernel测试")
    print("=" * 60)
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA版本: {torch.version.cuda}")
    print(f"数据类型: {torch_dtype}")
    print("=" * 60)
    
    # 基础功能测试（模仿test_cache_kernels.py的参数）
    print("\n" + "=" * 60)
    print("基础功能测试")
    print("=" * 60)
    
    dim_lora = 512
    dim_rope = 64
    
    for b in [128]:
        for s_q in [1, 2]:  # MTP = 1, 2
            print(f"\n测试配置: b={b}, s_q={s_q}")
            test_dequantize_fused(b, s_q, dim_lora, dim_rope, torch_dtype)
    
    # 更多batch size测试
    print("\n" + "=" * 60)
    print("不同Batch Size测试")
    print("=" * 60)
    
    for b in [32, 64, 128, 256, 512, 1024]:
        print(f"\n测试配置: b={b}, s_q=1")
        test_dequantize_fused(b, 1, dim_lora, dim_rope, torch_dtype)
    
    # 边界情况测试
    test_edge_cases(torch_dtype)
    
    # 不同scale范围测试
    test_different_scales(torch_dtype)
    
    # 性能对比测试
    benchmark_vs_pytorch(torch_dtype)
    
    print("\n" + "=" * 60)
    print("✅ 所有测试通过!")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="测试反量化融合kernel的正确性和性能"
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
