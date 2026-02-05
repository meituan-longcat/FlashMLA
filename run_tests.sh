echo "==== running test flash_mla bfloat16 ===="
python3 tests/test_flash_mla.py --dtype bf16

echo "==== running test flash_mla float16 ===="
python3 tests/test_flash_mla.py --dtype fp16

echo "==== running test flash_mla_ckv_fp8_per_token bfloat16 ===="
python3 tests/test_flash_mla_ckv_fp8_per_token.py --dtype bf16

echo "==== running test flash_mla_ckv_fp8_per_token float16 ===="
python3 tests/test_flash_mla_ckv_fp8_per_token.py --dtype fp16

echo "==== running test cache_kernels bfloat16 ===="
python3 tests/test_cache_kernels.py --dtype bf16

echo "==== running test cache_kernels float16 ===="
python3 tests/test_cache_kernels.py --dtype fp16

echo "==== running test dequantize_fused_indexed bfloat16 ===="
python3 tests/test_dequantize_fused_indexed.py --dtype bf16

echo "==== running test dequantize_fused_indexed float16 ===="
python3 tests/test_dequantize_fused_indexed.py --dtype fp16