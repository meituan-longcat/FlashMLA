__version__ = "1.0.0"

from flash_mla.flash_mla_interface import (
    get_mla_metadata,
    flash_mla_with_kvcache,
    flash_mla_ckv_fp8_per_token,
    quantize_ckv_per_token_head,
    dequantize_ckv_fused_indexed,
    quantize_and_cache_k,
)
