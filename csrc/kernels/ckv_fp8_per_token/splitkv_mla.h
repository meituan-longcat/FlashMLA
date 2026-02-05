#pragma once

#include "params.h"

namespace ckv_fp8_per_token {

template<typename InputT, typename CkvT>
void run_flash_splitkv_mla_kernel(Flash_fwd_mla_params &params, cudaStream_t stream);

}   // namespace ckv_fp8_per_token
