#pragma once

#include "params.h"

namespace ckv_fp8_per_token {

template<typename ElementT>
void run_flash_mla_combine_kernel(Flash_fwd_mla_params &params, cudaStream_t stream);

}   // namespace ckv_fp8_per_token
