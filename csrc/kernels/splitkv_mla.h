#pragma once

#include "params.h"

namespace swap {
template<typename InputT, int BLOCK_SIZE_N>
void run_flash_splitkv_mla_kernel(Flash_fwd_mla_params &params, cudaStream_t stream);
}
