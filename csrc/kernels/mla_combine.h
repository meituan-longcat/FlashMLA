#pragma once

#include "params.h"

namespace swap {
template<typename ElementT>
void run_flash_mla_combine_kernel(Flash_fwd_mla_params &params, cudaStream_t stream);

template<typename ElementT>
void run_low_latency_mla_combine_kernel(Flash_fwd_mla_params &params, cudaStream_t stream);
}
