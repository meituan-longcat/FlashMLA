#pragma once

namespace swap {

namespace Config {

static constexpr int PAGE_BLOCK_SIZE = 64;

static constexpr int HEAD_DIM_K = 576;
static constexpr int HEAD_DIM_V = 512;

static constexpr int CKV = 512;
static constexpr int ROPE = 64;

static constexpr int FIXED_OVERHEAD_NUM_BLOCKS = 5;

}

}