#pragma once

#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_types.h>
#include <cutlass/barrier.h>

#include "config.h"

using TMABarrier = cutlass::arch::ClusterTransactionBarrier;
using namespace cute;

struct TMABarrierPair {
    TMABarrier ckv;
    TMABarrier rope;
};

template<typename InputT_>
struct Traits {
    using InputT = InputT_;
    
    static constexpr int BLOCK_SIZE_M = Config::BLOCK_SIZE_M;
    static constexpr int PAGE_BLOCK_SIZE = Config::PAGE_BLOCK_SIZE;
    static constexpr int HEAD_DIM_K = Config::HEAD_DIM_K;
    static constexpr int HEAD_DIM_V = Config::HEAD_DIM_V;

    static constexpr int CKV = Config::CKV;
    static constexpr int ROPE = Config::ROPE;

    static constexpr int NUM_THREADS = 256;

    static_assert(std::is_same_v<InputT, cutlass::bfloat16_t> || std::is_same_v<InputT, cutlass::half_t>);

    struct TiledMMA_QK {
        using CKV = decltype(make_tiled_mma(
            GMMA::ss_op_selector<InputT, InputT, float, Shape<Int<BLOCK_SIZE_M>, Int<PAGE_BLOCK_SIZE>, Int<CKV>>, GMMA::Major::K, GMMA::Major::K>(),
            Layout<Shape<_1, _1, _1>>{}
        ));

        using ROPE_SS = decltype(make_tiled_mma(
            GMMA::ss_op_selector<InputT, InputT, float, Shape<Int<BLOCK_SIZE_M>, Int<PAGE_BLOCK_SIZE>, Int<ROPE>>, GMMA::Major::K, GMMA::Major::K>(),
            Layout<Shape<_1, _1, _1>>{}
        ));

        using ROPE_RS = decltype(make_tiled_mma(
            GMMA::rs_op_selector<InputT, InputT, float, Shape<Int<BLOCK_SIZE_M>, Int<PAGE_BLOCK_SIZE>, Int<ROPE>>, GMMA::Major::K, GMMA::Major::K>(),
            Layout<Shape<_1, _1, _1>>{}
        ));
    };

    using TiledMMA_PV_LocalP = decltype(make_tiled_mma(
        GMMA::rs_op_selector<InputT, InputT, float, Shape<Int<BLOCK_SIZE_M>, Int<HEAD_DIM_V/2>, Int<PAGE_BLOCK_SIZE>>, GMMA::Major::K, GMMA::Major::MN>(),
        Layout<Shape<_1, _1, _1>>{}
    ));

    using TiledMMA_PV_RemoteP = decltype(make_tiled_mma(
        GMMA::ss_op_selector<InputT, InputT, float, Shape<Int<BLOCK_SIZE_M>, Int<HEAD_DIM_V/2>, Int<PAGE_BLOCK_SIZE>>, GMMA::Major::K, GMMA::Major::MN>(),
        Layout<Shape<_1, _1, _1>>{}
    ));

    struct SmemLayoutQ {
        using CKV = decltype(tile_to_shape(
            GMMA::Layout_K_SW128_Atom<InputT>{},
            Shape<Int<BLOCK_SIZE_M>, Int<CKV>>{}
        ));

        using ROPE = decltype(tile_to_shape(
            GMMA::Layout_K_SW128_Atom<InputT>{},
            Shape<Int<BLOCK_SIZE_M>, Int<ROPE>>{}
        ));
    };

    struct SmemLayoutK {
        using CKV = decltype(tile_to_shape(
            GMMA::Layout_K_SW128_Atom<InputT>{},
            Shape<Int<PAGE_BLOCK_SIZE>, Int<CKV>>{}
        ));

        using ROPE = decltype(tile_to_shape(
            GMMA::Layout_K_SW128_Atom<InputT>{},
            Shape<Int<PAGE_BLOCK_SIZE>, Int<ROPE>>{}
        ));
    };

    using SmemLayoutV = decltype(composition(
        typename SmemLayoutK::CKV{},
        make_layout(Shape<Int<CKV>, Int<PAGE_BLOCK_SIZE>>{}, GenRowMajor{})
    ));	// A transposed version of SmemLayoutK

    using SmemLayoutP0 = decltype(tile_to_shape(
        GMMA::Layout_K_SW128_Atom<InputT>{},
        Shape<Int<BLOCK_SIZE_M>, Int<PAGE_BLOCK_SIZE>>{}
    ));

    using rP0Layout = decltype(layout(partition_fragment_C(
        typename TiledMMA_QK::CKV{},
        Shape<Int<BLOCK_SIZE_M>, Int<PAGE_BLOCK_SIZE>>{}
    )));

    struct SharedMemoryPlan {
        template<typename Layout>
        struct CKV_ROPE {
            cute::array_aligned<InputT, cosize_v<typename Layout::CKV>> ckv;
            cute::array_aligned<InputT, cosize_v<typename Layout::ROPE>> rope;
        };

        CKV_ROPE<SmemLayoutQ> smem_sQ;
        CKV_ROPE<SmemLayoutK> smem_sK0;
        CKV_ROPE<SmemLayoutK> smem_sK1;
        cute::array_aligned<InputT, cosize_v<SmemLayoutP0>> smem_sP0;
        cute::array_aligned<float, BLOCK_SIZE_M> smem_sM;
        cute::array_aligned<float, 2*BLOCK_SIZE_M> sL_reduction_wksp;
        cute::array_aligned<float, BLOCK_SIZE_M> smem_sScale0;
        cute::array_aligned<float, BLOCK_SIZE_M> smem_sScale1;
        TMABarrier barriers_K0[HEAD_DIM_K/64];
        TMABarrier barriers_K1[HEAD_DIM_K/64];
        TMABarrierPair barrier_Q;
    };
};

template<
    typename TensorCKV,
    typename TensorRope
>
struct CKV_ROPE {
    __device__ CKV_ROPE(TensorCKV _ckv, TensorRope _rope)
        : ckv{_ckv}, rope{_rope} {}

    TensorCKV ckv;
    TensorRope rope;

    template<typename IndexType>
    __forceinline__ __device__ auto operator()(IndexType i, IndexType j, int block_idx) {
        Tensor _ckv = ckv(i, j, block_idx);
        Tensor _rope = rope(i, j, block_idx);
        return CKV_ROPE<decltype(_ckv), decltype(_rope)>{_ckv, _rope};
    }
};

template<typename T, typename Layout>
__device__ auto get_ckv_rope(T* _ckv, T* _rope) {
    Tensor ckv = make_tensor(make_smem_ptr(_ckv), (typename Layout::CKV){});
    Tensor rope = make_tensor(make_smem_ptr(_rope), (typename Layout::ROPE){});

    return CKV_ROPE<decltype(ckv), decltype(rope)>(ckv, rope);
}

template<
    typename ShapeCKV, typename TMA_CKV,
    typename ShapeRope, typename TMA_ROPE>
struct TMAPair {
    ShapeCKV shape_ckv;
    TMA_CKV ckv;
    ShapeRope shape_rope;
    TMA_ROPE rope;
};

template<
    typename TMA_Q,
    typename TMA_K,
    typename ShapeO, typename TMA_O
>
struct TmaParams {
    TMA_Q tma_Q;
    TMA_K tma_K;
    ShapeO shape_O;
    TMA_O tma_O;
};

enum NamedBarriers : int {
    sScale0Ready = 0,
    sScale1Ready = 1,
    sP0Ready = 2,
    rO1sP0sV0RIssued = 3,
    sMInitialized = 4,
};
