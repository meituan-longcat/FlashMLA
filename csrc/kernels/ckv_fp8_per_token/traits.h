#pragma once

#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_types.h>
#include <cutlass/barrier.h>

#include "config.h"

using TMABarrier = cutlass::arch::ClusterTransactionBarrier;
using namespace cute;

struct TMABarrierGroup {
    TMABarrier ckv;
    TMABarrier ckv_scale;
    TMABarrier rope;
};

template<typename InputT_, typename CkvT_>
struct Traits {
    using InputT = InputT_;
    using CkvT = CkvT_;
    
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
            GMMA::ss_op_selector<CkvT, CkvT, float, Shape<Int<BLOCK_SIZE_M>, Int<PAGE_BLOCK_SIZE>, Int<CKV>>, GMMA::Major::K, GMMA::Major::K>(),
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

    static constexpr GMMA::Major PV_Major = std::is_same_v<CkvT, InputT> ? GMMA::Major::MN : GMMA::Major::K;
    using TiledMMA_PV_LocalP = decltype(make_tiled_mma(
        GMMA::rs_op_selector<CkvT, CkvT, float, Shape<Int<BLOCK_SIZE_M>, Int<HEAD_DIM_V/2>, Int<PAGE_BLOCK_SIZE>>, GMMA::Major::K, PV_Major>(),
        Layout<Shape<_1, _1, _1>>{}
    ));

    using TiledMMA_PV_RemoteP = decltype(make_tiled_mma(
        GMMA::ss_op_selector<CkvT, CkvT, float, Shape<Int<BLOCK_SIZE_M>, Int<HEAD_DIM_V/2>, Int<PAGE_BLOCK_SIZE>>, GMMA::Major::K, PV_Major>(),
        Layout<Shape<_1, _1, _1>>{}
    ));

    struct SmemLayoutQ {
        using CKV_Layout = decltype(tile_to_shape(
            GMMA::Layout_K_SW128_Atom<CkvT>{},
            Shape<Int<BLOCK_SIZE_M>, Int<CKV>>{}
        ));
        using CKV_Scale_Layout = decltype(make_layout(
            Shape<Int<1>, Int<BLOCK_SIZE_M>>{}, GenRowMajor{}
        ));

        using ROPE_Layout = decltype(tile_to_shape(
            GMMA::Layout_K_SW128_Atom<InputT>{},
            Shape<Int<BLOCK_SIZE_M>, Int<ROPE>>{}
        ));
    };

    struct SmemLayoutK {
        using CKV_Layout = decltype(tile_to_shape(
            GMMA::Layout_K_SW128_Atom<CkvT>{},
            Shape<Int<PAGE_BLOCK_SIZE>, Int<CKV>>{}
        ));
        using CKV_Scale_Layout = decltype(make_layout(
            Shape<Int<1>, Int<PAGE_BLOCK_SIZE>>{}, GenRowMajor{}
        ));
        using CKV_Layout_Half = decltype(tile_to_shape(
            GMMA::Layout_K_SW128_Atom<CkvT>{},
            Shape<Int<PAGE_BLOCK_SIZE>, Int<CKV/2>>{}
        ));

        using ROPE_Layout = decltype(tile_to_shape(
            GMMA::Layout_K_SW128_Atom<InputT>{},
            Shape<Int<PAGE_BLOCK_SIZE>, Int<ROPE>>{}
        ));
    };

    using SwizzleT = std::conditional_t<
        sizeof(CkvT) * PAGE_BLOCK_SIZE % 128 == 0,
        GMMA::Layout_K_SW128_Atom<CkvT>,
        std::conditional_t<
            sizeof(CkvT) * PAGE_BLOCK_SIZE % 64 == 0,
            GMMA::Layout_K_SW64_Atom<CkvT>,
            GMMA::Layout_K_SW32_Atom<CkvT>
        >
    >;

    using SmemLayoutV = decltype(tile_to_shape(
        SwizzleT{},
        Shape<Int<CKV>, Int<PAGE_BLOCK_SIZE>>{}
    ));
    using SmemLayoutVHalf = decltype(tile_to_shape(
        SwizzleT{},
        Shape<Int<CKV/2>, Int<PAGE_BLOCK_SIZE>>{}
    ));

    using SmemLayoutP0 = decltype(tile_to_shape(
        SwizzleT{},
        Shape<Int<BLOCK_SIZE_M>, Int<PAGE_BLOCK_SIZE>>{}
    ));

    using rP0Layout = decltype(layout(partition_fragment_C(
        typename TiledMMA_QK::CKV{},
        Shape<Int<BLOCK_SIZE_M>, Int<PAGE_BLOCK_SIZE>>{}
    )));

    struct SharedMemoryPlan {
        template<typename Layout>
        struct CKV_ROPE {
            cute::array_aligned<CkvT, cosize_v<typename Layout::CKV_Layout>> ckv;
            cute::array_aligned<InputT, cosize_v<typename Layout::ROPE_Layout>> rope;
        };

        CKV_ROPE<SmemLayoutQ> smem_sQ;
        CKV_ROPE<SmemLayoutK> smem_sK0;
        CKV_ROPE<SmemLayoutK> smem_sK1;
        cute::array_aligned<CkvT, cosize_v<SmemLayoutV>> smem_sVt0;
        cute::array_aligned<CkvT, cosize_v<SmemLayoutV>> smem_sVt1;
        cute::array_aligned<CkvT, cosize_v<SmemLayoutP0>> smem_sP0;
        cute::array_aligned<float, cosize_v<typename SmemLayoutQ::CKV_Scale_Layout>> smem_sQ_ckv_scale;
        cute::array_aligned<float, cosize_v<typename SmemLayoutK::CKV_Scale_Layout>> smem_sK0_ckv_scale;
        cute::array_aligned<float, cosize_v<typename SmemLayoutK::CKV_Scale_Layout>> smem_sK1_ckv_scale;
        cute::array_aligned<float, BLOCK_SIZE_M> smem_sM;
        cute::array_aligned<float, BLOCK_SIZE_M> smem_sPs;
        cute::array_aligned<float, 2*BLOCK_SIZE_M> sL_reduction_wksp;
        cute::array_aligned<float, BLOCK_SIZE_M> smem_sScale0;
        cute::array_aligned<float, BLOCK_SIZE_M> smem_sScale1;
        TMABarrier barriers_K0[HEAD_DIM_V/128 + 2];
        TMABarrier barriers_K1[HEAD_DIM_V/128 + 2];
        TMABarrierGroup barrier_Q;
    };
};

template<
    typename TensorCKV,
    typename TensorCKVScale,
    typename TensorRope
>
struct CKV_ROPE {
    __device__ CKV_ROPE(TensorCKV _ckv, TensorCKVScale _ckv_scale, TensorRope _rope)
        : ckv{_ckv}, ckv_scale{_ckv_scale}, rope{_rope} {}

    TensorCKV ckv;
    TensorCKVScale ckv_scale;
    TensorRope rope;

    template<typename IndexType>
    __forceinline__ __device__ auto operator()(IndexType i, IndexType j, int block_idx) {
        Tensor _ckv = ckv(i, j, block_idx);
        Tensor _ckv_scale = ckv_scale(block_idx, i);
        Tensor _rope = rope(i, j, block_idx);
        return CKV_ROPE<decltype(_ckv), decltype(_ckv_scale), decltype(_rope)>{_ckv, _ckv_scale, _rope};
    }
};

template<typename T, typename Layout>
__device__ auto get_ckv_rope(typename T::CkvT* _ckv, float* _ckv_scale, typename T::InputT* _rope) {
    Tensor ckv = make_tensor(make_smem_ptr(_ckv), (typename Layout::CKV_Layout){});
    Tensor ckv_scale = make_tensor(make_smem_ptr(_ckv_scale), (typename Layout::CKV_Scale_Layout){});
    Tensor rope = make_tensor(make_smem_ptr(_rope), (typename Layout::ROPE_Layout){});

    return CKV_ROPE<decltype(ckv), decltype(ckv_scale), decltype(rope)>(ckv, ckv_scale, rope);
}

template<typename TensorM, typename TensorPs>
struct sM_sPs {
    __device__ sM_sPs(TensorM _sM, TensorPs _sPs) : m{_sM}, p{_sPs} {}
    TensorM m;
    TensorPs p;
};

template<typename LayoutM>
__device__ auto get_sM_sPs(float* sm_ptr, float* sps_ptr) {
    Tensor sM = make_tensor(make_smem_ptr(sm_ptr), LayoutM{});
    Tensor sPs = make_tensor(make_smem_ptr(sps_ptr), LayoutM{});
    return sM_sPs(sM, sPs);
}

template<
    typename ShapeCKV, typename TMA_CKV,
    typename ShapeCKV_Scale, typename TMA_CKV_Scale,
    typename ShapeRope, typename TMA_ROPE>
struct TMAGroup {
    ShapeCKV shape_ckv;
    TMA_CKV ckv;
    ShapeCKV_Scale shape_ckv_scale;
    TMA_CKV_Scale ckv_scale;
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
    sV0LoobReady = 5,
    sV0RoobReady = 6,
    sV1LoobReady = 7,
    sV1RoobReady = 8,
};
