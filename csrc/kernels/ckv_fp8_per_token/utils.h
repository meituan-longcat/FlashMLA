#pragma once

#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
using namespace cute;

#define CHECK_CUDA(call)                                                                                  \
    do {                                                                                                  \
        cudaError_t status_ = call;                                                                       \
        if (status_ != cudaSuccess) {                                                                     \
            fprintf(stderr, "CUDA error (%s:%d): %s\n", __FILE__, __LINE__, cudaGetErrorString(status_)); \
            exit(1);                                                                              \
        }                                                                                                 \
    } while(0)

#define CHECK_CUDA_KERNEL_LAUNCH() CHECK_CUDA(cudaGetLastError())


#define FLASH_ASSERT(cond)                                                                                \
    do {                                                                                                  \
        if (not (cond)) {                                                                                 \
            fprintf(stderr, "Assertion failed (%s:%d): %s\n", __FILE__, __LINE__, #cond);                 \
            exit(1);                                                                                      \
        }                                                                                                 \
    } while(0)


#define FLASH_DEVICE_ASSERT(cond)                                                                         \
    do {                                                                                                  \
        if (not (cond)) {                                                                                 \
            printf("Assertion failed (%s:%d): %s\n", __FILE__, __LINE__, #cond);                          \
            asm("trap;");                                                                                 \
        }                                                                                                 \
    } while(0)

#define println(fmt, ...) { print(fmt, ##__VA_ARGS__); print("\n"); }


template <int kBlockN, int kHeadDim>
struct SmemTransposeFp8_64x128 {
    static_assert((kBlockN % 64 == 0) && (kHeadDim % 128 == 0));

    using Element = cutlass::float_e4m3_t;
    using TransposeShapeAtomV = Shape<_64, _128>;
    using SmemLayoutAtomV = decltype(tile_to_shape(GMMA::Layout_K_SW128_Atom<Element>{}, TransposeShapeAtomV{}));
    using SmemLayoutV =
        decltype(tile_to_shape(SmemLayoutAtomV{},
                 Shape<Int<kBlockN>, Int<kHeadDim>>{}));

    // for fp8 in-kernel transpose -- src layout
    using SmemLayoutDivideV = decltype(tiled_divide(SmemLayoutV{}, TransposeShapeAtomV{}));
    using SmemShapeLDSM = Shape<Shape<_8, _8>, Shape<_16, _8>>;
    using FactoringShapeV = decltype(make_shape(SmemShapeLDSM{}, shape<1>(SmemLayoutDivideV{}), shape<2>(SmemLayoutDivideV{})));
    using SmemLayoutTransposeV = decltype(composition(SmemLayoutDivideV{}, make_layout(FactoringShapeV{})));

    // For fp8, this is the memory transpose.
    using TransposeShapeAtomVt = Shape<_64, _64>;
    using SmemLayoutAtomVt = decltype(tile_to_shape(GMMA::Layout_K_SW64_Atom<Element>{}, TransposeShapeAtomVt{}));
    using SmemLayoutVt =
        decltype(tile_to_shape(SmemLayoutAtomVt{},
                 Shape<Int<kHeadDim>, Int<kBlockN>>{}));

    // for fp8 in-kernel transpose -- dst layout
    using SmemLayoutVtTrans = decltype(composition(
        SmemLayoutVt{}, make_ordered_layout(product_each(shape(SmemLayoutV{})), Step<_2, _1>{})));
    using SmemLayoutDivideVt = decltype(tiled_divide(SmemLayoutVtTrans{}, TransposeShapeAtomV{}));
    using SmemShapeSTSM = Shape<Shape<_16, _4>, Shape<_16, _8>>;
    using FactoringShapeVt = decltype(make_shape(SmemShapeSTSM{}, shape<1>(SmemLayoutDivideVt{}), shape<2>(SmemLayoutDivideVt{})));
    using SmemLayoutTransposeVt = decltype(composition(SmemLayoutDivideVt{}, make_layout(FactoringShapeVt{})));


    using ldsm_thread_shape = Shape<_4, _1, _8, _4>;
    using ldsm_value_shape = Shape<_2, _8, _2, _1>;
    using ldsm_value_stride = Stride<_2, _4, _1, _0>;
    using TiledCopyLDSM = decltype(make_tiled_copy(Copy_Atom<SM75_U16x8_LDSM_T, Element>{}, Layout<ldsm_thread_shape>{},
                                                    Layout<ldsm_value_shape, ldsm_value_stride>{}));
    TiledCopyLDSM tiled_copy_ldsm;

    using stsm_thread_shape = Shape<_4, _1, _8, _4>;
    // using stsm_thread_stride = Stride<_1, _0, _4, _32>;
    using stsm_value_shape = Shape<_4, _4, _2, _1>;
    using stsm_value_stride = Stride<_1, _8, _4, _0>;

    using TiledCopySTSM = decltype(make_tiled_copy(Copy_Atom<SM90_U32x4_STSM_N, Element>{}, Layout<stsm_thread_shape>{},
                                                    Layout<stsm_value_shape, stsm_value_stride>{}));
    TiledCopySTSM tiled_copy_stsm;

    template <class SmemTensor, class SmemTensorOut>
    CUTLASS_DEVICE void transpose(SmemTensor &&s_in, SmemTensorOut &&s_out) {
        using namespace cute;

        auto tid = threadIdx.x % cutlass::NumThreadsPerWarpGroup;
        auto thr_copy_ldsm = tiled_copy_ldsm.get_thread_slice(tid);
        auto thr_copy_stsm = tiled_copy_stsm.get_thread_slice(tid);

        auto tXsX = thr_copy_ldsm.partition_S(s_in);
        auto tXrX = make_tensor<Element>(shape(tXsX));
        auto tXsX_out = thr_copy_stsm.partition_D(s_out);

        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size<4>(tXrX); ++i) {
            auto tS = tXsX(_, _0{}, _0{}, _0{}, i);
            auto tR = tXrX(_, _0{}, _0{}, _0{}, i);
            auto tO = tXsX_out(_, _0{}, _0{}, _0{}, i);
            cute::copy(tiled_copy_ldsm, tS, tR);
            auto data = tR.data();
            CUTLASS_PRAGMA_UNROLL
            for (int n = 0; n < size(tR); n += 8) {
                uint32_t *data_32bit = reinterpret_cast<uint32_t *>(&data[n]);
                auto upper = data_32bit[0];
                auto lower = data_32bit[1];
                data_32bit[0] = __byte_perm(upper, lower, 0x6420);
                data_32bit[1] = __byte_perm(upper, lower, 0x7531);
            }
            cute::copy(tiled_copy_stsm, tR, tO);
        }
    }
};


template<
    typename T,
    typename TensorSrc,
    typename TensorDst
>
CUTLASS_DEVICE void fp8_transpose_v(
    TensorSrc& src_tensor,
    TensorDst& dst_tensor)
{
    // every tile: (64, 128)
    using Fp8Trans  = SmemTransposeFp8_64x128<T::PAGE_BLOCK_SIZE, T::CKV/2>;
    Fp8Trans trans;
    Tensor src = cute::as_position_independent_swizzle_tensor(
        make_tensor(make_smem_ptr(src_tensor.data()),
                    typename Fp8Trans::SmemLayoutTransposeV{}));

    Tensor dst = cute::as_position_independent_swizzle_tensor(
        make_tensor(make_smem_ptr(dst_tensor.data()),
                    typename Fp8Trans::SmemLayoutTransposeVt{}));
    CUTLASS_PRAGMA_UNROLL
    for (int tile_id = 0; tile_id < size<2>(src); tile_id++) {
        trans.transpose(
            flatten(src(_, _0{}, tile_id)),
            flatten(dst(_, _0{}, tile_id))
        );
    }
}
