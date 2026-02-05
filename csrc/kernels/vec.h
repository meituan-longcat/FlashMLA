#include <cuda.h>
#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cutlass/numeric_types.h>

#define FLASH_INLINE inline __attribute__((always_inline)) __device__

namespace swap
{
    template <typename T, size_t vec_size>
    struct vec_t;

    /*
    bf16 vec_t
    */
    template <size_t vec_size>
    struct vec_t<nv_bfloat16, vec_size>
    {
        static_assert(vec_size % 8 == 0, "Invalid vector size: must be multiple of 8 (128 bits)");

        // Each int4 contains 128 btis, that's 8 bf16 elements
        int4 data[vec_size / 8];

        FLASH_INLINE nv_bfloat16& operator[](size_t i) { return reinterpret_cast<nv_bfloat16*>(data)[i]; }
        FLASH_INLINE const nv_bfloat16& operator[](size_t i) const { return reinterpret_cast<const nv_bfloat16*>(data)[i]; }

        FLASH_INLINE nv_bfloat16* ptr() { return reinterpret_cast<nv_bfloat16*>(data); }

        FLASH_INLINE void load(const nv_bfloat16* src)
        {
#pragma unroll
            for (size_t i = 0; i < vec_size / 8; ++i) {
                data[i] = reinterpret_cast<const int4*>(src)[i];
            }
        }

        FLASH_INLINE void store(nv_bfloat16* dst) const
        {
#pragma unroll
            for (size_t i = 0; i < vec_size / 8; ++i) {
                reinterpret_cast<int4*>(dst)[i] = data[i];
            }
        }
        FLASH_INLINE void fill(nv_bfloat16 val) {
#pragma unroll
            for (size_t i = 0; i < vec_size / 8; ++i) {
                *(nv_bfloat162*)(&(data[i].x)) = make_bfloat162(val, val);
                *(nv_bfloat162*)(&(data[i].y)) = make_bfloat162(val, val);
                *(nv_bfloat162*)(&(data[i].z)) = make_bfloat162(val, val);
                *(nv_bfloat162*)(&(data[i].w)) = make_bfloat162(val, val);
            }
        }

        FLASH_INLINE void scale(nv_bfloat16 scale) {
            nv_bfloat162 scale2 = make_bfloat162(scale, scale);

#pragma unroll
            for (size_t i = 0; i < vec_size / 8; ++i) {
                nv_bfloat162* val_ptr = reinterpret_cast<nv_bfloat162*>(&data[i]);
                val_ptr[0] = __hmul2(val_ptr[0], scale2);
                val_ptr[1] = __hmul2(val_ptr[1], scale2);
                val_ptr[2] = __hmul2(val_ptr[2], scale2);
                val_ptr[3] = __hmul2(val_ptr[3], scale2);
            }
        }

        FLASH_INLINE void vec_add(const vec_t& other) {
#pragma unroll
            for (size_t i = 0; i < vec_size / 8; ++i) {
                nv_bfloat162* this_ptr = reinterpret_cast<nv_bfloat162*>(&data[i]);
                const nv_bfloat162* other_ptr = reinterpret_cast<const nv_bfloat162*>(&other.data[i]);
                this_ptr[0] = __hadd2(this_ptr[0], other_ptr[0]);
                this_ptr[1] = __hadd2(this_ptr[1], other_ptr[1]);
                this_ptr[2] = __hadd2(this_ptr[2], other_ptr[2]);
                this_ptr[3] = __hadd2(this_ptr[3], other_ptr[3]);
            }
        }
    };
    template <>
    struct vec_t<nv_bfloat16, 4> {
        uint2 data;

        FLASH_INLINE nv_bfloat16& operator[](size_t i) { return ((nv_bfloat16*)(&data))[i]; }
        FLASH_INLINE const nv_bfloat16& operator[](size_t i) const {
            return ((const nv_bfloat16*)(&data))[i];
        }
        FLASH_INLINE nv_bfloat16* ptr() { return reinterpret_cast<nv_bfloat16*>(&data); }
        FLASH_INLINE void fill(nv_bfloat16 val) {
            *(nv_bfloat162*)(&data.x) = make_bfloat162(val, val);
            *(nv_bfloat162*)(&data.y) = make_bfloat162(val, val);
        };
        FLASH_INLINE void load(const nv_bfloat16* ptr) {
            data = *((uint2*)ptr);
        };
        FLASH_INLINE void store(nv_bfloat16* ptr) const {
            *((uint2*)ptr) = data;
        };
        FLASH_INLINE void vec_add(const vec_t& other) {
            nv_bfloat162* this_ptr = reinterpret_cast<nv_bfloat162*>(&data);
            const nv_bfloat162* other_ptr = reinterpret_cast<const nv_bfloat162*>(&other.data);
            this_ptr[0] = __hadd2(this_ptr[0], other_ptr[0]);
            this_ptr[1] = __hadd2(this_ptr[1], other_ptr[1]);
        }
    };


    template<>
    struct vec_t<half, 4> {
        uint2 data;

        FLASH_INLINE half& operator[](size_t i) { return ((half*)(&data))[i]; }
        FLASH_INLINE const half& operator[](size_t i) const { return ((const half*)(&data))[i]; }
        FLASH_INLINE half* ptr() { return reinterpret_cast<half*>(&data); }
        FLASH_INLINE void fill(half val) {
            *(half2*)(&data.x) = make_half2(val, val);
            *(half2*)(&data.y) = make_half2(val, val);
        };
        FLASH_INLINE void load(const half* ptr) {
            data = *((uint2*)ptr);
        };
        FLASH_INLINE void store(half* ptr) const {
            *((uint2*)ptr) = data;
        };
        FLASH_INLINE void vec_add(const vec_t& other) {
            half2* this_ptr = reinterpret_cast<half2*>(&data);
            const half2* other_ptr = reinterpret_cast<const half2*>(&other.data);
            this_ptr[0] = __hadd2(this_ptr[0], other_ptr[0]);
            this_ptr[1] = __hadd2(this_ptr[1], other_ptr[1]);
        }
    };

    template <size_t vec_size>
    struct vec_t<half, vec_size>
    {
        static_assert(vec_size % 8 == 0, "Invalid vector size: must be multiple of 8 (128 bits)");

        int4 data[vec_size / 8];

        FLASH_INLINE half& operator[](size_t i) { return reinterpret_cast<half*>(data)[i]; }
        FLASH_INLINE const half& operator[](size_t i) const { return reinterpret_cast<const half*>(data)[i]; }

        FLASH_INLINE half* ptr() { return reinterpret_cast<half*>(data); }

        FLASH_INLINE void load(const half* src)
        {
#pragma unroll
            for (size_t i = 0; i < vec_size / 8; ++i) {
                data[i] = reinterpret_cast<const int4*>(src)[i];
            }
        }

        FLASH_INLINE void store(half* dst) const
        {
#pragma unroll
            for (size_t i = 0; i < vec_size / 8; ++i) {
                reinterpret_cast<int4*>(dst)[i] = data[i];
            }
        }

        FLASH_INLINE void fill(half val) {
#pragma unroll
            for (size_t i = 0; i < vec_size / 8; ++i) {
                *(half2*)(&(data[i].x)) = make_half2(val, val);
                *(half2*)(&(data[i].y)) = make_half2(val, val);
                *(half2*)(&(data[i].z)) = make_half2(val, val);
                *(half2*)(&(data[i].w)) = make_half2(val, val);
            }
        }

        FLASH_INLINE void scale_elements(half scale) {
            half2 scale2 = __half2half2(scale);
#pragma unroll
            for (size_t i = 0; i < vec_size / 8; ++i) {
                half2* h2_ptr = reinterpret_cast<half2*>(&data[i]);
                h2_ptr[0] = __hmul2(h2_ptr[0], scale2);
                h2_ptr[1] = __hmul2(h2_ptr[1], scale2);
                h2_ptr[2] = __hmul2(h2_ptr[2], scale2);
                h2_ptr[3] = __hmul2(h2_ptr[3], scale2);
            }
        }
        FLASH_INLINE void vec_add(const vec_t& other) {
#pragma unroll
            for (size_t i = 0; i < vec_size / 8; ++i) {
                half2* this_ptr = reinterpret_cast<half2*>(&data[i]);
                const half2* other_ptr = reinterpret_cast<const half2*>(&other.data[i]);
                this_ptr[0] = __hadd2(this_ptr[0], other_ptr[0]);
                this_ptr[1] = __hadd2(this_ptr[1], other_ptr[1]);
                this_ptr[2] = __hadd2(this_ptr[2], other_ptr[2]);
                this_ptr[3] = __hadd2(this_ptr[3], other_ptr[3]);
            }
        }
    };


    template <size_t vec_size>
    struct vec_t<float, vec_size> {
        static_assert(vec_size % 4 == 0, "Invalid vector size");
        float4 data[vec_size / 4];

        FLASH_INLINE float& operator[](size_t i) { return ((float*)(data))[i]; }
        FLASH_INLINE const float& operator[](size_t i) const { return ((const float*)(data))[i]; }
        FLASH_INLINE float* ptr() { return reinterpret_cast<float*>(&data); }
        FLASH_INLINE void fill(float val) {
#pragma unroll
            for (size_t i = 0; i < vec_size / 4; ++i) {
                data[i] = make_float4(val, val, val, val);
            }
        }
        FLASH_INLINE void load(const float* ptr) {
#pragma unroll
            for (size_t i = 0; i < vec_size / 4; ++i) {
                data[i] = ((float4*)ptr)[i];
            }
        }
        FLASH_INLINE void store(float* ptr) const {
#pragma unroll
            for (size_t i = 0; i < vec_size / 4; ++i) {
                ((float4*)ptr)[i] = data[i];
            }
        }
        FLASH_INLINE void scale(float scale) {
#pragma unroll
            for (size_t i = 0; i < vec_size / 4; ++i) {
                data[i].x *= scale;
                data[i].y *= scale;
                data[i].z *= scale;
                data[i].w *= scale;
            }
        }

        FLASH_INLINE void vec_add(const vec_t& other) {
#pragma unroll
            for (size_t i = 0; i < vec_size / 4; ++i) {
                data[i].x += other.data[i].x;
                data[i].y += other.data[i].y;
                data[i].z += other.data[i].z;
                data[i].w += other.data[i].w;
            }
        }
    };
}
