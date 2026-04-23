#pragma once

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <immintrin.h>

namespace simdsort::detail {

static inline void compress_store_i32(int* dst, __mmask16 m, __m512i v) {
    const int cnt = __builtin_popcount(static_cast<unsigned>(m));
    __m512i packed = _mm512_maskz_compress_epi32(m, v);
    const __mmask16 store_mask =
        static_cast<__mmask16>((1u << cnt) - 1u);
    _mm512_mask_storeu_epi32(dst, store_mask, packed);
}

static inline int* partition_i32(int* l, int* r, int pivot, int* scratch) {
    const std::size_t n = static_cast<std::size_t>(r - l);

    if (n < 32) {
        int* p = l;
        for (int* it = l; it != r; ++it) {
            if (*it < pivot) std::swap(*it, *p++);
        }
        return p;
    }

    const __m512i vpivot = _mm512_set1_epi32(pivot);
    std::size_t lo = 0;
    std::size_t hi = n;

    std::size_t i = 0;

    for (; i + 32 <= n; i += 32) {
        _mm_prefetch(reinterpret_cast<const char*>(l + i + 128), _MM_HINT_T0);

        __m512i v0 = _mm512_loadu_si512(l + i);
        __m512i v1 = _mm512_loadu_si512(l + i + 16);

        __mmask16 lt0 = _mm512_cmplt_epi32_mask(v0, vpivot);
        __mmask16 lt1 = _mm512_cmplt_epi32_mask(v1, vpivot);

        int cnt0 = __builtin_popcount(static_cast<unsigned>(lt0));
        int cnt1 = __builtin_popcount(static_cast<unsigned>(lt1));

        compress_store_i32(scratch + lo, lt0, v0);
        compress_store_i32(scratch + lo + cnt0, lt1, v1);
        lo += static_cast<std::size_t>(cnt0 + cnt1);

        hi -= static_cast<std::size_t>(16 - cnt0);
        compress_store_i32(scratch + hi,
                           static_cast<__mmask16>(~lt0), v0);
        hi -= static_cast<std::size_t>(16 - cnt1);
        compress_store_i32(scratch + hi,
                           static_cast<__mmask16>(~lt1), v1);
    }

    if (i + 16 <= n) {
        __m512i v = _mm512_loadu_si512(l + i);
        __mmask16 lt = _mm512_cmplt_epi32_mask(v, vpivot);
        int cnt = __builtin_popcount(static_cast<unsigned>(lt));
        compress_store_i32(scratch + lo, lt, v);
        hi -= static_cast<std::size_t>(16 - cnt);
        compress_store_i32(scratch + hi, static_cast<__mmask16>(~lt), v);
        lo += static_cast<std::size_t>(cnt);
        i += 16;
    }

    if (i < n) {
        const std::size_t tail_n = n - i;
        const __mmask16 tail_mask =
            static_cast<__mmask16>((1u << tail_n) - 1u);

        __m512i v = _mm512_maskz_loadu_epi32(tail_mask, l + i);
        __mmask16 lt = _mm512_cmplt_epi32_mask(v, vpivot) & tail_mask;
        __mmask16 ge = static_cast<__mmask16>(~lt) & tail_mask;
        int cnt_lt = __builtin_popcount(static_cast<unsigned>(lt));
        int cnt_ge = __builtin_popcount(static_cast<unsigned>(ge));

        compress_store_i32(scratch + lo, lt, v);
        hi -= static_cast<std::size_t>(cnt_ge);
        compress_store_i32(scratch + hi, ge, v);
        lo += static_cast<std::size_t>(cnt_lt);
    }

    std::memcpy(l, scratch, n * sizeof(int));
    return l + lo;
}

}
