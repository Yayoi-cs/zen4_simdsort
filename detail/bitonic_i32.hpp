#pragma once

#include <immintrin.h>

namespace simdsort::detail {

template <int IMM>
static inline __m512i coex_shuf_i32(__m512i v, __mmask16 keep_min) {
    __m512i p = _mm512_shuffle_epi32(v, static_cast<_MM_PERM_ENUM>(IMM));
    return _mm512_mask_min_epi32(_mm512_max_epi32(v, p), keep_min, v, p);
}

static inline __m512i coex_perm_i32(__m512i v, __m512i idx, __mmask16 keep_min) {
    __m512i p = _mm512_permutexvar_epi32(idx, v);
    return _mm512_mask_min_epi32(_mm512_max_epi32(v, p), keep_min, v, p);
}

static inline __m512i perm_idx_d4() {
    return _mm512_set_epi32(11,10, 9, 8,15,14,13,12, 3, 2, 1, 0, 7, 6, 5, 4);
}
static inline __m512i perm_idx_d8() {
    return _mm512_set_epi32( 7, 6, 5, 4, 3, 2, 1, 0,15,14,13,12,11,10, 9, 8);
}

static inline __m512i sort16_i32_asc(__m512i v) {
    const __m512i p4 = perm_idx_d4();
    const __m512i p8 = perm_idx_d8();

    v = coex_shuf_i32<_MM_PERM_CDAB>(v, 0x9999);
    v = coex_shuf_i32<_MM_PERM_BADC>(v, 0xC3C3);
    v = coex_shuf_i32<_MM_PERM_CDAB>(v, 0xA5A5);
    v = coex_perm_i32(v, p4, 0xF00F);
    v = coex_shuf_i32<_MM_PERM_BADC>(v, 0xCC33);
    v = coex_shuf_i32<_MM_PERM_CDAB>(v, 0xAA55);
    v = coex_perm_i32(v, p8, 0x00FF);
    v = coex_perm_i32(v, p4, 0x0F0F);
    v = coex_shuf_i32<_MM_PERM_BADC>(v, 0x3333);
    v = coex_shuf_i32<_MM_PERM_CDAB>(v, 0x5555);
    return v;
}

static inline __m512i sort16_i32_desc(__m512i v) {
    const __m512i p4 = perm_idx_d4();
    const __m512i p8 = perm_idx_d8();

    v = coex_shuf_i32<_MM_PERM_CDAB>(v, static_cast<__mmask16>(~0x9999));
    v = coex_shuf_i32<_MM_PERM_BADC>(v, static_cast<__mmask16>(~0xC3C3));
    v = coex_shuf_i32<_MM_PERM_CDAB>(v, static_cast<__mmask16>(~0xA5A5));
    v = coex_perm_i32(v, p4, static_cast<__mmask16>(~0xF00F));
    v = coex_shuf_i32<_MM_PERM_BADC>(v, static_cast<__mmask16>(~0xCC33));
    v = coex_shuf_i32<_MM_PERM_CDAB>(v, static_cast<__mmask16>(~0xAA55));
    v = coex_perm_i32(v, p8, static_cast<__mmask16>(~0x00FF));
    v = coex_perm_i32(v, p4, static_cast<__mmask16>(~0x0F0F));
    v = coex_shuf_i32<_MM_PERM_BADC>(v, static_cast<__mmask16>(~0x3333));
    v = coex_shuf_i32<_MM_PERM_CDAB>(v, static_cast<__mmask16>(~0x5555));
    return v;
}

static inline __m512i bitonic_merge_16_asc(__m512i v) {
    const __m512i p4 = perm_idx_d4();
    const __m512i p8 = perm_idx_d8();

    v = coex_perm_i32(v, p8, 0x00FF);
    v = coex_perm_i32(v, p4, 0x0F0F);
    v = coex_shuf_i32<_MM_PERM_BADC>(v, 0x3333);
    v = coex_shuf_i32<_MM_PERM_CDAB>(v, 0x5555);
    return v;
}

static inline void sort32_i32(__m512i& a, __m512i& b) {
    a = sort16_i32_asc(a);
    b = sort16_i32_desc(b);

    __m512i lo = _mm512_min_epi32(a, b);
    __m512i hi = _mm512_max_epi32(a, b);

    a = bitonic_merge_16_asc(lo);
    b = bitonic_merge_16_asc(hi);
}

}
