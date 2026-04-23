#pragma once

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <immintrin.h>
#include <memory>

#include "bitonic_i32.hpp"
#include "partition_i32.hpp"

namespace simdsort::detail {

static inline int median_of_3(int a, int b, int c) {
    if (a < b) {
        if (b < c) return b;
        return (a < c) ? c : a;
    } else {
        if (a < c) return a;
        return (b < c) ? c : b;
    }
}

static inline int pick_pivot(const int* l, const int* r) {
    const std::size_t n = static_cast<std::size_t>(r - l);
    return median_of_3(l[0], l[n / 2], l[n - 1]);
}

static inline void sort_base_case_i32(int* l, int* r) {
    const std::size_t n = static_cast<std::size_t>(r - l);
    if (n < 2) return;

    if (n <= 16) {
        const __mmask16 mask = static_cast<__mmask16>((1u << n) - 1u);
        __m512i v = _mm512_mask_loadu_epi32(_mm512_set1_epi32(INT32_MAX), mask, l);
        v = sort16_i32_asc(v);
        _mm512_mask_storeu_epi32(l, mask, v);
        return;
    }

    __m512i a = _mm512_loadu_si512(l);
    const std::size_t m = n - 16;
    const __mmask16 bmask = static_cast<__mmask16>((1u << m) - 1u);
    __m512i b = _mm512_mask_loadu_epi32(_mm512_set1_epi32(INT32_MAX), bmask, l + 16);

    sort32_i32(a, b);

    _mm512_storeu_si512(l, a);
    _mm512_mask_storeu_epi32(l + 16, bmask, b);
}

static void quicksort_i32_impl(int* l, int* r, int* scratch, int depth_limit) {
    while (r - l > 32) {
        if (depth_limit-- <= 0) {
            std::make_heap(l, r);
            std::sort_heap(l, r);
            return;
        }

        const int pivot = pick_pivot(l, r);
        int* mid = partition_i32(l, r, pivot, scratch);

        if (mid == l) {
            int* p = l;
            while (p < r && *p == pivot) ++p;
            if (p == r) return;
            l = p;
            continue;
        }

        if (mid - l < r - mid) {
            quicksort_i32_impl(l, mid, scratch, depth_limit);
            l = mid;
        } else {
            quicksort_i32_impl(mid, r, scratch, depth_limit);
            r = mid;
        }
    }
    sort_base_case_i32(l, r);
}

inline void quicksort_i32(int* l, int* r) {
    const std::size_t n = static_cast<std::size_t>(r - l);
    if (n < 2) return;

    const std::size_t scratch_bytes = n * sizeof(int) + 64;
    int* scratch = static_cast<int*>(std::malloc(scratch_bytes));
    if (!scratch) std::abort();
    std::unique_ptr<int, void(*)(void*)> scratch_guard(scratch, std::free);

    int depth = 0;
    for (std::size_t x = n; x > 1; x >>= 1) depth += 2;

    quicksort_i32_impl(l, r, scratch, depth);
}

}
