#pragma once

#include <cstddef>

#include "detail/quicksort_i32.hpp"

namespace simdsort {

inline void sort(int* begin, int* end) {
    detail::quicksort_i32(begin, end);
}

inline void sort(int* data, std::size_t n) {
    detail::quicksort_i32(data, data + n);
}

}
