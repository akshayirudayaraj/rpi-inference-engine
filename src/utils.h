#ifndef _UTILS_H
#define _UTILS_H

#include <stdint.h>

static inline bool in_range_inclusive(uint32_t x, uint32_t min, uint32_t max) {
  return x >= min && x <= max && min <= max;
}

static inline uint64_t product(uint32_t l[], uint32_t len_arr) {
  uint64_t prod = 1;
  for (uint32_t i = 0; i < len_arr; i++) {
    prod *= l[i];
  }
  return prod;
}

#endif // _UTILS_H