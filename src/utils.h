#ifndef _UTILS_H
#define _UTILS_H

#include "types.h"

static inline bool in_range_inclusive(uint32 x, uint32 min, uint32 max) {
  return x >= min && x <= max && min <= max;
}

static inline uint64 product(uint32 l[], uint32 len_arr) {
  uint64 prod = 1;
  for (uint32 i = 0; i < len_arr; i++) {
    prod *= l[i];
  }
  return prod;
}

static inline float32 sqrt(float32 x) {
  float32 result;
  __asm__("fsqrt %s0, %s1" : "=w" (result) : "w" (x));
  return result;
}

#endif // _UTILS_H