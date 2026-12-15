#ifndef _UTILS_H
#define _UTILS_H

#include "platform.h"
#include "types.h"
#include <float.h>
#include <stddef.h>

#define LN_2 0.6931471f
#define EXP_APPROX_NUM_POWERS 8
#define MAX_EXP_QUOTIENT 31

#define STRINGIFY_VALUE(x) #x
#define STRINGIFY(x) STRINGIFY_VALUE(x)
#define ASSERT_MESSAGE(cond) __FILE__ ":" STRINGIFY(__LINE__) ": assert failed: " #cond "\n"

#ifdef NDEBUG
#define ASSERT(cond) ((void) 0)
#else
#define ASSERT(cond) \
  do { \
    if (!(cond)) { \
      plat_print_text(ASSERT_MESSAGE(cond), (int) sizeof(ASSERT_MESSAGE(cond)) - 1); \
      plat_halt(1); \
    } \
  } while (0)
#endif

void* memcpy(void* dest, const void* src, size_t n);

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

static inline float32 max(float32 l[], uint32 len_arr) {
  float32 largest = -__builtin_inff();
  for (uint32 i = 0; i < len_arr; i++) {
    if (l[i] > largest) largest = l[i];
  }
  return largest;
}

static inline uint32 argmax(float32 l[], uint32 len_arr) {
  uint32 largest_idx = 0;
  for (uint32 i = 1; i < len_arr; i++) {
    if (l[i] > l[largest_idx]) largest_idx = i;
  }
  return largest_idx;
}

static inline float32 sqrt(float32 x) {
  float32 result;
  __asm__("fsqrt %s0, %s1" : "=w" (result) : "w" (x));
  return result;
}

static inline float32 abs(float32 x) {
  return (x > 0) ? x : -x;
}

static inline float32 sign(float32 x) {
  return (x >= 0) ? 1 : -1;
}

static inline float32 approx_exp_for_small_x(float32 x) {
  float32 powers[EXP_APPROX_NUM_POWERS];
  int32 coefficients[EXP_APPROX_NUM_POWERS];

  for (int i = 0; i < EXP_APPROX_NUM_POWERS; i++) {
    if (i == 0) {
      powers[i] = 1;
      coefficients[i] = 1;
    } else {
      powers[i] = powers[i-1] * x;
      coefficients[i] = i * coefficients[i-1]; // factorial
    }
  }

  float32 sum = 0;
  for (int i = 0; i < EXP_APPROX_NUM_POWERS; i++) {
    sum += powers[i] / coefficients[i];
  }

  return sum;
}

// |x| must be smaller than about 1.4e9. accurate to about 5e-6 for |x| < 22.18.
// 
// looots of tricks
static inline float32 exp(float32 x) {
  // write x as k * ln(2) + r
  int32 quotient = (int32) (x / LN_2);
  float32 remainder = x - quotient * LN_2;

  // exp(x) = exp(k * ln(2)) * exp(r)
  // = exp(ln(2))^k * exp(r) = 2^k * exp(r)

  if (quotient > MAX_EXP_QUOTIENT) {
    return __builtin_inff();
  } else if (quotient < -MAX_EXP_QUOTIENT) {
    return 0;
  }

  float32 two_to_k;
  if (quotient > 0) {
    two_to_k = 1U << quotient;
  } else {
    two_to_k = 1.0f / (1U << -quotient);
  }

  return two_to_k * approx_exp_for_small_x(remainder);
}

#endif // _UTILS_H