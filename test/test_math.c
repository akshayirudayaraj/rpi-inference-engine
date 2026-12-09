#include <stdio.h>

#include "utils.h"

// utils.h uses the names sqrt, exp and abs, thus math.h cannot be included here
float sqrtf(float);
float expf(float);

static int check(const char* name, float32 worst, float32 worst_at, float32 tol) {
  int passed = worst <= tol;
  printf("%s %-5s max rel error %.3e at x = %g (tol %.1e)\n",
    passed ? "ok  " : "FAIL", name, worst, worst_at, tol);
  return passed;
}

static int test_sqrt() {
  float32 worst = 0;
  float32 worst_at = 0;
  for (float32 x = 0.001f; x < 1000.0f; x *= 1.001f) {
    float32 want = sqrtf(x);
    float32 error = abs(sqrt(x) - want) / want;
    if (!(error <= worst)) {
      worst = error;
      worst_at = x;
    }
  }
  return check("sqrt", worst, worst_at, 0.0f);
}

static int test_exp() {
  float32 worst = 0;
  float32 worst_at = 0;
  for (float32 x = -22.0f; x <= 22.0f; x += 0.001f) {
    float32 want = expf(x);
    float32 error = abs(exp(x) - want) / want;
    if (!(error <= worst)) {
      worst = error;
      worst_at = x;
    }
  }
  return check("exp", worst, worst_at, 1e-5f);
}

int main() {
  int passed = 1;
  if (!test_sqrt()) passed = 0;
  if (!test_exp()) passed = 0;

  return passed ? 0 : 1;
}
