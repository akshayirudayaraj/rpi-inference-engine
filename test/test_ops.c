#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "model.h"
#include "ops.h"
#include "platform.h"
#include "ref.h"

static int check_close(const char* name, const float32* got, const float32* want, uint32 count, float32 tol) {
  float32 worst = 0;
  for (uint32 i = 0; i < count; i++) {
    float32 diff = fabsf(got[i] - want[i]);
    if (!(diff <= worst)) worst = diff;
  }

  int passed = worst <= tol;
  printf("%s %-14s max abs diff %.3e (tol %.1e)\n", passed ? "ok  " : "FAIL", name, worst, tol);
  return passed;
}

static int test_matvec() {
  float32 matrix_values[] = {1, 2, 3, 4, 5, 6};
  float32 vector_values[] = {1, 2, 3};
  float32 want[] = {14, 32};

  tensor_t matrix = {.n_dims = 2, .dims = {2, 3}, .values = matrix_values};
  tensor_t vector = {.n_dims = 1, .dims = {3}, .values = vector_values};

  tensor_t result;
  float32 result_buf[2];
  if (matrix_vector_product(matrix, vector, &result, result_buf) != 0) return 0;
  if (result.n_dims != 1 || result.dims[0] != 2) return 0;

  return check_close("matvec 2x3", result.values, want, 2, 0.0f);
}

static int test_softmax(const char* name, float32* scores, const float32* want) {
  tensor_t x = {.n_dims = 1, .dims = {3}, .values = scores};

  tensor_t result;
  float32 result_buf[3];
  if (stable_softmax(x, &result, result_buf) != 0) return 0;

  return check_close(name, result.values, want, 3, 1e-5f);
}

// rmsnorm of each reference embedding row with the layer 0 attention gain
static int test_rms_norm(const llama_2_model_t* model) {
  size_t num_values;
  float32* emb = ref_load_f32("emb", &num_values);
  uint32 dim = model->model_config.generic_model_config.dim;

  tensor_t gains;
  if (view_layer(model->attn_rmsnorm_gain, 0, &gains) != 0) return 0;

  float32* result_buf = malloc(num_values * sizeof(float32));
  for (size_t offset = 0; offset < num_values; offset += dim) {
    tensor_t x = {.n_dims = 1, .dims = {dim}, .values = emb + offset};
    tensor_t result;
    if (rms_norm(x, gains, &result, result_buf + offset) != 0) return 0;
  }

  int passed = ref_check("l0.attn_norm", result_buf, num_values, 1e-4f);

  free(emb);
  free(result_buf);
  return passed;
}

int main() {
  const void* weights;
  uint64 size = plat_locate_weights(&weights);
  if (size == 0) return 1;

  llama_2_model_t model;
  if (load_llama_2_model(weights, size, &model) != 0) return 1;

  int passed = 1;
  if (!test_matvec()) passed = 0;
  if (!test_softmax("softmax 1 2 3", (float32[]) {1, 2, 3},
    (float32[]) {0.09003057f, 0.24472847f, 0.66524096f})) passed = 0;
  if (!test_softmax("softmax 1000", (float32[]) {1, 2, 1000},
    (float32[]) {0, 0, 1})) passed = 0;
  if (!test_rms_norm(&model)) passed = 0;

  return passed ? 0 : 1;
}
