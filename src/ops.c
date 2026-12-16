#include "ops.h"

#include "model.h"
#include "types.h"
#include "utils.h"

#include <arm_neon.h>

tensor_t matrix_vector_product(const tensor_t matrix, const tensor_t vector, float32* data_buf) {
  ASSERT(matrix.n_dims == 2 && vector.n_dims == 1);
  ASSERT(matrix.dims[1] == vector.dims[0]);
  ASSERT(matrix.dims[1] % 4 == 0 && vector.dims[0] % 4 == 0);

  for (uint32 i = 0; i < matrix.dims[0]; i++) {
    float32x4_t acc = vdupq_n_f32(0);

    for (uint32 j = 0; j < matrix.dims[1]; j += 4) {
      float32x4_t p1 = vld1q_f32(&matrix.values[i * matrix.dims[1] + j]);
      float32x4_t p2 = vld1q_f32(&vector.values[j]);
      acc = vfmaq_f32(acc, p1, p2);
    }

    float32 sum = vaddvq_f32(acc);
    data_buf[i] = sum;
  }

  return (tensor_t) {
    .n_dims = 1,
    .dims = {matrix.dims[0]},
    .values = data_buf,
  };
}

float32 dot_product(const tensor_t v1, const tensor_t v2) {
  ASSERT(v1.n_dims == 1 && v2.n_dims == 1);
  ASSERT(v1.dims[0] == v2.dims[0]);

  float32 sum = 0;
  for (uint32 i = 0; i < v1.dims[0]; i++) {
    sum += (v1.values[i] * v2.values[i]);
  }

  return sum;
}

tensor_t vector_add(const tensor_t v1, const tensor_t v2, float32* data_buf) {
  ASSERT(v1.n_dims == 1 && v2.n_dims == 1);
  ASSERT(v1.dims[0] == v2.dims[0]);

  for (uint32 i = 0; i < v1.dims[0]; i++) {
    data_buf[i] = v1.values[i] + v2.values[i];
  }

  return (tensor_t) {
    .n_dims = 1,
    .dims = {v1.dims[0]},
    .values = data_buf,
  };
}

tensor_t view_layer(tensor_t input, uint32 layer_index) {
  ASSERT(input.n_dims > 1);
  ASSERT(input.dims[0] > 0);
  ASSERT(in_range_inclusive(layer_index, 0, input.dims[0]-1));

  tensor_t output = (tensor_t) {
    .n_dims = input.n_dims - 1
  };
  
  for (uint32 i = 0; i < output.n_dims; i++) {
    output.dims[i] = input.dims[i+1];
  }

  uint32 jump_size = (uint32) product(output.dims, output.n_dims);

  output.values = input.values + (layer_index * jump_size);

  return output;
}

float32 root_mean_square(tensor_t x) {
  ASSERT(x.n_dims == 1);
  
  float32 sum_of_squares = dot_product(x, x);
  float32 mean = sum_of_squares / x.dims[0];

  return sqrt(mean + EPSILON);
}

tensor_t rms_norm(tensor_t x, tensor_t gains, float32* data_buf) {
  ASSERT(x.n_dims == 1 && gains.n_dims == 1);
  ASSERT(x.dims[0] == gains.dims[0]);

  float32 x_rms = root_mean_square(x);

  for (uint32 i = 0; i < x.dims[0]; i++) {
    data_buf[i] = gains.values[i] * x.values[i] / x_rms;
  }

  return (tensor_t) {
    .n_dims = 1,
    .dims = {x.dims[0]},
    .values = data_buf,
  };
}

tensor_t stable_softmax(tensor_t x, float32* data_buf) {
  ASSERT(x.n_dims == 1);

  float32 max_val = max(x.values, x.dims[0]);

  float32 exp_sum = 0;
  for (uint32 i = 0; i < x.dims[0]; i++) {
    data_buf[i] = exp(x.values[i] - max_val); // temp storage
    exp_sum += data_buf[i];
  }

  for (uint32 i = 0; i < x.dims[0]; i++) {
    data_buf[i] /= exp_sum;
  }

  return (tensor_t) {
    .n_dims = 1,
    .dims = {x.dims[0]},
    .values = data_buf,
  };
}

float32 silu(float32 x) {
  return x / (1 + exp(-x));
}