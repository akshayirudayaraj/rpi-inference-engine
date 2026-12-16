#include "ops.h"

#include "model.h"
#include "platform.h"
#include "types.h"
#include "utils.h"

#include <arm_neon.h>

#ifndef MATMUL_MULT_ADD_THRESHOLD
#define MATMUL_MULT_ADD_THRESHOLD 1000000
#endif

#define NUM_THREADS 4 // num cores once multicore added

typedef struct matmul_thread_input {
  tensor_t matrix;
  tensor_t vector;
  float32* data_buf;
  uint32 row_start_idx;
  uint32 row_end_idx_uincl;
} matmul_thread_input_t;

static void matrix_vector_product_worker(void* x) {
  matmul_thread_input_t* input = (matmul_thread_input_t*) x;

  for (uint32 i = input->row_start_idx; i < input->row_end_idx_uincl; i++) {
    float32x4_t acc = vdupq_n_f32(0);

    for (uint32 j = 0; j < input->matrix.dims[1]; j += 4) {
      float32x4_t p1 = vld1q_f32(&input->matrix.values[i * input->matrix.dims[1] + j]);
      float32x4_t p2 = vld1q_f32(&input->vector.values[j]);
      acc = vfmaq_f32(acc, p1, p2);
    }

    float32 sum = vaddvq_f32(acc);
    input->data_buf[i] = sum;
  }
}

tensor_t matrix_vector_product(const tensor_t matrix, const tensor_t vector, float32* data_buf) {
  ASSERT(matrix.n_dims == 2 && vector.n_dims == 1);
  ASSERT(matrix.dims[1] == vector.dims[0]);
  ASSERT(matrix.dims[1] % 4 == 0 && vector.dims[0] % 4 == 0);

  uint32 mult_adds = matrix.dims[0] * matrix.dims[1];

  matmul_thread_input_t inputs[NUM_THREADS];

  if (mult_adds < MATMUL_MULT_ADD_THRESHOLD) {
    inputs[0] = (matmul_thread_input_t) {
      .matrix = matrix,
      .vector = vector,
      .data_buf = data_buf,
      .row_start_idx = 0,
      .row_end_idx_uincl = matrix.dims[0],
    };

    matrix_vector_product_worker(&inputs[0]);
  } else {
    uint32 rows_per_worker = matrix.dims[0] / NUM_THREADS;
    int32 tids[NUM_THREADS];
    for (int i = 0; i < NUM_THREADS; i++) {
      inputs[i] = (matmul_thread_input_t) {
        .matrix = matrix,
        .vector = vector,
        .data_buf = data_buf,
        .row_start_idx = i * rows_per_worker,
        .row_end_idx_uincl = (i + 1 == NUM_THREADS) 
          ? matrix.dims[0] 
          : (i + 1) * rows_per_worker,
      };

      tids[i] = plat_thread_create(matrix_vector_product_worker, &inputs[i]);
      ASSERT(tids[i] >= 0);
    }

    for (int i = 0; i < NUM_THREADS; i++) {
      plat_thread_join(tids[i]);
    }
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