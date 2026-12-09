#include "ops.h"

#include "model.h"
#include "types.h"
#include "utils.h"

int matrix_vector_product(const tensor_t matrix, const tensor_t vector, tensor_t* result, float32* data_buf) {
  if (matrix.n_dims != 2 || vector.n_dims != 1) return -1;
  if (matrix.dims[1] != vector.dims[0]) return -1;

  *result = (tensor_t) {
    .n_dims = 1,
    .dims = {matrix.dims[0]},
  };

  for (uint32 i = 0; i < matrix.dims[0]; i++) {
    float32 sum = 0;
    for (uint32 j = 0; j < matrix.dims[1]; j++) {
      sum += (matrix.values[i * matrix.dims[1] + j] * vector.values[j]);
    }
    data_buf[i] = sum;
  }

  result->values = data_buf;

  return 0;
}

int dot_product(const tensor_t v1, const tensor_t v2, float32* result) {
  if (v1.n_dims != 1 || v2.n_dims != 1) return -1;
  if (v1.dims[0] != v2.dims[0]) return -1;

  float32 sum = 0;
  for (uint32 i = 0; i < v1.dims[0]; i++) {
    sum += (v1.values[i] * v2.values[i]);
  }

  *result = sum;

  return 0;
}

int view_layer(tensor_t input, uint32 layer_index, tensor_t* output) {
  if (input.n_dims <= 1) { 
    return -1;
  }

  if (!in_range_inclusive(layer_index, 0, input.dims[0]-1)) {
    return -1;
  }

  if (input.dims[0] <= 0) {
    return -1;
  }

  *output = (tensor_t) {
    .n_dims = input.n_dims - 1
  };
  
  for (uint32 i = 0; i < output->n_dims; i++) {
    output->dims[i] = input.dims[i+1];
  }

  uint32 jump_size = (uint32) product(output->dims, output->n_dims);

  output->values = input.values + (layer_index * jump_size);

  return 0;
}

int root_mean_square(tensor_t x, float32* output) {
  if (x.n_dims != 1) return -1;
  
  float32 sum_of_squares;
  dot_product(x, x, &sum_of_squares);
  
  float32 mean = sum_of_squares / x.dims[0];

  *output = sqrt(mean + EPSILON);
  
  return 0;
}

int rms_norm(tensor_t x, tensor_t gains, tensor_t* output, float32* data_buf) {
  if (x.n_dims != 1 || gains.n_dims != 1) return -1;
  if (x.dims[0] != gains.dims[0]) return -1;

  *output = (tensor_t) {
    .n_dims = 1,
    .dims = {x.dims[0]},
  };

  float32 x_rms;
  root_mean_square(x, &x_rms);

  for (uint32 i = 0; i < output->dims[0]; i++) {
    data_buf[i] = gains.values[i] * x.values[i] / x_rms;
  }

  output->values = data_buf;

  return 0;
}

int stable_softmax(tensor_t x, tensor_t* output, float32* data_buf) {
  if (x.n_dims != 1) return -1;

  *output = (tensor_t) {
    .n_dims = 1,
    .dims = {x.dims[0]},
  };

  float32 max_val = max(x.values, x.dims[0]);

  float32 exp_sum = 0;
  for (uint32 i = 0; i < x.dims[0]; i++) {
    data_buf[i] = exp(x.values[i] - max_val); // temp storage
    exp_sum += data_buf[i];
  }

  for (uint32 i = 0; i < x.dims[0]; i++) {
    data_buf[i] /= exp_sum;
  }

  output->values = data_buf;

  return 0;
}

float32 silu(float32 x) {
  return x / (1 + exp(-x));
}