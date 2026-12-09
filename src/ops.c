#include "ops.h"

#include "model.h"
#include "utils.h"

int matrix_vector_product(const tensor_t matrix, const tensor_t vector, tensor_t* result, float* data_buf) {
  if (matrix.n_dims != 2 || vector.n_dims != 1) return -1;
  if (matrix.dims[1] != vector.dims[0]) return -1;

  *result = (tensor_t) {
    .n_dims = 1,
    .dims = {matrix.dims[0]},
  };

  for (uint32_t i = 0; i < matrix.dims[0]; i++) {
    float sum = 0;
    for (uint32_t j = 0; j < matrix.dims[1]; j++) {
      sum += (matrix.values[i * matrix.dims[1] + j] * vector.values[j]);
    }
    data_buf[i] = sum;
  }

  result->values = data_buf;

  return 0;
}

int dot_product(const tensor_t v1, const tensor_t v2, float* result) {
  if (v1.n_dims != 1 || v2.n_dims != 1) return -1;
  if (v1.dims[0] != v2.dims[0]) return -1;

  float sum = 0;
  for (uint32_t i = 0; i < v1.dims[0]; i++) {
    sum += (v1.values[i] * v2.values[i]);
  }

  *result = sum;

  return 0;
}

int view_layer(tensor_t input, uint32_t layer_index, tensor_t* output) {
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
  
  for (uint32_t i = 0; i < output->n_dims; i++) {
    output->dims[i] = input.dims[i+1];
  }

  uint32_t jump_size = (uint32_t) product(output->dims, output->n_dims);

  output->values = input.values + (layer_index * jump_size);

  return 0;
}