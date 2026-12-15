#ifndef _OPERATIONS_H
#define _OPERATIONS_H

#include "model.h"
#include "types.h"

#define EPSILON 1e-5f

tensor_t matrix_vector_product(const tensor_t matrix, const tensor_t vector, float32* data_buf);

float32 dot_product(const tensor_t v1, const tensor_t v2);
tensor_t vector_add(const tensor_t v1, const tensor_t v2, float32* data_buf);

// layer is zero-indexed
tensor_t view_layer(tensor_t input, uint32 layer_index);

float32 root_mean_square(tensor_t x);
tensor_t rms_norm(tensor_t x, tensor_t gains, float32* data_buf);

tensor_t stable_softmax(tensor_t x, float32* data_buf);

float32 silu(float32 x);

#endif // _OPERATIONS_H