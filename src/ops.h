#ifndef _OPERATIONS_H
#define _OPERATIONS_H

#include "model.h"
#include "types.h"

#define EPSILON 1e-5f

int matrix_vector_product(const tensor_t matrix, const tensor_t vector, tensor_t* result, float32* data_buf);

int dot_product(const tensor_t v1, const tensor_t v2, float32* result);

// layer is zero-indexed
int view_layer(tensor_t input, uint32 layer_index, tensor_t* output);

int root_mean_square(tensor_t x, float32* output);
int rms_norm(tensor_t x, tensor_t gains, tensor_t* output, float32* data_buf);

int stable_softmax(tensor_t x, tensor_t* output, float32* data_buf);

float32 silu(float32 x);

#endif // _OPERATIONS_H