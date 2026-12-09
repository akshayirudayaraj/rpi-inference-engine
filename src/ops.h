#ifndef _OPERATIONS_H
#define _OPERATIONS_H

#include "model.h"
#include "types.h"

int matrix_vector_product(const tensor_t matrix, const tensor_t vector, tensor_t* result, float32* data_buf);

int dot_product(const tensor_t v1, const tensor_t v2, float32* result);

// layer is zero-indexed
int view_layer(tensor_t input, uint32 layer_index, tensor_t* output);

#endif // _OPERATIONS_H