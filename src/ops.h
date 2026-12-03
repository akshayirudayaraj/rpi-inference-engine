#ifndef _OPERATIONS_H
#define _OPERATIONS_H

#include "model.h"

int matrix_vector_product(const tensor_t matrix, const tensor_t vector, tensor_t* result, float* data_buf);

int dot_product(const tensor_t v1, const tensor_t v2, float* result);

#endif // _OPERATIONS_H