#ifndef _FORWARD_H
#define _FORWARD_H

#include "model.h"
#include "types.h"

typedef struct run_state {
  tensor_t residual_stream;
  tensor_t cached_residual_stream;
  tensor_t scratch;
} run_state_t;

char* infer_from_text(char* input);
char* infer_from_tokens(int32* input, uint64 input_sz, run_state_t* run_state);
int set_up_run_state(uint64 input_size, run_state_t* run_state);

#endif // _FORWARD_H