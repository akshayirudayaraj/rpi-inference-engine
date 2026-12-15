#include "forward.h"

#include "model.h"
#include "platform.h"
#include "types.h"

char* infer_from_text(char* input) {
  uint64 input_sz = 0;

  char* ptr = input;
  while (*ptr != '\0') {
    input_sz++;
    ptr++;
  }

  run_state_t run_state;
  set_up_run_state(input_sz, &run_state);
  
  // TODO: tokenize and call infer from tokens

  return nullptr;
}


int set_up_run_state(uint64 input_size, run_state_t* run_state) {
  tensor_t resid_stream = (tensor_t) {
    .n_dims = 1,
    .dims = {input_size},
    .values = plat_alloc_bytes(input_size * sizeof(float32)),
  };

  tensor_t cached_resid_stream = (tensor_t) {
    .n_dims = 1,
    .dims = {input_size},
    .values = plat_alloc_bytes(input_size * sizeof(float32)),
  };

  tensor_t scratch = (tensor_t) {
    .n_dims = 1,
    .dims = {input_size},
    .values = plat_alloc_bytes(input_size * sizeof(float32)),
  };

  run_state->residual_stream = resid_stream;
  run_state->cached_residual_stream = cached_resid_stream;
  run_state->scratch = scratch;

  return 0;
}