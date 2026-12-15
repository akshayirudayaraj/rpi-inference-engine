#include "forward.h"

#include "model.h"
#include "platform.h"
#include "types.h"

char* llama_infer_from_text(char* input, const llama_2_model_t* model_details) {
  uint32 input_sz = 0;
  char* ptr = input;
  while (*ptr != '\0') {
    input_sz++;
    ptr++;
  }

  run_state_t run_state;
  uint32 model_dim = model_details->model_config.generic_model_config.dim;
  if (set_up_run_state(input_sz, model_dim, &run_state) < 0) {
    return nullptr;
  }
  
  // TODO: tokenize and call `infer_from_tokens`

  return nullptr;
}

char* llama_infer_from_tokens(int32* input, uint32 input_sz, 
  const llama_2_model_t* model_details, run_state_t* run_state) {
  (void) input;
  (void) input_sz;
  (void) run_state;
  (void) model_details;

  // TODO: forward pass

  return nullptr;
}

int set_up_run_state(uint32 input_size, uint32 model_dim, run_state_t* run_state) {
  void* resid_stream_buf = plat_alloc_bytes(input_size * model_dim * sizeof(float32));
  if (resid_stream_buf == nullptr) {
    return -1;
  }

  void* cached_resid_stream_buf = plat_alloc_bytes(input_size * model_dim * sizeof(float32));
  if (cached_resid_stream_buf == nullptr) {
    return -1;
  }

  void* scratch_buf = plat_alloc_bytes(input_size * sizeof(float32));
  if (scratch_buf == nullptr) {
    return -1;
  }

  tensor_t resid_stream = (tensor_t) {
    .n_dims = 2,
    .dims = {input_size, model_dim},
    .values = resid_stream_buf,
  };

  tensor_t cached_resid_stream = (tensor_t) {
    .n_dims = 2,
    .dims = {input_size, model_dim},
    .values = cached_resid_stream_buf,
  };

  tensor_t scratch = (tensor_t) {
    .n_dims = 1,
    .dims = {input_size},
    .values = scratch_buf,
  };

  run_state->residual_stream = resid_stream;
  run_state->cached_residual_stream = cached_resid_stream;
  run_state->scratch = scratch;

  return 0;
}