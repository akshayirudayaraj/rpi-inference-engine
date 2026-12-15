#include "forward.h"

#include "model.h"
#include "ops.h"
#include "platform.h"
#include "types.h"
#include "utils.h"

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

  // fill in embeddings
  for (uint32 i = 0; i < input_sz; i++) {
    tensor_t embedding_table_entry = view_layer(model_details->token_embedding_table, input[i]);
    tensor_t resid_stream_entry = view_layer(run_state->residual_stream, i);
    memcpy(
      resid_stream_entry.values, 
      embedding_table_entry.values, 
      model_details->model_config.generic_model_config.dim * sizeof(float32));
  }

  for (uint32 i = 0; i < model_details->model_config.generic_model_config.num_layers; i++) {
    block_forward_pass(i, model_details, run_state, input_sz);
  }

  // TODO:
  // rmsnorm, final gain
  // matvec with embedding matrix (weight tying) to get output logits

  return nullptr;
}

void block_forward_pass(uint32 block_idx, const llama_2_model_t* model_details, run_state_t* run_state, uint32 input_size) {
  for (uint32 i = 0; i < input_size; i++) {
    per_tok_block_forward_pass(i, block_idx, model_details, run_state);
  }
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

  void* scratch_buf = plat_alloc_bytes(model_dim * sizeof(float32));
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
    .dims = {model_dim},
    .values = scratch_buf,
  };

  run_state->residual_stream = resid_stream;
  run_state->cached_residual_stream = cached_resid_stream;
  run_state->scratch = scratch;

  return 0;
}