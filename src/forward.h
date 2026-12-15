#ifndef _FORWARD_H
#define _FORWARD_H

#include "model.h"
#include "types.h"

typedef struct run_state {
  tensor_t residual_stream;
  tensor_t cached_residual_stream;
  tensor_t scratch;
} run_state_t;

char* llama_infer_from_text(char* input, const llama_2_model_t* model_details);
char* llama_infer_from_tokens(int32* input, uint32 input_sz, 
  const llama_2_model_t* model_details, run_state_t* run_state);

void block_forward_pass(uint32 block_idx, const llama_2_model_t* model_details, run_state_t* run_state, uint32 input_size);
void per_tok_block_forward_pass(uint32 token_idx, uint32 block_idx, const llama_2_model_t* model_details, run_state_t* run_state);

int set_up_run_state(uint32 input_size, uint32 model_dim, run_state_t* run_state);

#endif // _FORWARD_H