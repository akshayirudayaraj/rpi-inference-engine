#ifndef _FORWARD_H
#define _FORWARD_H

#include "model.h"
#include "tokenizer.h"
#include "types.h"

#define MAX_TOTAL_TOKENS 256
#define MAX_OUTPUT_LEN_TOKENS 100
#define MAX_INPUT_LEN_TOKENS (MAX_TOTAL_TOKENS - MAX_OUTPUT_LEN_TOKENS)

typedef struct run_state {
  tensor_t residual_stream;
  tensor_t cached_residual_stream;
  tensor_t scratch;

  tensor_t q_proj;
  tensor_t k_proj;
  tensor_t v_proj;

  tensor_t attn;
  tensor_t attn_scores;

  tensor_t up_proj_1;
  tensor_t up_proj_2;

  tensor_t logits;

  tensor_t tokens;
} run_state_t;

int llama_infer_from_text(char* input, const llama_2_model_t* model_details, tokenizer_t tokenizer);

// returns tensor with values pointed to logits
tensor_t llama_infer_from_tokens(uint32* input, uint32 input_sz, 
  const llama_2_model_t* model_details, run_state_t* run_state);

void block_forward_pass(uint32 block_idx, const llama_2_model_t* model_details, run_state_t* run_state, uint32 input_size);
void per_tok_block_forward_pass(uint32 token_idx, uint32 block_idx, const llama_2_model_t* model_details, run_state_t* run_state);

void rope_rotate(tensor_t proj, uint32 token_idx, tensor_t rope_cos_tbl, tensor_t rope_sin_tbl);

tensor_t attention(uint32 token_idx, const llama_2_model_t* model_details, run_state_t* run_state);
void attention_head(uint32 head_idx, uint32 token_idx, const llama_2_model_t* model_details, run_state_t* run_state);

tensor_t gate(tensor_t up_1, tensor_t up_2, float32* data_buf);

int set_up_run_state(uint32 input_size, const llama_2_model_t* model_details, run_state_t* run_state);

#endif // _FORWARD_H