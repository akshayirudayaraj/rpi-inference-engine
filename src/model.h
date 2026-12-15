#ifndef _MODEL_H
#define _MODEL_H

#include "types.h"

#define MAX_TENSOR_DIMS 3

// TODO: make tensor struct opaque and put rules for keeping things in
// 
// check in interface functions.
// data always laid out row-major.
typedef struct tensor {
  uint32 n_dims;
  uint32 dims[MAX_TENSOR_DIMS];
  float32* values;
} tensor_t;

enum ModelFamily {
  LLAMA_2,
};

typedef struct model_config {
  uint32 dim;
  uint32 hidden_dim;
  uint32 num_layers;
  uint32 num_attn_heads;
  uint32 num_kv_heads; // ideally shouldn't be here
  uint32 vocab_size;
  uint32 seq_len;
} model_config_t;

typedef struct llama_2_model_config {
  model_config_t generic_model_config;
} llama_2_model_config_t;

typedef struct attn_weights {
  tensor_t query_weights;
  tensor_t key_weights;
  tensor_t value_weights;
  tensor_t output_weights;
} attn_weights_t;

// typically just one hidden layer (shallow MLP) so no add'l weights tensor
typedef struct mlp_weights {
  tensor_t project_up_matrix;
  tensor_t project_down_matrix;
  tensor_t gate_matrix;
} mlp_weights_t;

typedef struct llama_2_model {
  llama_2_model_config_t model_config;

  tensor_t token_embedding_table;

  tensor_t attn_rmsnorm_gain;
  attn_weights_t attn_weights;

  tensor_t mlp_rmsnorm_gain;
  mlp_weights_t mlp_weights;
  
  tensor_t last_rmsnorm_gain;

  tensor_t rope_cos_table;
  tensor_t rope_sin_table;
} llama_2_model_t;

typedef struct tokenizer_entry {
  uintptr token_ptr;
  uint32 num_bytes;
  float32 token_score;
} tokenizer_entry_t;

typedef struct tokenizer {
  uint32 max_token_len;
  uint32 num_entries;
  tokenizer_entry_t* tokenizer_table;
} tokenizer_t;

// return -1 on failure
int load_llama_2_model(const void* model_weights_ptr, uint64 size, llama_2_model_t* model);

// return -1 on failure
int load_tokenizer(const void* model_tokenizer_ptr, uint64 size, uint32 vocab_size, tokenizer_t* tokenizer);

#endif // _MODEL_H