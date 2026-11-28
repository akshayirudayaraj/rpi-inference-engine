#ifndef _MODEL_H
#define _MODEL_H

#include <stdint.h>

#define MAX_TENSOR_DIMS 3

// TODO: make tensor struct opaque and put rules for keeping things in
// check in interface functions
// data always laid out row-major
typedef struct tensor {
  uint32_t n_dims;
  uint32_t dims[MAX_TENSOR_DIMS];
  const float* values;
} tensor_t;

enum ModelFamily {
  LLAMA_2,
};

typedef struct model_config {
  uint32_t dim;
  uint32_t hidden_dim;
  uint32_t num_layers;
  uint32_t num_attn_heads;
  uint32_t num_kv_heads; // ideally shouldn't be here
  uint32_t vocab_size;
  uint32_t seq_len;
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
  
  const float* last_rmsnorm_gain;

  tensor_t rope_cos_table;
  tensor_t rope_sin_table;
} llama_2_model_t;

// return -1 on failure
int load_llama_2_model(const void* model_weights_ptr, uint64_t size, llama_2_model_t* model);

// return -1 on failure
int load_tokenizer(const void* model_tokenizer_ptr, uint64_t size);

#endif // _MODEL_H