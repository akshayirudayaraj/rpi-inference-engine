#include "model.h"

#include <stdint.h>

static int fill_tensor_dims(tensor_t* tensor, const void** data, const uint32_t* dims, uint32_t n_dims);
// TODO: make calls safe with try macro

#define fill_tensor(tensor, data, ...) \
  fill_tensor_dims((tensor), (data), (uint32_t[]){__VA_ARGS__}, \
  sizeof((uint32_t[]){__VA_ARGS__}) / sizeof(uint32_t))

// order matters!!
int load_llama_2_model(const void* model_weights_ptr, uint64_t size, llama_2_model_t* model) {
  uintptr_t init_weights_ptr = (uintptr_t) model_weights_ptr;

  model->model_config = *(llama_2_model_config_t*) model_weights_ptr;
  model_weights_ptr += sizeof(model->model_config);

  model_config_t gen_config = model->model_config.generic_model_config;

  fill_tensor(&model->token_embedding_table, &model_weights_ptr, 
    gen_config.vocab_size, gen_config.dim);

  fill_tensor(&model->attn_rmsnorm_gain, &model_weights_ptr, 
    gen_config.num_layers, gen_config.dim);
  
  fill_tensor(&model->attn_weights.query_weights, &model_weights_ptr, 
    gen_config.num_layers, gen_config.dim, gen_config.dim);

  fill_tensor(&model->attn_weights.key_weights, &model_weights_ptr,
    gen_config.num_layers, gen_config.dim, gen_config.dim);

  fill_tensor(&model->attn_weights.value_weights, &model_weights_ptr,
    gen_config.num_layers, gen_config.dim, gen_config.dim);

  fill_tensor(&model->attn_weights.output_weights, &model_weights_ptr,
    gen_config.num_layers, gen_config.dim, gen_config.dim);

  fill_tensor(&model->mlp_rmsnorm_gain, &model_weights_ptr,
    gen_config.num_layers, gen_config.dim);

  fill_tensor(&model->mlp_weights.project_up_matrix, &model_weights_ptr,
    gen_config.num_layers, gen_config.hidden_dim, gen_config.dim);

  fill_tensor(&model->mlp_weights.project_down_matrix, &model_weights_ptr,
    gen_config.num_layers, gen_config.dim, gen_config.hidden_dim);

  fill_tensor(&model->mlp_weights.gate_matrix, &model_weights_ptr,
    gen_config.num_layers, gen_config.hidden_dim, gen_config.dim);

  model->last_rmsnorm_gain = model_weights_ptr;
  model_weights_ptr += gen_config.dim * sizeof(float);

  uint32_t rope_pairs = gen_config.dim / gen_config.num_attn_heads / 2;

  fill_tensor(&model->rope_cos_table, &model_weights_ptr,
    gen_config.seq_len, rope_pairs);

  fill_tensor(&model->rope_sin_table, &model_weights_ptr,
    gen_config.seq_len, rope_pairs);

  uintptr_t final_weights_ptr = (uintptr_t) model_weights_ptr;

  if (final_weights_ptr - init_weights_ptr != size) {
    return -1;
  }

  return 0;
}

static int fill_tensor_dims(tensor_t* tensor, const void** data, const uint32_t* dims, uint32_t n_dims) {
  if (n_dims > MAX_TENSOR_DIMS) return -1;

  *tensor = (tensor_t) {
    .n_dims = n_dims,
    .values = *data,
  };

  uint64_t dim_product = 1;
  for (uint32_t i = 0; i < n_dims; i++) {
    tensor->dims[i] = dims[i];
    dim_product *= tensor->dims[i];
  }

  *data = ((const float*) *data) + dim_product;

  return 0;
}