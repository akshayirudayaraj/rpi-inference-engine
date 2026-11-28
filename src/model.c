#include "model.h"

#include <stdint.h>

static void fill_2d_tensor(tensor_t* tensor, const void** data, uint32_t dim1, uint32_t dim2);
static void fill_3d_tensor(tensor_t* tensor, const void** data, uint32_t dim1, uint32_t dim2, uint32_t dim3);

// order matters!!
int load_llama_2_model(const void* model_weights_ptr, uint64_t size, llama_2_model_t* model) {
  uintptr_t init_weights_ptr = (uintptr_t) model_weights_ptr;

  model->model_config = *(llama_2_model_config_t*) model_weights_ptr;
  model_weights_ptr += sizeof(model->model_config);

  model_config_t gen_config = model->model_config.generic_model_config;

  fill_2d_tensor(&model->token_embedding_table, &model_weights_ptr, 
    gen_config.vocab_size, gen_config.dim);

  fill_2d_tensor(&model->attn_rmsnorm_gain, &model_weights_ptr, 
    gen_config.num_layers, gen_config.dim);
  
  fill_3d_tensor(&model->attn_weights.query_weights, &model_weights_ptr, 
    gen_config.num_layers, gen_config.dim, gen_config.dim);

  fill_3d_tensor(&model->attn_weights.key_weights, &model_weights_ptr,
    gen_config.num_layers, gen_config.dim, gen_config.dim);

  fill_3d_tensor(&model->attn_weights.value_weights, &model_weights_ptr,
    gen_config.num_layers, gen_config.dim, gen_config.dim);

  fill_3d_tensor(&model->attn_weights.output_weights, &model_weights_ptr,
    gen_config.num_layers, gen_config.dim, gen_config.dim);

  fill_2d_tensor(&model->mlp_rmsnorm_gain, &model_weights_ptr,
    gen_config.num_layers, gen_config.dim);

  fill_3d_tensor(&model->mlp_weights.project_up_matrix, &model_weights_ptr,
    gen_config.num_layers, gen_config.hidden_dim, gen_config.dim);

  fill_3d_tensor(&model->mlp_weights.project_down_matrix, &model_weights_ptr,
    gen_config.num_layers, gen_config.dim, gen_config.hidden_dim);

  fill_3d_tensor(&model->mlp_weights.gate_matrix, &model_weights_ptr,
    gen_config.num_layers, gen_config.hidden_dim, gen_config.dim);

  model->last_rmsnorm_gain = model_weights_ptr;
  model_weights_ptr += gen_config.dim * sizeof(float);

  uint32_t rope_pairs = gen_config.dim / gen_config.num_attn_heads / 2;

  fill_2d_tensor(&model->rope_cos_table, &model_weights_ptr,
    gen_config.seq_len, rope_pairs);

  fill_2d_tensor(&model->rope_sin_table, &model_weights_ptr,
    gen_config.seq_len, rope_pairs);

  uintptr_t final_weights_ptr = (uintptr_t) model_weights_ptr;

  if (final_weights_ptr - init_weights_ptr != size) {
    return -1;
  }

  return 0;
}

static void fill_2d_tensor(tensor_t* tensor, const void** data, 
  uint32_t dim1, uint32_t dim2) {
  *tensor = (tensor_t) {
    .n_dims = 2,
    .dims = {dim1, dim2},
    .values = *data,
  };
  *data = ((float*) *data) + (dim1 * dim2);
}

static void fill_3d_tensor(tensor_t* tensor, const void** data, 
  uint32_t dim1, uint32_t dim2, uint32_t dim3) {
  *tensor = (tensor_t) {
    .n_dims = 3,
    .dims = {dim1, dim2, dim3},
    .values = *data,
  };
  *data = ((float*) *data) + (dim1 * dim2 * dim3);
}