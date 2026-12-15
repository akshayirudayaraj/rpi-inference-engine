#include "model.h"

#include "platform.h"
#include "types.h"
#include "utils.h"

static int fill_tensor_dims(tensor_t* tensor, const void** data, const uint32* dims, uint32 n_dims);
// TODO: make calls safe with try macro

#define fill_tensor(tensor, data, ...) \
  fill_tensor_dims((tensor), (data), (uint32[]){__VA_ARGS__}, \
  sizeof((uint32[]){__VA_ARGS__}) / sizeof(uint32))

// order matters!!
int load_llama_2_model(const void* model_weights_ptr, uint64 size, llama_2_model_t* model) {
  uintptr init_weights_ptr = (uintptr) model_weights_ptr;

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

  fill_tensor(&model->last_rmsnorm_gain, &model_weights_ptr, gen_config.dim);

  uint32 rope_pairs = gen_config.dim / gen_config.num_attn_heads / 2;

  fill_tensor(&model->rope_cos_table, &model_weights_ptr,
    gen_config.seq_len, rope_pairs);

  fill_tensor(&model->rope_sin_table, &model_weights_ptr,
    gen_config.seq_len, rope_pairs);

  uintptr final_weights_ptr = (uintptr) model_weights_ptr;

  if (final_weights_ptr - init_weights_ptr != size) {
    return -1;
  }

  return 0;
}

int load_tokenizer(const void* model_tokenizer_ptr, uint64 size, uint32 vocab_size, tokenizer_t* tokenizer) {
  const uint8* ptr = model_tokenizer_ptr;
  const uint8* end = ptr + size;

  if (size < sizeof(int32)) return -1;

  tokenizer->num_entries = vocab_size;
  tokenizer->tokenizer_table = plat_alloc_bytes((uint64) vocab_size * sizeof(tokenizer_entry_t));
  if (tokenizer->tokenizer_table == nullptr) return -1;

  memcpy(&tokenizer->max_token_len, ptr, sizeof(int32));
  ptr += sizeof(int32);

  for (uint32 i = 0; i < vocab_size; i++) {
    tokenizer_entry_t* entry = &tokenizer->tokenizer_table[i];

    memcpy(&entry->token_score, ptr, sizeof(float32));
    ptr += sizeof(float32);

    int32 num_bytes;
    memcpy(&num_bytes, ptr, sizeof(int32));
    ptr += sizeof(int32);

    entry->num_bytes = num_bytes;
    entry->token_ptr = (uintptr) ptr;
    ptr += num_bytes;
  }

  if (ptr != end) return -1;

  return 0;
}

static int fill_tensor_dims(tensor_t* tensor, const void** data, const uint32* dims, uint32 n_dims) {
  if (n_dims > MAX_TENSOR_DIMS) return -1;

  *tensor = (tensor_t) {
    .n_dims = n_dims,
    .values = (float32*) *data,
  };

  uint64 dim_product = 1;
  for (uint32 i = 0; i < n_dims; i++) {
    tensor->dims[i] = dims[i];
    dim_product *= tensor->dims[i];
  }

  *data = ((const float32*) *data) + dim_product;

  return 0;
}