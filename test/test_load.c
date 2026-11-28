#include <stdio.h>
#include <stdlib.h>

#include "model.h"
#include "platform.h"
#include "ref.h"

static int check(const char* name, int passed) {
  printf("%s %s\n", passed ? "ok  " : "FAIL", name);
  return passed;
}

static int test_config(const llama_2_model_t* model) {
  model_config_t config = model->model_config.generic_model_config;
  return check("config",
    config.dim == 288 &&
    config.hidden_dim == 768 &&
    config.num_layers == 6 &&
    config.num_attn_heads == 6 &&
    config.num_kv_heads == 6 &&
    config.vocab_size == 32000 &&
    config.seq_len == 256);
}

static int test_wrong_size_fails(const void* weights, uint64_t size) {
  llama_2_model_t model;
  return check("wrong size fails", load_llama_2_model(weights, size - 4, &model) == -1);
}

// row of each reference token must equal the reference embedding exactly
static int test_embedding_rows(const llama_2_model_t* model) {
  size_t num_tokens;
  int32_t* tokens = ref_load_i32("tokens", &num_tokens);
  uint32_t dim = model->model_config.generic_model_config.dim;

  int passed = 1;
  for (size_t i = 0; i < num_tokens; i++) {
    const float* row = model->token_embedding_table.values + (size_t) tokens[i] * dim;
    if (!ref_check_at("emb", i * dim, row, dim, 0.0f)) passed = 0;
  }

  free(tokens);
  return passed;
}

static size_t num_values(const tensor_t* tensor) {
  size_t count = 1;
  for (uint32_t i = 0; i < tensor->n_dims; i++) count *= tensor->dims[i];
  return count;
}

static int check_ends(const char* name, const float* values, size_t count) {
  float ends[2] = {values[0], values[count - 1]};
  return ref_check(name, ends, 2, 0.0f);
}

// first and last value of each tensor must equal what pytorch has
static int test_tensor_ends(const llama_2_model_t* model) {
  struct { const char* name; const tensor_t* tensor; } cases[] = {
    {"w.emb", &model->token_embedding_table},
    {"w.attn_gain", &model->attn_rmsnorm_gain},
    {"w.wq", &model->attn_weights.query_weights},
    {"w.wk", &model->attn_weights.key_weights},
    {"w.wv", &model->attn_weights.value_weights},
    {"w.wo", &model->attn_weights.output_weights},
    {"w.mlp_gain", &model->mlp_rmsnorm_gain},
    {"w.w1", &model->mlp_weights.project_up_matrix},
    {"w.w2", &model->mlp_weights.project_down_matrix},
    {"w.w3", &model->mlp_weights.gate_matrix},
    {"w.rope_cos", &model->rope_cos_table},
    {"w.rope_sin", &model->rope_sin_table},
  };

  int passed = 1;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    const tensor_t* tensor = cases[i].tensor;
    if (!check_ends(cases[i].name, tensor->values, num_values(tensor))) passed = 0;
  }

  uint32_t dim = model->model_config.generic_model_config.dim;
  if (!check_ends("w.final_gain", model->last_rmsnorm_gain, dim)) passed = 0;

  return passed;
}

int main() {
  const void* weights;
  uint64_t size = plat_locate_weights(&weights);
  if (!check("locate weights", size != 0)) return 1;

  llama_2_model_t model;
  if (!check("load", load_llama_2_model(weights, size, &model) == 0)) return 1;

  int passed = 1;
  if (!test_config(&model)) passed = 0;
  if (!test_wrong_size_fails(weights, size)) passed = 0;
  if (!test_embedding_rows(&model)) passed = 0;
  if (!test_tensor_ends(&model)) passed = 0;

  return passed ? 0 : 1;
}
