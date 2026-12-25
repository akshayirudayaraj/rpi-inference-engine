#include "forward.h"

#include "model.h"
#include "ops.h"
#include "platform.h"
#include "tokenizer.h"
#include "types.h"
#include "utils.h"

static void rope_rotate(tensor_t proj, uint32 token_idx, tensor_t rope_cos_tbl, tensor_t rope_sin_tbl);
static tensor_t attention(uint32 token_idx, uint32 block_idx, const llama_2_model_t* model_details, run_state_t* run_state);
static void attention_head(uint32 head_idx, uint32 token_idx, uint32 block_idx, 
  const llama_2_model_t* model_details, run_state_t* run_state);
static tensor_t gate(tensor_t up_1, tensor_t up_2, float32* data_buf);

int llama_infer_from_text(char* input, const llama_2_model_t* model_details, tokenizer_t tokenizer) {
  uint32 input_sz = 0;
  char* ptr = input;
  while (*ptr != '\0') {
    input_sz++;
    ptr++;
  }

  run_state_t run_state;
  if (set_up_run_state(MAX_TOTAL_TOKENS, model_details, &run_state) < 0) {
    return -1;
  }
  
  int32 init_num_tokens = encode(input, input_sz, tokenizer, 
      (uint32*) run_state.tokens.values, MAX_TOTAL_TOKENS);

  if (init_num_tokens < 0) {
    return -1;
  }

  uint32* tok_buffer = (uint32*) run_state.tokens.values;

  // fill in embeddings
  for (uint32 i = 0; i < (uint32) init_num_tokens; i++) {
    embed(i, &run_state, model_details);
  }

  // prefill
  for (uint32 block_idx = 0; block_idx < model_details->model_config.generic_model_config.num_layers; block_idx++) {
    for (uint32 tok_idx = 0; tok_idx < (uint32) init_num_tokens - 1; tok_idx++) {
      per_tok_block_forward_pass(tok_idx, block_idx, model_details, &run_state);
    }
  }
  
  uint32 len = init_num_tokens;
  while (len < (uint32) init_num_tokens + MAX_OUTPUT_LEN_TOKENS) {
    tensor_t logits = llama_generate_next_token(len - 1, model_details, &run_state);

    uint32 best_tok_id = argmax(logits.values, tokenizer.num_entries);
    if (best_tok_id == BOS_TOKEN) break;

    decode(&best_tok_id, 1, tokenizer);

    tok_buffer[len] = best_tok_id;
    embed(len, &run_state, model_details);

    len++;
  }

  return 0;
}

void embed(uint32 index, run_state_t* run_state, const llama_2_model_t* model_details) {
  tensor_t embedding_table_entry = view_layer(model_details->token_embedding_table, 
    ((uint32*) run_state->tokens.values)[index]);
  tensor_t resid_stream_entry = view_layer(run_state->residual_stream, index);
  memcpy(
    resid_stream_entry.values, 
    embedding_table_entry.values, 
    model_details->model_config.generic_model_config.dim * sizeof(float32));
}

tensor_t llama_generate_next_token(uint32 token_idx, const llama_2_model_t* model_details, run_state_t* run_state) {
  for (uint32 i = 0; i < model_details->model_config.generic_model_config.num_layers; i++) {
    per_tok_block_forward_pass(token_idx, i, model_details, run_state);
  }

  tensor_t final_norm = rms_norm(
    view_layer(run_state->residual_stream, token_idx),
    model_details->last_rmsnorm_gain,
    view_layer(run_state->residual_stream, token_idx).values);

  tensor_t logits = matrix_vector_product(
    model_details->token_embedding_table,
    final_norm,
    run_state->logits.values);

  return logits;
}

void per_tok_block_forward_pass(uint32 token_idx, uint32 block_idx, const llama_2_model_t* model_details, run_state_t* run_state) {
  tensor_t resid_stream_at_tok = view_layer(run_state->residual_stream, token_idx);

  tensor_t attn_norm = rms_norm(
    resid_stream_at_tok, 
    view_layer(model_details->attn_rmsnorm_gain, block_idx), 
    run_state->scratch.values);

  tensor_t tok_q_proj = matrix_vector_product(
    view_layer(model_details->attn_weights.query_weights, block_idx), 
    attn_norm, 
    run_state->q_proj.values);

  tensor_t tok_k_proj = matrix_vector_product(
    view_layer(model_details->attn_weights.key_weights, block_idx), 
    attn_norm, 
    view_layer(view_layer(run_state->k_proj, token_idx), block_idx).values);

  tensor_t tok_v_proj = matrix_vector_product(
    view_layer(model_details->attn_weights.value_weights, block_idx), 
    attn_norm, 
    view_layer(view_layer(run_state->v_proj, token_idx), block_idx).values);
  (void) tok_v_proj;
  
  rope_rotate(tok_q_proj, token_idx, model_details->rope_cos_table, model_details->rope_sin_table);
  rope_rotate(tok_k_proj, token_idx, model_details->rope_cos_table, model_details->rope_sin_table);

  tensor_t attn = attention(token_idx, block_idx, model_details, run_state);

  tensor_t attn_out = matrix_vector_product(
    view_layer(model_details->attn_weights.output_weights, block_idx), 
    attn, 
    run_state->scratch.values);

  tensor_t h_attn = vector_add(
    attn_out, 
    resid_stream_at_tok, 
    resid_stream_at_tok.values);

  tensor_t ffn_norm = rms_norm(
    h_attn, 
    view_layer(model_details->mlp_rmsnorm_gain, block_idx), 
    run_state->scratch.values);

  tensor_t up_1 = matrix_vector_product(
    view_layer(model_details->mlp_weights.project_up_matrix, block_idx), 
    ffn_norm, 
    run_state->up_proj_1.values);

  tensor_t up_2 = matrix_vector_product(
    view_layer(model_details->mlp_weights.gate_matrix, block_idx), 
    ffn_norm, 
    run_state->up_proj_2.values);

  tensor_t gate_output = gate(up_1, up_2, run_state->up_proj_1.values);

  tensor_t ffn_out = matrix_vector_product(
    view_layer(model_details->mlp_weights.project_down_matrix, block_idx), 
    gate_output,
    run_state->scratch.values);

  tensor_t out = vector_add(
    ffn_out, 
    resid_stream_at_tok,
    resid_stream_at_tok.values);

  (void) out;
}

static tensor_t gate(tensor_t up_1, tensor_t up_2, float32* data_buf) {
  for (uint32 i = 0; i < up_1.dims[0]; i++) {
    data_buf[i] = silu(up_1.values[i]) * up_2.values[i]; 
  }

  return (tensor_t) {
    .n_dims = 1,
    .dims = {up_1.dims[0]},
    .values = data_buf,
  };
}

static tensor_t attention(uint32 token_idx, uint32 block_idx, const llama_2_model_t* model_details, run_state_t* run_state) {
  uint32 num_heads = model_details->model_config.generic_model_config.num_attn_heads;

  for (uint32 i = 0; i < num_heads; i++) {
    attention_head(i, token_idx, block_idx, model_details, run_state);
  }

  return run_state->attn;
}

static void attention_head(uint32 head_idx, uint32 token_idx, uint32 block_idx, 
  const llama_2_model_t* model_details, run_state_t* run_state) {
  uint32 num_heads = model_details->model_config.generic_model_config.num_attn_heads;
  uint32 model_dim = model_details->model_config.generic_model_config.dim;

  uint32 head_i_region_len = model_dim / num_heads;
  float32 sqrt_head_region_len = sqrt(head_i_region_len);

  float32* attn_scores_buf = run_state->attn_scores.values;

  tensor_t q_head = view_layer(run_state->q_proj, head_idx);

  for (uint32 i = 0; i <= token_idx; i++) {
    tensor_t k_head = view_layer(
      view_layer(
        view_layer(run_state->k_proj, i), 
        block_idx), 
      head_idx);

    attn_scores_buf[i] = dot_product(q_head, k_head) / sqrt_head_region_len;
  }

  tensor_t shortened_attn_scores = (tensor_t) {
    .n_dims = 1,
    .dims = {token_idx + 1},
    .values = attn_scores_buf,
  };
  tensor_t attn_weights = stable_softmax(shortened_attn_scores, attn_scores_buf);

  for (uint32 i = 0; i < head_i_region_len; i++) {
    float32 sum = 0;
    for (uint32 j = 0; j <= token_idx; j++) {
      sum += attn_weights.values[j] * view_layer(
        view_layer(
          view_layer(run_state->v_proj, j), 
          block_idx), 
        head_idx).values[i];
    }

    run_state->attn.values[head_idx * head_i_region_len + i] = sum;
  }
}

static void rope_rotate(tensor_t proj, uint32 token_idx, tensor_t rope_cos_tbl, tensor_t rope_sin_tbl) {
  for (uint32 i = 0; i < proj.dims[0]; i += 2) {
    float32 a = proj.values[i];
    float32 b = proj.values[i + 1];

    uint32 pair_number = i / 2;
    uint32 col = pair_number % rope_cos_tbl.dims[1];

    float32 cos = view_layer(rope_cos_tbl, token_idx).values[col];
    float32 sin = view_layer(rope_sin_tbl, token_idx).values[col];

    float32 new_a = a * cos - b * sin;
    float32 new_b = a * sin + b * cos;

    proj.values[i] = new_a;
    proj.values[i + 1] = new_b;
  }
}

int set_up_run_state(uint32 input_size, const llama_2_model_t* model_details, run_state_t* run_state) {
  uint32 model_dim = model_details->model_config.generic_model_config.dim;
  uint32 hidden_dim = model_details->model_config.generic_model_config.hidden_dim;
  uint32 num_attn_heads = model_details->model_config.generic_model_config.num_attn_heads;
  uint32 vocab_size = model_details->model_config.generic_model_config.vocab_size;
  uint32 num_layers = model_details->model_config.generic_model_config.num_layers;

  void* resid_stream_buf = plat_alloc_bytes(input_size * model_dim * sizeof(float32));
  if (resid_stream_buf == nullptr) {
    return -1;
  }

  void* q_proj_buf = plat_alloc_bytes( model_dim * sizeof(float32));
  if (q_proj_buf == nullptr) {
    return -1;
  }

  void* k_proj_buf = plat_alloc_bytes(MAX_TOTAL_TOKENS * num_layers * model_dim * sizeof(float32));
  if (k_proj_buf == nullptr) {
    return -1;
  }

  void* v_proj_buf = plat_alloc_bytes(MAX_TOTAL_TOKENS * num_layers * model_dim * sizeof(float32));
  if (v_proj_buf == nullptr) {
    return -1;
  }

  void* attn_buf = plat_alloc_bytes(model_dim * sizeof(float32));
  if (attn_buf == nullptr) {
    return -1;
  }

  void* scores_buf = plat_alloc_bytes(input_size * sizeof(float32));
  if (scores_buf == nullptr) {
    return -1;
  }
  
  void* scratch_buf = plat_alloc_bytes(model_dim * sizeof(float32));
  if (scratch_buf == nullptr) {
    return -1;
  }

  void* up_proj_buf_1 = plat_alloc_bytes(hidden_dim * sizeof(float32));
  if (up_proj_buf_1 == nullptr) {
    return -1;
  }

  void* up_proj_buf_2 = plat_alloc_bytes(hidden_dim * sizeof(float32));
  if (up_proj_buf_2 == nullptr) {
    return -1;
  }

  void* logits_buf = plat_alloc_bytes(vocab_size * sizeof(float32));
  if (logits_buf == nullptr) {
    return -1;
  }

  void* tokens_buf = plat_alloc_bytes((MAX_INPUT_LEN_TOKENS + MAX_OUTPUT_LEN_TOKENS) * sizeof(uint32));
  if (tokens_buf == nullptr) {
    return -1;
  }

  tensor_t resid_stream = (tensor_t) {
    .n_dims = 2,
    .dims = {input_size, model_dim},
    .values = resid_stream_buf,
  };

  tensor_t q_proj = (tensor_t) {
    .n_dims = 2,
    .dims = {num_attn_heads, model_dim / num_attn_heads},
    .values = q_proj_buf,
  };

  tensor_t k_proj = (tensor_t) {
    .n_dims = 4,
    .dims = {MAX_TOTAL_TOKENS, num_layers, num_attn_heads, model_dim / num_attn_heads},
    .values = k_proj_buf,
  };

  tensor_t v_proj = (tensor_t) {
    .n_dims = 4,
    .dims = {MAX_TOTAL_TOKENS, num_layers, num_attn_heads, model_dim / num_attn_heads},
    .values = v_proj_buf,
  };

  tensor_t attn = (tensor_t) {
    .n_dims = 1,
    .dims = {model_dim},
    .values = attn_buf,
  };

  tensor_t scores = (tensor_t) {
    .n_dims = 1,
    .dims = {input_size},
    .values = scores_buf,
  };

  tensor_t scratch = (tensor_t) {
    .n_dims = 1,
    .dims = {model_dim},
    .values = scratch_buf,
  };

  tensor_t up_proj_1 = (tensor_t) {
    .n_dims = 1,
    .dims = {hidden_dim},
    .values = up_proj_buf_1,
  };

  tensor_t up_proj_2 = (tensor_t) {
    .n_dims = 1,
    .dims = {hidden_dim},
    .values = up_proj_buf_2,
  };

  tensor_t logits = (tensor_t) {
    .n_dims = 1,
    .dims = {vocab_size},
    .values = logits_buf,
  };

  tensor_t tokens = (tensor_t) {
    .n_dims = 1,
    .dims = {MAX_INPUT_LEN_TOKENS + MAX_OUTPUT_LEN_TOKENS},
    .values = tokens_buf,
  };

  run_state->residual_stream = resid_stream;
  run_state->scratch = scratch;

  run_state->q_proj = q_proj;
  run_state->k_proj = k_proj;
  run_state->v_proj = v_proj;

  run_state->attn = attn;
  run_state->attn_scores = scores;

  run_state->up_proj_1 = up_proj_1;
  run_state->up_proj_2 = up_proj_2;

  run_state->logits = logits;

  run_state->tokens = tokens;
  
  return 0;
}