#include "tokenizer.h"

#include "model.h"
#include "platform.h"
#include "types.h"
#include "utils.h"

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

static bool is_byte_token(tokenizer_entry_t entry) {
  const char* text = (const char*) entry.token_ptr;
  return entry.num_bytes == 6 && text[0] == '<' && text[1] == '0' && text[2] == 'x' && text[5] == '>';
}

static bool starts_with_space_after_bos(uint32* token_ids, uint32 token_idx, tokenizer_entry_t entry) {
  const char* text = (const char*) entry.token_ptr;
  return token_idx > 0 && token_ids[token_idx - 1] == BOS_TOKEN && entry.num_bytes > 0 && text[0] == ' ';
}

void decode(uint32* token_ids, uint32 output_len, tokenizer_t tokenizer) {
  for (uint32 i = 0; i < output_len; i++) {
    ASSERT(in_range_inclusive(token_ids[i], 0, tokenizer.num_entries - 1));

    if (token_ids[i] == BOS_TOKEN) {
      continue;
    }

    tokenizer_entry_t token_entry = tokenizer.tokenizer_table[token_ids[i]];
    char* token_ptr = (char*) token_entry.token_ptr;
    uint32 token_num_bytes = token_entry.num_bytes;
    char val = (char) (token_ids[i] - FIRST_BYTE_TOKEN);

    if (is_byte_token(token_entry)) {
      token_ptr = &val;
      token_num_bytes = 1;
    } else if (starts_with_space_after_bos(token_ids, i, token_entry)) {
      token_ptr++;
      token_num_bytes--;
    }

    plat_print_text(token_ptr, token_num_bytes);
  }
}

static int32 find_token(const char* text, uint32 num_bytes, tokenizer_t tokenizer) {
  for (uint32 i = 0; i < tokenizer.num_entries; i++) {
    tokenizer_entry_t entry = tokenizer.tokenizer_table[i];
    if (entry.num_bytes != num_bytes) continue;

    const char* entry_text = (const char*) entry.token_ptr;
    uint32 num_equal = 0;
    while (num_equal < num_bytes && entry_text[num_equal] == text[num_equal]) num_equal++;

    if (num_equal == num_bytes) return (int32) i;
  }

  return -1;
}

static uint32 utf8_char_len(uint8 first_byte) {
  if (first_byte >= 0xF0) return 4;
  if (first_byte >= 0xE0) return 3;
  if (first_byte >= 0xC0) return 2;
  return 1;
}

int encode(const char* text, uint32 text_len, tokenizer_t tokenizer, uint32* token_ids, uint32 max_tokens) {
  ASSERT(tokenizer.max_token_len <= MAX_MERGED_LEN);

  if (text_len + 2 > max_tokens) return -1;

  uint32 num_tokens = 0;
  token_ids[num_tokens++] = BOS_TOKEN;

  if (text_len > 0) {
    int32 space_token = find_token(" ", 1, tokenizer);
    ASSERT(space_token >= 0);
    token_ids[num_tokens++] = space_token;
  }

  uint32 text_idx = 0;
  while (text_idx < text_len) {
    uint32 char_len = utf8_char_len((uint8) text[text_idx]);
    if (char_len > text_len - text_idx) char_len = text_len - text_idx;

    int32 char_token = find_token(text + text_idx, char_len, tokenizer);
    if (char_token >= 0) {
      token_ids[num_tokens++] = char_token;
    } else {
      for (uint32 i = 0; i < char_len; i++) {
        token_ids[num_tokens++] = (uint8) text[text_idx + i] + FIRST_BYTE_TOKEN;
      }
    }

    text_idx += char_len;
  }

  char merged[MAX_MERGED_LEN];

  while (true) {
    float32 best_score = -__builtin_inff();
    int32 best_token = -1;
    uint32 best_idx = 0;

    for (uint32 i = 0; i + 1 < num_tokens; i++) {
      tokenizer_entry_t left = tokenizer.tokenizer_table[token_ids[i]];
      tokenizer_entry_t right = tokenizer.tokenizer_table[token_ids[i + 1]];

      uint32 merged_len = left.num_bytes + right.num_bytes;
      if (merged_len > tokenizer.max_token_len) continue;

      memcpy(merged, (const char*) left.token_ptr, left.num_bytes);
      memcpy(merged + left.num_bytes, (const char*) right.token_ptr, right.num_bytes);

      int32 merged_token = find_token(merged, merged_len, tokenizer);
      if (merged_token < 0) continue;

      float32 score = tokenizer.tokenizer_table[merged_token].token_score;
      if (score > best_score) {
        best_score = score;
        best_token = merged_token;
        best_idx = i;
      }
    }

    if (best_token < 0) break;

    token_ids[best_idx] = best_token;
    for (uint32 i = best_idx + 1; i + 1 < num_tokens; i++) {
      token_ids[i] = token_ids[i + 1];
    }
    num_tokens--;
  }

  return (int) num_tokens;
}