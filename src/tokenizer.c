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
  return token_idx > 0 && token_ids[token_idx - 1] == 1 && entry.num_bytes > 0 && text[0] == ' ';
}

void decode(uint32* token_ids, uint32 output_len, tokenizer_t tokenizer) {
  for (uint32 i = 0; i < output_len; i++) {
    ASSERT(in_range_inclusive(token_ids[i], 0, tokenizer.num_entries - 1));

    if (token_ids[i] == 1) { // BOS
      continue;
    }

    tokenizer_entry_t token_entry = tokenizer.tokenizer_table[token_ids[i]];
    char* token_ptr = (char*) token_entry.token_ptr;
    uint32 token_num_bytes = token_entry.num_bytes;
    char val = (char) (token_ids[i] - 3);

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