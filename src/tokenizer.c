#include "tokenizer.h"

#include "platform.h"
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