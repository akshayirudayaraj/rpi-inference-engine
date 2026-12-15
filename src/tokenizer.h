#ifndef _TOKENIZER_H
#define _TOKENIZER_H

#include "model.h"
#include "types.h"

#define BOS_TOKEN 1
#define FIRST_BYTE_TOKEN 3
#define MAX_MERGED_LEN 64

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
int load_tokenizer(const void* model_tokenizer_ptr, uint64 size, uint32 vocab_size, tokenizer_t* tokenizer);

void decode(uint32* token_ids, uint32 output_len, tokenizer_t tokenizer);

// returns num tokens written, or -1 if they do not fit in max_tokens
int encode(const char* text, uint32 text_len, tokenizer_t tokenizer, uint32* token_ids, uint32 max_tokens);

#endif // _TOKENIZER_H