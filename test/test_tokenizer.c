#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model.h"
#include "platform.h"
#include "ref.h"
#include "tokenizer.h"

#define MAX_LINE 1024
#define MAX_IDS 256

// each line of ref/tok_cases.txt is the text, a tab, then the ids
static int test_encode_cases(tokenizer_t tokenizer) {
  FILE* file = fopen("ref/tok_cases.txt", "rb");
  if (file == nullptr) return 0;

  int passed = 1;
  char line[MAX_LINE];
  while (fgets(line, sizeof(line), file) != nullptr) {
    char* tab = strchr(line, '\t');
    if (tab == nullptr) continue;
    *tab = '\0';

    int32_t want[MAX_IDS];
    size_t num_want = 0;
    char* cursor = tab + 1;
    while (true) {
      char* end;
      long id = strtol(cursor, &end, 10);
      if (end == cursor) break;
      want[num_want++] = (int32_t) id;
      cursor = end;
    }

    uint32 got[MAX_IDS];
    int num_got = encode(line, (uint32) strlen(line), tokenizer, got, MAX_IDS);

    int case_passed = num_got == (int) num_want;
    for (size_t i = 0; case_passed && i < num_want; i++) {
      if ((int32_t) got[i] != want[i]) case_passed = 0;
    }

    printf("%s encode \"%s\"\n", case_passed ? "ok  " : "FAIL", line);
    if (!case_passed) passed = 0;
  }

  fclose(file);
  return passed;
}

static int test_encode_too_long(tokenizer_t tokenizer) {
  uint32 got[4];
  int passed = encode("hello", 5, tokenizer, got, 4) == -1;
  printf("%s encode fails when the ids do not fit\n", passed ? "ok  " : "FAIL");
  return passed;
}

int main() {
  const void* weights;
  uint64 size = plat_locate_weights(&weights);
  if (size == 0) return 1;

  llama_2_model_t model;
  if (load_llama_2_model(weights, size, &model) != 0) return 1;

  const void* tokenizer_file;
  uint64 tokenizer_size = plat_locate_tokenizer(&tokenizer_file);
  if (tokenizer_size == 0) return 1;

  tokenizer_t tokenizer;
  uint32 vocab_size = model.model_config.generic_model_config.vocab_size;
  if (load_tokenizer(tokenizer_file, tokenizer_size, vocab_size, &tokenizer) != 0) return 1;

  int passed = 1;
  if (!test_encode_cases(tokenizer)) passed = 0;
  if (!test_encode_too_long(tokenizer)) passed = 0;

  return passed ? 0 : 1;
}
