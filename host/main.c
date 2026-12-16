#include <stdio.h>
#include <string.h>

#include "forward.h"
#include "model.h"
#include "platform.h"
#include "tokenizer.h"
#include "types.h"

// encode returns at most two more tokens than the prompt has chars
#define MAX_PROMPT_LEN_CHARS (MAX_INPUT_LEN_TOKENS - 2)

int main(int argc, char** argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: %s \"prompt\"\n", argv[0]);
    return 1;
  }

  char* prompt = argv[1];
  if (strlen(prompt) > MAX_PROMPT_LEN_CHARS) {
    fprintf(stderr, "prompt is longer than %d chars\n", MAX_PROMPT_LEN_CHARS);
    return 1;
  }

  const void* weights;
  uint64 weights_size = plat_locate_weights(&weights);
  if (weights_size == 0) {
    fprintf(stderr, "could not find weights\n");
    return 1;
  }

  llama_2_model_t model;
  if (load_llama_2_model(weights, weights_size, &model) != 0) {
    fprintf(stderr, "could not load model\n");
    return 1;
  }

  const void* tokenizer_file;
  uint64 tokenizer_size = plat_locate_tokenizer(&tokenizer_file);
  if (tokenizer_size == 0) {
    fprintf(stderr, "could not find tokenizer\n");
    return 1;
  }

  tokenizer_t tokenizer;
  uint32 vocab_size = model.model_config.generic_model_config.vocab_size;
  if (load_tokenizer(tokenizer_file, tokenizer_size, vocab_size, &tokenizer) != 0) {
    fprintf(stderr, "could not load tokenizer\n");
    return 1;
  }

  printf("%s", prompt);
  fflush(stdout);

  if (llama_infer_from_text(prompt, &model, tokenizer) != 0) {
    fprintf(stderr, "inference failed\n");
    return 1;
  }

  printf("\n");
  return 0;
}
