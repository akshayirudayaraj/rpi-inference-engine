#include "platform.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define WEIGHTS_PATH "models/stories15M.bin"
#define TOKENIZER_PATH "models/tokenizer.bin"

// mapping is never unmapped since the engine keeps pointers into it
static uint64_t map_file(const char* path, const void** start_ptr) {
  int fd = open(path, O_RDONLY);
  if (fd < 0) return 0;

  struct stat st;
  if (fstat(fd, &st) < 0 || st.st_size <= 0) {
    close(fd);
    return 0;
  }

  void* start = mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (start == MAP_FAILED) return 0;

  *start_ptr = start;
  return (uint64_t) st.st_size;
}

uint64_t plat_locate_weights(const void** weights_start_ptr) {
  return map_file(WEIGHTS_PATH, weights_start_ptr);
}

uint64_t plat_locate_tokenizer(const void** tokenizer_start_ptr) {
  return map_file(TOKENIZER_PATH, tokenizer_start_ptr);
}

void* plat_alloc_bytes(uint64_t size) {
  return calloc(1, (size_t) size);
}

uint64_t plat_get_time_ns() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
}

int plat_print_text(const char* buf, int size) {
  if (size < 0) return -1;
  if (fwrite(buf, 1, (size_t) size, stdout) != (size_t) size) return -1;
  if (fflush(stdout) != 0) return -1;
  return 0;
}

[[noreturn]] void plat_halt(int status) {
  exit(status);
}
