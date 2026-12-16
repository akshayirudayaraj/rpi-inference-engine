#include "platform.h"

#include "u_malloc.h"
#include "u_syscalls.h"

#define NS_PER_MS 1000000ull

typedef struct thread_start_info {
  void (*fn)(void*);
  void* arg;
} thread_start_info_t;

uint64_t plat_locate_weights(const void** weights_start_ptr) {
  struct model_info info;
  if (model_map(&info) < 0) return 0;

  *weights_start_ptr = info.weights;
  return info.weights_size;
}

uint64_t plat_locate_tokenizer(const void** tokenizer_start_ptr) {
  struct model_info info;
  if (model_map(&info) < 0) return 0;

  *tokenizer_start_ptr = info.tokenizer;
  return info.tokenizer_size;
}

void* plat_alloc_bytes(uint64_t size) {
  volatile uint8_t* bytes = malloc(size);
  if (bytes == nullptr) return nullptr;

  for (uint64_t i = 0; i < size; i++) {
    bytes[i] = 0;
  }

  return (void*) bytes;
}

uint64_t plat_get_time_ns() {
  return ticks() * NS_PER_MS;
}

static int write_all(const char* buf, int size) {
  int num_written = 0;
  while (num_written < size) {
    int64 n = write(STDOUT, buf + num_written, (uint64) (size - num_written));
    if (n <= 0) return -1;
    num_written += (int) n;
  }

  return 0;
}

// the serial console needs "\r\n" to start a new line
int plat_print_text(const char* buf, int size) {
  if (size < 0) return -1;

  int run_start = 0;
  for (int i = 0; i < size; i++) {
    if (buf[i] != '\n') continue;

    if (write_all(buf + run_start, i - run_start) < 0) return -1;
    if (write_all("\r\n", 2) < 0) return -1;
    run_start = i + 1;
  }

  return write_all(buf + run_start, size - run_start);
}

[[noreturn]] void plat_halt(int status) {
  exit(status);
}

static void thread_start(void* arg) {
  thread_start_info_t info = *(thread_start_info_t*) arg;
  free(arg);

  info.fn(info.arg);
  thread_exit();
}

int plat_thread_create(void (*fn)(void*), void* arg) {
  thread_start_info_t* info = malloc(sizeof(thread_start_info_t));
  if (info == nullptr) return -1;

  info->fn = fn;
  info->arg = arg;

  int tid = thread_create(thread_start, info);
  if (tid < 0) free(info);

  return tid;
}

int plat_thread_join(int tid) {
  return thread_join(tid);
}
