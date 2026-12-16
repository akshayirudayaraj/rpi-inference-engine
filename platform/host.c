#include "platform.h"

#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define WEIGHTS_PATH "models/stories15M.bin"
#define TOKENIZER_PATH "models/tokenizer.bin"
#define MAX_THREADS 16

typedef struct thread_slot {
  bool in_use;
  pthread_t thread;
  void (*fn)(void*);
  void* arg;
} thread_slot_t;

static thread_slot_t thread_slots[MAX_THREADS];
static pthread_mutex_t thread_slots_lock = PTHREAD_MUTEX_INITIALIZER;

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

static void* thread_start(void* arg) {
  thread_slot_t* slot = arg;
  slot->fn(slot->arg);
  return nullptr;
}

int plat_thread_create(void (*fn)(void*), void* arg) {
  pthread_mutex_lock(&thread_slots_lock);

  int tid = -1;
  for (int i = 0; i < MAX_THREADS && tid < 0; i++) {
    if (!thread_slots[i].in_use) tid = i;
  }

  if (tid >= 0) {
    thread_slot_t* slot = &thread_slots[tid];
    slot->fn = fn;
    slot->arg = arg;
    if (pthread_create(&slot->thread, nullptr, thread_start, slot) == 0) {
      slot->in_use = true;
    } else {
      tid = -1;
    }
  }

  pthread_mutex_unlock(&thread_slots_lock);
  return tid;
}

int plat_thread_join(int tid) {
  if (tid < 0 || tid >= MAX_THREADS) return -1;

  pthread_mutex_lock(&thread_slots_lock);
  bool in_use = thread_slots[tid].in_use;
  pthread_t thread = thread_slots[tid].thread;
  pthread_mutex_unlock(&thread_slots_lock);

  if (!in_use || pthread_join(thread, nullptr) != 0) return -1;

  pthread_mutex_lock(&thread_slots_lock);
  thread_slots[tid].in_use = false;
  pthread_mutex_unlock(&thread_slots_lock);
  return 0;
}
