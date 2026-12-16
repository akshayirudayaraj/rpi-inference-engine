#ifndef _PLATFORM_H
#define _PLATFORM_H

#include <stdint.h>

// returns num bytes there or 0 on failure (weight file of 0 bytes is invalid)
// 
// writes address of first byte of weights into input ptr
uint64_t plat_locate_weights(const void** weights_start_ptr);

// returns num bytes there or 0 on failure (tokenizer file of 0 bytes is invalid)
// 
// writes address of first byte of tokenizer into input ptr
uint64_t plat_locate_tokenizer(const void** tokenizer_start_ptr);

// alloc n bytes and return pointer to the start, nullptr on failure
// 
// memory is zeroed and 4-byte aligned, and there is no way to free memory
void* plat_alloc_bytes(uint64_t size);

// returns current time from arbitrary start (used only for differences)
// 
// timer must not jump back
uint64_t plat_get_time_ns();

// print n bytes or return -1 on failure
int plat_print_text(const char* buf, int size);

// platform exit, which is needed when asserts fail
[[noreturn]] void plat_halt(int status);

// return thread id or -1 on failure
int plat_thread_create(void (*fn)(void*), void* arg);

// return 0 or -1 on failure
int plat_thread_join(int tid);

#endif // _PLATFORM_H