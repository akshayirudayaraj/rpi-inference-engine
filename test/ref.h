// Host-only test helpers. They read the reference files in ref/.
// Do not include this file in engine code (src/).
#ifndef TEST_REF_H
#define TEST_REF_H

#include <stddef.h>
#include <stdint.h>

// Read ref/<name>.bin. Set *count to the number of elements.
// The program stops with a message if the file is missing.
// Set the environment variable REF_DIR to use a different directory.
float *ref_load_f32(const char *name, size_t *count);
int32_t *ref_load_i32(const char *name, size_t *count);

// Compare got[0..count) with ref/<name>.bin and print one line.
// Return 1 if the largest absolute difference is <= tol. Return 0 if not.
// A NaN in got[] is a failure.
int ref_check(const char *name, const float *got, size_t count, float tol);

// Same as ref_check, but compare with elements [offset, offset+count) of the
// reference file. Use it to compare one row (one position) of a tensor.
int ref_check_at(const char *name, size_t offset, const float *got,
                 size_t count, float tol);

// Compare two int32 arrays for exact equality. Print the first difference.
int ref_check_i32(const char *name, const int32_t *got, size_t count);

#endif
