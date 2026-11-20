// Host-only test helpers. See ref.h.
#include "ref.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static void *load(const char *name, size_t elem, size_t *count) {
    const char *dir = getenv("REF_DIR");
    char path[512];
    snprintf(path, sizeof path, "%s/%s.bin", dir ? dir : "ref", name);
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "ref: cannot open %s (run `make ref`)\n", path);
        exit(2);
    }
    fseek(f, 0, SEEK_END);
    long bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *buf = malloc(bytes > 0 ? (size_t)bytes : 1);
    if (!buf || fread(buf, 1, (size_t)bytes, f) != (size_t)bytes) {
        fprintf(stderr, "ref: cannot read %s\n", path);
        exit(2);
    }
    fclose(f);
    *count = (size_t)bytes / elem;
    return buf;
}

float *ref_load_f32(const char *name, size_t *count) {
    return load(name, sizeof(float), count);
}

int32_t *ref_load_i32(const char *name, size_t *count) {
    return load(name, sizeof(int32_t), count);
}

int ref_check_at(const char *name, size_t offset, const float *got,
                 size_t count, float tol) {
    size_t n;
    float *want = ref_load_f32(name, &n);
    if (offset + count > n) {
        printf("FAIL %-14s range [%zu, %zu) is outside the file (%zu elements)\n",
               name, offset, offset + count, n);
        free(want);
        return 0;
    }
    float worst = 0.0f;
    size_t at = 0;
    int bad = 0;
    for (size_t i = 0; i < count; i++) {
        float d = fabsf(got[i] - want[offset + i]);
        if (isnan(d)) {
            bad = 1;
            at = i;
            break;
        }
        if (d > worst) {
            worst = d;
            at = i;
        }
    }
    int ok = !bad && worst <= tol;
    printf("%s %-14s max abs diff %.3e at [%zu]: got %.7g, want %.7g (tol %.1e)\n",
           ok ? "ok  " : "FAIL", name, bad ? NAN : worst, offset + at, got[at],
           want[offset + at], tol);
    free(want);
    return ok;
}

int ref_check(const char *name, const float *got, size_t count, float tol) {
    size_t n;
    free(ref_load_f32(name, &n));
    if (n != count) {
        printf("FAIL %-14s count is %zu, reference has %zu\n", name, count, n);
        return 0;
    }
    return ref_check_at(name, 0, got, count, tol);
}

int ref_check_i32(const char *name, const int32_t *got, size_t count) {
    size_t n;
    int32_t *want = ref_load_i32(name, &n);
    int ok = 1;
    if (n != count) {
        printf("FAIL %-14s count is %zu, reference has %zu\n", name, count, n);
        ok = 0;
    }
    for (size_t i = 0; ok && i < count; i++) {
        if (got[i] != want[i]) {
            printf("FAIL %-14s first difference at [%zu]: got %d, want %d\n",
                   name, i, got[i], want[i]);
            ok = 0;
        }
    }
    if (ok) printf("ok   %-14s %zu values are equal\n", name, count);
    free(want);
    return ok;
}
