// SPDX-License-Identifier: MIT
#ifndef STRATA_PS5_NATIVE_RUNTIME_H
#define STRATA_PS5_NATIVE_RUNTIME_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* One small admission check, not a GPU executor or model-memory planner. */
enum { STRATA_NATIVE_PROBE_BYTES = 2 * 1024 * 1024 };
typedef struct {
    void *context;
    int64_t (*pool_size)(void *);
    int (*available)(void *, int64_t, size_t *);
    int (*allocate)(void *, int64_t, size_t, int64_t *);
    int (*map)(void *, int64_t, size_t, void **);
    int (*unmap)(void *, void *, size_t);
    int (*release)(void *, int64_t, size_t);
} strata_native_memory_ops;

typedef struct {
    int64_t pool_bytes;
    size_t available_bytes;
    int available_rc, allocate_rc, map_rc, unmap_rc, release_rc;
    int available_called, allocate_called, map_called, unmap_called, release_called;
    int cpu_pattern_ok, passed;
} strata_native_admission;

/* Never reserves model-sized memory. Always cleans up an acquired mapping and
 * allocation. If unmap fails, retains the reservation rather than freeing
 * physical pages that might still be mapped. */
int strata_native_check_memory(const strata_native_memory_ops *, strata_native_admission *);

#ifdef __cplusplus
}
#endif
#endif
