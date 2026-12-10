// SPDX-License-Identifier: MIT
#include "ps5_native/runtime.h"
#include <string.h>

int strata_native_check_memory(const strata_native_memory_ops *ops, strata_native_admission *r) {
    if (!r) return -1;
    memset(r, 0, sizeof(*r));
    if (!ops || !ops->pool_size || !ops->available || !ops->allocate ||
        !ops->map || !ops->unmap || !ops->release) return -1;
    void *ctx = ops->context;
    r->pool_bytes = ops->pool_size(ctx);
    if (r->pool_bytes < STRATA_NATIVE_PROBE_BYTES) return 0;
    r->available_called = 1;
    r->available_rc = ops->available(ctx, r->pool_bytes, &r->available_bytes);
    if (r->available_rc || r->available_bytes < STRATA_NATIVE_PROBE_BYTES) return 0;
    int64_t physical = 0;
    r->allocate_called = 1;
    r->allocate_rc = ops->allocate(ctx, r->pool_bytes, STRATA_NATIVE_PROBE_BYTES, &physical);
    if (r->allocate_rc) return 0;
    void *mapping = NULL;
    r->map_called = 1;
    r->map_rc = ops->map(ctx, physical, STRATA_NATIVE_PROBE_BYTES, &mapping);
    if (!r->map_rc && mapping) {
        volatile uint32_t *p = (volatile uint32_t *)mapping;
        const size_t words = STRATA_NATIVE_PROBE_BYTES / sizeof(*p);
        for (size_t i = 0; i < words; ++i) p[i] = (uint32_t)i ^ UINT32_C(0xa17c5e39);
        r->cpu_pattern_ok = 1;
        for (size_t i = 0; i < words; ++i) {
            if (p[i] != ((uint32_t)i ^ UINT32_C(0xa17c5e39))) {
                r->cpu_pattern_ok = 0;
                break;
            }
        }
        r->unmap_called = 1;
        r->unmap_rc = ops->unmap(ctx, mapping, STRATA_NATIVE_PROBE_BYTES);
        if (r->unmap_rc) return 0;
    }
    r->release_called = 1;
    r->release_rc = ops->release(ctx, physical, STRATA_NATIVE_PROBE_BYTES);
    r->passed = r->map_rc == 0 && r->cpu_pattern_ok && r->unmap_called && r->release_rc == 0;
    return 0;
}
