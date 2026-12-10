// SPDX-License-Identifier: MIT
#include "ps5_native/runtime.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "line %d: %s\n", __LINE__, #x); exit(1); } } while (0)
typedef struct {
    int64_t pool;
    size_t available;
    int available_rc, allocate_rc, map_rc, unmap_rc, release_rc, null_mapping;
    unsigned allocations, mappings, unmaps, releases;
    void *data;
} fixture;
static int64_t pool(void *v) { return ((fixture *)v)->pool; }
static int available(void *v, int64_t end, size_t *bytes) {
    fixture *f = v; CHECK(end == f->pool); *bytes = f->available; return f->available_rc;
}
static int allocate(void *v, int64_t end, size_t bytes, int64_t *physical) {
    fixture *f = v; CHECK(end == f->pool); CHECK(bytes == STRATA_NATIVE_PROBE_BYTES);
    f->allocations++; *physical = 0x400000; return f->allocate_rc;
}
static int map(void *v, int64_t physical, size_t bytes, void **ptr) {
    fixture *f = v; CHECK(physical == 0x400000); CHECK(bytes == STRATA_NATIVE_PROBE_BYTES);
    f->mappings++;
    if (!f->map_rc && !f->null_mapping) *ptr = f->data;
    return f->map_rc;
}
static int unmap(void *v, void *p, size_t bytes) {
    fixture *f = v; CHECK(p == f->data); CHECK(bytes == STRATA_NATIVE_PROBE_BYTES);
    f->unmaps++; return f->unmap_rc;
}
static int release(void *v, int64_t physical, size_t bytes) {
    fixture *f = v; CHECK(physical == 0x400000); CHECK(bytes == STRATA_NATIVE_PROBE_BYTES);
    f->releases++; return f->release_rc;
}
int main(void) {
    void *data = malloc(STRATA_NATIVE_PROBE_BYTES); CHECK(data);
    for (int scenario = 0; scenario < 10; ++scenario) {
        fixture f = {0}; f.data = data; f.pool = 1024 * 1024 * 1024; f.available = 16 * 1024 * 1024;
        switch (scenario) {
            case 1: f.pool = 0; break;
            case 2: f.pool = -1; break;
            case 3: f.available_rc = -3; break;
            case 4: f.available = 4096; break;
            case 5: f.allocate_rc = -5; break;
            case 6: f.map_rc = -6; break;
            case 7: f.unmap_rc = -7; break;
            case 8: f.release_rc = -8; break;
            case 9: f.null_mapping = 1; break;
        }
        strata_native_memory_ops ops = {&f, pool, available, allocate, map, unmap, release};
        strata_native_admission r;
        CHECK(strata_native_check_memory(&ops, &r) == 0);
        CHECK(r.passed == (scenario == 0));
        CHECK(f.allocations == (scenario == 0 || scenario >= 5));
        CHECK(f.mappings == (scenario == 0 || scenario >= 6));
        CHECK(f.unmaps == (scenario == 0 || scenario == 7 || scenario == 8));
        CHECK(f.releases == (scenario == 0 || scenario == 6 || scenario == 8 || scenario == 9));
    }
    strata_native_admission invalid;
    CHECK(strata_native_check_memory(NULL, &invalid) == -1);
    CHECK(strata_native_check_memory(NULL, NULL) == -1);
    free(data);
    puts("native memory admission: 10 lifecycle/failure cases passed");
    return 0;
}
