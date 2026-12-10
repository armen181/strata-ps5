// SPDX-License-Identifier: MIT
// Minimal AGC entry wrap for the single-GPU-client title. The RADV driver in
// the pinned title archive calls sceAgcInit; the link recipe rewrites it to
// this symbol. PS5LM serializes two GPU clients here; this title has one, so
// forwarding to the real entry is enough.
#include <stdint.h>

extern int __real_sceAgcInit(uint32_t flags);

int __wrap_sceAgcInit(uint32_t flags) {
    return __real_sceAgcInit(flags);
}
