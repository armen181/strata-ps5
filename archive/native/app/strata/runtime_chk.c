// SPDX-License-Identifier: GPL-3.0-or-later
// Bounds-checked string entry points that Clang's host builtins library calls
// from emutls.c. The console libc exports none of them. Nothing in this app
// needs the bounds check, so forward to the plain function.
//
// This file is appended to ps5-homebrew-ui's src/runtime/runtime_shims.c by
// build.sh. It is only needed when the link uses the host Clang's
// libclang_rt.builtins-x86_64.a (Clang 22 here); it is harmless otherwise.

#include <string.h>

void *__memset_chk(void *dest, int value, size_t count, size_t dest_size)
{
    (void)dest_size;
    return memset(dest, value, count);
}

void *__memcpy_chk(void *dest, const void *src, size_t count, size_t dest_size)
{
    (void)dest_size;
    return memcpy(dest, src, count);
}

void *__memmove_chk(void *dest, const void *src, size_t count, size_t dest_size)
{
    (void)dest_size;
    return memmove(dest, src, count);
}
