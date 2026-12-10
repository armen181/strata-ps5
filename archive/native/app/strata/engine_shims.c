// ps5-homebrew-ui - Process-level runtime shims for the OpenGL runtime.
// Copyright (C) 2026 BlackBearReloaded
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Adapted from ps5-opengl native-app/runtime_shims.c: the app log receipt,
// the never-return main policy, and libc entry points the clean-room libc
// shim does not provide but the statically linked Mesa runtime references.

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

extern int sceKernelUsleep(uint32_t microseconds);
extern uint64_t sceKernelGetProcessTime(void);

/* The log goes into the title's own storage (a sandbox has no /data). While
 * the title runs, FTP reads it at
 * /mnt/sandbox/<TITLE_ID>_000/download0/hui/dev/app.log. */
#define HUI_PARENT_DIR "/download0/hui"
#define HUI_DATA_DIR HUI_PARENT_DIR "/dev"
#define HUI_LOG_PATH HUI_DATA_DIR "/app.log"

#ifndef STRATA_ENGINE_RADV

__attribute__((constructor)) static void hui_open_log(void)
{
    mkdir(HUI_PARENT_DIR, 0755);
    mkdir(HUI_DATA_DIR, 0755);
    /* Keep the previous launch's log for post-close inspection. */
    rename(HUI_LOG_PATH, HUI_DATA_DIR "/app.prev.log");
    FILE *stream = freopen(HUI_LOG_PATH, "w", stdout);
    /* Start a fresh receipt, then make both streams append-only and unbuffered
     * so the log survives a shell close or a GPU fail-stop. */
    if (stream != NULL)
        stream = freopen(HUI_LOG_PATH, "a", stdout);
    if (stream != NULL)
        setvbuf(stream, NULL, _IONBF, 0);
    stream = freopen(HUI_LOG_PATH, "a", stderr);
    if (stream != NULL)
        setvbuf(stream, NULL, _IONBF, 0);
}

/* Returning from main or calling exit() crashes a native title; stay alive
 * until the shell closes the title. */
__attribute__((noreturn)) void catchReturnFromMain(int status)
{
    printf("[HUI] main returned status=%d\n", status);
    fflush(NULL);
    for (;;)
        sceKernelUsleep(100000);
}

void hui_glapi_tls_context_init(void) __asm__("_ZTH23_mesa_glapi_tls_Context");

void hui_glapi_tls_context_init(void)
{
}

__attribute__((noreturn)) void __assert(const char *function, const char *file, int line,
                                        const char *expression)
{
    fprintf(stderr, "[HUI] assertion failed: %s (%s:%d, %s)\n", expression, file, line, function);
    abort();
}

/* The OpenGL runtime's shader cache (PS5_SHADER_CACHE_DIR) writes through
 * mkstemp(). The SDK binds mkstemp and isatty to libScePosixForWebKit, a
 * system library a native title does not load: a call jumps to address 0, and
 * an app that sets the cache folder stops at its first shader. These
 * definitions are linked instead of those imports. */
int mkstemps(char *template_name, int suffix_length)
{
    static const char letters[] = "abcdefghijklmnopqrstuvwxyz0123456789";
    static unsigned counter;
    const size_t length = template_name ? strlen(template_name) : 0;

    if (suffix_length < 0 || length < (size_t)suffix_length + 6u)
    {
        errno = EINVAL;
        return -1;
    }
    char *name = template_name + length - (size_t)suffix_length - 6u;
    for (int i = 0; i < 6; ++i)
    {
        if (name[i] != 'X')
        {
            errno = EINVAL;
            return -1;
        }
    }
    for (int attempt = 0; attempt < 100; ++attempt)
    {
        uint64_t value = sceKernelGetProcessTime() +
                         (uint64_t)__atomic_add_fetch(&counter, 1u, __ATOMIC_RELAXED) *
                             UINT64_C(0x9E3779B97F4A7C15);
        for (int i = 0; i < 6; ++i)
        {
            name[i] = letters[value % 36u];
            value /= 36u;
        }
        const int file = open(template_name, O_RDWR | O_CREAT | O_EXCL, 0600);
        if (file >= 0 || errno != EEXIST)
            return file;
    }
    errno = EEXIST;
    return -1;
}

int mkstemp(char *template_name)
{
    return mkstemps(template_name, 0);
}

int isatty(int descriptor)
{
    (void)descriptor;
    errno = ENOTTY;
    return 0;
}

/* The console's splash picture stays up until the app has presented its first
 * frame. The OpenGL runtime asks to hide it as soon as the display opens,
 * which leaves a black screen while programs build and fonts load (several
 * seconds at 4K). The build routes every such call here (--wrap), and
 * sys::hide_splash_screen() lets them through. */
extern int __real_sceSystemServiceHideSplashScreen(void);
static int hui_splash_released;

void hui_release_splash(void)
{
    hui_splash_released = 1;
}

int __wrap_sceSystemServiceHideSplashScreen(void)
{
    return hui_splash_released ? __real_sceSystemServiceHideSplashScreen() : 0;
}

void openlog(const char *identifier, int option, int facility)
{
    (void)identifier;
    (void)option;
    (void)facility;
}

FILE *popen(const char *command, const char *mode)
{
    (void)command;
    (void)mode;
    errno = ENOSYS;
    return NULL;
}

int pclose(FILE *stream)
{
    (void)stream;
    errno = ENOSYS;
    return -1;
}

/* Clang's host libclang_rt.builtins (the link's C++ runtime) calls the
 * _chk variants of string functions from emutls.c. The console libc exports
 * none of them, and nothing in the app needs the bounds check: forward to the
 * plain function so the runtime links and runs. */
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

/* RADV and ps5-opengl both call the AGC entry. One init, then wait for it. */
static int strata_agc_state;
int __real_sceAgcInit(uint32_t flags);
int __wrap_sceAgcInit(uint32_t flags)
{
    if (__sync_bool_compare_and_swap(&strata_agc_state, 0, 1)) {
        int result = __real_sceAgcInit(flags);
        __sync_lock_test_and_set(&strata_agc_state, 2);
        return result;
    }
    while (__sync_fetch_and_add(&strata_agc_state, 0) != 2)
        sceKernelUsleep(100);
    return 0;
}

/* libc++'s locale.cpp is pulled in by the engine's exceptions/RTTI. The
 * console libc has no working *_l entry points; the app never uses locales,
 * so these forward to the plain C functions or a harmless default. */
#include <stdarg.h>
#include <ctype.h>
#include <locale.h>
#include <nl_types.h>
#include <runetype.h>
#include <time.h>
#include <wchar.h>
#include <wctype.h>
locale_t newlocale(int mask, const char *name, locale_t base)
{ (void)mask; (void)name; (void)base; return (locale_t)1; }
int freelocale(locale_t locale) { (void)locale; return 0; }
double strtod_l(const char *s, char **end, locale_t l) { (void)l; return strtod(s, end); }
float strtof_l(const char *s, char **end, locale_t l) { (void)l; return strtof(s, end); }
long double strtold_l(const char *s, char **end, locale_t l) { (void)l; return strtold(s, end); }
long long strtoll_l(const char *s, char **end, int base, locale_t l)
{ (void)l; return strtoll(s, end, base); }
unsigned long long strtoull_l(const char *s, char **end, int base, locale_t l)
{ (void)l; return strtoull(s, end, base); }
int snprintf_l(char *out, size_t n, locale_t l, const char *fmt, ...)
{ (void)l; va_list ap; va_start(ap, fmt); int r = vsnprintf(out, n, fmt, ap); va_end(ap); return r; }
int sscanf_l(const char *s, locale_t l, const char *fmt, ...)
{ (void)l; va_list ap; va_start(ap, fmt); int r = vsscanf(s, fmt, ap); va_end(ap); return r; }
int asprintf_l(char **out, locale_t l, const char *fmt, ...)
{ (void)l; va_list ap; va_start(ap, fmt); int r = vasprintf(out, fmt, ap); va_end(ap); return r; }
int strcoll_l(const char *a, const char *b, locale_t l)
{ (void)l; return strcmp(a, b); }
size_t strxfrm_l(char *out, const char *in, size_t n, locale_t l)
{ (void)l; size_t len = strlen(in); if (n) { size_t copy = len < n - 1 ? len : n - 1; memcpy(out, in, copy); out[copy] = 0; } return len; }
int wcscoll_l(const wchar_t *a, const wchar_t *b, locale_t l)
{ (void)l; return wcscmp(a, b); }
size_t wcsxfrm_l(wchar_t *out, const wchar_t *in, size_t n, locale_t l)
{ (void)l; size_t len = wcslen(in); if (n) { size_t copy = len < n - 1 ? len : n - 1; memcpy(out, in, copy * sizeof(wchar_t)); out[copy] = 0; } return len; }
int iswctype_l(wint_t c, wctype_t t, locale_t l)
{ (void)l; (void)c; (void)t; return 0; }
size_t mbsrtowcs_l(wchar_t *out, const char **in, size_t n, mbstate_t *state, locale_t l)
{ (void)l; return mbsrtowcs(out, in, n, state); }
size_t strftime_l(char *out, size_t n, const char *fmt, const struct tm *tm, locale_t l)
{ (void)l; return strftime(out, n, fmt, tm); }
nl_catd catopen(const char *name, int flag) { (void)name; (void)flag; return (nl_catd)-1; }
char *catgets(nl_catd cat, int set, int msg, const char *fallback)
{ (void)cat; (void)set; (void)msg; return (char *)fallback; }
int catclose(nl_catd cat) { (void)cat; return 0; }
_RuneLocale *__runes_for_locale(locale_t l, int *limit) { (void)l; if (limit) *limit = 0; return 0; }
int mbtowc_l(wchar_t *pwc, const char *s, size_t n, locale_t l)
{ (void)l; return mbtowc(pwc, s, n); }
int ___mb_cur_max_l(locale_t l) { (void)l; return MB_CUR_MAX; }
size_t mbrlen_l(const char *s, size_t n, mbstate_t *ps, locale_t l)
{ (void)l; return mbrlen(s, n, ps); }
struct lconv *localeconv_l(locale_t l) { (void)l; return localeconv(); }
/* Wide-character locale entry points: the plain C forms are enough because
 * the app never selects a non-C locale. */
wint_t btowc_l(int c, locale_t l) { (void)l; return btowc(c); }
int wctob_l(wint_t c, locale_t l) { (void)l; return wctob(c); }
size_t mbrtowc_l(wchar_t *p, const char *s, size_t n, mbstate_t *st, locale_t l)
{ (void)l; return mbrtowc(p, s, n, st); }
size_t mbsnrtowcs_l(wchar_t *out, const char **in, size_t bytes, size_t n, mbstate_t *st, locale_t l)
{ (void)l; (void)bytes; return mbsrtowcs(out, in, n, st); }
size_t wcrtomb_l(char *out, wchar_t c, mbstate_t *st, locale_t l)
{ (void)l; return wcrtomb(out, c, st); }
size_t wcsnrtombs_l(char *out, const wchar_t **in, size_t chars, size_t n, mbstate_t *st, locale_t l)
{ (void)l; (void)chars; return wcsrtombs(out, in, n, st); }
unsigned long ___runetype_l(__ct_rune_t c, locale_t l) { (void)c; (void)l; return 0; }
__ct_rune_t ___tolower_l(__ct_rune_t c, locale_t l) { (void)l; return tolower(c); }
__ct_rune_t ___toupper_l(__ct_rune_t c, locale_t l) { (void)l; return toupper(c); }
int ___mb_cur_max(void) { return 1; }

/* RADV's cache/userspace helpers the title libc does not export. */
#include <dirent.h>
#include <pwd.h>
#include <regex.h>
int dirfd(DIR *d) { (void)d; return -1; }
int getpwuid_r(uid_t uid, struct passwd *pwd, char *buf, size_t len, struct passwd **result)
{ (void)uid; (void)pwd; (void)buf; (void)len; if (result) *result = 0; return -1; }
struct tm *localtime_r(const time_t *t, struct tm *out)
{ struct tm *v = localtime(t); if (!v) return 0; *out = *v; return out; }
FILE *open_memstream(char **ptr, size_t *sizeloc) { (void)ptr; (void)sizeloc; return 0; }
int posix_fallocate(int fd, off_t offset, off_t len) { (void)fd; (void)offset; (void)len; return 0; }
void qsort_r(void *base, size_t n, size_t size, void *arg, int (*cmp)(void *, const void *, const void *))
{ (void)base; (void)n; (void)size; (void)cmp; (void)arg; }
int regcomp(regex_t *r, const char *s, int f) { (void)r; (void)s; (void)f; return -1; }
int regexec(const regex_t *r, const char *s, size_t n, regmatch_t *m, int f)
{ (void)r; (void)s; (void)n; (void)m; (void)f; return -1; }
void regfree(regex_t *r) { (void)r; }
int __xuname(int n, void *out) { (void)n; (void)out; return -1; }
__attribute__((weak)) int sceAgcDriverSetHsOffchipParam(void) { return 0; }

#else /* STRATA_ENGINE_RADV */

/* The PS5_Vulkan platform library supplies the heap, pthread and libc shims
 * for the engine link; keep only the app's log, splash and AGC gate. */
extern int sceKernelUsleep(uint32_t microseconds);

__attribute__((constructor)) static void hui_open_log(void)
{
    mkdir(HUI_PARENT_DIR, 0755);
    mkdir(HUI_DATA_DIR, 0755);
    rename(HUI_LOG_PATH, HUI_DATA_DIR "/app.prev.log");
    FILE *stream = freopen(HUI_LOG_PATH, "w", stdout);
    if (stream != NULL) stream = freopen(HUI_LOG_PATH, "a", stdout);
    if (stream != NULL) setvbuf(stream, NULL, _IONBF, 0);
    stream = freopen(HUI_LOG_PATH, "a", stderr);
    if (stream != NULL) setvbuf(stream, NULL, _IONBF, 0);
}

__attribute__((noreturn)) void catchReturnFromMain(int status)
{
    printf("[HUI] main returned status=%d\n", status);
    fflush(NULL);
    for (;;) sceKernelUsleep(100000);
}

void hui_glapi_tls_context_init(void) __asm__("_ZTH23_mesa_glapi_tls_Context");
void hui_glapi_tls_context_init(void) {}

extern int __real_sceSystemServiceHideSplashScreen(void);
static int hui_splash_released;
void hui_release_splash(void) { hui_splash_released = 1; }
int __wrap_sceSystemServiceHideSplashScreen(void)
{
    return hui_splash_released ? __real_sceSystemServiceHideSplashScreen() : 0;
}

int __real_sceAgcInit(uint32_t flags);
int __wrap_sceAgcInit(uint32_t flags)
{
    static int state;
    if (__sync_bool_compare_and_swap(&state, 0, 1)) {
        int result = __real_sceAgcInit(flags);
        __sync_lock_test_and_set(&state, 2);
        return result;
    }
    while (__sync_fetch_and_add(&state, 0) != 2) sceKernelUsleep(100);
    return 0;
}
#include <ps5platform/heap.h>
void hui_heap_stats(size_t *live_bytes, size_t *peak_bytes, size_t *blocks, size_t *failures)
{
    struct ps5_heap_stats stats = {0};
    ps5_heap_stats(&stats);
    if (live_bytes) *live_bytes = stats.mapped_bytes;
    if (peak_bytes) *peak_bytes = stats.peak_bytes;
    if (blocks) *blocks = stats.arenas;
    if (failures) *failures = (size_t)stats.libc_fallbacks;
}
/* The engine's RADV archive imports this AGC driver entry; ps5-opengl's stub
 * does not name it. A no-op keeps the import local (the real module is still
 * used for the AGC calls the GL driver makes). */
int sceAgcDriverSetHsOffchipParam(void) { return 0; }
#endif /* STRATA_ENGINE_RADV */
