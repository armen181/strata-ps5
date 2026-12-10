// SPDX-License-Identifier: MIT
// Payload: copy model files between console drives (USB, M.2, internal) and check
// each file's SHA-256 while copying. Runs outside the title sandbox.
//
// Job file /data/strata/copy-job.txt, one file per line, tab separated:
//   SOURCE  DEST  SIZE  SHA256
// SOURCE "-" means: only hash DEST (read-only check, nothing written).
// SHA256 "auto" means: no known hash; hash SOURCE while copying, then re-read
// DEST and require the same hash before publishing it.
// Each file is written to DEST.part and renamed to DEST only when the size and
// the SHA-256 both match. A DEST that already exists is never overwritten: the
// line is skipped and reported. Log: /data/strata/copy-job.log (appended);
// summary: /data/strata/copy-job.done. Reads SOURCE read-only.
#include <errno.h>
#include <fcntl.h>
#include <immintrin.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define JOB "/data/strata/copy-job.txt"
#define LOG "/data/strata/copy-job.log"
#define DONE "/data/strata/copy-job.done"
#define NBUF 8
#define BUFSZ (16u << 20)

// ---- SHA-256 with the x86 SHA extensions (Zen 2 has them) ----
static const uint32_t K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

__attribute__((target("sha,sse4.1,ssse3")))
static void sha_blocks(uint32_t st[8], const uint8_t* p, size_t n) {
    const __m128i MASK = _mm_set_epi64x(0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL);
    __m128i tmp = _mm_loadu_si128((const __m128i*) &st[0]);
    __m128i s1 = _mm_loadu_si128((const __m128i*) &st[4]);
    tmp = _mm_shuffle_epi32(tmp, 0xB1);
    s1 = _mm_shuffle_epi32(s1, 0x1B);
    __m128i s0 = _mm_alignr_epi8(tmp, s1, 8);
    s1 = _mm_blend_epi16(s1, tmp, 0xF0);
    while (n--) {
        const __m128i a0 = s0, c0 = s1;
        __m128i w[4];
        for (int i = 0; i < 4; ++i) w[i] = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*) (p + 16 * i)), MASK);
        for (int k = 0; k < 16; ++k) {
            if (k >= 4) {
                __m128i x = _mm_sha256msg1_epu32(w[k & 3], w[(k + 1) & 3]);
                x = _mm_add_epi32(x, _mm_alignr_epi8(w[(k + 3) & 3], w[(k + 2) & 3], 4));
                w[k & 3] = _mm_sha256msg2_epu32(x, w[(k + 3) & 3]);
            }
            __m128i m = _mm_add_epi32(w[k & 3], _mm_loadu_si128((const __m128i*) &K[4 * k]));
            s1 = _mm_sha256rnds2_epu32(s1, s0, m);
            m = _mm_shuffle_epi32(m, 0x0E);
            s0 = _mm_sha256rnds2_epu32(s0, s1, m);
        }
        s0 = _mm_add_epi32(s0, a0);
        s1 = _mm_add_epi32(s1, c0);
        p += 64;
    }
    tmp = _mm_shuffle_epi32(s0, 0x1B);
    s1 = _mm_shuffle_epi32(s1, 0xB1);
    s0 = _mm_blend_epi16(tmp, s1, 0xF0);
    s1 = _mm_alignr_epi8(s1, tmp, 8);
    _mm_storeu_si128((__m128i*) &st[0], s0);
    _mm_storeu_si128((__m128i*) &st[4], s1);
}

typedef struct { uint32_t h[8]; uint64_t bytes; size_t used; uint8_t block[64]; } sha_ctx;
static void sha_init(sha_ctx* c) {
    static const uint32_t iv[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                   0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    memcpy(c->h, iv, sizeof iv); c->bytes = 0; c->used = 0;
}
static void sha_update(sha_ctx* c, const uint8_t* p, size_t n) {
    c->bytes += n;
    if (c->used) {
        size_t take = 64 - c->used < n ? 64 - c->used : n;
        memcpy(c->block + c->used, p, take); c->used += take; p += take; n -= take;
        if (c->used == 64) { sha_blocks(c->h, c->block, 1); c->used = 0; }
    }
    if (n >= 64) { sha_blocks(c->h, p, n / 64); p += n / 64 * 64; n %= 64; }
    if (n) { memcpy(c->block, p, n); c->used = n; }
}
static void sha_hex(sha_ctx* c, char out[65]) {
    const uint64_t bits = c->bytes * 8;
    uint8_t pad[72] = {0x80};
    const size_t padn = (c->used < 56 ? 56 - c->used : 120 - c->used);
    uint8_t len[8];
    for (int i = 0; i < 8; ++i) len[i] = (uint8_t) (bits >> (56 - 8 * i));
    const uint64_t keep = c->bytes;
    sha_update(c, pad, padn);
    sha_update(c, len, 8);
    c->bytes = keep;
    for (int i = 0; i < 8; ++i) sprintf(out + 8 * i, "%08x", c->h[i]);
    out[64] = 0;
}

// ---- logging ----
static FILE* logf_;
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec / 1e9; }
static void logline(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
static void logline(const char* fmt, ...) {
    va_list ap; va_start(ap, fmt);
    vfprintf(logf_, fmt, ap); fputc('\n', logf_); fflush(logf_);
    va_end(ap);
}

// ---- pipeline: reader -> (writer, hasher) ----
static uint8_t* buf[NBUF];
static size_t blen[NBUF];
static long long filled, written, hashed;
static int eof_, werr_;
static int out_fd;
static sha_ctx sha;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cv = PTHREAD_COND_INITIALIZER;

static void* writer(void* arg) {
    (void) arg;
    for (long long i = 0;; ++i) {
        pthread_mutex_lock(&mu);
        while (filled <= i && !eof_) pthread_cond_wait(&cv, &mu);
        const int stop = filled <= i;
        pthread_mutex_unlock(&mu);
        if (stop) break;
        const int s = (int) (i % NBUF);
        size_t done = 0;
        while (!werr_ && done < blen[s]) {
            ssize_t w = write(out_fd, buf[s] + done, blen[s] - done);
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) { werr_ = errno ? errno : EIO; break; }
            done += (size_t) w;
        }
        pthread_mutex_lock(&mu); written = i + 1; pthread_cond_broadcast(&cv); pthread_mutex_unlock(&mu);
    }
    return NULL;
}
static void* hasher(void* arg) {
    (void) arg;
    for (long long i = 0;; ++i) {
        pthread_mutex_lock(&mu);
        while (filled <= i && !eof_) pthread_cond_wait(&cv, &mu);
        const int stop = filled <= i;
        pthread_mutex_unlock(&mu);
        if (stop) break;
        const int s = (int) (i % NBUF);
        sha_update(&sha, buf[s], blen[s]);
        pthread_mutex_lock(&mu); hashed = i + 1; pthread_cond_broadcast(&cv); pthread_mutex_unlock(&mu);
    }
    return NULL;
}

static void mkdirs(const char* path) {
    char tmp[1024]; snprintf(tmp, sizeof tmp, "%s", path);
    char* slash = strrchr(tmp, '/');
    if (!slash) return;
    *slash = 0;
    for (char* p = tmp + 1; *p; ++p) if (*p == '/') { *p = 0; mkdir(tmp, 0777); *p = '/'; }
    mkdir(tmp, 0777);
}

// Returns 0 on success.
static int one(const char* src, const char* dst, unsigned long long size, const char* want, char* summary, size_t room) {
    const int verify_only = strcmp(src, "-") == 0;
    const char* in_path = verify_only ? dst : src;
    struct stat st;
    if (!verify_only && stat(dst, &st) == 0) {
        logline("skip %s: exists (%llu bytes), not overwritten", dst, (unsigned long long) st.st_size);
        snprintf(summary, room, "{\"dest\":\"%s\",\"status\":\"exists\"}", dst);
        return 0;
    }
    int in = open(in_path, O_RDONLY);
    if (in < 0) {
        logline("error %s: open: %s", in_path, strerror(errno));
        snprintf(summary, room, "{\"dest\":\"%s\",\"status\":\"open-error\",\"errno\":%d}", dst, errno);
        return 1;
    }
    char part[1100];
    snprintf(part, sizeof part, "%s.part", dst);
    out_fd = -1;
    if (!verify_only) {
        mkdirs(dst);
        out_fd = open(part, O_WRONLY | O_CREAT | O_TRUNC, 0666);
        if (out_fd < 0) {
            logline("error %s: create: %s", part, strerror(errno));
            snprintf(summary, room, "{\"dest\":\"%s\",\"status\":\"create-error\",\"errno\":%d}", dst, errno);
            close(in);
            return 1;
        }
    }
    filled = written = hashed = 0; eof_ = 0; werr_ = 0;
    sha_init(&sha);
    pthread_t tw, th;
    if (!verify_only) pthread_create(&tw, NULL, writer, NULL);
    pthread_create(&th, NULL, hasher, NULL);
    const double t0 = now_s();
    double last = t0;
    unsigned long long total = 0;
    int rerr = 0;
    for (long long i = 0;; ++i) {
        pthread_mutex_lock(&mu);
        while (i - (verify_only ? hashed : (written < hashed ? written : hashed)) >= NBUF) pthread_cond_wait(&cv, &mu);
        pthread_mutex_unlock(&mu);
        const int s = (int) (i % NBUF);
        size_t got = 0;
        while (got < BUFSZ) {
            ssize_t n = read(in, buf[s] + got, BUFSZ - got);
            if (n < 0 && errno == EINTR) continue;
            if (n < 0) { rerr = errno; break; }
            if (n == 0) break;
            got += (size_t) n;
        }
        blen[s] = got;
        total += got;
        pthread_mutex_lock(&mu);
        if (got) filled = i + 1;
        if (got < BUFSZ || rerr || werr_) eof_ = 1;
        pthread_cond_broadcast(&cv);
        const int stop = eof_;
        pthread_mutex_unlock(&mu);
        const double t = now_s();
        if (t - last >= 10) {
            last = t;
            logline("progress %s %.2f / %.2f GB  %.0f MB/s", dst, total / 1e9, size / 1e9, total / 1e6 / (t - t0));
        }
        if (stop) break;
    }
    if (!verify_only) pthread_join(tw, NULL);
    pthread_join(th, NULL);
    close(in);
    char got_hex[65];
    sha_hex(&sha, got_hex);
    const int automatic = strcmp(want, "auto") == 0;
    char check_hex[65] = "";
    if (automatic && !verify_only && !rerr && !werr_) {
        // Re-read what was written and hash it independently of the copy pass.
        fsync(out_fd);
        const int again = open(part, O_RDONLY);
        sha_ctx v; sha_init(&v);
        unsigned long long back = 0;
        if (again >= 0) {
            for (;;) {
                ssize_t n = read(again, buf[0], BUFSZ);
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) break;
                sha_update(&v, buf[0], (size_t) n);
                back += (unsigned long long) n;
            }
            close(again);
        }
        sha_hex(&v, check_hex);
        logline("verify %s: re-read %llu bytes, sha256 %s", part, back, check_hex);
        if (back != total) check_hex[0] = 0;
    }
    if (automatic) want = check_hex[0] ? check_hex : "mismatch";
    const double secs = now_s() - t0;
    int ok = !rerr && !werr_ && total == size && strcmp(got_hex, want) == 0;
    if (!verify_only) {
        if (fsync(out_fd) != 0) ok = 0;
        if (close(out_fd) != 0) ok = 0;
        if (ok && rename(part, dst) != 0) { logline("error %s: rename: %s", dst, strerror(errno)); ok = 0; }
    }
    logline("%s %s %llu bytes %.1f s %.0f MB/s sha256 %s%s%s read_errno %d write_errno %d",
            ok ? "ok" : "FAILED", dst, total, secs, total / 1e6 / (secs > 0 ? secs : 1), got_hex,
            strcmp(got_hex, want) == 0 ? " (matches)" : " (expected ", strcmp(got_hex, want) == 0 ? "" : want,
            rerr, werr_);
    snprintf(summary, room,
             "{\"dest\":\"%s\",\"status\":\"%s\",\"mode\":\"%s\",\"bytes\":%llu,\"seconds\":%.1f,\"sha256\":\"%s\"}",
             dst, ok ? "ok" : "failed", verify_only ? "verify" : "copy", total, secs, got_hex);
    return ok ? 0 : 1;
}

int main(void) {
    signal(SIGPIPE, SIG_IGN);
    mkdir("/data/strata", 0777);
    logf_ = fopen(LOG, "a");
    if (!logf_) logf_ = stderr;
    unlink(DONE);
    for (int i = 0; i < NBUF; ++i) {
        buf[i] = aligned_alloc(4096, BUFSZ);
        if (!buf[i]) { logline("error: no memory"); return 1; }
    }
    FILE* job = fopen(JOB, "r");
    if (!job) { logline("error: cannot open %s: %s", JOB, strerror(errno)); return 1; }
    logline("start job %s", JOB);
    char line[4096];
    char results[16384] = "";
    int failures = 0, files = 0;
    while (fgets(line, sizeof line, job)) {
        char *src = strtok(line, "\t\r\n"), *dst = strtok(NULL, "\t\r\n"), *sz = strtok(NULL, "\t\r\n"),
             *hex = strtok(NULL, "\t\r\n");
        if (!src || src[0] == '#' || !dst || !sz || !hex || (strlen(hex) != 64 && strcmp(hex, "auto") != 0)) continue;
        char summary[1600];
        failures += one(src, dst, strtoull(sz, NULL, 10), hex, summary, sizeof summary);
        if (strlen(results) + strlen(summary) + 2 < sizeof results) {
            if (files) strcat(results, ",");
            strcat(results, summary);
        }
        ++files;
    }
    fclose(job);
    logline("end job: %d files, %d failed", files, failures);
    FILE* d = fopen(DONE, "w");
    if (d) {
        fprintf(d, "{\"schema\":\"strata-native-copy-job-v1\",\"status\":\"%s\",\"files\":[%s]}\n",
                failures ? "failed" : "ok", results);
        fclose(d);
    }
    printf("STRATA_NATIVE_JSON_BEGIN\n{\"schema\":\"strata-native-copy-job-v1\",\"status\":\"%s\",\"files\":%d}\n"
           "STRATA_NATIVE_JSON_END\n", failures ? "failed" : "ok", files);
    return failures ? 1 : 0;
}
