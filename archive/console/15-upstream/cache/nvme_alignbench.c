// Does the M.2 read an expert faster from a 16 KiB-aligned offset? (strata-ps5, 1 Dec 2026; patch blob-align)
// A two-minute check before q38_align_pack.py writes a 50 GB aligned copy. Read only.
//
//   gcc -O2 -o nvme_alignbench nvme_alignbench.c -lpthread
//   ./nvme_alignbench /data/models/qwen38-iq3-s/contiguous-pack/experts.bin [REQ_BYTES] [THREADS] [ROUNDS]
//
// Random O_DIRECT preads of REQ_BYTES (default 2,176,000: an IQ3_S blob, a multiple of 512, not of 16 KiB) at offsets
// k * 16384 + shift, for shift = 0 (aligned, what blob-align gives), 512, 4096 and 8192 (what back-to-back blobs give),
// THREADS at a time (default 4: the engine's queue depth per layer is about that), 768 MiB per arm, the arms interleaved
// ROUNDS times (default 3) so drift hits all of them. If the aligned arm is not faster by more than the spread between
// rounds, the aligned pack is not worth building. Theory for IQ3_S: 0.33% fewer 16 KiB units per read on average.
#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>
static const char* path;
static uint64_t limit, per_thread_bytes, shift;
static size_t req;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec / 1e9; }
static void* worker(void* arg) {
    unsigned seed = (unsigned) (uintptr_t) arg * 2654435761u + 1;
    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) { perror("open"); return NULL; }
    void* buf;
    if (posix_memalign(&buf, 16384, req + 16384)) { close(fd); return NULL; }
    const uint64_t units = (limit - req - 16384) / 16384;
    uint64_t done = 0;
    while (done < per_thread_bytes) {
        seed = seed * 1103515245u + 12345u;
        const uint64_t r = ((uint64_t) seed << 20) ^ (uint64_t) rand_r(&seed);
        const off_t off = (off_t) ((r % units) * 16384 + shift);
        const ssize_t n = pread(fd, buf, req, off);
        if (n != (ssize_t) req) { perror("pread"); break; }
        done += (uint64_t) n;
    }
    free(buf);
    close(fd);
    return NULL;
}
int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s FILE [REQ_BYTES] [THREADS] [ROUNDS]\n", argv[0]); return 2; }
    path = argv[1];
    req = argc > 2 ? (size_t) strtoull(argv[2], 0, 10) : 2176000;
    const int threads = argc > 3 ? atoi(argv[3]) : 4, rounds = argc > 4 ? atoi(argv[4]) : 3;
    if (req == 0 || req % 512 || threads < 1 || threads > 64 || rounds < 1) { fprintf(stderr, "bad arguments\n"); return 2; }
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open"); return 1; }
    limit = (uint64_t) lseek(fd, 0, SEEK_END);
    close(fd);
    if (limit < (uint64_t) req + (1u << 30)) { fprintf(stderr, "file too small\n"); return 1; }
    const uint64_t shifts[] = {0, 512, 4096, 8192};
    double sum[4] = {0}, lo[4], hi[4];
    for (int r = 0; r < rounds; ++r)
        for (int s = 0; s < 4; ++s) {
            shift = shifts[s];
            per_thread_bytes = (768ull << 20) / (uint64_t) threads;
            pthread_t th[64];
            const double t0 = now();
            for (int i = 0; i < threads; ++i) pthread_create(&th[i], 0, worker, (void*) (uintptr_t) (i + 1 + 100 * s + 1000 * r));
            for (int i = 0; i < threads; ++i) pthread_join(th[i], 0);
            const double gbs = (double) (per_thread_bytes * (uint64_t) threads) / (now() - t0) / 1e9;
            sum[s] += gbs;
            if (r == 0 || gbs < lo[s]) lo[s] = gbs;
            if (r == 0 || gbs > hi[s]) hi[s] = gbs;
            printf("round %d  shift %5llu  req %zu B  threads %d  %6.3f GB/s\n", r, (unsigned long long) shift, req, threads, gbs);
            fflush(stdout);
        }
    for (int s = 0; s < 4; ++s)
        printf("shift %5llu: mean %6.3f GB/s (min %6.3f, max %6.3f)%s\n", (unsigned long long) shifts[s], sum[s] / rounds,
               lo[s], hi[s], s == 0 ? "  <- 16 KiB-aligned (blob-align)" : "");
    return 0;
}
