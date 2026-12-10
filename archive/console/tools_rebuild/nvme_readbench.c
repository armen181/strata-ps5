// Random O_DIRECT read throughput of the PS5 NVMe, threads = queue depth.
// usage: nvme_readbench FILE LIMIT_BYTES  (reads only [0, LIMIT) of FILE)
#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>
static const char* path; static uint64_t limit, per_thread_bytes; static size_t req;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec / 1e9; }
static void* worker(void* arg) {
    unsigned seed = (unsigned)(uintptr_t) arg * 2654435761u + 1;
    int fd = open(path, O_RDONLY | O_DIRECT); if (fd < 0) { perror("open"); return NULL; }
    void* buf; if (posix_memalign(&buf, 4096, req)) return NULL;
    uint64_t done = 0, slots = (limit - req) / 4096;
    while (done < per_thread_bytes) {
        seed = seed * 1103515245u + 12345u; uint64_t r = ((uint64_t) seed << 20) ^ (uint64_t) rand_r(&seed);
        off_t off = (off_t) ((r % slots) * 4096);
        ssize_t n = pread(fd, buf, req, off); if (n != (ssize_t) req) { perror("pread"); break; }
        done += (uint64_t) n;
    }
    free(buf); close(fd); return NULL;
}
int main(int argc, char** argv) {
    // nvme_readbench FILE LIMIT_BYTES [REQ_BYTES THREADS...]: the default is the first table (2/8 MiB, 1-64 threads)
    if (argc < 3) return 2;
    path = argv[1]; limit = strtoull(argv[2], 0, 10);
    size_t sizes[] = {2u << 20, 8u << 20}; int threads[] = {1, 4, 8, 16, 32, 64};
    int n_sizes = 2, n_threads = 6;
    if (argc >= 5) {
        sizes[0] = (size_t) strtoull(argv[3], 0, 10); n_sizes = 1; n_threads = 0;
        for (int i = 4; i < argc && n_threads < 6; ++i) threads[n_threads++] = atoi(argv[i]);
    }
    for (int s = 0; s < n_sizes; ++s) for (int t = 0; t < n_threads; ++t) {
        req = sizes[s]; uint64_t total = (uint64_t) 3 << 30; per_thread_bytes = total / threads[t];
        pthread_t th[64]; double t0 = now();
        for (int i = 0; i < threads[t]; ++i) pthread_create(&th[i], 0, worker, (void*)(uintptr_t)(i + 1 + 100 * t + 1000 * s));
        for (int i = 0; i < threads[t]; ++i) pthread_join(th[i], 0);
        double dt = now() - t0;
        printf("req %7zu B  threads %2d  %6.2f GB/s\n", req, threads[t], (double)(per_thread_bytes * threads[t]) / dt / 1e9);
        fflush(stdout);
    }
    return 0;
}
