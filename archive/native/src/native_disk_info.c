// SPDX-License-Identifier: MIT
// Byte-limited read-only M.2 partition identification. No writes, mounts or
// ioctls. A transport timeout does not terminate a blocked remote syscall.
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static uint32_t le32(const unsigned char* p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}
static uint64_t le64(const unsigned char* p) {
    return le32(p) | (uint64_t)le32(p + 4) << 32;
}
static void string(const char* s) {
    putchar('"');
    for (const unsigned char* p = (const unsigned char*)s; *p; ++p) {
        if (*p == '"' || *p == '\\') printf("\\%c", *p);
        else if (*p < 32 || *p >= 127) printf("\\u%04x", *p);
        else putchar(*p);
    }
    putchar('"');
}
static void superblock(int fd, uint64_t base) {
    unsigned char* buf = NULL;
    if (posix_memalign((void**)&buf, 16384, 16384)) { printf("{\"allocation_failed\":true}"); return; }
    errno = 0;
    ssize_t n = pread(fd, buf, 16384, (off_t)base);
    const int error = errno;
    printf("{\"base\":%llu,\"read_bytes\":%lld,\"errno\":%d", (unsigned long long)base, (long long)n, error);
    if (n >= 2048 && buf[1080] == 0x53 && buf[1081] == 0xef) {
        const unsigned char* s = buf + 1024;
        char label[17] = {0}; memcpy(label, s + 120, 16);
        printf(",\"ext_magic\":true,\"label\":"); string(label);
        printf(",\"block_log2\":%u,\"blocks_lo\":%u,\"blocks_hi\":%u,"
               "\"compat\":%u,\"incompat\":%u,\"ro_compat\":%u",
               le32(s+24), le32(s+4), le32(s+336), le32(s+92), le32(s+96), le32(s+100));
    }
    printf("}");
    free(buf);
}
static void inspect(const char* path) {
    printf("{\"path\":"); string(path);
    int fd = open(path, O_RDONLY | O_NONBLOCK);
    if (fd < 0) { printf(",\"open_errno\":%d}", errno); return; }
    printf(",\"opened\":true");
    unsigned char* buf = NULL;
    if (posix_memalign((void**)&buf, 16384, 65536)) {
        printf(",\"allocation_failed\":true}"); close(fd); return;
    }
    errno = 0;
    ssize_t n = pread(fd, buf, 65536, 0);
    const int error = errno;
    printf(",\"header_bytes\":%lld,\"read_errno\":%d,\"mbr_signature\":%s,\"superblock\":",
           (long long)n, error, n >= 512 && buf[510] == 0x55 && buf[511] == 0xaa ? "true" : "false");
    superblock(fd, 0);
    printf(",\"gpt\":[");
    unsigned printed = 0;
    for (unsigned sector = 512; sector <= 4096; sector *= 8) {
        if (n < (ssize_t)(sector+92) || memcmp(buf+sector, "EFI PART", 8)) continue;
        const unsigned char* h = buf+sector;
        uint64_t table = le64(h+72);
        uint32_t entries = le32(h+80), stride = le32(h+84);
        if (stride < 128 || stride > 512 || entries > 128 || table > (1ULL<<20)) continue;
        unsigned char* parts = NULL;
        if (posix_memalign((void**)&parts, 16384, 65536)) continue;
        ssize_t got = pread(fd, parts, 65536, (off_t)(table*sector));
        for (uint32_t i = 0; i < entries && (uint64_t)(i+1)*stride <= (uint64_t)(got < 0 ? 0 : got); ++i) {
            const unsigned char* p = parts+(size_t)i*stride;
            unsigned used = 0; for (unsigned j = 0; j < 16; ++j) used |= p[j];
            if (!used) continue;
            uint64_t first = le64(p+32), last = le64(p+40);
            if (first > INT64_MAX/sector || last < first) continue;
            char label[37] = {0};
            for (unsigned j = 0; j < 36; ++j) label[j] = p[56+j*2+1] || p[56+j*2] >= 127 ? '?' : (char)p[56+j*2];
            if (printed++) putchar(',');
            printf("{\"index\":%u,\"sector_size\":%u,\"first_lba\":%llu,\"last_lba\":%llu,\"name\":",
                   i+1, sector, (unsigned long long)first, (unsigned long long)last);
            string(label); printf(",\"superblock\":"); superblock(fd, first*sector); putchar('}');
        }
        free(parts);
    }
    printf("]}"); free(buf); close(fd);
}
int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    puts("STRATA_NATIVE_JSON_BEGIN");
    printf("{\"schema\":\"strata-native-disk-info-v1\",\"status\":\"ok\",\"read_only\":true,\"devices\":[");
    // Do not open raw NVMe/controller nodes. /dev/nvme1ns1 blocked in open()
    // on this console. Only PS5's existing logical M.2 volumes are selected.
    const char* paths[] = {"/dev/ssd1.user", "/dev/ssd1.system", "/dev/ssd1"};
    for (unsigned i = 0; i < sizeof(paths)/sizeof(paths[0]); ++i) {
        if (i) putchar(',');
        inspect(paths[i]);
    }
    puts("]}"); puts("STRATA_NATIVE_JSON_END"); fflush(stdout); _Exit(0);
}
