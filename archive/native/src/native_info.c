// SPDX-License-Identifier: MIT
// Read-only native payload: no GPU access, file writes or memory-pool allocation.
#include <dirent.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <sys/utsname.h>
#include <unistd.h>

struct system_version {
    uint64_t size;
    char text[28];
    uint32_t version;
};
extern int sceKernelGetSystemSwVersion(struct system_version*);
extern int64_t sceKernelGetDirectMemorySize(void);

static void string(const char* text) {
    putchar('"');
    for (const unsigned char* at = (const unsigned char*)text; *at; ++at) {
        if (*at == '"' || *at == '\\') printf("\\%c", *at);
        else if (*at < 32 || *at >= 127) printf("\\u%04x", *at);
        else putchar(*at);
    }
    putchar('"');
}

static void directory(const char* path) {
    printf("{\"path\":"); string(path);
    DIR* dir = opendir(path);
    if (!dir) { printf(",\"errno\":%d}", errno); return; }
    printf(",\"entries\":[");
    unsigned count = 0;
    struct dirent* entry;
    while ((entry = readdir(dir)) != NULL) {
        if (!strcmp(entry->d_name, ".") || !strcmp(entry->d_name, "..")) continue;
        if (count == 64) break;
        if (count++) putchar(',');
        string(entry->d_name);
    }
    printf("],\"truncated\":%s}", entry ? "true" : "false");
    closedir(dir);
}

static void storage_devices(void) {
    printf("\"storage_devices\":[");
    DIR* dir = opendir("/dev");
    unsigned count = 0;
    struct dirent* entry;
    while (dir && (entry = readdir(dir)) != NULL) {
        const char* n = entry->d_name;
        if (strncmp(n, "ssd", 3) && strncmp(n, "nvme", 4) &&
            strncmp(n, "nvd", 3) && !(n[0] == 'd' && n[1] == 'a' &&
            n[2] >= '0' && n[2] <= '9')) continue;
        if (count == 128) break;
        if (count++) putchar(',');
        string(n);
    }
    if (dir) closedir(dir);
    printf("],");
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    puts("STRATA_NATIVE_JSON_BEGIN");
    printf("{\"schema\":\"strata-native-info-v1\",\"status\":\"ok\","
           "\"execution_context\":\"elf-loader-payload\",\"pid\":%d,\"uid\":%u,",
           getpid(), (unsigned)getuid());
    struct system_version sw = {0};
    sw.size = sizeof(sw);
    int sw_result = sceKernelGetSystemSwVersion(&sw);
    sw.text[sizeof(sw.text) - 1] = '\0';
    printf("\"firmware\":{\"result\":%d,\"text\":", sw_result); string(sw.text);
    printf(",\"version_hex\":\"0x%08x\"},", sw.version);
    struct utsname name = {0};
    int uname_result = uname(&name);
    printf("\"uname\":{\"result\":%d,\"system\":", uname_result); string(name.sysname);
    printf(",\"release\":"); string(name.release);
    printf(",\"machine\":"); string(name.machine); printf("},");
    printf("\"payload_direct_pool_bytes\":%lld,", (long long)sceKernelGetDirectMemorySize());
    uint32_t sdk = 0;
    size_t size = sizeof(sdk);
    int sdk_result = sysctlbyname("kern.sdk_version", &sdk, &size, NULL, 0);
    printf("\"sdk_sysctl\":{\"result\":%d,\"value_hex\":\"0x%08x\"},", sdk_result, sdk);
    struct statfs* mounts = NULL;
    const int count = getmntinfo(&mounts, MNT_NOWAIT);
    printf("\"mount_count\":%d,\"mounts\":[", count);
    unsigned printed = 0;
    for (int at = 0; mounts && at < count && printed < 128; ++at) {
        if (!strncmp(mounts[at].f_mntonname, "/mnt/sandbox/", 13) ||
            !strncmp(mounts[at].f_mntonname, "/mnt/pfs/", 9)) continue;
        if (printed++) putchar(',');
        mounts[at].f_mntonname[sizeof(mounts[at].f_mntonname) - 1] = '\0';
        mounts[at].f_mntfromname[sizeof(mounts[at].f_mntfromname) - 1] = '\0';
        mounts[at].f_fstypename[sizeof(mounts[at].f_fstypename) - 1] = '\0';
        printf("{\"path\":"); string(mounts[at].f_mntonname);
        printf(",\"source\":"); string(mounts[at].f_mntfromname);
        printf(",\"type\":"); string(mounts[at].f_fstypename);
        printf(",\"block_size\":%llu,\"blocks\":%llu,\"free_blocks\":%llu,\"available_blocks\":%lld}",
               (unsigned long long)mounts[at].f_bsize, (unsigned long long)mounts[at].f_blocks,
               (unsigned long long)mounts[at].f_bfree, (long long)mounts[at].f_bavail);
    }
    printf("],");
    storage_devices();
    printf("\"directories\":[");
    const char* paths[] = {"/data", "/mnt", "/data/homebrew", "/user/homebrew",
        "/mnt/original_m2", "/mnt/ext0", "/mnt/ext1", "/mnt/usb0", "/mnt/usb1",
        "/data/shadowmount", "/data/etaHEN/plugins", "/data/homebrew/PPSA99000", "/system_ex", "/system_ex/app", "/system_ex/app/PPSA99584", "/data/homebrew/PPSA99584",
        "/mnt/ext1/user", "/mnt/ext1/user/data", "/mnt/ext1/user/home",
        "/mnt/ext1/data", "/data/models", "/data/strata", "/data/linuxdebug",
        "/mnt/ext1/user/bgft", "/dev"};
    for (unsigned at = 0; at < sizeof(paths) / sizeof(paths[0]); ++at) {
        if (at) putchar(',');
        directory(paths[at]);
    }
    puts("]}");
    puts("STRATA_NATIVE_JSON_END");
    fflush(stdout);
    _Exit(0);
}
