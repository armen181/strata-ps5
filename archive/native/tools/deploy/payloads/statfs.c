#include <stdio.h>
#include <sys/statvfs.h>
#include <sys/mount.h>
int main(void) {
    const char* paths[] = {"/data", "/data/strata", "/user", "/mnt/ext1", "/mnt/ext1/strata-native"};
    printf("STRATA_NATIVE_JSON_BEGIN\n{\"schema\":\"strata-native-statfs-v1\",\"status\":\"ok\",\"paths\":[");
    for (int i = 0; i < 5; ++i) {
        struct statvfs v; int rc = statvfs(paths[i], &v);
        struct statfs f; int rc2 = statfs(paths[i], &f);
        printf("%s{\"path\":\"%s\",\"rc\":%d,\"free\":%llu,\"total\":%llu,\"fs\":\"%s\",\"from\":\"%s\"}", i ? "," : "", paths[i], rc,
               rc ? 0ULL : (unsigned long long)v.f_bavail * v.f_frsize, rc ? 0ULL : (unsigned long long)v.f_blocks * v.f_frsize,
               rc2 ? "" : f.f_fstypename, rc2 ? "" : f.f_mntfromname);
    }
    printf("]}\nSTRATA_NATIVE_JSON_END\n");
    return 0;
}
