// SPDX-License-Identifier: MIT
// Bind the downloaded Qwen model directory into the title-visible /data tree.
//
// A title's sandbox can read /data but not /mnt/ext1. This payload (run once
// through elfldr) mounts the external model directory at a stable /data path
// with nullfs, the same mechanism ShadowMountPlus uses for title folders.
// Usage: build with the payload SDK and send the ELF to elfldr 9021.
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#ifndef STRATA_MOUNT_SOURCE
#define STRATA_MOUNT_SOURCE "/mnt/ext1/strata-native/models"
#endif
#ifndef STRATA_MOUNT_TARGET
#define STRATA_MOUNT_TARGET "/data/strata/models"
#endif

#define ENTRY(name, value) { (char *)(name), sizeof(name) }, { (char *)(value), strlen(value) + 1 }

int main(void) {
    mkdir("/data", 0777);
    mkdir("/data/strata", 0777);
    mkdir(STRATA_MOUNT_TARGET, 0777);
    struct iovec iov[] = {
        ENTRY("fstype", "nullfs"),
        ENTRY("from", STRATA_MOUNT_SOURCE),
        ENTRY("fspath", STRATA_MOUNT_TARGET),
    };
    const int rc = nmount(iov, sizeof(iov) / sizeof(iov[0]), 0);
    const int err = errno;
    printf("{\"schema\":\"strata-model-mount-v1\",\"source\":\"%s\",\"target\":\"%s\","
           "\"nmount_rc\":%d,\"errno\":%d,\"error\":\"%s\"}\n",
           STRATA_MOUNT_SOURCE, STRATA_MOUNT_TARGET, rc, err,
           rc == 0 ? "" : strerror(err));
    return rc == 0 ? 0 : 1;
}
