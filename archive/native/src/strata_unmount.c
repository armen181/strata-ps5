// SPDX-License-Identifier: MIT
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <sys/mount.h>
#ifndef STRATA_MOUNT_TARGET
#define STRATA_MOUNT_TARGET "/data/strata/models"
#endif
int main(void) {
    const int rc = unmount(STRATA_MOUNT_TARGET, 0);
    printf("{\"schema\":\"strata-model-unmount-v1\",\"target\":\"%s\",\"rc\":%d,\"errno\":%d,\"error\":\"%s\"}\n",
           STRATA_MOUNT_TARGET, rc, errno, rc == 0 ? "" : strerror(errno));
    return rc == 0 ? 0 : 1;
}
