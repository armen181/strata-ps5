// SPDX-License-Identifier: MIT
#include <stdio.h>
#include <unistd.h>
#include <sys/reboot.h>
int main(void) {
    sync();
    printf("rebooting\n");
    fflush(stdout);
    reboot(RB_AUTOBOOT);
    return 0;
}
