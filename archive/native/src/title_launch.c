// SPDX-License-Identifier: MIT
// One launch request for this build's fixed local development title.
#include "title_config.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef STRATA_LAUNCH_SYSTEM_SERVICE_LOGIN
#define STRATA_LAUNCH_SYSTEM_SERVICE_LOGIN 0
#endif

typedef struct {
    uint32_t size, user_id, options;
    uint64_t crash_report;
    uint64_t check_flag;
} strata_launch_parameters;
_Static_assert(sizeof(strata_launch_parameters) == 32, "launch ABI changed");
extern int sceUserServiceInitialize(void *);
extern int sceUserServiceGetForegroundUser(int *);
extern int sceUserServiceGetLoginUserIdList(int *);
extern int sceLncUtilLaunchApp(const char *, const char **, strata_launch_parameters *);
extern int sceSystemServiceLaunchApp(const char *, const char **, strata_launch_parameters *);
extern uint32_t sceLncUtilGetAppIdOfRunningBigApp(void);
extern int sceLncUtilGetAppTitleId(uint32_t, char *);

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    int user = -1;
    int init_rc = sceUserServiceInitialize(NULL);
    const char *method;
    int user_rc;
#if STRATA_LAUNCH_SYSTEM_SERVICE_LOGIN
    method = "system-service-login";
    int users[4] = {-1, -1, -1, -1};
    user_rc = sceUserServiceGetLoginUserIdList(users);
    if (!user_rc) for (unsigned i = 0; i < 4; ++i) if (users[i] >= 0) { user = users[i]; break; }
#else
    method = "lnc-foreground";
    user_rc = sceUserServiceGetForegroundUser(&user);
#endif
    uint32_t running = sceLncUtilGetAppIdOfRunningBigApp();
    char running_title[32] = {0};
    int running_rc = running != UINT32_MAX ? sceLncUtilGetAppTitleId(running, running_title) : -1;
    /* Never displace an application. An already running instance is observed,
     * rather than sent another launch request. */
    int idle = running == UINT32_MAX;
    int already = !idle && !running_rc && !strcmp(running_title, STRATA_TITLE_ID);
    strata_launch_parameters parameters = {0};
    parameters.size = sizeof(parameters);
    parameters.user_id = (uint32_t)user;
    int launch_called = user_rc == 0 && user >= 0 && idle;
    int rc = already ? 0 : -1;
    if (launch_called) {
#if STRATA_LAUNCH_SYSTEM_SERVICE_LOGIN
        rc = sceSystemServiceLaunchApp(STRATA_TITLE_ID, NULL, &parameters);
#else
        rc = sceLncUtilLaunchApp(STRATA_TITLE_ID, NULL, &parameters);
#endif
    }
    puts("STRATA_NATIVE_JSON_BEGIN");
    printf("{\"schema\":\"strata-native-title-launch-v1\",\"status\":\"%s\","
           "\"title_id\":\"%s\",\"build_id\":\"%s\",\"user_init_rc\":%d,"
           "\"user_rc\":%d,\"launch_called\":%s,\"launch_rc\":%d,\"launch_rc_hex\":\"0x%08x\","
           "\"method\":\"%s\",\"user_id\":%d,\"running_app_id\":%u,"
           "\"another_app_running\":%s,\"already_running\":%s,\"title_execution_confirmed\":false}\n",
           (launch_called || already) && rc >= 0 ? "ok" : "error", STRATA_TITLE_ID, STRATA_TITLE_BUILD_ID,
           init_rc, user_rc, launch_called ? "true" : "false", rc, (unsigned)rc,
           method, user, running, !idle && !already ? "true" : "false", already ? "true" : "false");
    puts("STRATA_NATIVE_JSON_END");
    fflush(stdout);
    _Exit((launch_called || already) && rc >= 0 ? 0 : 1);
}
