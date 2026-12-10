#include "title_config.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <stdlib.h>
typedef struct { uint32_t size, user_id, options; uint64_t crash_report, check_flag; } params_t;
_Static_assert(sizeof(params_t) == 32, "launch ABI");
extern int sceUserServiceInitialize(void *);
extern int sceUserServiceGetForegroundUser(int *);
extern int sceLncUtilLaunchApp(const char *, const char **, params_t *);
extern uint32_t sceLncUtilGetAppIdOfRunningBigApp(void);
extern int sceLncUtilGetAppTitleId(uint32_t, char *);
extern int sceLncUtilKillApp(uint32_t);
extern int sceLncUtilForceKillApp(uint32_t);
int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    int user = -1, init_rc = sceUserServiceInitialize(NULL);
    int user_rc = sceUserServiceGetForegroundUser(&user);
    uint32_t app = sceLncUtilGetAppIdOfRunningBigApp();
    char title[32] = {0};
    int trc = app != UINT32_MAX ? sceLncUtilGetAppTitleId(app, title) : -1;
    int ours = !trc && !strcmp(title, STRATA_TITLE_ID);
    int kill_rc = -1, force_rc = -1;
    if (ours) {
        kill_rc = sceLncUtilKillApp(app);
        for (int i = 0; i < 30 && sceLncUtilGetAppIdOfRunningBigApp() != UINT32_MAX; ++i) sleep(1);
        if (sceLncUtilGetAppIdOfRunningBigApp() != UINT32_MAX) {
            force_rc = sceLncUtilForceKillApp(app);
            for (int i = 0; i < 15 && sceLncUtilGetAppIdOfRunningBigApp() != UINT32_MAX; ++i) sleep(1);
        }
    }
    params_t p = {0}; p.size = sizeof(p); p.user_id = (uint32_t)user;
    int launch_rc = -1;
    if (user_rc == 0 && user >= 0 && sceLncUtilGetAppIdOfRunningBigApp() == UINT32_MAX)
        launch_rc = sceLncUtilLaunchApp(STRATA_TITLE_ID, NULL, &p);
    printf("STRATA_NATIVE_JSON_BEGIN\n");
    printf("{\"schema\":\"strata-native-relaunch-v1\",\"title_id\":\"%s\",\"build_id\":\"%s\","
           "\"user_init_rc\":%d,\"user_rc\":%d,\"user\":%d,\"running_app\":%u,"
           "\"running_title\":\"%s\",\"ours\":%s,\"kill_rc\":%d,\"force_kill_rc\":%d,"
           "\"launch_rc\":%d,\"still_running\":%s}\n", STRATA_TITLE_ID, STRATA_TITLE_BUILD_ID,
           init_rc, user_rc, user, app, title, ours ? "true" : "false", kill_rc, force_rc,
           launch_rc, sceLncUtilGetAppIdOfRunningBigApp() == UINT32_MAX ? "false" : "true");
    printf("STRATA_NATIVE_JSON_END\n");
    _Exit(0);
}
