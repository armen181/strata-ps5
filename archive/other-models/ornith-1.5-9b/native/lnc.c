/* Reports the running big app; with -DDO_LAUNCH it starts LAUNCH_TITLE only when no big app runs.
 * Never kills anything. Output uses the project's strata-native JSON envelope (tools/console.py). */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <stdlib.h>
typedef struct { uint32_t size, user_id, options; uint64_t crash_report, check_flag; } params_t;
extern int sceUserServiceInitialize(void *);
extern int sceUserServiceGetForegroundUser(int *);
extern int sceLncUtilLaunchApp(const char *, const char **, params_t *);
extern uint32_t sceLncUtilGetAppIdOfRunningBigApp(void);
extern int sceLncUtilGetAppTitleId(uint32_t, char *);
#ifndef LAUNCH_TITLE
#define LAUNCH_TITLE "PPSA99575"
#endif
int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    int user = -1, init_rc = sceUserServiceInitialize(NULL);
    int user_rc = sceUserServiceGetForegroundUser(&user);
    uint32_t app = sceLncUtilGetAppIdOfRunningBigApp();
    char title[32] = {0};
    int trc = app != UINT32_MAX ? sceLncUtilGetAppTitleId(app, title) : -1;
    int launch_rc = -1, tried = 0;
#ifdef DO_LAUNCH
    if (user_rc == 0 && user >= 0 && app == UINT32_MAX) {
        params_t p = {0}; p.size = sizeof(p); p.user_id = (uint32_t)user;
        launch_rc = sceLncUtilLaunchApp(LAUNCH_TITLE, NULL, &p); tried = 1;
        sleep(3);
    }
#endif
    uint32_t after = sceLncUtilGetAppIdOfRunningBigApp();
    char title2[32] = {0};
    if (after != UINT32_MAX) sceLncUtilGetAppTitleId(after, title2);
    printf("STRATA_NATIVE_JSON_BEGIN\n");
    printf("{\"schema\":\"strata-native-lnc-v1\",\"status\":\"ok\",\"want\":\"%s\",\"user_init_rc\":%d,\"user_rc\":%d,"
           "\"user\":%d,\"running_app\":%u,\"title_rc\":%d,\"running_title\":\"%s\",\"launch_tried\":%d,"
           "\"launch_rc\":%d,\"after_app\":%u,\"after_title\":\"%s\"}\n",
           LAUNCH_TITLE, init_rc, user_rc, user, app, trc, title, tried, launch_rc, after, title2);
    printf("STRATA_NATIVE_JSON_END\n");
    _Exit(0);
}
