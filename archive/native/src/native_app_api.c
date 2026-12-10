// SPDX-License-Identifier: MIT
// Ordinary application-library capability queries in this payload process.
// No hooks, process injection, app database changes or registration attempts.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>

extern int sceKernelLoadStartModule(const char *, size_t, const void *, unsigned, const void *, int *);
extern int sceKernelDlsym(int, const char *, void **);
struct system_version { uint64_t size; char text[28]; uint32_t version; };
extern int sceKernelGetSystemSwVersion(struct system_version *);
static atomic_uint phase;
static void *watchdog(void *unused) {
    (void)unused;
    struct timespec delay={6,0};nanosleep(&delay,NULL);
    const unsigned at=atomic_load(&phase);
    if (at>=100) return NULL;
    const char *report=at==1 ?
        "STRATA_NATIVE_JSON_BEGIN\n{\"schema\":\"strata-native-app-api-v1\",\"status\":\"error\",\"error\":\"application module load exceeded deadline\",\"registration_attempted\":false}\nSTRATA_NATIVE_JSON_END\n" :
        "STRATA_NATIVE_JSON_BEGIN\n{\"schema\":\"strata-native-app-api-v1\",\"status\":\"error\",\"error\":\"application API call exceeded deadline; see stage log\",\"registration_attempted\":false}\nSTRATA_NATIVE_JSON_END\n";
    (void)write(STDOUT_FILENO,report,strlen(report));_Exit(2);
}

static void quote(const char *s, size_t limit) {
    putchar('"');
    for (size_t i=0; i<limit && s[i]; ++i) {
        unsigned char c=(unsigned char)s[i];
        if (c=='"' || c=='\\') { putchar('\\');putchar(c); }
        else if (c>=32 && c<127) putchar(c);
        else printf("\\u%04x",c);
    }
    putchar('"');
}
int main(void) {
    setvbuf(stdout,NULL,_IONBF,0);
    struct system_version firmware={0};firmware.size=sizeof(firmware);
    int firmware_rc=sceKernelGetSystemSwVersion(&firmware);
    firmware.text[sizeof(firmware.text)-1]=0;
    unsigned major=(unsigned)strtoul(firmware.text,NULL,10);
    /* The ordinary module load stalled on 13.590. ShadowMount's public code
     * also disables its ordinary TitleDir resolver on 12+. Fail closed before
     * another module call; an unresolved firmware query is not permission. */
    if (firmware_rc || !major || major>=12) {
        puts("STRATA_NATIVE_JSON_BEGIN");
        printf("{\"schema\":\"strata-native-app-api-v1\",\"status\":\"error\",\"firmware_rc\":%d,\"firmware\":",firmware_rc);
        quote(firmware.text,sizeof(firmware.text));
        puts(",\"error\":\"ordinary application-module probing disabled on this firmware\",\"module_load_attempted\":false,\"registration_attempted\":false}\nSTRATA_NATIVE_JSON_END");
        _Exit(2);
    }
    pthread_t timer;
    if (pthread_create(&timer,NULL,watchdog,NULL)) {
        puts("STRATA_NATIVE_JSON_BEGIN\n{\"schema\":\"strata-native-app-api-v1\",\"status\":\"error\",\"error\":\"watchdog unavailable\"}\nSTRATA_NATIVE_JSON_END");
        _Exit(2);
    }
    atomic_store(&phase,1);
    printf("app-api: pid=%d stage=load-module\n",getpid());
    int start_result=0;
    int module=sceKernelLoadStartModule("/system/common/lib/libSceAppInstUtil.sprx",0,NULL,0,NULL,&start_result);
    atomic_store(&phase,2);
    printf("app-api: stage=resolve module_rc=%d start_rc=%d\n",module,start_result);
    const char *names[]={"sceAppInstUtilInitialize", "sceAppInstUtilAppInstallTitleDir",
        "sceAppInstUtilAppInstallAll", "sceAppInstUtilAppGetSize", "sceAppInstUtilInstallByPackage"};
    void *symbols[sizeof(names)/sizeof(names[0])]; int rc[sizeof(names)/sizeof(names[0])];
    memset(symbols,0,sizeof(symbols));
    for (size_t i=0; i<sizeof(names)/sizeof(names[0]); ++i)
        rc[i]=module>=0 ? sceKernelDlsym(module,names[i],&symbols[i]) : module;
    int initialized=0,init_rc=-1,size_rc=-1; uint64_t installed_size=0;
    if (symbols[0]) {
        atomic_store(&phase,3);puts("app-api: stage=initialize");
        int (*initialize)(void)=NULL;memcpy(&initialize,&symbols[0],sizeof(initialize));
        init_rc=initialize();initialized=init_rc>=0;
    }
    if (initialized && symbols[3]) {
        atomic_store(&phase,4);puts("app-api: stage=title-size");
        int (*get_size)(const char *,uint64_t *)=NULL;memcpy(&get_size,&symbols[3],sizeof(get_size));
        size_rc=get_size("PPSA99584",&installed_size);
    }
    char metadata[8193]={0};ssize_t metadata_bytes=-1;
    int fd=open("/data/homebrew/PPSA99000/sce_sys/param.json",O_RDONLY|O_NOFOLLOW);
    if (fd>=0) {
        struct stat st;
        if (!fstat(fd,&st) && S_ISREG(st.st_mode) && st.st_size>0 && st.st_size<=8192)
            metadata_bytes=read(fd,metadata,(size_t)st.st_size);
        close(fd);
    }
    atomic_store(&phase,100);
    puts("STRATA_NATIVE_JSON_BEGIN");
    printf("{\"schema\":\"strata-native-app-api-v1\",\"status\":\"ok\",\"module_handle_rc\":%d,"
        "\"module_start_rc\":%d,\"initialize_called\":%s,\"initialize_rc\":%d,\"exports\":[",
        module,start_result,symbols[0] ? "true" : "false",init_rc);
    for (size_t i=0; i<sizeof(names)/sizeof(names[0]); ++i) {
        if (i) putchar(',');
        printf("{\"name\":");quote(names[i],128);
        printf(",\"resolve_rc\":%d,\"available\":%s}",rc[i],symbols[i] ? "true" : "false");
    }
    printf("],\"title_id\":\"PPSA99584\",\"get_size_called\":%s,\"get_size_rc\":%d,"
        "\"installed_size\":%llu,\"other_title_metadata_bytes\":%lld,\"other_title_metadata\":",
        initialized && symbols[3] ? "true" : "false",size_rc,(unsigned long long)installed_size,(long long)metadata_bytes);
    quote(metadata,metadata_bytes>0 ? (size_t)metadata_bytes : 0);
    puts(",\"registration_attempted\":false,\"inference_available\":false}\nSTRATA_NATIVE_JSON_END");
    fflush(stdout);_Exit(0);
}
