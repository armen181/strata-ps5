// SPDX-License-Identifier: MIT
// Read our own transfer status and model sizes without contacting the busy receiver.
#include "transfer_config.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

int main(void){
    setvbuf(stdout,NULL,_IONBF,0);
    char path[512],state[4096]={0};
    snprintf(path,sizeof(path),"%s/download-status.json",SN_ROOT);
    int fd=open(path,O_RDONLY|O_NOFOLLOW),error=fd<0?errno:0;
    ssize_t n=fd>=0?read(fd,state,sizeof(state)-1):-1;
    if(fd>=0)close(fd);
    if(n<=0||!strstr(state,"strata-native-download-status-v1")){
        puts("STRATA_NATIVE_JSON_BEGIN");
        printf("{\"schema\":\"strata-native-download-inspect-v1\",\"status\":\"error\",\"errno\":%d}\n",error);
        puts("STRATA_NATIVE_JSON_END");fflush(stdout);_Exit(1);
    }
    puts("STRATA_NATIVE_JSON_BEGIN");
    printf("{\"schema\":\"strata-native-download-inspect-v1\",\"status\":\"ok\",\"receiver_state\":%s,\"files\":[",state);
    const char* files[]={SN_FILE0,SN_FILE1};
    for(unsigned i=0;i<2;++i){
        if(i)putchar(',');
        printf("{\"index\":%u,",i);
        for(unsigned part=0;part<2;++part){
            snprintf(path,sizeof(path),"%s/%s%s",SN_ROOT,files[i],part?".part":"");
            struct stat st={0};int rc=lstat(path,&st);
            printf("\"%s_bytes\":%lld%s",part?"partial":"final",rc?-1LL:(long long)st.st_size,part?"}":",");
        }
    }
    puts("]}");puts("STRATA_NATIVE_JSON_END");fflush(stdout);_Exit(0);
}
