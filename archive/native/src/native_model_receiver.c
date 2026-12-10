// SPDX-License-Identifier: MIT
// Temporary receiver restricted to the two pinned model files in its own M.2 directory.
// No shell, arbitrary paths, disk-device access or changes to other model files.
#define _DEFAULT_SOURCE 1
#include "transfer_config.h"
#include "ps5_native/sha256.h"
#include <arpa/inet.h>
#include <netinet/in.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/select.h>
#include <sys/time.h>
#ifdef __FreeBSD__
#include <sys/mount.h>
#else
#include <sys/vfs.h>
#endif
#include <time.h>
#include <unistd.h>

static const char* names[2]={SN_FILE0,SN_FILE1};
static const char* digests[2]={SN_HASH0,SN_HASH1};
static const uint64_t lengths[2]={SN_SIZE0,SN_SIZE1};
static char last_error[160]="";
static unsigned char buffer[1024*1024];
static int rootfd=-1;
static const char* startup_phase="prepare";
// fstatat returned an unusable result in this SDK/runtime. Use the ordinary
// path APIs already qualified by the native reader. Names never come from clients.
static int open_model(const char* name,int flags,mode_t mode){char path[512];snprintf(path,sizeof(path),"%s/%s",SN_ROOT,name);return open(path,flags,mode);}
static int stat_model(const char* name,struct stat* st){char path[512];snprintf(path,sizeof(path),"%s/%s",SN_ROOT,name);return lstat(path,st);}
static int rename_model(const char* from,const char* to){char a[512],b[512];snprintf(a,sizeof(a),"%s/%s",SN_ROOT,from);snprintf(b,sizeof(b),"%s/%s",SN_ROOT,to);return rename(a,b);}
static uint64_t rd64(const unsigned char* p){uint64_t n=0;for(unsigned i=0;i<8;++i)n=(n<<8)|p[i];return n;}
static int exact(int fd,void* out,size_t n){unsigned char* p=out;while(n){ssize_t v=read(fd,p,n);if(v<0&&errno==EINTR)continue;if(v<=0)return -1;p+=v;n-=(size_t)v;}return 0;}
static int send_all(int fd,const void* data,size_t n){const unsigned char* p=data;while(n){ssize_t v=write(fd,p,n);if(v<0&&errno==EINTR)continue;if(v<=0)return -1;p+=v;n-=(size_t)v;}return 0;}
static void path_for(unsigned i,int part,char out[192]){snprintf(out,192,"%s%s",names[i],part?".part":"");}
static int info(unsigned i,int part,uint64_t* size){
    char path[192];path_for(i,part,path);struct stat st;
    if(stat_model(path,&st)){if(errno==ENOENT){*size=0;return 0;}return -1;}
    if(!S_ISREG(st.st_mode)||st.st_size<0||(uint64_t)st.st_size>lengths[i])return -1;
    *size=(uint64_t)st.st_size;return 1;
}
static void reply(int sock,const char* text){send_all(sock,text,strlen(text));send_all(sock,"\n",1);}
static void error(int sock,const char* why){snprintf(last_error,sizeof(last_error),"%s errno=%d",why,errno);char out[240];snprintf(out,sizeof(out),"{\"status\":\"error\",\"error\":\"%s\"}",last_error);reply(sock,out);}
static void snapshot(const char* phase,unsigned index,uint64_t offset){
    char out[1024];uint64_t sizes[2]={0,0}, finals[2]={0,0};
    for(unsigned i=0;i<2;++i){info(i,1,&sizes[i]);info(i,0,&finals[i]);}
    int n=snprintf(out,sizeof(out),"{\"schema\":\"strata-native-download-status-v1\",\"status\":\"ok\",\"phase\":\"%s\",\"pid\":%d,\"index\":%u,\"offset\":%llu,\"partial_bytes\":[%llu,%llu],\"final_bytes\":[%llu,%llu],\"last_error\":\"%s\"}\n",
        phase,getpid(),index,(unsigned long long)offset,(unsigned long long)sizes[0],(unsigned long long)sizes[1],
        (unsigned long long)finals[0],(unsigned long long)finals[1],last_error);
    int fd=open_model("download-status.tmp",O_WRONLY|O_CREAT|O_TRUNC|O_NOFOLLOW,0600);
    if(fd>=0){if(send_all(fd,out,(size_t)n)==0)rename_model("download-status.tmp","download-status.json");close(fd);}
}
static int ensure_dir(const char* path){
    if(mkdir(path,0700)&&errno!=EEXIST)return -1;
    struct stat st;return lstat(path,&st)==0&&S_ISDIR(st.st_mode)?0:-1;
}
static int prepare(void){
    startup_phase="mkdir";
    if(ensure_dir(SN_PARENT)||ensure_dir(SN_MODELS)||ensure_dir(SN_ROOT))return -1;
    startup_phase="open-directory";
    rootfd=open(SN_ROOT,O_RDONLY|O_DIRECTORY|O_NOFOLLOW);if(rootfd<0)return -1;
    startup_phase="free-space";
    struct statfs space;if(fstatfs(rootfd,&space))return -1;
    uint64_t needed=4ULL<<30;
    startup_phase="existing-files";
    for(unsigned i=0;i<2;++i){uint64_t partial=0,final=0;int a=info(i,1,&partial),b=info(i,0,&final);
        if(a<0||b<0||(b&&final!=lengths[i]))return -1;
        if(!b)needed+=lengths[i]-partial;
    }
    if((int64_t)space.f_bavail<0||(uint64_t)space.f_bavail*(uint64_t)space.f_bsize<needed){errno=ENOSPC;return -1;}
    return 0;
}
static void put(int sock,unsigned i,uint64_t offset,uint64_t count){
    uint64_t have=0,done=0;
    if(i>1||!count||count>(128ULL<<20)||offset>lengths[i]||count>lengths[i]-offset){error(sock,"invalid range");return;}
    int final=info(i,0,&done);
    if(final!=0||info(i,1,&have)<0||offset!=have){error(sock,"offset conflict or existing final");return;}
    char path[192];path_for(i,1,path);
    int fd=open_model(path,O_WRONLY|O_CREAT|O_NOFOLLOW,0600);
    if(fd<0){error(sock,"open part");return;}
    struct stat st;
    if(fstat(fd,&st)||!S_ISREG(st.st_mode)||(uint64_t)st.st_size!=offset||lseek(fd,(off_t)offset,SEEK_SET)<0){close(fd);error(sock,"part changed");return;}
    reply(sock,"{\"status\":\"ready\"}");
    uint64_t remaining=count;
    while(remaining){size_t take=remaining<sizeof(buffer)?(size_t)remaining:sizeof(buffer);
        ssize_t got=read(sock,buffer,take);
        if(got<0&&errno==EINTR)continue;
        if(got<=0)break;
        if(send_all(fd,buffer,(size_t)got))break;
        remaining-=(size_t)got;
    }
    int sync=fsync(fd);close(fd);snapshot("receiving",i,offset+count-remaining);
    if(remaining||sync){error(sock,"interrupted part retained");return;}
    reply(sock,"{\"status\":\"ok\"}");
}
static void verify(int sock,unsigned i){
    uint64_t size=0;char path[192];int final=info(i,0,&size);
    if(final<0){error(sock,"invalid final");return;}
    if(!final&&info(i,1,&size)!=1){error(sock,"missing part");return;}
    if(size!=lengths[i]){error(sock,"incomplete shard");return;}
    path_for(i,!final,path);
    int fd=open_model(path,O_RDONLY|O_NOFOLLOW,0);if(fd<0){error(sock,"open for verification");return;}
    sn_sha256 hash;sn_sha_init(&hash);uint64_t read_bytes=0;
    snapshot("verifying",i,0);
    for(;;){ssize_t n=read(fd,buffer,sizeof(buffer));if(n<0&&errno==EINTR)continue;if(n<=0)break;
        sn_sha_update(&hash,buffer,(size_t)n);read_bytes+=(size_t)n;
        if((read_bytes&((256ULL<<20)-1))==0)snapshot("verifying",i,read_bytes);
    }
    close(fd);char digest[65];sn_sha_hex(&hash,digest);
    if(read_bytes!=lengths[i]||strcmp(digest,digests[i])){error(sock,"SHA256 mismatch; part retained");snapshot("verification-failed",i,read_bytes);return;}
    if(!final){char target[192];uint64_t existing=0;path_for(i,0,target);
        if(info(i,0,&existing)!=0||rename_model(path,target)){error(sock,"publish verified shard");return;}
        fsync(rootfd);
    }
    char out[160];snprintf(out,sizeof(out),"{\"status\":\"ok\",\"sha256\":\"%s\",\"verified_bytes\":%llu}",digest,(unsigned long long)size);
    snapshot("verified",i,size);reply(sock,out);
}
int main(void){
    signal(SIGPIPE,SIG_IGN);setvbuf(stdout,NULL,_IONBF,0);
    int server=-1,rc=1;
    if(prepare())goto startup;
    startup_phase="socket";
    server=socket(AF_INET,SOCK_STREAM,0);if(server<0)goto startup;
    int one=1;setsockopt(server,SOL_SOCKET,SO_REUSEADDR,&one,sizeof(one));
    struct sockaddr_in addr={0};addr.sin_family=AF_INET;addr.sin_port=htons(SN_PORT);addr.sin_addr.s_addr=INADDR_ANY;
    startup_phase="bind-listen";
    if(bind(server,(struct sockaddr*)&addr,sizeof(addr))||listen(server,4))goto startup;
    rc=0;
startup:
    puts("STRATA_NATIVE_JSON_BEGIN");
    printf("{\"schema\":\"strata-native-model-receiver-v1\",\"status\":\"%s\",\"pid\":%d,\"port\":%d,\"phase\":\"%s\",\"errno\":%d}\n",rc?"error":"ok",getpid(),(int)SN_PORT,startup_phase,rc?errno:0);
    puts("STRATA_NATIVE_JSON_END");fflush(stdout);
    if(rc){if(server>=0)close(server);_Exit(rc);}
    int null=open("/dev/null",O_WRONLY);if(null>=0){dup2(null,1);dup2(null,2);close(null);}
    snapshot("ready",0,0);
    const time_t deadline=time(NULL)+8*60*60;
    int stop=0;
    while(!stop&&time(NULL)<deadline){
        fd_set set;FD_ZERO(&set);FD_SET(server,&set);struct timeval wait={30,0};
        int ready=select(server+1,&set,NULL,NULL,&wait);if(ready<0&&errno==EINTR)continue;if(ready<=0)continue;
        struct sockaddr_in peer;socklen_t peer_n=sizeof(peer);
        int sock=accept(server,(struct sockaddr*)&peer,&peer_n);if(sock<0)continue;
        struct timeval timeout={60,0};setsockopt(sock,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout));setsockopt(sock,SOL_SOCKET,SO_SNDTIMEO,&timeout,sizeof(timeout));
        unsigned char header[96];
        if(peer.sin_addr.s_addr!=inet_addr(SN_PEER)||exact(sock,header,sizeof(header))||memcmp(header,"SNMDL001",8)||memcmp(header+8,SN_KEY,64)){close(sock);continue;}
        unsigned op=(unsigned)rd64(header+72),index=(unsigned)rd64(header+80);uint64_t offset=rd64(header+88),count=0;
        if(index>1){error(sock,"invalid index");close(sock);continue;}
        if(op==1){uint64_t a=0,b=0;int f=info(index,0,&b),p=info(index,1,&a);char out[160];
            if(f<0||p<0)error(sock,"invalid stored file");else{snprintf(out,sizeof(out),"{\"status\":\"ok\",\"partial\":%llu,\"final\":%llu}",(unsigned long long)a,(unsigned long long)b);reply(sock,out);}}
        else if(op==2){unsigned char tail[8];if(!exact(sock,tail,8)){count=rd64(tail);put(sock,index,offset,count);}}
        else if(op==3)verify(sock,index);
        else if(op==4){stop=1;reply(sock,"{\"status\":\"ok\"}");}
        else error(sock,"unknown operation");
        close(sock);
    }
    snapshot(stop?"stopped":"expired",0,0);close(server);close(rootfd);_Exit(0);
}
