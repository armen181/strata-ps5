// SPDX-License-Identifier: MIT
// Read one small public HTTPS document using PS5's ordinary network libraries.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern int sceNetInit(void);
extern int sceNetPoolCreate(const char*, int, int);
extern int sceSslInit(size_t);
extern int sceHttp2Init(int, int, size_t, int);
extern int sceHttp2CreateTemplate(int, const char*, int, int);
extern int sceHttp2CreateRequestWithURL(int, const char*, const char*, uint64_t);
extern int sceHttp2SetAutoRedirect(int, int);
extern int sceHttp2SetConnectTimeOut(int, uint32_t);
extern int sceHttp2SetRecvTimeOut(int, uint32_t);
extern int sceHttp2SendRequest(int, const void*, size_t);
extern int sceHttp2GetStatusCode(int, int*);
extern int sceHttp2ReadData(int, void*, size_t);
extern int sceHttp2DeleteRequest(int);
extern int sceHttp2DeleteTemplate(int);
extern int sceHttp2Term(int);
extern int sceSslTerm(int);
extern int sceNetPoolDestroy(int);

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    puts("STRATA_NATIVE_JSON_BEGIN");
    printf("{\"schema\":\"strata-native-http-probe-v1\",\"steps\":[");
    int net=-1, ssl=-1, http=-1, tmpl=-1, req=-1, code=0, bytes=0, rc=0, ok=0;
    const char* phase="net-init";
#define STEP(name, call) do { phase=name; rc=(call); printf("{\"step\":\"%s\",\"result\":%d},", phase, rc); if(rc<0) goto done; } while(0)
    STEP("net-init", sceNetInit());
    STEP("net-pool", (net=sceNetPoolCreate("strata-model-fetch", 128*1024, 0)));
    STEP("ssl-init", (ssl=sceSslInit(512*1024)));
    STEP("http-init", (http=sceHttp2Init(net, ssl, 512*1024, 4)));
    STEP("http-template", (tmpl=sceHttp2CreateTemplate(http, "StrataNative/0.1", 3, 1)));
    STEP("http-request", (req=sceHttp2CreateRequestWithURL(tmpl, "GET",
        "https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/raw/ed59f92082b1e93c0e96d60a8b11aab089b52f09/README.md", 0)));
    STEP("redirect", sceHttp2SetAutoRedirect(req, 1));
    STEP("connect-timeout", sceHttp2SetConnectTimeOut(req, 5000000));
    STEP("recv-timeout", sceHttp2SetRecvTimeOut(req, 5000000));
    STEP("send", sceHttp2SendRequest(req, NULL, 0));
    STEP("status", sceHttp2GetStatusCode(req, &code));
    char buf[16384];
    STEP("read", (bytes=sceHttp2ReadData(req, buf, sizeof(buf))));
    ok = code==200 && bytes>0;
done:
    printf("{\"step\":\"complete\",\"result\":%d}],\"status\":\"%s\",\"http_status\":%d,\"bytes\":%d,\"last_phase\":\"%s\"}\n",
           ok, ok?"ok":"error", code, bytes, phase);
    puts("STRATA_NATIVE_JSON_END"); fflush(stdout);
    if(req>=0) sceHttp2DeleteRequest(req);
    if(tmpl>=0) sceHttp2DeleteTemplate(tmpl);
    if(http>=0) sceHttp2Term(http);
    if(ssl>=0) sceSslTerm(ssl);
    if(net>=0) sceNetPoolDestroy(net);
    _Exit(ok?0:1);
}
