// SPDX-License-Identifier: MIT
// Minimal native-title bring-up: open the title display, present one frame,
// and prove main() was reached.
#include <fcntl.h>
#include <ps5platform/kernel.h>
#include <ps5platform/videoout.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>

extern int sceSystemServiceLoadExec(const char *, const char *const *);
extern int sceSystemServiceHideSplashScreen(void);

static void mark(const char *path, const char *text) {
    int fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_NOFOLLOW, 0666);
    if (fd >= 0) {
        (void)write(fd, text, strlen(text));
        fsync(fd);
        close(fd);
    }
}

static int display_init(void) {
    const uint32_t width = 1920, height = 1080;
    const size_t align = 2u << 20;
    const size_t frame = (size_t)width * height * 4;
    const size_t buffer = (frame + align - 1) / align * align;
    const size_t memory = buffer * 3;
    int handle = sceVideoOutOpen(PS5_VIDEO_OUT_USER_SYSTEM, 0, 0, NULL);
    if (handle < 0) return handle;
    int64_t physical = 0;
    void *mapped = NULL;
    int rc = sceKernelAllocateDirectMemory(0, sceKernelGetDirectMemorySize(), memory,
                                           align, 3, &physical);
    if (rc) return rc;
    rc = sceKernelMapDirectMemory(&mapped, memory, 0x33, 0, physical, align);
    if (rc) return rc;
    memset(mapped, 0, memory);
    uint8_t attribute[PS5_VIDEO_OUT_ATTRIBUTE_BYTES] = {0};
    sceVideoOutSetBufferAttribute2(attribute, PS5_VIDEO_OUT_PIXEL_FORMAT_B8G8R8A8_SDR,
                                   PS5_VIDEO_OUT_TILING_64KB_R_X, width, height, 0, 0, 0);
    struct ps5_video_out_buffer buffers[3];
    memset(buffers, 0, sizeof buffers);
    for (int i = 0; i < 3; ++i) buffers[i].data = (uint8_t *)mapped + (size_t)i * buffer;
    rc = sceVideoOutSetFlipRate(handle, 0);
    if (rc) return rc;
    rc = sceVideoOutRegisterBuffers2(handle, 0, 0, buffers, 3, attribute, 0, NULL);
    if (rc) return rc;
    rc = sceVideoOutSubmitFlip(handle, 0, PS5_VIDEO_OUT_FLIP_VSYNC, 1);
    return rc ? rc : handle;
}

int main(void) {
    int splash = sceSystemServiceHideSplashScreen();
    mark("/data/PS5LM/splash.log", splash == 0 ? "splash_ok\n" : "splash_fail\n");
    int display = display_init();
    mark("/data/PS5LM/display.log", display >= 0 ? "display_ok\n" : "display_fail\n");
    mark("/data/PS5LM/min-title.log", "start\n");
    mark("/data/strata-native/min-title.log", "start\n");
    sleep(10);
    mark("/data/PS5LM/min-title.log", "exit\n");
    mark("/data/strata-native/min-title.log", "exit\n");
    int rc = sceSystemServiceLoadExec("exit", NULL);
    return rc < 0 ? 1 : 0;
}
