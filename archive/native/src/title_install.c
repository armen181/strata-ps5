// SPDX-License-Identifier: MIT
// Bounded, create-only deployment of the build's exact native title files.
#include "ps5_native/sha256.h"
#include "title_install_config.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

static int directory(const char *path, int create) {
    struct stat st;
    if (lstat(path, &st) == 0) return S_ISDIR(st.st_mode) && !S_ISLNK(st.st_mode) ? 0 : ENOTDIR;
    if (errno != ENOENT || !create) return errno;
    return mkdir(path, 0755) == 0 ? 0 : errno;
}
static int install_file(const struct title_file *file) {
    char path[512];
    int n = snprintf(path, sizeof(path), "%s/%s", STRATA_INSTALL_ROOT, file->name);
    if (n <= 0 || (size_t)n >= sizeof(path)) return ENAMETOOLONG;
    sn_sha256 sha; char digest[65];
    sn_sha_init(&sha); sn_sha_update(&sha, file->data, file->bytes); sn_sha_hex(&sha, digest);
    if (strcmp(digest, file->sha256)) return EIO;
    int fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0644);
    if (fd < 0) return errno;
    size_t written = 0; int error = 0;
    while (written < file->bytes) {
        ssize_t nwrite = write(fd, file->data + written, file->bytes - written);
        if (nwrite < 0 && errno == EINTR) continue;
        if (nwrite <= 0) { error = nwrite < 0 ? errno : EIO; break; }
        written += (size_t)nwrite;
    }
    if (!error && fsync(fd)) error = errno;
    if (close(fd) && !error) error = errno;
    if (error) return error;
    fd = open(path, O_RDONLY | O_NOFOLLOW);
    if (fd < 0) return errno;
    struct stat st;
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 0 || (uint64_t)st.st_size != file->bytes) {
        close(fd); return EIO;
    }
    unsigned char buffer[16384];
    sn_sha_init(&sha);
    for (;;) {
        ssize_t nread = read(fd, buffer, sizeof(buffer));
        if (nread < 0 && errno == EINTR) continue;
        if (nread < 0) { error = errno; break; }
        if (!nread) break;
        sn_sha_update(&sha, buffer, (size_t)nread);
    }
    close(fd); sn_sha_hex(&sha, digest);
    return error ? error : strcmp(digest, file->sha256) ? EIO : 0;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    int error = directory(STRATA_INSTALL_PARENT, 0);
    /* Exclusive mkdir is the ownership boundary; never reuse even our own
     * previous directory, and retain a partial install for diagnosis. */
    if (!error && mkdir(STRATA_INSTALL_ROOT, 0755)) error = errno;
    if (!error) error = directory(STRATA_INSTALL_ROOT "/sce_sys", 1);
    if (!error) error = directory(STRATA_INSTALL_ROOT "/sce_module", 1);
    unsigned verified = 0;
    for (size_t i = 0; !error && i < sizeof(title_files) / sizeof(title_files[0]); ++i) {
        error = install_file(&title_files[i]);
        if (!error) verified++;
    }
    puts("STRATA_NATIVE_JSON_BEGIN");
    printf("{\"schema\":\"strata-native-title-install-v1\",\"status\":\"%s\","
           "\"title_id\":\"%s\",\"build_id\":\"%s\",\"errno\":%d,\"verified_files\":%u,"
           "\"registered\":false,\"launched\":false,\"existing_files_overwritten\":false}\n",
           error ? "error" : "ok", STRATA_TITLE_ID, STRATA_TITLE_BUILD_ID, error, verified);
    puts("STRATA_NATIVE_JSON_END");
    fflush(stdout);
    _Exit(error ? 1 : 0);
}
