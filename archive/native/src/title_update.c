// SPDX-License-Identifier: MIT
// Update only an exact previous Strata build. Stage and verify all new files,
// retain the old directory, and restore it if publication fails. No registration.
#include "ps5_native/sha256.h"
#include "title_install_config.h"
#include "title_previous_config.h"
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

extern uint32_t sceLncUtilGetAppIdOfRunningBigApp(void);
extern int sceLncUtilGetAppTitleId(uint32_t, char *);

static int child_directory(int parent, const char *name) {
    return openat(parent, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW);
}
static int file_open(int root, const char *name, int flags, mode_t mode) {
    const char *slash = strchr(name, '/');
    if (!slash) return openat(root, name, flags | O_NOFOLLOW, mode);
    char component[64]; size_t n = (size_t)(slash - name);
    if (!n || n >= sizeof(component) || strchr(slash + 1, '/')) { errno = EINVAL; return -1; }
    memcpy(component, name, n); component[n] = 0;
    int directory = child_directory(root, component);
    if (directory < 0) return -1;
    int fd = openat(directory, slash + 1, flags | O_NOFOLLOW, mode);
    int error = errno; close(directory); errno = error; return fd;
}
static int verify_file(int root, const char *name, size_t bytes, const char *expected) {
    int fd = file_open(root, name, O_RDONLY, 0);
    if (fd < 0) return errno;
    struct stat st; int error = 0;
    if (fstat(fd, &st)) error = errno;
    else if (!S_ISREG(st.st_mode) || st.st_size < 0 || (uint64_t)st.st_size != bytes) error = EIO;
    sn_sha256 sha; sn_sha_init(&sha); unsigned char buffer[16384];
    size_t total = 0;
    while (!error && total < bytes) {
        size_t want = bytes - total < sizeof(buffer) ? bytes - total : sizeof(buffer);
        ssize_t n = read(fd, buffer, want);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { error = n < 0 ? errno : EIO; break; }
        sn_sha_update(&sha, buffer, (size_t)n); total += (size_t)n;
    }
    close(fd); char digest[65]; sn_sha_hex(&sha, digest);
    return error ? error : strcmp(digest, expected) ? EIO : 0;
}
static int expected_entry(const char *prefix, const char *name) {
    if (!*prefix && (!strcmp(name, "sce_sys") || !strcmp(name, "sce_module"))) return 1;
    size_t n = strlen(prefix);
    for (size_t i = 0; i < sizeof(previous_files)/sizeof(previous_files[0]); ++i) {
        const char *p = previous_files[i].name;
        if (*prefix) {
            if (strncmp(p, prefix, n) || p[n] != '/') continue;
            p += n + 1;
        }
        if (!strchr(p, '/') && !strcmp(p, name)) return 1;
    }
    return 0;
}
static int reject_extra_files(int root, const char *prefix) {
    int copy = *prefix ? child_directory(root, prefix) : dup(root);
    if (copy < 0) return errno;
    DIR *directory = fdopendir(copy);
    if (!directory) { int error = errno; close(copy); return error; }
    int error = 0; struct dirent *entry;
    while ((entry = readdir(directory))) {
        if (!strcmp(entry->d_name, ".") || !strcmp(entry->d_name, "..")) continue;
        if (!expected_entry(prefix, entry->d_name)) { error = EEXIST; break; }
    }
    closedir(directory); return error;
}
static int stage_file(int root, const struct title_file *file) {
    sn_sha256 sha; char digest[65];
    sn_sha_init(&sha); sn_sha_update(&sha, file->data, file->bytes); sn_sha_hex(&sha, digest);
    if (strcmp(digest, file->sha256)) return EIO;
    int fd = file_open(root, file->name, O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd < 0) return errno;
    int error = fchmod(fd, 0644) ? errno : 0; size_t at = 0;
    while (!error && at < file->bytes) {
        ssize_t n = write(fd, file->data + at, file->bytes - at);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { error = n < 0 ? errno : EIO; break; }
        at += (size_t)n;
    }
    if (!error && fsync(fd)) error = errno;
    if (close(fd) && !error) error = errno;
    return error ? error : verify_file(root, file->name, file->bytes, file->sha256);
}
static int new_directory(int parent, const char *name, const char *absolute) {
    if (mkdir(absolute, 0755)) return errno;
    int fd = child_directory(parent, name);
    if (fd < 0) return errno;
    int error = fchmod(fd, 0755) ? errno : 0; close(fd); return error;
}
int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    // Complete potentially logging system calls before the JSON frame.
    uint32_t app = sceLncUtilGetAppIdOfRunningBigApp(); char title[32] = {0};
    int active = app != UINT32_MAX && sceLncUtilGetAppTitleId(app, title) == 0 && !strcmp(title, STRATA_TITLE_ID);
    int error = active ? EBUSY : 0, rollback_error = 0, published = 0, backup_made = 0;
    unsigned old_verified = 0, new_verified = 0;
    const char *phase = "previous_files";
    int parent = -1, old = -1, stage = -1;
    const char *stage_name = ".strata-" STRATA_TITLE_ID "-" STRATA_TITLE_BUILD_ID ".stage";
    const char *backup_name = ".strata-" STRATA_TITLE_ID "-" STRATA_PREVIOUS_BUILD_ID ".backup";
    const char *live_path = STRATA_INSTALL_PARENT "/" STRATA_TITLE_ID;
    const char *stage_path = STRATA_INSTALL_PARENT "/.strata-" STRATA_TITLE_ID "-" STRATA_TITLE_BUILD_ID ".stage";
    const char *backup_path = STRATA_INSTALL_PARENT "/.strata-" STRATA_TITLE_ID "-" STRATA_PREVIOUS_BUILD_ID ".backup";
    if (!error && (parent = open(STRATA_INSTALL_PARENT, O_RDONLY | O_DIRECTORY | O_NOFOLLOW)) < 0) error = errno;
    if (!error && (old = child_directory(parent, STRATA_TITLE_ID)) < 0) error = errno;
    for (size_t i = 0; !error && i < sizeof(previous_files)/sizeof(previous_files[0]); ++i) {
        error = verify_file(old, previous_files[i].name, previous_files[i].bytes, previous_files[i].sha256);
        if (!error) ++old_verified;
    }
    if (!error) { phase = "root_entries"; error = reject_extra_files(old, ""); }
    if (!error) { phase = "sce_sys_entries"; error = reject_extra_files(old, "sce_sys"); }
    if (!error) { phase = "sce_module_entries"; error = reject_extra_files(old, "sce_module"); }
    struct stat st;
    if (!error) {
        phase = "backup_collision";
        // fstatat failed for absent paths in this native loader. Use fixed
        // absolute paths for namespace operations; reads and verification
        // retain directory-fd/O_NOFOLLOW checks.
        if (!lstat(backup_path, &st)) error = EEXIST;
        else if (errno != ENOENT) error = errno;
    }
    if (!error) { phase = "create_stage"; error = new_directory(parent, stage_name, stage_path); }
    if (!error && (stage = child_directory(parent, stage_name)) < 0) error = errno;
    if (!error) error = new_directory(stage, "sce_sys", STRATA_INSTALL_PARENT "/.strata-" STRATA_TITLE_ID "-" STRATA_TITLE_BUILD_ID ".stage/sce_sys");
    if (!error) error = new_directory(stage, "sce_module", STRATA_INSTALL_PARENT "/.strata-" STRATA_TITLE_ID "-" STRATA_TITLE_BUILD_ID ".stage/sce_module");
    for (size_t i = 0; !error && i < sizeof(title_files)/sizeof(title_files[0]); ++i) {
        phase = "new_files";
        error = stage_file(stage, &title_files[i]); if (!error) ++new_verified;
    }
    // Recheck ownership after the staging I/O and before moving the live path.
    for (size_t i = 0; !error && i < sizeof(previous_files)/sizeof(previous_files[0]); ++i)
        error = verify_file(old, previous_files[i].name, previous_files[i].bytes, previous_files[i].sha256);
    if (!error) phase = "publish";
    if (!error && rename(live_path, backup_path)) error = errno;
    else if (!error) backup_made = 1;
    if (!error) {
        if (rename(stage_path, live_path)) {
            error = errno;
            if (rename(backup_path, live_path)) rollback_error = errno;
            else backup_made = 0;
        } else published = 1;
    }
    if (stage >= 0) close(stage);
    if (old >= 0) close(old);
    if (parent >= 0) close(parent);
    puts("STRATA_NATIVE_JSON_BEGIN");
    printf("{\"schema\":\"strata-native-title-update-v1\",\"status\":\"%s\",\"title_id\":\"%s\","
           "\"previous_build_id\":\"%s\",\"build_id\":\"%s\",\"phase\":\"%s\",\"errno\":%d,\"rollback_errno\":%d,"
           "\"previous_verified_files\":%u,\"new_verified_files\":%u,\"published\":%s,\"backup_retained\":%s,"
           "\"backup_name\":\"%s\",\"registered\":false,\"launched\":false,\"inference_available\":false}\n",
           !error && published ? "ok" : "error", STRATA_TITLE_ID, STRATA_PREVIOUS_BUILD_ID, STRATA_TITLE_BUILD_ID,
           phase, error, rollback_error, old_verified, new_verified, published ? "true" : "false", backup_made ? "true" : "false", backup_name);
    puts("STRATA_NATIVE_JSON_END"); fflush(stdout); _Exit(!error && published ? 0 : 1);
}
