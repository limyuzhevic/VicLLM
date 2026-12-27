/* Static probe used by the `vic box` tests: it is linked with -static so it can
 * run inside a rootfs that contains nothing but this binary. Keep it small and
 * portable; it is a test fixture, not part of the runtime. */
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <net/if.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mount.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

static int count_interfaces(void) {
    struct if_nameindex* list = if_nameindex();
    if (list == NULL) return -1;
    int count = 0;
    while (list[count].if_index != 0) ++count;
    if_freenameindex(list);
    return count;
}

static int cmd_alloc(long megabytes) {
    const size_t page = 4096;
    const size_t bytes = (size_t)megabytes * 1024 * 1024;
    char* block = malloc(bytes);
    if (block == NULL) {
        printf("alloc-failed\n");
        return 1;
    }
    for (size_t offset = 0; offset < bytes; offset += page) block[offset] = (char)(offset >> 12);
    printf("alloc-ok %ld\n", megabytes);
    return 0;
}

static int cmd_fork(int children) {
    int failed = 0;
    for (int i = 0; i < children; ++i) {
        const pid_t pid = fork();
        if (pid == 0) {
            sleep(1);
            _exit(0);
        }
        if (pid < 0) {
            ++failed;
            continue;
        }
    }
    while (wait(NULL) > 0) {
    }
    printf("forks %d failed %d\n", children, failed);
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: box_probe <cmd> [args]\n");
        return 2;
    }
    const char* cmd = argv[1];
    if (strcmp(cmd, "echo") == 0) {
        for (int i = 2; i < argc; ++i) printf("%s%s", i > 2 ? " " : "", argv[i]);
        printf("\n");
        return 0;
    }
    if (strcmp(cmd, "-c") == 0 && argc > 2) {
        /* A shell stand-in for the builder tests: split on spaces and exec the
         * first word. No quoting, no redirection - enough for one RUN step. */
        char* line = strdup(argv[2]);
        char* words[64];
        int count = 0;
        for (char* token = strtok(line, " "); token != NULL && count < 63; token = strtok(NULL, " ")) {
            words[count++] = token;
        }
        words[count] = NULL;
        if (count == 0) return 0;
        execv(words[0], words);
        printf("exec-failed %s\n", words[0]);
        return 127;
    }
    if (strcmp(cmd, "pid") == 0) {
        printf("%d\n", (int)getpid());
        return 0;
    }
    if (strcmp(cmd, "uid") == 0) {
        printf("%d\n", (int)getuid());
        return 0;
    }
    if (strcmp(cmd, "hostname") == 0) {
        char name[256] = {0};
        if (gethostname(name, sizeof name - 1) != 0) return 1;
        printf("%s\n", name);
        return 0;
    }
    if (strcmp(cmd, "env") == 0) {
        const char* value = argc > 2 ? getenv(argv[2]) : NULL;
        printf("%s\n", value != NULL ? value : "(unset)");
        return value != NULL ? 0 : 1;
    }
    if (strcmp(cmd, "write") == 0 && argc > 2) {
        const int fd = open(argv[2], O_CREAT | O_WRONLY | O_TRUNC, 0644);
        if (fd < 0) {
            printf("write-failed %s\n", strerror(errno));
            return 1;
        }
        const char* payload = "written-by-box-probe";
        if (write(fd, payload, strlen(payload)) < 0) {
            close(fd);
            return 1;
        }
        close(fd);
        printf("write-ok\n");
        return 0;
    }
    if (strcmp(cmd, "roundtrip") == 0 && argc > 2) {
        /* write then read back in one process: the writable layer is per run */
        const char* payload = "written-by-box-probe";
        const int wfd = open(argv[2], O_CREAT | O_WRONLY | O_TRUNC, 0644);
        if (wfd < 0) {
            printf("write-failed %s\n", strerror(errno));
            return 1;
        }
        if (write(wfd, payload, strlen(payload)) < 0) {
            close(wfd);
            return 1;
        }
        close(wfd);
        char buffer[512];
        const int rfd = open(argv[2], O_RDONLY);
        if (rfd < 0) return 1;
        const ssize_t n = read(rfd, buffer, sizeof buffer - 1);
        close(rfd);
        if (n < 0) return 1;
        buffer[n] = '\0';
        printf("%s\n", buffer);
        return 0;
    }
    if (strcmp(cmd, "cat") == 0 && argc > 2) {
        char buffer[512];
        const int fd = open(argv[2], O_RDONLY);
        if (fd < 0) return 1;
        const ssize_t n = read(fd, buffer, sizeof buffer - 1);
        close(fd);
        if (n < 0) return 1;
        buffer[n] = '\0';
        printf("%s\n", buffer);
        return 0;
    }
    if (strcmp(cmd, "ls") == 0 && argc > 2) {
        DIR* dir = opendir(argv[2]);
        if (dir == NULL) return 1;
        struct dirent* entry;
        while ((entry = readdir(dir)) != NULL) printf("%s\n", entry->d_name);
        closedir(dir);
        return 0;
    }
    if (strcmp(cmd, "mount") == 0) {
        if (mount("tmpfs", "/tmp", "tmpfs", 0, "size=1m") == 0) {
            printf("mount-ok\n");
            umount2("/tmp", 0);
            return 0;
        }
        printf("mount-denied %s\n", strerror(errno));
        return 0;  /* the test reads the message, not the status */
    }
    if (strcmp(cmd, "interfaces") == 0) {
        printf("%d\n", count_interfaces());
        return 0;
    }
    if (strcmp(cmd, "alloc") == 0 && argc > 2) return cmd_alloc(atol(argv[2]));
    if (strcmp(cmd, "fork") == 0 && argc > 2) return cmd_fork(atoi(argv[2]));
    if (strcmp(cmd, "sleep") == 0 && argc > 2) {
        sleep((unsigned)atoi(argv[2]));
        return 0;
    }
    if (strcmp(cmd, "exit") == 0 && argc > 2) return atoi(argv[2]);
    fprintf(stderr, "unknown probe command: %s\n", cmd);
    return 2;
}
