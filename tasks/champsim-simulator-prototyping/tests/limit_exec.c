/* Candidate-only limits, installed after the namespace is constructed. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/sched.h>
#include <seccomp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <unistd.h>

static void fail(const char *what) { perror(what); exit(125); }
static void limit(int resource, rlim_t value) {
    struct rlimit bounds = {value, value};
    if (setrlimit(resource, &bounds)) fail("setrlimit");
}
static void deny(scmp_filter_ctx ctx, const char *name, int error) {
    int number = seccomp_syscall_resolve_name(name);
    if (number != __NR_SCMP_ERROR && seccomp_rule_add(ctx, SCMP_ACT_ERRNO(error), number, 0)) fail("seccomp rule");
}
int main(int argc, char **argv) {
    if (argc < 8 || (strcmp(argv[1], "build") && strcmp(argv[1], "replay") && strcmp(argv[1], "transport"))) return 125;
    int replay = !strcmp(argv[1], "replay");
    char *end = NULL;
    unsigned long long as_bytes = strtoull(argv[2], &end, 10);
    if (!end || *end || !as_bytes) return 125;
    unsigned long cpu_seconds = strtoul(argv[3], &end, 10);
    if (!end || *end || !cpu_seconds || strcmp(argv[6], "--")) return 125;
    int ready_fd = atoi(argv[4]), ack_fd = atoi(argv[5]);
    if ((ready_fd < 0) != (ack_fd < 0)) return 125;
    if (ready_fd >= 0 && (fcntl(ready_fd, F_SETFD, FD_CLOEXEC) || fcntl(ack_fd, F_SETFD, FD_CLOEXEC))) fail("handshake descriptors");
    limit(RLIMIT_AS, as_bytes);
    limit(RLIMIT_CPU, cpu_seconds);
    limit(RLIMIT_CORE, 0);
    limit(RLIMIT_NOFILE, 128);
    limit(RLIMIT_FSIZE, replay ? 64 * 1024 * 1024 : 2ULL * 1024 * 1024 * 1024);
    limit(RLIMIT_NPROC, !strcmp(argv[1], "build") ? 16 : 64);
    limit(RLIMIT_STACK, 16 * 1024 * 1024);
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)) fail("no_new_privs");
    scmp_filter_ctx ctx = seccomp_init(SCMP_ACT_ALLOW);
    if (!ctx) fail("seccomp_init");
    const char *blocked[] = {
        "unshare", "setns", "mount", "umount2", "pivot_root", "chroot",
        "fsopen", "fsconfig", "fsmount", "fspick", "open_tree", "move_mount", "mount_setattr",
        "ptrace", "process_vm_readv", "process_vm_writev", "pidfd_getfd",
        "memfd_create", "memfd_secret", "shmget", "shmat", "shmctl", "msgget", "semget", "mq_open",
        "io_uring_setup", "userfaultfd", "perf_event_open", "bpf", "add_key", "request_key", "keyctl",
        "fanotify_init", "inotify_init", "inotify_init1", "socket", "socketpair", "sched_setaffinity",
        NULL
    };
    for (const char **name = blocked; *name; ++name) deny(ctx, *name, EPERM);
    /* Extended attributes cannot be set; "not supported" lets cp -p, cp -a and install continue. */
    const char *xattr[] = {"setxattr", "lsetxattr", "fsetxattr", "setxattrat", NULL};
    for (const char **name = xattr; *name; ++name) deny(ctx, *name, EOPNOTSUPP);
    /* glibc falls back to legacy clone when clone3 is unavailable. */
    deny(ctx, "clone3", ENOSYS);
    int close_range_number = seccomp_syscall_resolve_name("close_range");
    if (close_range_number != __NR_SCMP_ERROR &&
        seccomp_rule_add(ctx, SCMP_ACT_ERRNO(EPERM), close_range_number, 1,
                         SCMP_A2(SCMP_CMP_MASKED_EQ, 2, 2))) fail("close_range unshare rule");
    unsigned long namespaces[] = {CLONE_NEWUSER, CLONE_NEWNS, CLONE_NEWPID, CLONE_NEWNET,
                                 CLONE_NEWIPC, CLONE_NEWUTS, CLONE_NEWCGROUP};
    for (unsigned i = 0; i < sizeof(namespaces)/sizeof(namespaces[0]); ++i)
        if (seccomp_rule_add(ctx, SCMP_ACT_ERRNO(EPERM), SCMP_SYS(clone), 1,
                             SCMP_A0(SCMP_CMP_MASKED_EQ, namespaces[i], namespaces[i]))) fail("clone namespace rule");
    if (replay) {
        deny(ctx, "fork", EPERM);
        deny(ctx, "vfork", EPERM);
        if (seccomp_rule_add(ctx, SCMP_ACT_ERRNO(EPERM), SCMP_SYS(clone), 1,
                             SCMP_A0(SCMP_CMP_MASKED_EQ, CLONE_THREAD, 0)) ||
            seccomp_rule_add(ctx, SCMP_ACT_ERRNO(EPERM), SCMP_SYS(clone), 1,
                             SCMP_A0(SCMP_CMP_MASKED_EQ, CLONE_VM, 0)) ||
            seccomp_rule_add(ctx, SCMP_ACT_ERRNO(EPERM), SCMP_SYS(clone), 1,
                             SCMP_A0(SCMP_CMP_MASKED_EQ, CLONE_FILES, 0))) fail("clone thread rule");
    }
    if (seccomp_load(ctx)) fail("seccomp_load");
    seccomp_release(ctx);
    if (ready_fd >= 0) {
        char ack;
        if (write(ready_fd, "READY\n", 6) != 6 || read(ack_fd, &ack, 1) != 1 || ack != '1') return 125;
        close(ready_fd);
        close(ack_fd);
    }
    execvp(argv[7], argv + 7);
    fail("execvp");
}
