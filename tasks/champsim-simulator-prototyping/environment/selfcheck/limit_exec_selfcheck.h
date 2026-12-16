/* Compiled into the self-check's copy of the verifier's limit_exec.c (cc -include this file):
 * every limit of that file applies except RLIMIT_NPROC. The kernel counts RLIMIT_NPROC over all
 * processes and threads of a user ID; the verifier runs each build and invocation under its own
 * user ID, while check_submission.py runs under the user ID of the caller's other processes.
 * check_submission.py samples the process and thread count instead. */
#define _GNU_SOURCE
#include <sys/resource.h>

static int self_check_setrlimit(int resource, const struct rlimit *bounds) {
    if (resource == RLIMIT_NPROC) return 0;
    return setrlimit(resource, bounds);
}
#define setrlimit self_check_setrlimit
