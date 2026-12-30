// Predictor process of the isolated evaluator. fd 3 is the request area (mapped read-only)
// and fd 4 the reply area (protocol.h). Before any predictor code runs it maps both, closes
// every descriptor except 1 (discarded output) and 2 (diagnostics), and installs a system call
// filter that allows only writing fds 1 and 2, futex and exiting; any other system call ends
// the process (SIGSYS). Predictor code runs on the stack of stack.h, cleared after each batch.
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <unistd.h>

#include "protocol.h"
#include "stack.h"

extern "C" {
void *bp_create();
int bp_predict(void *, unsigned long long);
void bp_update(void *, unsigned long long, int, int, int, unsigned long long);
void bp_track(void *, unsigned long long, int, int, unsigned long long);
extern int bp_in_predictor;
extern size_t bp_heap_used;
}

static void die(const char *message) {
  ssize_t ignored = write(2, message, strlen(message));
  (void)ignored;
  _exit(90);
}

static void install_filter() {
#define LOAD_NR BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr))
#define ALLOW(nr) BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, nr, 0, 1), BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW)
#define ALLOW_FD(nr, fd)                                                              \
  BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, nr, 0, 3),                                      \
      BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, args[0])),     \
      BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, fd, 0, 1), BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW)
  struct sock_filter filter[] = {
      BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, arch)),
      BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, AUDIT_ARCH_X86_64, 1, 0),
      BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS),
      LOAD_NR, ALLOW_FD(__NR_write, 1),
      LOAD_NR, ALLOW_FD(__NR_write, 2),
      LOAD_NR, ALLOW(__NR_futex), ALLOW(__NR_exit_group), ALLOW(__NR_exit),
      BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS),
  };
#undef LOAD_NR
#undef ALLOW
#undef ALLOW_FD
  struct sock_fprog program = {(unsigned short)(sizeof filter / sizeof filter[0]), filter};
  if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) die("no_new_privs failed\n");
  if (syscall(__NR_seccomp, SECCOMP_SET_MODE_FILTER, 0, &program) != 0) die("seccomp failed\n");
}

static const Request *request;
static Reply *reply;

// Waits until the evaluator publishes a batch after `last`.
static uint32_t wait_batch(uint32_t last) {
  Request *r = const_cast<Request *>(request);  // read-only mapping; only loads and futex waits
  for (int i = 0; i < SPINS; i++) {
    uint32_t seq = r->seq.load(std::memory_order_acquire);
    if (seq != last) return seq;
    __builtin_ia32_pause();
  }
  for (;;) {
    reply->child_waiting.store(1, std::memory_order_seq_cst);
    uint32_t seq = r->seq.load(std::memory_order_seq_cst);
    if (seq != last) {
      reply->child_waiting.store(0, std::memory_order_relaxed);
      return seq;
    }
    bp_futex(&r->seq, FUTEX_WAIT, last, nullptr);
    reply->child_waiting.store(0, std::memory_order_relaxed);
    seq = r->seq.load(std::memory_order_acquire);
    if (seq != last) return seq;
  }
}

static void publish(uint32_t seq) {
  reply->seq.store(seq, std::memory_order_seq_cst);
  if (request->evaluator_waiting.load(std::memory_order_seq_cst))
    bp_futex(&reply->seq, FUTEX_WAKE, 1, nullptr);
}

static void *predictor;

static void construct(void *) { predictor = bp_create(); }

// Handles the messages of the current batch up to MSG_END; *arg is set to 1 at MSG_END.
static void run_batch(void *arg) {
  uint32_t count = request->count;
  if (count > MAX_BATCH) _exit(92);
  for (uint32_t i = 0; i < count; i++) {
    const Message &m = request->msgs[i];
    switch (m.kind) {
      case MSG_PREDICT:
        reply->answer = (uint32_t)bp_predict(predictor, m.pc);
        break;
      case MSG_UPDATE:
        bp_update(predictor, m.pc, m.op, m.taken, m.predicted, m.target);
        break;
      case MSG_TRACK:
        bp_track(predictor, m.pc, m.op, m.taken, m.target);
        break;
      case MSG_END:
        *(int *)arg = 1;
        return;
      default:
        _exit(92);
    }
  }
}

int main() {
  void *req = mmap(nullptr, REQUEST_BYTES, PROT_READ, MAP_SHARED, 3, 0);
  void *rep = mmap(nullptr, REPLY_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, 4, 0);
  if (req == MAP_FAILED || rep == MAP_FAILED) die("cannot map the evaluator's memory\n");
  request = (const Request *)req;
  reply = (Reply *)rep;
  if (!bp_stack_init()) die("cannot protect the predictor stack\n");
  // Only fds 1 and 2 stay open; stdio output is unbuffered so it allocates nothing.
  for (int fd = 0; fd < 1024; fd++)
    if (fd != 1 && fd != 2) close(fd);
  setvbuf(stdout, nullptr, _IONBF, 0);
  setvbuf(stderr, nullptr, _IONBF, 0);
  struct rlimit zero = {0, 0};
  setrlimit(RLIMIT_CORE, &zero);
  signal(SIGXFSZ, SIG_IGN);  // diagnostics beyond the file size limit are dropped
  install_filter();

  bp_in_predictor = 1;
  bp_stack_call(construct, nullptr);
  bp_stack_clear();
  reply->heap = bp_heap_used;
  reply->state = STATE_READY;
  publish(1);

  uint32_t last = 1;
  for (;;) {
    last = wait_batch(last);
    int end = 0;
    bp_stack_call(run_batch, &end);
    bp_stack_clear();
    if (end) {
      reply->heap = bp_heap_used;
      reply->state = STATE_DONE;
      publish(last);
      _exit(0);
    }
    publish(last);
  }
}
