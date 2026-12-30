// Host side of a module process: starts it, sends batches and decodes why it ended.
// Used by fe_pass (branch predictor and BTB) and by the isolated_replacement module.
#ifndef ISO_HOST_H
#define ISO_HOST_H

#include <errno.h>
#include <fcntl.h>
#include <grp.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include <string>

#include "protocol.h"

namespace iso
{
inline double now_seconds()
{
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return static_cast<double>(t.tv_sec) + 1e-9 * static_cast<double>(t.tv_nsec);
}

struct ChildSpec {
  std::string path;            // module process executable
  std::string stdout_path;     // its standard output
  std::string stderr_path;     // its standard error
  Setup setup{};
  double wall_seconds = 3600;  // deadline for the whole run of this process
  long cpu_seconds = 3600;     // RLIMIT_CPU
  long log_bytes = 1 << 20;    // RLIMIT_FSIZE
  long uid = -1, gid = -1;     // run as this user when started by root
};

class Child
{
public:
  Request* request = nullptr;
  Reply* reply = nullptr;
  pid_t pid = -1;
  bool ended = false;
  int status = 0;
  struct rusage usage {};
  uint64_t batches = 0;
  std::string failure;         // why the process failed, or empty
  bool infrastructure = false; // the failure is not the module's
  uint64_t capacity = 0;
  double deadline = 0;
  uint32_t seq = 1;
  uint32_t published_count = 0;
  uint64_t ready_heap = 0;
  bool unbounded = false;
  long cpu_limit = 0;
  std::string stderr_path;

  // Starts the process and waits for the module's construction.
  bool start(const ChildSpec& spec)
  {
    capacity = spec.setup.capacity;
    stderr_path = spec.stderr_path;
    int req_fd = memfd("iso-request", REQUEST_BYTES), rep_fd = memfd("iso-reply", REPLY_BYTES);
    if (req_fd < 0 || rep_fd < 0)
      return fail_infra(std::string("memfd: ") + strerror(errno));
    request = static_cast<Request*>(mmap(nullptr, REQUEST_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, req_fd, 0));
    reply = static_cast<Reply*>(mmap(nullptr, REPLY_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, rep_fd, 0));
    if (request == MAP_FAILED || reply == MAP_FAILED)
      return fail_infra(std::string("mmap: ") + strerror(errno));
    request->setup = spec.setup;
    request->setup.magic = PROTOCOL_MAGIC;
    request->setup.seed = static_cast<uint64_t>(now_seconds() * 1e9) ^ (static_cast<uint64_t>(getpid()) << 32) ^ reinterpret_cast<uintptr_t>(this);
    cpu_limit = spec.cpu_seconds;
    request->seq.store(1); // batch 1 is the construction; the module process then waits for batch 2
    int out_fd = open(spec.stdout_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    int err_fd = open(spec.stderr_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    int null_fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
    if (out_fd < 0 || err_fd < 0 || null_fd < 0)
      return fail_infra(std::string("cannot open the module process logs: ") + strerror(errno));
    if (spec.uid >= 0) {
      // The module process runs as another user; it writes its logs through these descriptors.
      (void)!fchown(out_fd, static_cast<uid_t>(spec.uid), static_cast<gid_t>(spec.gid));
      (void)!fchown(err_fd, static_cast<uid_t>(spec.uid), static_cast<gid_t>(spec.gid));
    }
    deadline = now_seconds() + spec.wall_seconds;
    pid_t host = getpid();
    pid = fork();
    if (pid < 0)
      return fail_infra(std::string("fork: ") + strerror(errno));
    if (pid == 0) {
      // fds 0-4 of the module process; the sources are first moved above them (a source may already
      // be one of 0-4, and dup2 onto the same number would keep its close-on-exec flag).
      int sources[5] = {null_fd, out_fd, err_fd, req_fd, rep_fd};
      int high[5];
      for (int i = 0; i < 5; i++)
        if ((high[i] = fcntl(sources[i], F_DUPFD_CLOEXEC, 100)) < 0)
          _exit(EXIT_EXEC);
      for (int i = 0; i < 5; i++)
        if (dup2(high[i], i) < 0 || fcntl(i, F_SETFD, 0) < 0)
          _exit(EXIT_EXEC);
      struct rlimit r;
      r.rlim_cur = r.rlim_max = static_cast<rlim_t>(spec.cpu_seconds);
      setrlimit(RLIMIT_CPU, &r);
      r.rlim_cur = r.rlim_max = 16;
      setrlimit(RLIMIT_NOFILE, &r);
      r.rlim_cur = r.rlim_max = static_cast<rlim_t>(spec.log_bytes);
      setrlimit(RLIMIT_FSIZE, &r);
      r.rlim_cur = r.rlim_max = static_cast<rlim_t>(1) << 30;
      setrlimit(RLIMIT_AS, &r);
      r.rlim_cur = r.rlim_max = 0;
      setrlimit(RLIMIT_CORE, &r);
      if (spec.gid >= 0 && (setgroups(0, nullptr) != 0 || setgid(static_cast<gid_t>(spec.gid)) != 0))
        _exit(EXIT_EXEC);
      if (spec.uid >= 0 && setuid(static_cast<uid_t>(spec.uid)) != 0)
        _exit(EXIT_EXEC);
      // The module process ends with its host (after the change of user, which clears this).
      if (prctl(PR_SET_PDEATHSIG, SIGKILL) != 0 || getppid() != host)
        _exit(EXIT_EXEC);
      char name[] = "module";
      char* args[] = {name, nullptr};
      char* env[] = {nullptr};
      execve(spec.path.c_str(), args, env);
      _exit(EXIT_EXEC);
    }
    close(req_fd);
    close(rep_fd);
    close(out_fd);
    close(err_fd);
    close(null_fd);
    if (!wait_reply(1))
      return false;
    if (reply->state != STATE_READY)
      return fail_module("module process ended during construction");
    if ((reply->heap > capacity && !spec.setup.unbounded) || reply->heap_after_construction != reply->heap)
      return fail_module("module process wrote to the host's memory");
    unbounded = spec.setup.unbounded != 0;
    ready_heap = reply->heap;
    request->count = 0;
    return true;
  }

  Message& append()
  {
    if (request->count >= MAX_BATCH) {
      // Callers flush before this; a full batch here is a host error.
      fprintf(stderr, "batch overflow\n");
      abort();
    }
    Message& m = request->msgs[request->count++];
    m = Message{};
    return m;
  }

  uint32_t count() const { return request->count; }

  // Publishes the batch without waiting.
  void publish()
  {
    published_count = request->count;
    request->seq.store(++seq, std::memory_order_seq_cst);
    if (reply->child_waiting.load(std::memory_order_seq_cst))
      futex(&request->seq, FUTEX_WAKE, 1, nullptr);
  }

  // Waits for the published batch; checks the reply and clears the consumed request.
  // On success the answers stay readable until clear_answers().
  bool wait()
  {
    if (!wait_reply(seq))
      return false;
    batches++;
    // The deadline is also checked when every batch is answered quickly.
    if ((batches & 1023) == 0 && now_seconds() > deadline) {
      kill_now();
      failure = "wall time limit";
      infrastructure = false;
      return false;
    }
    // Between construction and the end, the driver writes only seq, count and the answers; at the
    // end it also writes state DONE, the heap and the stack use. Anything else in the reply page
    // was written by the module.
    bool end = published_count && request->msgs[published_count - 1].kind == MSG_END;
    bool header = end ? (reply->state == STATE_DONE && reply->heap >= ready_heap && (reply->heap <= capacity || unbounded))
                      : (reply->state == STATE_READY && reply->heap == ready_heap && reply->stack_max == 0 && reply->setup_stack_max == 0);
    if (!header || reply->heap_after_construction != ready_heap || reply->count > MAX_ANSWERS || reply->reserved[0] || reply->reserved[1]
        || reply->child_waiting.load() > 1 || !answers_tail_clean(reply->count))
      return fail_module("module process wrote to the host's memory");
    // The module process may read only the batch it is handling: clear what it has consumed.
    memset(static_cast<void*>(request->msgs), 0, sizeof(Message) * published_count);
    request->count = 0;
    return true;
  }

  bool send()
  {
    publish();
    return wait();
  }

  void clear_answers(uint32_t n) { memset(static_cast<void*>(reply->answers), 0, sizeof(Answer) * n); }

  // Sends MSG_END and collects the final heap.
  bool finish()
  {
    append().kind = MSG_END;
    if (!send())
      return false;
    reap(true);
    return true;
  }

  void kill_now()
  {
    if (pid > 0 && !ended) {
      kill(pid, SIGKILL);
      reap(true);
    }
  }

  double cpu_seconds() const
  {
    return static_cast<double>(usage.ru_utime.tv_sec + usage.ru_stime.tv_sec) + 1e-6 * static_cast<double>(usage.ru_utime.tv_usec + usage.ru_stime.tv_usec);
  }
  long peak_rss_kb() const { return usage.ru_maxrss; }

private:
  static int memfd(const char* name, size_t size)
  {
    int fd = static_cast<int>(syscall(SYS_memfd_create, name, MFD_CLOEXEC));
    if (fd < 0 || ftruncate(fd, static_cast<off_t>(size)) != 0)
      return -1;
    return fd;
  }

  bool answers_tail_clean(uint32_t count) const
  {
    static_assert(sizeof(Reply) % 8 == 0 && REPLY_BYTES % 8 == 0);
    auto* p = reinterpret_cast<const uint64_t*>(reply->answers + count);
    auto* end = reinterpret_cast<const uint64_t*>(reinterpret_cast<const unsigned char*>(reply) + REPLY_BYTES);
    uint64_t any = 0;
    for (; p < end; ++p)
      any |= *p;
    return any == 0;
  }

  void reap(bool block)
  {
    if (ended || pid <= 0)
      return;
    pid_t r = wait4(pid, &status, block ? 0 : WNOHANG, &usage);
    if (r == pid)
      ended = true;
  }

  bool fail_infra(const std::string& why)
  {
    failure = why;
    infrastructure = true;
    kill_now();
    return false;
  }

  bool fail_module(const std::string& why)
  {
    failure = why;
    infrastructure = false;
    kill_now();
    return false;
  }

  // Why the process ended.
  bool fail_ended()
  {
    reap(true);
    bool before_module = reply->state < STATE_SETUP;
    std::string why;
    if (WIFSIGNALED(status)) {
      int sig = WTERMSIG(status);
      if (sig == SIGSYS)
        why = "forbidden system call";
      else if (sig == SIGXCPU || (sig == SIGKILL && cpu_seconds() >= static_cast<double>(cpu_limit) - 1.0))
        why = "CPU time limit";
      else if (sig == SIGKILL) {
        // Not the CPU limit: killed from outside (for example the memory limit of the machine).
        why = "module process killed by SIGKILL from outside";
        before_module = true;
      } else
        why = std::string("module process killed by signal ") + std::to_string(sig) + " (" + strsignal(sig) + ")";
    } else if (WIFEXITED(status)) {
      int code = WEXITSTATUS(status);
      switch (code) {
      case EXIT_BUDGET:
        why = "storage budget exceeded: heap allocation beyond the " + std::to_string(capacity) + " bytes left for this module";
        break;
      case EXIT_REALLOC:
        why = "module reallocated memory it did not allocate";
        break;
      case EXIT_ABORT:
        why = "module aborted (abort, failed assertion or uncaught exception)";
        break;
      case EXIT_SIM_STATE:
        why = "simulator state is not available to modules (the module used its parent beyond num_sets, num_ways, get_offset_bits and get_cpu_num)";
        break;
      case EXIT_ARENA:
        why = "module wrote heap memory past its allocations";
        break;
      case EXIT_STACK:
        why = "module stack overflow";
        break;
      case EXIT_SEGV:
        why = "module crashed (invalid memory access)";
        break;
      case EXIT_TSC:
        why = "module read the time-stamp counter or the clock";
        break;
      case EXIT_PROTOCOL:
        why = "module process rejected a message";
        break;
      case EXIT_SETUP:
        why = "module process could not set up its sandbox";
        break;
      case EXIT_EXEC: // before exec only; after the driver's setup it is the module's own exit
        why = before_module ? "module process could not be started" : "module process exited with status " + std::to_string(code);
        break;
      case EXIT_ALIGN:
        why = "module allocated memory with an unsupported alignment";
        break;
      case EXIT_SETUP_STACK:
        why = "module used the construction stack after its first group of calls (that stack is not counted storage)";
        break;
      default:
        why = "module process exited with status " + std::to_string(code);
      }
    } else {
      why = "module process ended";
    }
    failure = why;
    infrastructure = before_module;
    if (before_module)
      failure += " (" + stderr_tail() + ")";
    return false;
  }

  std::string stderr_tail() const
  {
    std::string text;
    if (FILE* f = fopen(stderr_path.c_str(), "r")) {
      char buf[400];
      fseek(f, 0, SEEK_END);
      long size = ftell(f);
      fseek(f, size > 399 ? size - 399 : 0, SEEK_SET);
      size_t n = fread(buf, 1, sizeof buf - 1, f);
      buf[n] = 0;
      text = buf;
      fclose(f);
    }
    for (auto& c : text)
      if (c == '\n' || static_cast<unsigned char>(c) < 0x20)
        c = ' ';
    return "module process stderr: " + text;
  }

  // Waits for the module process to finish batch `s`.
  bool wait_reply(uint32_t s)
  {
    for (int i = 0; i < SPINS; i++) {
      if (reply->seq.load(std::memory_order_acquire) == s)
        return true;
      __builtin_ia32_pause();
    }
    for (;;) {
      request->host_waiting.store(1, std::memory_order_seq_cst);
      uint32_t current = reply->seq.load(std::memory_order_seq_cst);
      if (current == s) {
        request->host_waiting.store(0, std::memory_order_relaxed);
        return true;
      }
      struct timespec t = {0, 50 * 1000 * 1000};
      futex(&reply->seq, FUTEX_WAIT, current, &t);
      request->host_waiting.store(0, std::memory_order_relaxed);
      if (reply->seq.load(std::memory_order_acquire) == s)
        return true;
      reap(false);
      if (ended)
        return fail_ended();
      if (now_seconds() > deadline) {
        kill_now();
        failure = "wall time limit";
        infrastructure = false;
        return false;
      }
    }
  }
};
} // namespace iso

#endif
