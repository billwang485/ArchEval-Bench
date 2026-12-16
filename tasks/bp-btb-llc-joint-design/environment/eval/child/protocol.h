// Shared memory between a host (fe_pass for the branch predictor and the BTB, the
// isolated_replacement module inside the simulator for the replacement policy) and a module
// process (child_bp, child_btb, child_repl). The host writes a batch of messages to the request
// area, which the module process maps read-only; the module process writes only the reply area.
// Either side waits by spinning briefly and then sleeping on a futex.
//
// A batch ends with the one request that needs an answer (a prediction of a branch instruction,
// or find_victim), so the module process never sees anything that develop calls after that point.
#ifndef ISO_PROTOCOL_H
#define ISO_PROTOCOL_H

#include <linux/futex.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <atomic>

namespace iso
{
enum : uint32_t { KIND_BP = 1, KIND_BTB = 2, KIND_REPL = 3 };
enum : uint32_t { SETUP_MAGIC = 0x4d4f4433 };

enum : uint8_t {
  MSG_INIT = 1,           // initialize_branch_predictor / initialize_btb / initialize_replacement
  MSG_END = 2,            // end of the run: the module process reports its heap and exits
  MSG_BTB_PREDICT = 10,   // btb_prediction(ip = a, branch_type = type)
  MSG_BTB_UPDATE = 11,    // update_btb(ip = a, branch_target = b, taken = flag, branch_type = type)
  MSG_BP_PREDICT = 20,    // predict_branch(ip = a, predicted_target = b, always_taken = flag, branch_type = type)
  MSG_BP_RESULT = 21,     // last_branch_result(ip = a, branch_target = b, taken = flag, branch_type = type)
  MSG_REPL_UPDATE = 30,   // update_replacement_state(cpu, set, way, full_addr = a, ip = b, victim_addr = c, type, hit = flag)
  MSG_REPL_FILL = 31,     // replacement_cache_fill(cpu, set, way, full_addr = a, ip = b, victim_addr = c, type)
  MSG_REPL_VICTIM = 32,   // find_victim(cpu, instr_id = d, set, current_set = Request::blocks, ip = b, full_addr = a, type)
  MSG_REPL_FINAL = 33,    // replacement_final_stats()
};

struct Message {
  uint8_t kind, type, flag, reserved;
  uint32_t cpu;
  int64_t set, way;
  uint64_t a, b, c, d;
};

// One champsim::cache_block, field by field (the module process rebuilds the block from it).
struct Block {
  uint8_t valid, prefetch, dirty, reserved[5];
  uint64_t address, v_address, data;
  uint32_t pf_metadata, reserved2;
};

constexpr uint32_t MAX_BATCH = 4096;   // messages in one batch
constexpr uint32_t MAX_ANSWERS = 248;  // BTB answers in one batch (they fit the reply page)
constexpr uint32_t MAX_WAYS = 64;

// Written by the host before the module process starts; read once by the driver.
struct Setup {
  uint32_t magic, kind;
  uint64_t capacity;        // arena bytes the module may allocate
  uint64_t num_sets, num_ways, offset_bits, cpu;
  uint32_t measure_stack;   // 1: report the deepest stack use (fills the stack with a pattern)
  uint32_t unbounded;       // 1 (tests without the budget): no capacity (arena.h)
  uint32_t accounting;      // ACCOUNT_CUMULATIVE or ACCOUNT_PEAK_LIVE (arena.h; limits.py chooses)
  uint32_t reserved;
  uint64_t seed;            // when the arena is checked (a sequence the module cannot know in advance)
  uint64_t clock_period_ps; // the parent's clock period (operable::clock_period of the stub parent)
};
enum : uint32_t { ACCOUNT_CUMULATIVE = 0, ACCOUNT_PEAK_LIVE = 1 };

struct Request {  // written by the host
  Setup setup;
  std::atomic<uint32_t> seq;           // number of the batch in msgs
  std::atomic<uint32_t> host_waiting;  // 1 while the host sleeps on Reply::seq
  uint32_t count;
  uint32_t reserved;
  Message msgs[MAX_BATCH];
  Block blocks[MAX_WAYS];              // current_set of the batch's MSG_REPL_VICTIM
};

enum : uint32_t { STATE_RUNNING = 0, STATE_SETUP = 1, STATE_READY = 2, STATE_DONE = 3 };

struct Answer {
  uint64_t value;  // BTB: target; replacement: victim way
  uint8_t flag;    // BTB: always_taken; BP: prediction
  uint8_t reserved[7];
};

constexpr size_t REPLY_BYTES = 4096;

struct Reply {  // written by the module process; the host zeroes the answers after each batch
  std::atomic<uint32_t> seq;            // number of the last batch handled
  std::atomic<uint32_t> child_waiting;  // 1 while the module process sleeps on Request::seq
  uint32_t state;
  uint32_t count;                       // answers written for this batch
  uint64_t heap;                        // arena bytes used, written by the driver at READY and DONE
  uint64_t heap_after_construction;
  uint64_t stack_max;                   // deepest use of the call stack (measure_stack only)
  uint64_t setup_stack_max;             // deepest use of the setup stack (measure_stack only)
  uint64_t reserved[2];
  Answer answers[MAX_ANSWERS];
};
static_assert(sizeof(Reply) <= REPLY_BYTES, "reply must fit one page");

constexpr size_t REQUEST_BYTES = (sizeof(Request) + 4095) & ~static_cast<size_t>(4095);
// Setup::magic: a module process built against another version of this file refuses to start.
constexpr uint32_t PROTOCOL_MAGIC = SETUP_MAGIC ^ static_cast<uint32_t>(sizeof(Request) << 8) ^ static_cast<uint32_t>(sizeof(Reply) << 20);
constexpr int SPINS = 1 << 14;

static inline long futex(std::atomic<uint32_t>* word, int op, uint32_t value, const struct timespec* timeout)
{
  return syscall(SYS_futex, reinterpret_cast<uint32_t*>(word), op, value, timeout, nullptr, 0);
}

// Exit statuses of a module process. Before STATE_SETUP only the driver has run; after it, the
// module's own code can also end the process with any status.
enum : int {
  EXIT_BUDGET = 86,       // heap allocation beyond the arena capacity
  EXIT_REALLOC = 87,      // realloc of memory the module did not allocate
  EXIT_ABORT = 88,        // abort(), a failed assert or std::terminate
  EXIT_SIM_STATE = 89,    // the stub parent was asked for simulator state
  EXIT_SETUP = 90,        // the driver could not set up the process
  EXIT_ARENA = 91,        // a byte of the arena beyond the allocations was written
  EXIT_PROTOCOL = 92,     // a malformed message
  EXIT_STACK = 93,        // stack overflow (guard page)
  EXIT_SEGV = 94,         // invalid memory access
  EXIT_EXEC = 95,         // the module process could not be started
  EXIT_TSC = 96,          // time-stamp counter or clock read
  EXIT_ALIGN = 97,        // an allocation with an unsupported alignment
  EXIT_SETUP_STACK = 98,  // the construction stack used after construction (it is not counted storage)
};
} // namespace iso

#endif
