// The module's stacks. The module's construction and the first batch of calls (which begins with
// initialize_*) run on the setup stack (8 MiB, the size of a default main-thread stack); every later
// batch runs on the call stack (32 KiB). Each has an inaccessible page below it, and each is cleared
// after use: the setup stack once, after the first batch; the call stack after every batch, so
// nothing left on it outlives the batch. With measure_stack, the stacks are filled with a pattern
// instead of zeros, and the deepest byte that differs from the pattern gives the stack use.
#ifndef ISO_STACK_H
#define ISO_STACK_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>

#ifndef MODULE_STACK_BYTES
#define MODULE_STACK_BYTES (32 << 10)
#endif
#ifndef SETUP_STACK_BYTES
#define SETUP_STACK_BYTES (8 << 20)
#endif

namespace iso
{
namespace
{
constexpr size_t STACK_BYTES = MODULE_STACK_BYTES;
constexpr size_t SETUP_BYTES = SETUP_STACK_BYTES;
constexpr unsigned char STACK_PATTERN = 0xa5;

struct Stack {
  unsigned char* memory; // guard page, then the stack
  size_t bytes;
  size_t max_use = 0;
  unsigned char* guard() const { return memory; }
  unsigned char* base() const { return memory + 4096; }
  unsigned char* top() const { return memory + 4096 + bytes; }
};

alignas(4096) static unsigned char call_stack_memory[4096 + STACK_BYTES];
alignas(4096) static unsigned char setup_stack_memory[4096 + SETUP_BYTES];
static Stack call_stack{call_stack_memory, STACK_BYTES};
static Stack setup_stack{setup_stack_memory, SETUP_BYTES};
static bool stack_measure = false;
} // namespace
} // namespace iso

// iso_on_stack(arg, fn, top): calls fn(arg) with the stack pointer at `top`. The caller's stack
// pointer is kept in rbx, which the callee preserves.
extern "C" void iso_on_stack(void* arg, void (*fn)(void*), void* top);
asm(R"(
    .text
    .p2align 4
    .type iso_on_stack, @function
iso_on_stack:
    pushq %rbp
    pushq %rbx
    movq %rsp, %rbx
    movq %rdx, %rsp
    xorl %ebp, %ebp
    call *%rsi
    movq %rbx, %rsp
    popq %rbx
    popq %rbp
    ret
    .size iso_on_stack, .-iso_on_stack
)");

namespace iso
{
namespace
{
// Makes the pages below the stacks inaccessible and fills them; call before any module code runs.
// (The setup stack is filled lazily: its untouched pages read as zeros.)
inline bool stack_init(bool measure)
{
  stack_measure = measure;
  memset(call_stack.base(), measure ? STACK_PATTERN : 0, call_stack.bytes);
  if (measure)
    memset(setup_stack.base(), STACK_PATTERN, setup_stack.bytes);
  return mprotect(call_stack.guard(), 4096, PROT_NONE) == 0 && mprotect(setup_stack.guard(), 4096, PROT_NONE) == 0;
}

inline void stack_call(Stack& s, void (*fn)(void*), void* arg) { iso_on_stack(arg, fn, s.top()); }

// The offset of the deepest byte that differs from `fill` (bytes from the bottom of the stack).
inline size_t lowest_used(const Stack& s, unsigned char fill)
{
  const uint64_t pattern = 0x0101010101010101ULL * fill;
  size_t i = 0;
  while (i + 8 <= s.bytes) {
    uint64_t w;
    memcpy(&w, s.base() + i, 8);
    if (w != pattern)
      break;
    i += 8;
  }
  while (i < s.bytes && s.base()[i] == fill)
    ++i;
  return i;
}

// Clears what was used of the stack (all of it below the deepest byte written).
inline void stack_clear(Stack& s)
{
  unsigned char fill = stack_measure ? STACK_PATTERN : 0;
  size_t low = (stack_measure || &s == &setup_stack) ? lowest_used(s, fill) : 0;
  if (stack_measure && s.bytes - low > s.max_use)
    s.max_use = s.bytes - low;
  memset(s.base() + low, fill, s.bytes - low);
  asm volatile("" ::: "memory");
}
} // namespace
} // namespace iso

#endif
