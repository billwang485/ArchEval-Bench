// develop's simulator-wide globals (main.cc), with the values of the one-core configuration, for
// module processes, where modules may read them (champsim.h declares them).
#include <cstddef>

std::size_t NUM_CPUS = 1;
unsigned BLOCK_SIZE = 64;
unsigned PAGE_SIZE = 4096;
unsigned LOG2_BLOCK_SIZE = 6;
unsigned LOG2_PAGE_SIZE = 12;
