#ifndef BTB_BASIC_BTB_INDIRECT_PREDICTOR_PACKED_H
#define BTB_BASIC_BTB_INDIRECT_PREDICTOR_PACKED_H
// [repack] develop btb/basic_btb/indirect_predictor.h with 48-bit target entries and a 12-bit history register.

#include <array>
#include <bitset>
#include <cstdint>
#include <utility>

#include "address.h"
#include "champsim.h"
#include "msl/bits.h"
#include "bitpack.h"

// [repack] std::array<champsim::address, N> stored as BITS-bit fields (exact for addresses < 2^BITS)
template <std::size_t N, unsigned BITS>
class packed_address_array
{
  std::array<uint64_t, bitpack::words_for(N * BITS)> words{};

public:
  struct ref {
    uint64_t* w;
    std::size_t bit;
    operator champsim::address() const { return champsim::address{bitpack::get(w, bit, BITS)}; }
    ref& operator=(champsim::address a)
    {
      bitpack::set(w, bit, BITS, a.to<uint64_t>());
      return *this;
    }
  };
  ref operator[](std::size_t i) { return {words.data(), i * BITS}; }
  constexpr std::size_t size() const { return N; }
};

// [repack] std::bitset<W> stored in a uint16_t (the operations indirect_predictor uses)
template <std::size_t W>
class small_bitset
{
  static_assert(W <= 16);
  uint16_t v = 0;

public:
  small_bitset& operator<<=(std::size_t s)
  {
    v = static_cast<uint16_t>((v << s) & ((1u << W) - 1));
    return *this;
  }
  void set(std::size_t pos, bool b) { v = static_cast<uint16_t>(b ? (v | (1u << pos)) : (v & ~(1u << pos))); }
  unsigned long long to_ullong() const { return v; }
};

struct indirect_predictor_packed { // [repack] was indirect_predictor
  static constexpr std::size_t size = 4096;
  packed_address_array<size, 48> predictor = {};                          // [repack] was std::array<champsim::address, size>
  small_bitset<champsim::msl::lg2(size)> conditional_history = {};         // [repack] was std::bitset<lg2(size)>

  std::pair<champsim::address, bool> prediction(champsim::address ip);
  void update_target(champsim::address ip, champsim::address branch_target);
  void update_direction(bool taken);
};

#endif
