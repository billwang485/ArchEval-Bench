#ifndef BTB_BASIC_BTB_DIRECT_PREDICTOR_PACKED_H
#define BTB_BASIC_BTB_DIRECT_PREDICTOR_PACKED_H
// [repack] develop btb/basic_btb/direct_predictor.h with the table stored in lru_table_packed (92 bits per way).

#include <cstdint>
#include <optional>

#include "address.h"
#include "champsim.h"
#include "msl/lru_table.h"
#include "lru_table_packed.h"

struct direct_predictor_packed { // [repack] was direct_predictor
  enum class branch_info {
    INDIRECT,
    RETURN,
    ALWAYS_TAKEN,
    CONDITIONAL,
  };

  static constexpr std::size_t sets = 1024;
  static constexpr std::size_t ways = 8;

  struct btb_entry_t {
    champsim::address ip_tag{};
    champsim::address target{};
    branch_info type = branch_info::ALWAYS_TAKEN;

    auto index() const
    {
      using namespace champsim::data::data_literals;
      return ip_tag.slice_upper<2_b>();
    }
    auto tag() const
    {
      using namespace champsim::data::data_literals;
      return ip_tag.slice_upper<2_b>();
    }
  };

  // [repack] element fields as stored: tag 38 | type 2 | target 48. The tag holds ip bits [49:12]: the set index is
  // ip bits [11:2] and develop's tag() (ip >> 2) never looks at ip bits [1:0]. Exact for ip < 2^50, target < 2^48;
  // anything wider is counted in bitpack::overflows (reported; 0 on all runs).
  struct codec {
    static constexpr unsigned TAG_BITS = 38, TYPE_BITS = 2, TARGET_BITS = 48;
    static constexpr unsigned payload_bits = TAG_BITS + TYPE_BITS + TARGET_BITS;
    static void encode(uint64_t* w, std::size_t bit, const btb_entry_t& e, long /*set*/)
    {
      bitpack::set(w, bit, TAG_BITS, e.ip_tag.to<uint64_t>() >> 12);
      bitpack::set(w, bit + TAG_BITS, TYPE_BITS, static_cast<uint64_t>(e.type));
      bitpack::set(w, bit + TAG_BITS + TYPE_BITS, TARGET_BITS, e.target.to<uint64_t>());
    }
    static btb_entry_t decode(const uint64_t* w, std::size_t bit, long set)
    {
      uint64_t ip = (bitpack::get(w, bit, TAG_BITS) << 12) | (static_cast<uint64_t>(set) << 2);
      return {champsim::address{ip}, champsim::address{bitpack::get(w, bit + TAG_BITS + TYPE_BITS, TARGET_BITS)},
              static_cast<branch_info>(bitpack::get(w, bit + TAG_BITS, TYPE_BITS))};
    }
  };
  champsim::msl::lru_table_packed<btb_entry_t, codec, sets, ways> BTB{}; // [repack] was lru_table<btb_entry_t> BTB{sets, ways}
  std::optional<btb_entry_t> check_hit(champsim::address ip);
  void update(champsim::address ip, champsim::address branch_target, uint8_t branch_type);
};

#endif
