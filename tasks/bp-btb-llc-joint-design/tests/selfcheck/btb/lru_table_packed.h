#ifndef MSL_LRU_TABLE_PACKED_H
#define MSL_LRU_TABLE_PACKED_H
// [repack] Storage format for develop's champsim::msl::lru_table (inc/msl/lru_table.h). Same interface and same
// replacement decisions; only the representation of a way changes. develop keeps, per way, a 64-bit last_used
// timestamp and the whole element. Here a way is packed into ENTRY_BITS bits:
//   valid (1) | LRU rank (log2 ways; 0 = most recently used) | payload (Codec::payload_bits, element fields)
// check_hit/fill decode one set into develop's block_t layout, run develop's selection code on it unchanged
// (find_if + match_func, minmax_element + match_and_check, copied below), then encode the set again.
// Among valid ways the rank order equals develop's timestamp order, which is all match_and_check compares;
// develop treats last_used == 0 as invalid, here the valid bit does.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "bitpack.h"
#include "msl/bits.h"
#include "msl/lru_table.h"
#include "util/type_traits.h"

namespace champsim::msl
{
template <typename T, typename Codec, std::size_t SETS, std::size_t WAYS>
class lru_table_packed
{
public:
  using value_type = T;

private:
  struct block_t {
    uint64_t last_used = 0;
    value_type data;
  };
  using diff_type = long;

  detail::table_indexer<T> set_projection;
  detail::table_tagger<T> tag_projection;

  static constexpr diff_type NUM_SET = static_cast<diff_type>(SETS);
  static constexpr diff_type NUM_WAY = static_cast<diff_type>(WAYS);
  static constexpr unsigned RANK_BITS = champsim::msl::lg2(WAYS);
  static constexpr unsigned ENTRY_BITS = 1 + RANK_BITS + Codec::payload_bits;
  static_assert((SETS & (SETS - 1)) == 0, "Sets is not a power of 2");
  std::array<uint64_t, bitpack::words_for(SETS * WAYS * ENTRY_BITS)> words{};

  diff_type set_index(const value_type& elem) const
  {
    diff_type set_idx;
    if constexpr (champsim::is_specialization_v<std::invoke_result_t<detail::table_indexer<T>, decltype(elem)>, champsim::address_slice>) {
      set_idx = set_projection(elem).template to<decltype(set_idx)>();
    } else {
      set_idx = static_cast<diff_type>(set_projection(elem));
    }
    if (set_idx < 0)
      throw std::range_error{"Set projection produced negative set index: " + std::to_string(set_idx)};
    return set_idx % NUM_SET;
  }

  void decode(diff_type set, block_t* b) const
  {
    for (diff_type way = 0; way < NUM_WAY; ++way) {
      const std::size_t base = static_cast<std::size_t>(set * NUM_WAY + way) * ENTRY_BITS;
      const bool valid = bitpack::get(words.data(), base, 1);
      const uint64_t rank = bitpack::get(words.data(), base + 1, RANK_BITS);
      b[way].last_used = valid ? static_cast<uint64_t>(NUM_WAY) - rank : 0; // newer way -> larger value, like develop
      b[way].data = valid ? Codec::decode(words.data(), base + 1 + RANK_BITS, set) : value_type{};
    }
  }

  void encode(diff_type set, const block_t* b)
  {
    for (diff_type way = 0; way < NUM_WAY; ++way) {
      const std::size_t base = static_cast<std::size_t>(set * NUM_WAY + way) * ENTRY_BITS;
      const bool valid = b[way].last_used > 0;
      uint64_t rank = 0;
      for (diff_type o = 0; o < NUM_WAY; ++o)
        rank += (b[o].last_used > b[way].last_used);
      bitpack::set(words.data(), base, 1, valid);
      bitpack::set(words.data(), base + 1, RANK_BITS, valid ? rank : 0);
      if (valid)
        Codec::encode(words.data(), base + 1 + RANK_BITS, b[way].data, set);
    }
  }

  // ---- develop's selection code (inc/msl/lru_table.h:122-140), unchanged ----
  auto match_func(const value_type& elem)
  {
    return [tag = tag_projection(elem), proj = this->tag_projection](const block_t& x) {
      return x.last_used > 0 && proj(x.data) == tag;
    };
  }

  template <typename U>
  auto match_and_check(U tag)
  {
    return [tag, proj = this->tag_projection](const auto& x, const auto& y) {
      auto x_valid = x.last_used > 0;
      auto y_valid = y.last_used > 0;
      auto x_match = proj(x.data) == tag;
      auto y_match = proj(y.data) == tag;
      auto cmp_lru = x.last_used < y.last_used;
      return !x_valid || (y_valid && ((!x_match && y_match) || ((x_match == y_match) && cmp_lru)));
    };
  }

public:
  // develop inc/msl/lru_table.h:152-163; "++access_count" = newer than every way of the set
  std::optional<value_type> check_hit(const value_type& elem)
  {
    const diff_type set = set_index(elem);
    block_t blk[WAYS];
    decode(set, blk);
    auto set_begin = std::begin(blk), set_end = std::end(blk);
    auto hit = std::find_if(set_begin, set_end, match_func(elem));

    if (hit == set_end) {
      return std::nullopt;
    }

    hit->last_used = static_cast<uint64_t>(NUM_WAY) + 1;
    encode(set, blk);
    return hit->data;
  }

  // develop inc/msl/lru_table.h:173-186
  void fill(const value_type& elem)
  {
    auto tag = tag_projection(elem);
    const diff_type set = set_index(elem);
    block_t blk[WAYS];
    decode(set, blk);
    auto set_begin = std::begin(blk), set_end = std::end(blk);
    if (set_begin != set_end) {
      auto [miss, hit] = std::minmax_element(set_begin, set_end, match_and_check(tag));

      if (tag_projection(hit->data) == tag) {
        *hit = {static_cast<uint64_t>(NUM_WAY) + 1, elem};
      } else {
        *miss = {static_cast<uint64_t>(NUM_WAY) + 1, elem};
      }
    }
    encode(set, blk);
  }
};
} // namespace champsim::msl

#endif
