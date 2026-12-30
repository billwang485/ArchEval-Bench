#ifndef JOINT_BITPACK_H
#define JOINT_BITPACK_H
// Storage-format helpers for the repacked baselines: fields of arbitrary width packed back to back in uint64_t words.
// Only the representation changes; every value read back equals the value written (fields are wide enough for
// every value the algorithm stores; writes that would not fit are counted in bitpack::overflows, which must stay 0).
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>

namespace bitpack
{
inline uint64_t overflows = 0; // values that did not fit their field (would change behaviour; reported, must be 0)

inline uint64_t get(const uint64_t* w, std::size_t bit, unsigned width)
{
  if (width == 0)
    return 0;
  std::size_t i = bit >> 6;
  unsigned o = bit & 63;
  uint64_t v = w[i] >> o;
  if (o + width > 64)
    v |= w[i + 1] << (64 - o);
  return width == 64 ? v : (v & ((uint64_t{1} << width) - 1));
}

inline void set(uint64_t* w, std::size_t bit, unsigned width, uint64_t v)
{
  if (width == 0) {
    overflows += (v != 0);
    return;
  }
  const uint64_t mask = width == 64 ? ~uint64_t{0} : ((uint64_t{1} << width) - 1);
  overflows += ((v & ~mask) != 0);
  v &= mask;
  std::size_t i = bit >> 6;
  unsigned o = bit & 63;
  w[i] = (w[i] & ~(mask << o)) | (v << o);
  if (o + width > 64) {
    unsigned lo = 64 - o;
    w[i + 1] = (w[i + 1] & ~(mask >> lo)) | (v >> lo);
  }
}

constexpr std::size_t words_for(std::size_t bits) { return (bits + 63) / 64; }

// Proxy for one field: behaves like an integer lvalue of type T (signed fields are stored two's complement in `width` bits).
template <typename T>
struct field {
  uint64_t* w;
  std::size_t bit;
  unsigned width;

  T load() const
  {
    uint64_t v = get(w, bit, width);
    if constexpr (std::is_signed_v<T>) {
      if (width > 0 && width < 64 && (v >> (width - 1)) & 1)
        v |= ~((uint64_t{1} << width) - 1);
    }
    return static_cast<T>(v);
  }
  void store(T v)
  {
    uint64_t u = static_cast<uint64_t>(v);
    if constexpr (std::is_signed_v<T>) {
      // a signed value fits if sign-extending its low `width` bits gives it back
      const uint64_t mask = width >= 64 ? ~uint64_t{0} : ((uint64_t{1} << width) - 1);
      uint64_t low = u & mask;
      uint64_t back = (width > 0 && width < 64 && ((low >> (width - 1)) & 1)) ? (low | ~mask) : low;
      overflows += (back != u);
      set(w, bit, width, low);
    } else {
      set(w, bit, width, u);
    }
  }
  operator T() const { return load(); }
  field& operator=(T v)
  {
    store(v);
    return *this;
  }
  field& operator=(const field& o)
  {
    store(o.load());
    return *this;
  }
  T operator++(int)
  {
    T old = load();
    store(static_cast<T>(old + 1));
    return old;
  }
  T operator--(int)
  {
    T old = load();
    store(static_cast<T>(old - 1));
    return old;
  }
  field& operator++()
  {
    store(static_cast<T>(load() + 1));
    return *this;
  }
  field& operator--()
  {
    store(static_cast<T>(load() - 1));
    return *this;
  }
  field& operator>>=(int s)
  {
    store(static_cast<T>(load() >> s));
    return *this;
  }
};

// Fixed array of `count` unsigned fields of `width` bits, heap-allocated once.
struct array {
  std::unique_ptr<uint64_t[]> w;
  std::size_t count = 0;
  unsigned width = 0;
  array() = default;
  array(std::size_t n, unsigned bits) : w(new uint64_t[words_for(n * bits)]()), count(n), width(bits) {}
  uint64_t get_at(std::size_t i) const { return get(w.get(), i * width, width); }
  void set_at(std::size_t i, uint64_t v) { set(w.get(), i * width, width, v); }
};
} // namespace bitpack

#endif
