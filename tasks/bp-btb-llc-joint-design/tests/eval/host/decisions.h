// Decision file: for each branch instruction (ooo_model_instr::is_branch) of the instruction
// stream that fe_pass drove, the BTB's answer (target, always_taken) and the branch predictor's
// prediction, which the isolated_btb and isolated_bp modules give back to the simulator.
//
// Layout: a Header, then records.
//   branch record:  byte0 = prediction | always_taken << 1 | mode << 2 | min(gap, 15) << 4
//                   byte1 = low 8 bits of the instruction's ip
//                   [varint gap - 15]               when gap >= 15
//                   [varint zigzag(target - ip)]    when mode == MODE_NEW
//     gap = number of instructions since the previous branch instruction (index difference - 1);
//     mode: MODE_ZERO target 0; MODE_SAME the target last recorded for the ip's slot of a
//     65536-entry table; MODE_NEW a new target (which then fills the slot).
//   control record: byte0 = MODE_CONTROL << 2 | kind << 4, then 8 bytes:
//     CHECK  the running hash of (index, ip, type, target, taken) of every branch so far
//     END    the number of branch records, then 8 more bytes: the final hash
// Every CHECK_EVERY branch records a CHECK record follows, which the reader compares with the
// hash of the branches the simulator actually resolved (update_btb).
#ifndef ISO_DECISIONS_H
#define ISO_DECISIONS_H

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <memory>
#include <string>
#include <vector>

namespace iso
{
constexpr char DECISIONS_MAGIC[8] = {'I', 'S', 'O', 'D', 'E', 'C', '1', '\n'};
constexpr uint64_t CHECK_EVERY = 1 << 20;
enum : uint8_t { MODE_ZERO = 0, MODE_SAME = 1, MODE_NEW = 2, MODE_CONTROL = 3 };
enum : uint8_t { CONTROL_CHECK = 0, CONTROL_END = 1 };

struct DecisionsHeader {
  char magic[8];
  uint64_t warmup, simulation, slack, instructions; // instructions = warmup + simulation + slack
};

struct Decision {
  uint64_t index = 0;   // instruction index (0 = first instruction of the trace)
  uint64_t target = 0;  // BTB target
  bool always_taken = false;
  bool prediction = false;
  uint8_t ip_low = 0;
};

inline uint64_t mix(uint64_t h, uint64_t v)
{
  h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
  h *= 0xff51afd7ed558ccdULL;
  return h ^ (h >> 33);
}

inline uint64_t branch_hash(uint64_t h, uint64_t index, uint64_t ip, uint8_t type, uint64_t target, bool taken)
{
  h = mix(h, index);
  h = mix(h, ip);
  h = mix(h, (static_cast<uint64_t>(type) << 1) | (taken ? 1 : 0));
  return mix(h, target);
}

inline uint32_t slot_of(uint64_t ip) { return static_cast<uint32_t>((ip ^ (ip >> 16) ^ (ip >> 32) ^ (ip >> 48)) & 0xffff); }

class DecisionWriter
{
  FILE* file = nullptr;
  std::vector<uint64_t> table = std::vector<uint64_t>(1 << 16, 0);
  std::vector<unsigned char> buffer;
  uint64_t last_index = UINT64_MAX; // index of the previous branch; UINT64_MAX before the first
  uint64_t count = 0;
  uint64_t hash = 0;

  void byte(unsigned char b) { buffer.push_back(b); }
  void varint(uint64_t v)
  {
    while (v >= 0x80) {
      byte(static_cast<unsigned char>(v | 0x80));
      v >>= 7;
    }
    byte(static_cast<unsigned char>(v));
  }
  void u64(uint64_t v)
  {
    for (int i = 0; i < 8; i++)
      byte(static_cast<unsigned char>(v >> (8 * i)));
  }
  bool flush()
  {
    if (!buffer.empty() && fwrite(buffer.data(), 1, buffer.size(), file) != buffer.size())
      return false;
    buffer.clear();
    return true;
  }

public:
  uint64_t bytes = 0;

  bool open(const std::string& path, const DecisionsHeader& header)
  {
    file = fopen(path.c_str(), "wb");
    if (!file)
      return false;
    buffer.reserve(1 << 20);
    DecisionsHeader h = header;
    memcpy(h.magic, DECISIONS_MAGIC, 8);
    bytes += sizeof h;
    return fwrite(&h, sizeof h, 1, file) == 1;
  }

  // One branch instruction; type, branch_target and taken are the trace's (for the check hash).
  bool add(uint64_t index, uint64_t ip, uint8_t type, uint64_t branch_target, bool taken, uint64_t btb_target, bool always_taken, bool prediction)
  {
    uint64_t gap = last_index == UINT64_MAX ? index : index - last_index - 1;
    last_index = index;
    uint8_t mode;
    uint32_t slot = slot_of(ip);
    if (btb_target == 0)
      mode = MODE_ZERO;
    else if (table[slot] == btb_target)
      mode = MODE_SAME;
    else {
      mode = MODE_NEW;
      table[slot] = btb_target;
    }
    byte(static_cast<unsigned char>((prediction ? 1 : 0) | (always_taken ? 2 : 0) | (mode << 2) | ((gap < 15 ? gap : 15) << 4)));
    byte(static_cast<unsigned char>(ip & 0xff));
    if (gap >= 15)
      varint(gap - 15);
    if (mode == MODE_NEW) {
      int64_t delta = static_cast<int64_t>(btb_target - ip);
      varint((static_cast<uint64_t>(delta) << 1) ^ static_cast<uint64_t>(delta >> 63));
    }
    hash = branch_hash(hash, index, ip, type, branch_target, taken);
    if (++count % CHECK_EVERY == 0) {
      byte(static_cast<unsigned char>((MODE_CONTROL << 2) | (CONTROL_CHECK << 4)));
      u64(hash);
    }
    if (buffer.size() >= (1 << 20)) {
      bytes += buffer.size();
      return flush();
    }
    return true;
  }

  bool close()
  {
    byte(static_cast<unsigned char>((MODE_CONTROL << 2) | (CONTROL_END << 4)));
    u64(count);
    u64(hash);
    bytes += buffer.size();
    bool ok = flush();
    ok = (fclose(file) == 0) && ok;
    file = nullptr;
    return ok;
  }
};

class DecisionReader
{
  FILE* file = nullptr;
  std::vector<uint64_t> table = std::vector<uint64_t>(1 << 16, 0);
  std::unique_ptr<unsigned char[]> buffer{new unsigned char[1 << 20]};
  size_t pos = 0, len = 0;
  uint64_t last_index = UINT64_MAX;

  bool fill()
  {
    if (pos < len)
      return true;
    len = fread(buffer.get(), 1, 1 << 20, file);
    pos = 0;
    return len > 0;
  }
  bool byte(unsigned char& b)
  {
    if (!fill())
      return false;
    b = buffer[pos++];
    return true;
  }
  bool varint(uint64_t& v)
  {
    v = 0;
    for (int shift = 0; shift < 64; shift += 7) {
      unsigned char b;
      if (!byte(b))
        return false;
      v |= static_cast<uint64_t>(b & 0x7f) << shift;
      if (!(b & 0x80))
        return true;
    }
    return false;
  }
  bool u64(uint64_t& v)
  {
    v = 0;
    for (int i = 0; i < 8; i++) {
      unsigned char b;
      if (!byte(b))
        return false;
      v |= static_cast<uint64_t>(b) << (8 * i);
    }
    return true;
  }

public:
  DecisionsHeader header{};
  uint64_t records = 0;        // branch records read
  uint64_t checks = 0;         // CHECK records compared
  bool at_end = false;         // the END record has been read
  uint64_t end_count = 0, end_hash = 0;
  std::string error;

  bool open(const std::string& path)
  {
    file = fopen(path.c_str(), "rb");
    if (!file) {
      error = "cannot open the decision file " + path;
      return false;
    }
    if (fread(&header, sizeof header, 1, file) != 1 || memcmp(header.magic, DECISIONS_MAGIC, 8) != 0) {
      error = "not a decision file: " + path;
      return false;
    }
    return true;
  }

  // Reads the next branch record. Control records are handled with check(expected hash): a CHECK
  // record calls check(hash) and the result decides. Returns false at the END record or on error.
  template <typename Check>
  bool next(Decision& d, Check&& check)
  {
    for (;;) {
      unsigned char b0, b1;
      if (!byte(b0)) {
        error = "decision file is truncated";
        return false;
      }
      uint8_t mode = (b0 >> 2) & 3;
      if (mode == MODE_CONTROL) {
        uint64_t value;
        if (!u64(value)) {
          error = "decision file is truncated";
          return false;
        }
        if ((b0 >> 4) == CONTROL_CHECK) {
          checks++;
          if (!check(value)) {
            error = "the simulator's branches differ from the branches of the decision file";
            return false;
          }
          continue;
        }
        if ((b0 >> 4) == CONTROL_END) {
          end_count = value;
          if (!u64(end_hash) || end_count != records) {
            error = "decision file is inconsistent";
            return false;
          }
          at_end = true;
          return false;
        }
        error = "decision file is corrupt";
        return false;
      }
      if (!byte(b1)) {
        error = "decision file is truncated";
        return false;
      }
      uint64_t gap = b0 >> 4;
      if (gap == 15) {
        uint64_t more;
        if (!varint(more)) {
          error = "decision file is truncated";
          return false;
        }
        gap += more;
      }
      d.index = last_index == UINT64_MAX ? gap : last_index + 1 + gap;
      last_index = d.index;
      d.prediction = b0 & 1;
      d.always_taken = (b0 >> 1) & 1;
      d.ip_low = b1;
      d.target = 0;
      // The slot needs the full ip, which the reader gets from the simulator: resolve() finishes.
      pending_mode = mode;
      pending_delta = 0;
      if (mode == MODE_NEW) {
        uint64_t z;
        if (!varint(z)) {
          error = "decision file is truncated";
          return false;
        }
        pending_delta = static_cast<int64_t>((z >> 1) ^ (~(z & 1) + 1));
      }
      records++;
      return true;
    }
  }

  // Completes the target of the record just read, given the instruction's full ip.
  uint64_t resolve(uint64_t ip)
  {
    uint32_t slot = slot_of(ip);
    if (pending_mode == MODE_ZERO)
      return 0;
    if (pending_mode == MODE_SAME)
      return table[slot];
    uint64_t target = ip + static_cast<uint64_t>(pending_delta);
    table[slot] = target;
    return target;
  }

private:
  uint8_t pending_mode = 0;
  int64_t pending_delta = 0;
};
} // namespace iso

#endif
