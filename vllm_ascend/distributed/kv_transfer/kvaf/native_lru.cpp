// SPDX-License-Identifier: Apache-2.0
// Batched CPU implementation of kvip.cache._lru_kernel._commit_lru_rows.
#include <algorithm>
#include <cstdint>

namespace {
constexpr int kWordBits = 32;
constexpr int kProtectionMargin = 128;

// All live arrays belong to one KVIP SlotLRU. Keep this in sync with _Row.
struct Row {
  int32_t* next;
  int32_t* previous;
  int32_t* head;
  int32_t* tail;
  int32_t* victims;
  uint32_t* bitmap;
  int32_t capacity;
  int32_t history;
  int32_t victim_count;
  int32_t words;
  int32_t mask_offset;
  int32_t* consumption;
};

int32_t Update(const Row& row, uint32_t* seen, int protect) {
  int32_t head = *row.head;
  int32_t tail = *row.tail;
  int32_t unique = 0;
  // Like KVIP, promote in ascending slot ID order, independent of MTP query order.
  for (int word = 0; word < row.words; ++word) {
    auto bits = seen[word];
    while (bits) {
      const int slot = word * kWordBits + __builtin_ctz(bits);
      bits &= bits - 1;
      ++unique;
      if (slot == tail) continue;
      const int before = row.previous[slot];
      const int after = row.next[slot];
      if (before >= 0) {
        row.next[before] = after;
      } else {
        head = after;
      }
      row.previous[after] = before;
      row.next[tail] = slot;
      row.previous[slot] = tail;
      row.next[slot] = -1;
      tail = slot;
    }
  }
  if (!unique) return 0;
  *row.head = head;
  *row.tail = tail;
  // With two-step feedback lag, the last CPU victim prefix predicts the
  // slots that may be overwritten in the intervening step. Reuse scratch
  // after relinking. Skip only as many cold slots as we can spare without
  // admitting a newly accessed slot. Never reorder the chain itself.
  int skips = std::min(protect, row.history - unique - row.victim_count);
  if (skips > 0) {
    std::fill_n(seen, row.words, 0);
    for (int i = 0; i < std::min(protect, row.victim_count); ++i) {
      const int slot = row.victims[i];
      if (static_cast<uint32_t>(slot) < static_cast<uint32_t>(row.history)) {
        seen[slot / kWordBits] |= uint32_t{1} << (slot % kWordBits);
      }
    }
  }
  std::fill_n(row.bitmap, row.words, 0);
  int slot = head;
  for (int i = 0; i < row.victim_count;) {
    const int word = slot / kWordBits;
    const auto bit = uint32_t{1} << (slot % kWordBits);
    if (skips > 0 && (seen[word] & bit)) {
      --skips;
    } else {
      row.victims[i++] = slot;
      row.bitmap[word] |= bit;
    }
    slot = row.next[slot];
  }
  return unique;
}
}  // namespace

extern "C" int64_t kvaf_commit_lru(const Row* rows, int owners, int requests, const int32_t* offsets,
                                   const int32_t* feedback, int pitch, int topk, uint32_t* scratch,
                                   int64_t* references, int protect, const uint32_t* const* masks) {
  // Owner pitch includes optional graph padding. Offsets cover real queries.
  // An invalid last row must leave all chains and snapshots unchanged.
  int64_t accesses = 0;
  auto* seen = scratch;
  for (int i = 0; i < owners * requests; ++i) {
    const auto& row = rows[i];
    if (!row.history) continue;  // Fully resident request.
    std::fill_n(seen, row.words, 0);
    const int request = i % requests;
    const auto* begin = feedback + (static_cast<int64_t>(i / requests) * pitch + offsets[request]) * topk;
    const auto* end = begin + (offsets[request + 1] - offsets[request]) * static_cast<int64_t>(topk);
    // The common history case needs one range check. ABC slots count as
    // accesses but cannot be victims, and -1 denotes padding.
    accesses += end - begin;
    for (auto input = begin; input < end; ++input) {
      const int slot = *input;
      if (static_cast<uint32_t>(slot) < static_cast<uint32_t>(row.history)) {
        seen[slot / kWordBits] |= uint32_t{1} << (slot % kWordBits);
      } else if (slot == -1) {
        --accesses;
      } else if (slot < 0 || slot >= row.capacity) {
        return -1;
      }
    }
    seen += row.words;
  }

  seen = scratch;
  for (int i = 0; i < owners * requests; ++i) {
    const auto& row = rows[i];
    if (!row.history) continue;
    int prefix = protect;
    if (masks && masks[i % requests]) {
      // Candidates are forced misses. Each distinct touched candidate was used
      // as a destination, even when several MTP queries share its token.
      const auto* installed = masks[i % requests] + row.mask_offset;
      int used = 0;
      for (int w = 0; w < (row.history + kWordBits - 1) / kWordBits; ++w) {
        used += __builtin_popcount(seen[w] & installed[w]);
      }
      auto& ema = *row.consumption;
      ema = ema < 0 ? used : (3 * ema + used + 2) / 4;
      // Keep learning on +1, but only skip candidates for an intervening step.
      if (protect) prefix = std::min(row.victim_count, ema + kProtectionMargin);
    }
    references[i] = Update(row, seen, prefix);
    seen += row.words;
  }
  return accesses;
}
