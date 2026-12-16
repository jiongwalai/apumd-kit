// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>

namespace LAMMPS_NS {
namespace compact_canonical {

// A zero limit disables candidate-sized storage for source-major graphs.
// Ignore malformed values rather than admitting an unbounded allocation.
inline std::uint64_t source_row_limit(const char* value) {
  constexpr std::uint64_t default_rows = std::uint64_t{1} << 22;
  if (!value || *value < '0' || *value > '9') {
    return default_rows;
  }
  char* end = nullptr;
  errno = 0;
  const auto rows = std::strtoull(value, &end, 10);
  return errno == 0 && *end == '\0' ? rows : default_rows;
}

inline bool bounded_source_storage(std::uint64_t candidates,
                                   std::uint64_t bytes,
                                   std::uint64_t row_limit) {
  // A source-major graph also stores a 64-bit edge permutation.
  constexpr std::uint64_t row_bytes =
      sizeof(std::uint32_t) + 3 * sizeof(float) + sizeof(std::int64_t);
  return row_limit != 0 && candidates <= row_limit &&
         candidates <= bytes / row_bytes;
}

// Round 20% headroom to a whole page of rows. The caller checks required
// against the addressable vector allocation before asking for extra rows.
inline std::uint64_t domain_edge_capacity(std::uint64_t required,
                                          std::uint64_t max_rows) {
  constexpr std::uint64_t page = 4096;
  const auto slack = required / 5 + (required % 5 != 0);
  const auto target = required + std::min(slack, max_rows - required);
  const auto padding = (page - target % page) % page;
  return target + std::min(padding, max_rows - target);
}

}  // namespace compact_canonical
}  // namespace LAMMPS_NS
