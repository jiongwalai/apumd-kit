// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include "../../lmp/compact_canonical_storage.h"

using LAMMPS_NS::compact_canonical::bounded_source_storage;
using LAMMPS_NS::compact_canonical::source_row_limit;

TEST(CompactCanonicalStorage, SourceLimit) {
  constexpr std::uint64_t fallback = 4194304;
  EXPECT_EQ(source_row_limit(nullptr), fallback);
  EXPECT_EQ(source_row_limit(""), fallback);
  EXPECT_EQ(source_row_limit("-1"), fallback);
  EXPECT_EQ(source_row_limit("4x"), fallback);
  EXPECT_EQ(source_row_limit("18446744073709551616"), fallback);
  EXPECT_EQ(source_row_limit("0"), 0u);
  EXPECT_EQ(source_row_limit("123"), 123u);
}

TEST(CompactCanonicalStorage, CandidateBudgetIncludesSourceOrder) {
  EXPECT_FALSE(bounded_source_storage(0, 96, 0));
  EXPECT_FALSE(bounded_source_storage(4, 96, 3));
  EXPECT_FALSE(bounded_source_storage(4, 95, 4));
  EXPECT_TRUE(bounded_source_storage(4, 96, 4));
}
