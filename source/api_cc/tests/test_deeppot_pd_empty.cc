// SPDX-License-Identifier: LGPL-3.0-or-later
#ifdef BUILD_PADDLE
#include <gtest/gtest.h>

#include <vector>

#include "DeepPot.h"
#include "neighbor_list.h"

namespace {
using Values = std::vector<double>;

TEST(DeepPotPDEmpty, NoRetainedLocalAtoms) {
  deepmd::DeepPot model("../../tests/infer/deeppot_sea.json");
  const Values box = {8., 0., 0., 0., 8., 0., 0., 0., 8.};
  auto check = [&](const std::vector<int>& types, int nghost) {
    const size_t nall = types.size();
    const Values coord(3 * nall, 0.);
    const int nloc = static_cast<int>(nall) - nghost;
    int index = 0;
    int count = 0;
    int* row = nullptr;
    deepmd::InputNlist list(nloc, &index, &count, &row);
    Values energy(1, 1.), force(3 * nall, 1.), virial(9, 1.);
    Values atomic_energy(nall, 1.), atomic_virial(9 * nall, 1.);
    model.compute(energy, force, virial, atomic_energy, atomic_virial, coord,
                  types, box, nghost, list, 0);
    EXPECT_EQ(energy, Values(1, 0.));
    EXPECT_EQ(force, Values(3 * nall, 0.));
    EXPECT_EQ(virial, Values(9, 0.));
    EXPECT_EQ(atomic_energy, Values(nall, 0.));
    EXPECT_EQ(atomic_virial, Values(9 * nall, 0.));

    double scalar = 1.;
    model.compute(scalar, force, virial, coord, types, box, nghost, list, 1);
    EXPECT_EQ(scalar, 0.);
    EXPECT_EQ(force, Values(3 * nall, 0.));
    EXPECT_EQ(virial, Values(9, 0.));
  };
  check({}, 0);
  check({-1}, 0);
  check({0}, 1);
  check({-1, 0}, 1);
}

TEST(DeepPotPDEmpty, SingleFrameWithoutAtoms) {
  deepmd::DeepPot model("../../tests/infer/deeppot_sea.json");
  Values energy, force, virial, atomic_energy, atomic_virial;
  model.compute(energy, force, virial, atomic_energy, atomic_virial, Values{},
                std::vector<int>{}, Values{});
  EXPECT_EQ(energy, Values(1, 0.));
  EXPECT_TRUE(force.empty());
  EXPECT_EQ(virial, Values(9, 0.));
  EXPECT_TRUE(atomic_energy.empty());
  EXPECT_TRUE(atomic_virial.empty());
}
}  // namespace
#endif
