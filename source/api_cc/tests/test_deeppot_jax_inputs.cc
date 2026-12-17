// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <vector>

#include "DeepPot.h"
#include "deeppot_universal_test_common.h"
#include "neighbor_list.h"

namespace {

class TestDeepPotJAXInputs : public ::testing::Test {
 protected:
  deepmd::DeepPot dp;

  void SetUp() override {
    const char* model = "../../tests/infer/deeppot_sea.savedmodel";
    if (!deepmd_test::universal::backend_enabled(
            deepmd_test::universal::Backend::JAX) ||
        !deepmd_test::universal::path_exists(model)) {
      GTEST_SKIP() << "JAX backend or SavedModel fixture unavailable.";
    }
    dp.init(model);
  }
};

TEST_F(TestDeepPotJAXInputs, ZeroesReusedOutputsWhenAllLocalAtomsAreExcluded) {
  for (bool external : {false, true}) {
    // The external list has one retained ghost but no retained local atoms.
    const int frames = external ? 1 : 2;
    std::vector<int> type = {2, 2, external ? 1 : 2};
    const int size = frames * type.size();
    std::vector<double> coord(size * 3, 0.0), box;
    std::vector<double> energy(frames, 1.0), force(size * 3, 1.0),
        virial(frames * 9, 1.0), atom_energy(size, 1.0),
        atom_virial(size * 9, 1.0);
    if (external) {
      deepmd::InputNlist nlist;
      dp.compute(energy, force, virial, atom_energy, atom_virial, coord, type,
                 box, 1, nlist, 0);
    } else {
      dp.compute(energy, force, virial, atom_energy, atom_virial, coord, type,
                 box);
    }
    EXPECT_EQ(energy, std::vector<double>(frames, 0.0));
    EXPECT_EQ(force, std::vector<double>(size * 3, 0.0));
    EXPECT_EQ(virial, std::vector<double>(frames * 9, 0.0));
    EXPECT_EQ(atom_energy, std::vector<double>(size, 0.0));
    EXPECT_EQ(atom_virial, std::vector<double>(size * 9, 0.0));
  }
}

TEST_F(TestDeepPotJAXInputs, ClearsExcludedOutputsAcrossFrames) {
  const std::vector<int> type = {0, 2, 1, 1};
  const std::vector<double> coord = {0, 0, 0, 5, 5, 5, 0.9, 0, 0, -0.3, 0.9, 0,
                                     0, 0, 0, 5, 5, 5, 1.1, 0, 0, -0.3, 0.9, 0};
  const size_t size = 2 * type.size();
  std::vector<double> box, energy, virial, force(size * 3, 1.0),
      atom_energy(size, 1.0), atom_virial(size * 9, 1.0);
  dp.compute(energy, force, virial, atom_energy, atom_virial, coord, type, box);
  ASSERT_EQ(force.size(), size * 3);
  ASSERT_EQ(atom_energy.size(), size);
  ASSERT_EQ(atom_virial.size(), size * 9);
  for (size_t ii = 1; ii < size; ii += type.size()) {
    EXPECT_EQ(atom_energy[ii], 0.0);
    for (int dd = 0; dd < 3; ++dd) {
      EXPECT_EQ(force[ii * 3 + dd], 0.0);
    }
    for (int dd = 0; dd < 9; ++dd) {
      EXPECT_EQ(atom_virial[ii * 9 + dd], 0.0);
    }
  }
}

TEST_F(TestDeepPotJAXInputs, BroadcastsTypesAcrossFrames) {
  std::vector<int> type = {0, 1, 1};
  std::vector<double> coord = {0, 0, 0, 0.9, 0, 0, -0.3, 0.9, 0,
                               0, 0, 0, 1.1, 0, 0, -0.3, 0.9, 0};
  std::vector<double> box, energy, force, virial;
  dp.compute(energy, force, virial, coord, type, box);
  ASSERT_EQ(energy.size(), 2);
  ASSERT_EQ(force.size(), coord.size());
  for (int ff = 0; ff < 2; ++ff) {
    const auto start = coord.begin() + ff * 9;
    std::vector<double> frame(start, start + 9), frame_force, frame_virial;
    double frame_energy;
    dp.compute(frame_energy, frame_force, frame_virial, frame, type, box);
    EXPECT_NEAR(energy[ff], frame_energy, 1e-10);
    ASSERT_EQ(frame_force.size(), 9);
    for (int ii = 0; ii < 9; ++ii) {
      EXPECT_NEAR(force[9 * ff + ii], frame_force[ii], 1e-10);
    }
  }
}

TEST_F(TestDeepPotJAXInputs, RemapsFilteredAtomsWhenGhostCountGrows) {
  // The first local atom is excluded. The fourth atom maps to compact index 2.
  std::vector<int> type = {2, 0, 1, 1};
  std::vector<double> coord = {5, 5, 5, 0, 0, 0, 0.9, 0, 0, -0.3, 0.9, 0};
  std::vector<int> mapping = {0, 1, 2, 3, 1};
  std::vector<std::vector<int>> rows = {
      {1, 2, 3}, {0, 2, 3}, {0, 1, 3}, {0, 1, 2}};
  std::vector<int> ilist(4), counts(4);
  std::vector<int*> first(4);
  deepmd::InputNlist nlist(4, ilist.data(), counts.data(), first.data());
  deepmd::convert_nlist(nlist, rows);
  nlist.set_mapping(mapping.data());

  std::vector<double> box, force, virial;
  double initial, grown;
  dp.compute(initial, force, virial, coord, type, box, 0, nlist, 0);
  // An unused periodic image changes the required capacity from 3 to 4
  // while the number of local atoms and the physical neighbors stay fixed.
  type.push_back(0);
  coord.insert(coord.end(), {10, 0, 0});
  dp.compute(grown, force, virial, coord, type, box, 1, nlist, 0);
  EXPECT_NEAR(initial, grown, 1e-10);
  ASSERT_EQ(force.size(), 15);
  for (int ii = 0; ii < 3; ++ii) {
    EXPECT_EQ(force[ii], 0.0);
    EXPECT_EQ(force[12 + ii], 0.0);
  }
}

}  // namespace
