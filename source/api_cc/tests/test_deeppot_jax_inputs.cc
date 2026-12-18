// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "../src/jax_config.h"
#include "../src/jax_frame_inputs.h"
#include "DeepPot.h"
#include "common.h"
#include "deeppot_universal_test_common.h"
#include "neighbor_list.h"

namespace {

TEST(JAXConfig, EncodesThreadCountsWithoutOverwritingGpuOptions) {
  // Bytes from TensorFlow ConfigProto with 128 intra-op and 256 inter-op
  // threads. Check the wire format without allocating a large thread pool.
  const std::vector<std::uint8_t> expected = {
      0x10, 0x80, 0x01, 0x28, 0x80, 0x02, 0x32, 0x0b, 0x09, 0xcd, 0xcc,
      0xcc, 0xcc, 0xcc, 0xcc, 0xec, 0x3f, 0x20, 0x01, 0x38, 0x01};
  EXPECT_EQ(deepmd::jax_config::session_config(128, 256), expected);
  std::vector<std::uint8_t> small = {0x10, 0x00, 0x28, 0x7f};
  small.insert(small.end(), expected.begin() + 6, expected.end());
  EXPECT_EQ(deepmd::jax_config::session_config(0, 127), small);
}

TEST(JAXFrameInputs, SharedParametersPrecedeAtomSelection) {
  const std::vector<double> fparam = {1.5, 2.5};
  const std::vector<double> aparam = {0.2, 0.4};
  std::vector<double> fstorage, astorage;
  const auto& frames =
      deepmd::jax_input::parameter(fparam, 2, 2, "fparam", fstorage);
  EXPECT_EQ(frames, (std::vector<double>{1.5, 2.5, 1.5, 2.5}));
  const auto& atoms =
      deepmd::jax_input::parameter(aparam, 2, 2, "aparam", astorage);
  EXPECT_EQ(atoms, (std::vector<double>{0.2, 0.4, 0.2, 0.4}));
  // Exclude the first local atom. Each retained value must come from its own
  // frame with the unfiltered stride.
  std::vector<double> selected(2);
  deepmd::select_map<double>(selected, atoms, {-1, 0}, 1, 2, 1, 2);
  EXPECT_EQ(selected, (std::vector<double>{0.4, 0.4}));
}

TEST(JAXFrameInputs, PreservesBatchesAndRejectsInvalidSizes) {
  const std::vector<float> input = {1, 2, 3, 4};
  std::vector<float> storage;
  const auto& batch =
      deepmd::jax_input::parameter(input, 2, 2, "aparam", storage);
  EXPECT_EQ(batch, input);
  EXPECT_TRUE(storage.empty());
  EXPECT_THROW(deepmd::jax_input::parameter(input, 3, 2, "aparam", storage),
               deepmd::deepmd_exception);
  EXPECT_THROW(deepmd::jax_input::parameter(input, 1, 2, "fparam", storage),
               deepmd::deepmd_exception);
  EXPECT_THROW(deepmd::jax_input::frame_count(9, 2, 0),
               deepmd::deepmd_exception);
  EXPECT_THROW(deepmd::jax_input::frame_count(0, 2, 0),
               deepmd::deepmd_exception);
  EXPECT_THROW(deepmd::jax_input::frame_count(6, 2, 3),
               deepmd::deepmd_exception);
  EXPECT_EQ(deepmd::jax_input::frame_count(0, 0, 0), 1);
}

TEST(JAXFrameInputs, PadsAndTrimsEachFrameIndependently) {
  std::vector<double> input = {1, 2, 3, 4};
  deepmd::jax_input::resize_frames(input, 2, 3);
  EXPECT_EQ(input, (std::vector<double>{1, 2, 0, 3, 4, 0}));
  deepmd::jax_input::resize_frames(input, 2, 2);
  EXPECT_EQ(input, (std::vector<double>{1, 2, 3, 4}));
}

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

TEST_F(TestDeepPotJAXInputs, SharesExternalTopologyAcrossFrames) {
  const std::vector<int> type = {0, 1, 1};
  const std::vector<double> coord = {0, 0, 0, 0.9, 0, 0, -0.3, 0.9, 0,
                                     0, 0, 0, 1.1, 0, 0, -0.3, 0.9, 0};
  std::vector<std::vector<int>> rows = {{1, 2}, {0, 2}, {0, 1}};
  std::vector<int> ilist(3), counts(3);
  std::vector<int*> first(3);
  deepmd::InputNlist list(3, ilist.data(), counts.data(), first.data());
  deepmd::convert_nlist(list, rows);
  std::vector<double> box, energy, force, virial;
  dp.compute(energy, force, virial, coord, type, box, 0, list, 0);
  ASSERT_EQ(energy.size(), 2);
  ASSERT_EQ(force.size(), coord.size());
  for (int ff = 0; ff < 2; ++ff) {
    const auto start = coord.begin() + ff * 9;
    std::vector<double> frame(start, start + 9), frame_force, frame_virial;
    double frame_energy;
    dp.compute(frame_energy, frame_force, frame_virial, frame, type, box, 0,
               list, 1);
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
