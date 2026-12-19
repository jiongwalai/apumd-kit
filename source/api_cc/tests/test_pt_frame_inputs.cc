// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include <vector>

#include "DeepPot.h"
#include "DeepSpin.h"
#ifdef BUILD_PYTORCH
#include "../src/pt_comm.h"
#include "../src/pt_frame_inputs.h"
#endif

namespace {
using Values = std::vector<double>;
const Values coord = {12.83, 2.56, 2.18, 12.09, 2.87, 2.74, 0.25, 3.32, 1.68,
                      3.36,  3.00, 1.81, 3.51,  2.51, 2.60, 4.27, 3.22, 1.56};
const Values box = {13., 0., 0., 0., 13., 0., 0., 0., 13.};
const std::vector<int> types = {0, 1, 1, 0, 1, 1};

Values join_frames(Values first, const Values& second) {
  first.insert(first.end(), second.begin(), second.end());
  return first;
}

void check_frame(const Values& batch, const Values& frame, size_t index) {
  ASSERT_EQ(batch.size(), frame.size() * 2);
  for (size_t ii = 0; ii < frame.size(); ++ii) {
    EXPECT_NEAR(batch[index * frame.size() + ii], frame[ii], 1e-10);
  }
}

#ifdef BUILD_PYTORCH
TEST(PTFrameInputs, RefreshCommunicationOnRebuild) {
  torch::Dict<std::string, torch::Tensor> comm;
  auto rebuild = [&](const deepmd::InputNlist& list) {
    deepmd::build_comm_dict(comm, list, list.sendlist, list.sendnum,
                            list.recvnum);
  };

  int atom = 0;
  int* rows[] = {&atom, &atom};
  int one = 1;
  deepmd::InputNlist first(0, nullptr, nullptr, nullptr, 1, &one, &one, nullptr,
                           rows, &one, &one, nullptr);
  rebuild(first);
  ASSERT_EQ(comm.at("send_num").size(0), 1);
  EXPECT_EQ(comm.at("communicator").item<int64_t>(), 0);

  // A new domain decomposition can replace every buffer and the swap count.
  int send[] = {1, 0}, recv[] = {0, 1};
  int src[] = {2, 3}, dst[] = {3, 2};
  int* new_rows[] = {&atom, nullptr};
  int64_t world = 17;
  deepmd::InputNlist second(0, nullptr, nullptr, nullptr, 2, send, recv,
                            nullptr, new_rows, src, dst, &world);
  rebuild(second);
  EXPECT_EQ(comm.size(), 6u);
  for (auto key :
       {"send_list", "send_proc", "recv_proc", "send_num", "recv_num"}) {
    EXPECT_EQ(comm.at(key).size(0), 2);
  }
  EXPECT_EQ(comm.at("send_list").data_ptr(), static_cast<void*>(new_rows));
  EXPECT_EQ(comm.at("send_proc").data_ptr<int>(), src);
  EXPECT_EQ(comm.at("recv_proc").data_ptr<int>(), dst);
  EXPECT_EQ(comm.at("send_num").data_ptr<int>(), send);
  EXPECT_EQ(comm.at("recv_num").data_ptr<int>(), recv);
  EXPECT_EQ(comm.at("communicator").data_ptr<int64_t>(), &world);

  rebuild(deepmd::InputNlist{});
  EXPECT_EQ(comm.at("send_list").numel(), 0);
  EXPECT_EQ(comm.at("send_num").numel(), 0);
  EXPECT_EQ(comm.at("communicator").item<int64_t>(), 0);
}

TEST(PTFrameInputs, RemapFilteredCommunicationBySwap) {
  // The first swap sends two real atoms and receives one. The second
  // forwards that ghost and receives two atoms from a different rank.
  const std::vector<int> map = {0, -1, 1, -1, 2, 3, 4};
  int send[] = {3, 2}, recv[] = {2, 2}, first[] = {3, 5};
  int local[] = {2, 1, 0}, ghost[] = {3, 4};
  int* rows[] = {local, ghost};
  int src[] = {1, 2}, dst[] = {2, 1};
  deepmd::InputNlist list(0, nullptr, nullptr, nullptr, 2, send, recv, first,
                          rows, src, dst, nullptr);
  torch::Dict<std::string, torch::Tensor> comm;
  std::vector<std::vector<int>> compact;
  std::vector<int*> ptrs;
  std::vector<int> counts, incoming;
  auto rebuild = [&]() {
    deepmd::build_comm_dict_with_virtual_atoms(comm, list, map, compact, ptrs,
                                               counts, incoming);
  };
  rebuild();
  EXPECT_EQ(compact, (std::vector<std::vector<int>>{{1, 0}, {2}}));
  EXPECT_EQ(counts, (std::vector<int>{2, 1}));
  EXPECT_EQ(incoming, (std::vector<int>{1, 2}));
  ASSERT_EQ(ptrs.size(), 2u);
  EXPECT_EQ(ptrs[0], compact[0].data());
  EXPECT_EQ(ptrs[1], compact[1].data());
  EXPECT_EQ(comm.at("send_list").data_ptr(), static_cast<void*>(ptrs.data()));
  EXPECT_EQ(comm.at("send_num").data_ptr<int>(), counts.data());
  EXPECT_EQ(comm.at("recv_num").data_ptr<int>(), incoming.data());

  // A new list can filter out an entire send even when its peer sends data.
  list.nswap = 1;
  send[0] = 1;
  local[0] = 1;
  rebuild();
  EXPECT_EQ(comm.at("send_num").item<int>(), 0);
  EXPECT_EQ(comm.at("recv_num").item<int>(), 1);
  ASSERT_EQ(compact.size(), 1u);
  EXPECT_TRUE(compact[0].empty());

  recv[0] = 0;
  list.firstrecv = nullptr;
  rebuild();
  EXPECT_EQ(comm.at("recv_num").item<int>(), 0);
  recv[0] = 1;
  EXPECT_THROW(rebuild(), deepmd::deepmd_exception);
}

TEST(PTFrameInputs, OwnsCompactMappingOnCpu) {
  // Original atom 1 is excluded. Atom 3 is a ghost of atom 2.
  const int mapping[] = {0, 1, 2, 2};
  const std::vector<int> fwd = {0, -1, 1, 2}, bkw = {0, 2, 3};
  auto cached =
      deepmd::pt_input::compact_mapping(mapping, fwd, bkw, torch::kCPU);
  ASSERT_TRUE(cached.has_value());
  // A borrowed from_blob buffer is not resizable on CPU.
  EXPECT_TRUE(cached->storage().resizable());
  EXPECT_TRUE(cached->equal(torch::tensor({{0, 1, 1}}, torch::kInt64)));
  EXPECT_FALSE(
      deepmd::pt_input::compact_mapping(nullptr, fwd, bkw, torch::kCPU));
}
#endif

TEST(PTFrameInputs, EnergyBatchMatchesSingleFrames) {
  deepmd::DeepPot model("../../tests/infer/deeppot_sea.pth");
  Values coord2 = coord, box2 = box;
  coord2[3] += 0.1;
  box2[0] += 0.25;
  Values e, f, v, ae, av;
  model.compute(e, f, v, ae, av, join_frames(coord, coord2), types,
                join_frames(box, box2));
  ASSERT_EQ(e.size(), 2);
  for (size_t ii = 0; ii < 2; ++ii) {
    Values se, sf, sv, sae, sav;
    model.compute(se, sf, sv, sae, sav, ii ? coord2 : coord, types,
                  ii ? box2 : box);
    check_frame(e, se, ii);
    check_frame(f, sf, ii);
    check_frame(v, sv, ii);
    check_frame(ae, sae, ii);
    check_frame(av, sav, ii);
  }
  coord2.pop_back();
  EXPECT_THROW(model.compute(e, f, v, coord2, types, box),
               deepmd::deepmd_exception);
}

TEST(PTFrameInputs, ParametersCanBeBroadcastOrFrameSpecific) {
  deepmd::DeepPot model("../../tests/infer/fparam_aparam.pth");
  const Values fp = {0.15, 0.35};
  const Values ap(types.size(), 0.23);
  const std::vector<int> all_zero(types.size(), 0);
  Values e, f, v;
  model.compute(e, f, v, join_frames(coord, coord), all_zero, box, fp, ap);
  ASSERT_EQ(e.size(), 2);
  for (size_t ii = 0; ii < 2; ++ii) {
    Values se, sf, sv;
    model.compute(se, sf, sv, coord, all_zero, box, Values{fp[ii]}, ap);
    check_frame(e, se, ii);
    check_frame(f, sf, ii);
    check_frame(v, sv, ii);
  }
  EXPECT_THROW(model.compute(e, f, v, coord, all_zero, box, fp, ap),
               deepmd::deepmd_exception);
}

TEST(PTFrameInputs, AtomicParametersFollowRetainedAtoms) {
  deepmd::DeepPot model("../../tests/infer/fparam_aparam.pth");
  auto compute = [&model](const Values& xyz, const std::vector<int>& atype,
                          const Values& aparam) {
    const int count = static_cast<int>(atype.size());
    std::vector<std::vector<int>> neighbors(count);
    std::vector<int> ilist(count), numneigh(count);
    std::vector<int*> firstneigh(count);
    for (int i = 0; i < count; ++i) {
      ilist[i] = i;
      for (int j = 0; j < count; ++j) {
        if (j != i && atype[i] >= 0 && atype[j] >= 0) {
          neighbors[i].push_back(j);
        }
      }
      numneigh[i] = static_cast<int>(neighbors[i].size());
      firstneigh[i] = neighbors[i].data();
    }
    deepmd::InputNlist list(count, ilist.data(), numneigh.data(),
                            firstneigh.data());
    double energy;
    Values force, virial;
    model.compute(energy, force, virial, xyz, atype, box, 0, list, 0,
                  Values{0.15}, aparam);
    return energy;
  };
  const Values xyz = {0., 0., 0., 1., 0., 0.};
  const double compact = compute(xyz, {0, 0}, {0.2, 0.4});
  // An excluded atom must remove one row, not change the parameter width.
  const Values padded = {0., 0., 0., 4., 4., 4., 1., 0., 0.};
  EXPECT_NEAR(compute(padded, {0, -1, 0}, {0.2, 0.9, 0.4}), compact, 1e-10);
}

TEST(PTFrameInputs, SpinBatchMatchesSingleFrames) {
  deepmd::DeepSpin model("../../tests/infer/deeppot_dpa_spin.pth");
  Values spin(coord.size(), 0.0);
  spin[0] = 0.13;
  spin[9] = 0.14;
  Values spin2 = spin, coord2 = coord;
  spin2[9] += 0.2;
  coord2[3] += 0.1;
  Values e, f, fm, v;
  model.compute(e, f, fm, v, join_frames(coord, coord2),
                join_frames(spin, spin2), types, box);
  ASSERT_EQ(e.size(), 2);
  for (size_t ii = 0; ii < 2; ++ii) {
    Values se, sf, sfm, sv;
    model.compute(se, sf, sfm, sv, ii ? coord2 : coord, ii ? spin2 : spin,
                  types, box);
    check_frame(e, se, ii);
    check_frame(f, sf, ii);
    check_frame(fm, sfm, ii);
    check_frame(v, sv, ii);
  }
  EXPECT_THROW(
      model.compute(e, f, fm, v, join_frames(coord, coord2), spin, types, box),
      deepmd::deepmd_exception);
}
}  // namespace
