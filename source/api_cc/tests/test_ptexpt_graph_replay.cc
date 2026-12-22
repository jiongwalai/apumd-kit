// SPDX-License-Identifier: LGPL-3.0-or-later
#include <gtest/gtest.h>

#include "DeepPotPTExpt.h"

#if defined(BUILD_PYTORCH) && defined(DEEPMD_TORCH_HAS_CUDA) && BUILD_PT_EXPT
#include <stdexcept>

#include "../src/commonPTExpt.h"

TEST(PTExptGraphReplay, PartialCaptureDoesNotDisableAnotherLayout) {
  if (!torch::cuda::is_available()) {
    GTEST_SKIP() << "CUDA is required";
  }
  deepmd::ptexpt::GraphReplay replay;
  auto output = torch::zeros({1}, torch::TensorOptions().device(torch::kCUDA));
  int evaluations = 0;
  auto evaluate = [&]() {
    ++evaluations;
    output.add_(torch::ones_like(output));
    if (evaluations == 2) {
      throw std::runtime_error("interrupted evaluation");
    }
  };

  // A partial graph never executes. The failed call and the next call of
  // this layout evaluate eagerly, updating the output exactly once each.
  const auto device = output.get_device();
  for (int i = 0; i < 3; ++i) {
    replay.run({1}, device, evaluate);
  }
  EXPECT_EQ(evaluations, 4);
  EXPECT_EQ(output.item<float>(), 3.0f);

  // Warm, capture, replay. Only the first two execute the host callback.
  for (int i = 0; i < 3; ++i) {
    replay.run({2}, device, evaluate);
  }
  EXPECT_EQ(evaluations, 6);
  EXPECT_EQ(output.item<float>(), 6.0f);
}

TEST(PTExptGraphReplay, PartialRecaptureRetiresPreviousGraph) {
  if (!torch::cuda::is_available()) {
    GTEST_SKIP() << "CUDA is required";
  }
  deepmd::ptexpt::GraphReplay replay;
  auto output = torch::zeros({1}, torch::TensorOptions().device(torch::kCUDA));
  const auto device = output.get_device();
  int evaluations = 0;
  auto evaluate = [&]() {
    output.add_(torch::ones_like(output));
    if (++evaluations == 4) {
      throw std::runtime_error("interrupted recapture");
    }
  };
  // Capture one layout, interrupt the next capture, then try a third layout.
  for (int layout : {1, 2, 3}) {
    for (int i = 0; i < 3; ++i) {
      replay.run({layout}, device, evaluate);
    }
  }
  EXPECT_EQ(evaluations, 8);
  EXPECT_EQ(output.item<float>(), 9.0f);
  replay.invalidate();
  replay.run({3}, device, evaluate);
  EXPECT_EQ(evaluations, 9);
  EXPECT_EQ(output.item<float>(), 10.0f);
}

TEST(PTExptGraphReplay, SameKeyOnAnotherDeviceWarmsUpAgain) {
  if (torch::cuda::device_count() < 2) {
    GTEST_SKIP() << "Two CUDA devices are required";
  }
  deepmd::ptexpt::GraphReplay replay;
  for (int device : {0, 1, 0}) {
    const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    auto output = torch::zeros({1}, torch::TensorOptions().device(torch::kCUDA));
    int evaluations = 0;
    for (int i = 0; i < 3; ++i) {
      replay.run({1}, device, [&]() {
        ++evaluations;
        output.add_(torch::ones_like(output));
      });
    }
    EXPECT_EQ(evaluations, 2);
    EXPECT_EQ(output.item<float>(), 3.0f);
  }
}
#endif
