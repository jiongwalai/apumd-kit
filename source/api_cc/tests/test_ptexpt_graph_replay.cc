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

TEST(PTExptGraphReplay, CanonicalLayoutChangesRespectPoolLifetime) {
  if (!torch::cuda::is_available()) {
    GTEST_SKIP() << "CUDA is required";
  }
  if (c10::cuda::CUDACachingAllocator::name() != "native") {
    GTEST_SKIP() << "The test measures native allocator reservations";
  }
  const auto options =
      torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat);
  constexpr std::int64_t elements = 8 * 1024 * 1024;
  constexpr std::int64_t bytes = elements * sizeof(float);
  for (const bool domain : {false, true}) {
    SCOPED_TRACE(domain);
    deepmd::ptexpt::CanonicalExecution execution;
    auto output = torch::zeros({1}, options);
    const auto device = output.get_device();
    const int total = domain ? 2 : 1;
    execution.prepare(domain, 1, total, nullptr, output.options());
    int evaluations = 0;
    auto evaluate = [&]() {
      ++evaluations;
      auto scratch = torch::ones({elements}, options);
      output.add_(scratch.narrow(0, 0, 1));
    };
    // Probe between calls. Trimming unused blocks cannot free the private
    // storage of a graph that still owns its pool.
    const auto reserved = [device]() {
      c10::cuda::device_synchronize();
      c10::cuda::CUDACachingAllocator::emptyCache();
      const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(device);
      return stats
          .reserved_bytes[static_cast<std::size_t>(
              c10::CachingAllocator::StatType::AGGREGATE)]
          .current;
    };
    std::int64_t baseline = 0;
    for (int i = 0; i < 6; ++i) {
      SCOPED_TRACE(i);
      auto run = [&]() {
        execution.run({i % 2}, total, 1, 32, device, evaluate);
      };
      run();  // Warm up a new layout.
      const auto eager = reserved();
      if (i == 0) {
        baseline = eager;
      } else if (domain) {
        EXPECT_GE(eager - baseline, bytes);
      } else {
        EXPECT_LT(eager - baseline, bytes);
      }
      run();  // Capture.
      run();  // Replay without another host evaluation.
      EXPECT_GE(reserved() - baseline, bytes);
      EXPECT_EQ(evaluations, 2 * (i + 1));
      EXPECT_EQ(output.item<float>(), 3.0f * (i + 1));
    }
    execution.invalidate();
    EXPECT_LT(reserved() - baseline, bytes);
  }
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
