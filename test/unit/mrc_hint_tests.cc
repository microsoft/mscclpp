// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <array>
#include <cstring>
#include <limits>

#include "../framework.hpp"
#include "mrc_hints.hpp"

namespace {

template <typename Function>
bool invalidUsage(Function&& function) {
  try {
    function();
  } catch (const mscclpp::Error& error) {
    return error.getErrorCode() == mscclpp::ErrorCode::InvalidUsage;
  }
  return false;
}

}  // namespace

TEST(MrcHintTest, HintsAreLocalToEachEndpoint) {
  mscclpp::EndpointConfig first(mscclpp::Transport::RDMA0);
  auto second = first;
  first.mrc = {true, 1048576, 65536, 1048576};
  second.mrc.ccMinRate = -1;
  EXPECT_FALSE(mscclpp::detail::makeMrcCcHint(second.mrc).has_value());
  auto hint = mscclpp::detail::makeMrcCcHint(first.mrc);
  ASSERT_TRUE(hint.has_value());
  EXPECT_EQ(hint->minRate, uint32_t{65536});
  second.mrc.qpHintEnable = true;
  EXPECT_TRUE(invalidUsage([&] { mscclpp::detail::makeMrcCcHint(second.mrc); }));
}

TEST(MrcHintTest, ZeroRatesPreserveProviderDefaults) {
  std::array<unsigned char, 16> zero{};
  for (int qps : {1, 2, 3, 8}) {
    auto hint = mscclpp::detail::makeMrcCcHint({true}, qps);
    ASSERT_TRUE(hint.has_value());
    EXPECT_EQ(std::memcmp(&*hint, zero.data(), zero.size()), 0);
  }
  auto truncated = mscclpp::detail::makeMrcCcHint({true, 0, 1, 0}, 8);
  ASSERT_TRUE(truncated.has_value());
  EXPECT_EQ(std::memcmp(&*truncated, zero.data(), zero.size()), 0);
}

TEST(MrcHintTest, VersionOneAbiAndMinimumDivision) {
  static_assert(sizeof(mscclpp::detail::MrcCcHint) == 16);
  constexpr int64_t max = std::numeric_limits<uint32_t>::max();
  for (int qps : {1, 2, 3, 8}) {
    for (auto rates : {std::array<int64_t, 3>{1048576, 65536, 1048576},
                       {100, 0, 0},
                       {0, 65536, 0},
                       {0, 0, 1048576},
                       {max, max * qps, max}}) {
      auto hint = mscclpp::detail::makeMrcCcHint({true, rates[0], rates[1], rates[2]}, qps);
      ASSERT_TRUE(hint.has_value());
      std::array<unsigned char, 16> expected{};
      expected[0] = 1;
      std::array<uint32_t, 3> encoded{static_cast<uint32_t>(rates[0]), static_cast<uint32_t>(rates[1] / qps),
                                      static_cast<uint32_t>(rates[2])};
      std::memcpy(expected.data() + 4, encoded.data(), sizeof(encoded));
      EXPECT_EQ(std::memcmp(&*hint, expected.data(), expected.size()), 0);
    }
  }
}

TEST(MrcHintTest, InvalidRatesAreRejected) {
  constexpr int64_t overflow = int64_t{std::numeric_limits<uint32_t>::max()} + 1;
  for (auto bad : {std::array<int64_t, 3>{-1, 0, 0},
                   {0, -1, 0},
                   {0, 0, -1},
                   {overflow, 0, 0},
                   {0, overflow, 0},
                   {0, 0, overflow}}) {
    EXPECT_TRUE(invalidUsage([&] { mscclpp::detail::makeMrcCcHint({true, bad[0], bad[1], bad[2]}); }));
  }
  EXPECT_TRUE(invalidUsage([] { mscclpp::detail::makeMrcCcHint({true, 0, -1, 0}, 8); }));
  EXPECT_TRUE(invalidUsage([] { mscclpp::detail::makeMrcCcHint({true}, 0); }));
  EXPECT_TRUE(invalidUsage([] { mscclpp::detail::makeMrcCcHint({true}, -1); }));
}
