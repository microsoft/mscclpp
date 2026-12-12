// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <string>
#include <thread>
#include <vector>

#include "../framework.hpp"
#include "utils_internal.hpp"

TEST(UtilsInternalTest, getHostHash) {
  uint64_t hash1 = mscclpp::getHostHash();
  uint64_t hash2;

  std::thread th([&hash2]() { hash2 = mscclpp::getHostHash(); });

  ASSERT_TRUE(th.joinable());
  th.join();

  EXPECT_EQ(hash1, hash2);
}

TEST(UtilsInternalTest, parseStringList) {
  auto list = mscclpp::parseStringList("eth0:123,ib", 4);
  ASSERT_EQ(list.size(), 2U);
  EXPECT_EQ(list[0].prefix, "eth0");
  EXPECT_EQ(list[0].port, 123);
  EXPECT_EQ(list[1].prefix, "ib");
  EXPECT_EQ(list[1].port, -1);

  EXPECT_TRUE(mscclpp::parseStringList("", 4).empty());
  EXPECT_TRUE(mscclpp::parseStringList("eth0:123", 0).empty());
  EXPECT_EQ(mscclpp::parseStringList("eth0:123,ib:456", 1).size(), 1U);
  auto plusList = mscclpp::parseStringList("eth0:+50000,ib: 456", 4);
  ASSERT_EQ(plusList.size(), 2U);
  EXPECT_EQ(plusList[0].port, 50000);
  EXPECT_EQ(plusList[1].port, 456);
  EXPECT_TRUE(mscclpp::matchIfList("eth0", 123, list, true));
  EXPECT_FALSE(mscclpp::matchIfList("eth01", 123, list, true));
  EXPECT_TRUE(mscclpp::matchIfList("eth01", 123, list, false));
}

TEST(UtilsInternalTest, parseStringListLongEntries) {
  for (size_t len : {size_t{63}, size_t{64}, size_t{253}, size_t{4096}}) {
    const std::string host(len, 'a');
    auto list = mscclpp::parseStringList(host + ":50000,eth0", 2);
    ASSERT_EQ(list.size(), 2U);
    EXPECT_EQ(list[0].prefix, host);
    EXPECT_EQ(list[0].port, 50000);
    EXPECT_EQ(list[1].prefix, "eth0");
    EXPECT_EQ(list[1].port, -1);
  }
}
