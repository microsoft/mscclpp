// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <mscclpp/errors.hpp>
#include <string>
#include <thread>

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
  mscclpp::netIf list[4];
  ASSERT_EQ(mscclpp::parseStringList("eth0:123,ib", list, 4), 2);
  EXPECT_EQ(std::string(list[0].prefix), "eth0");
  EXPECT_EQ(list[0].port, 123);
  EXPECT_EQ(std::string(list[1].prefix), "ib");
  EXPECT_EQ(list[1].port, -1);
}

TEST(UtilsInternalTest, parseStringListEntryLength) {
  mscclpp::netIf list[2];
  const size_t maxLen = sizeof(list[0].prefix) - 1;  // leave room for '\0'

  // The longest entry that fits.
  const std::string longest(maxLen, 'a');
  ASSERT_EQ(mscclpp::parseStringList((longest + ":50000").c_str(), list, 2), 1);
  EXPECT_EQ(std::string(list[0].prefix), longest);
  EXPECT_EQ(list[0].port, 50000);

  // One more character must be rejected, wherever the entry is, instead of writing past the buffer.
  const std::string tooLong(maxLen + 1, 'a');
  for (const std::string& str : {tooLong + ":50000", "eth0," + tooLong, tooLong, std::string(4096, 'a')}) {
    try {
      mscclpp::parseStringList(str.c_str(), list, 2);
      FAIL() << "Expected an over-long entry to be rejected";
    } catch (const mscclpp::Error& error) {
      ASSERT_TRUE(error.getErrorCode() == mscclpp::ErrorCode::InvalidUsage);
    }
  }
}
