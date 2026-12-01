// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include "doca_checks.hpp"
#include "framework.hpp"

TEST(DocaRcxErrorTest, SuccessfulChecksDoNotEvaluateDiagnostics) {
  int calls = 0;
  auto operation = [&] {
    ++calls;
    return DOCA_SUCCESS;
  };
  MSCCLPP_DOCA_THROW(operation(), ++calls);
  ASSERT_EQ(calls, 1);
}

TEST(DocaRcxErrorTest, FailedChecksPreserveContextAndErrorType) {
  int calls = 0;
  auto operation = [&] {
    ++calls;
    return DOCA_ERROR_INVALID_VALUE;
  };
  try {
    MSCCLPP_DOCA_THROW(operation(), "SDK check context");
    FAIL() << "Expected DOCA failure";
  } catch (const mscclpp::Error& error) {
    ASSERT_EQ(error.getErrorCode(), mscclpp::ErrorCode::SystemError);
    ASSERT_EQ(calls, 1);
    const std::string message = error.what();
    ASSERT_NE(message.find("operation()"), std::string::npos);
    ASSERT_NE(message.find("SDK check context"), std::string::npos);
  }
}

int main(int argc, char* argv[]) {
  const int result = RUN_ALL_TESTS();
  mscclpp::test::utils::cleanupMPI();
  return result;
}
