// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include "framework.hpp"

namespace {

class SelectionEnvironment : public mscclpp::test::Environment {
 public:
  void SetUp() override { std::cout << "CLI_SETUP\n"; }
};

class SelectedTest : public mscclpp::test::TestCase {
 public:
  void TestBody() override {}
};

}  // namespace

int main(int argc, char* argv[]) {
  auto& registry = mscclpp::test::TestRegistry::instance();
  registry.addEnvironment(new SelectionEnvironment);
  registry.registerTest("Selector", "First", [] { return new SelectedTest; });
  registry.registerTest("Selector", "Second", [] { return new SelectedTest; });
  registry.registerTest("Selector", "Performance", [] { return new SelectedTest; }, true);
  const int result = registry.runAllTests(argc, argv);
  mscclpp::test::utils::cleanupMPI();
  return result;
}
