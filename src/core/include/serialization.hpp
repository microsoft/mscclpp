// Copyright (c) Microsoft Corporation.
// Licensed under the MIT license.

#ifndef MSCCLPP_SERIALIZATION_HPP_
#define MSCCLPP_SERIALIZATION_HPP_

#include <algorithm>
#include <type_traits>
#include <vector>

namespace mscclpp::detail {

template <typename T>
void serialize(std::vector<char>& buffer, const T& value) {
  static_assert(std::is_trivially_copyable_v<T>, "Raw serialization requires a trivially copyable type");
  const char* data = reinterpret_cast<const char*>(&value);
  std::copy_n(data, sizeof(T), std::back_inserter(buffer));
}

template <typename T>
std::vector<char>::const_iterator deserialize(const std::vector<char>::const_iterator& pos, T& value) {
  static_assert(std::is_trivially_copyable_v<T>, "Raw deserialization requires a trivially copyable type");
  std::copy_n(pos, sizeof(T), reinterpret_cast<char*>(&value));
  return pos + sizeof(T);
}

}  // namespace mscclpp::detail

#endif  // MSCCLPP_SERIALIZATION_HPP_
