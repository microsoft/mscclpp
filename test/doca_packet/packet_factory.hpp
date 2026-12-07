// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_TEST_DOCA_PACKET_FACTORY_HPP_
#define MSCCLPP_TEST_DOCA_PACKET_FACTORY_HPP_

#include "../../src/core/include/sdk_queue_pair.hpp"

namespace mscclpp::test {
using ::mscclpp::detail::allocatePacketBuffer;
using ::mscclpp::detail::checkCuda;
using ::mscclpp::detail::PacketHandle;
using ::mscclpp::detail::PacketPeer;
using PacketFactory = ::mscclpp::detail::SdkQueuePair;
}  // namespace mscclpp::test

#endif  // MSCCLPP_TEST_DOCA_PACKET_FACTORY_HPP_
