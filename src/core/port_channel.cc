// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <mscclpp/numa.hpp>
#include <mscclpp/port_channel.hpp>
#include <utility>

#include "api.h"
#include "atomic.hpp"
#include "connection.hpp"
#include "logger.hpp"
#include "proxy_impl.hpp"

namespace mscclpp {

namespace {
template <typename... Args>
void warnNoexcept(Args&&... args) noexcept {
  try {
    WARN(CONN, std::forward<Args>(args)...);
  } catch (...) {
  }
}
}  // namespace

template <PortChannelBackend Backend>
MSCCLPP_API_CPP BasePortChannel<Backend>::BasePortChannel(SemaphoreId semaphoreId,
                                                          std::shared_ptr<Host2DeviceSemaphore> semaphore,
                                                          std::shared_ptr<Proxy> proxy)
  requires(Backend == PortChannelBackend::Host)
    : semaphoreId_(semaphoreId), semaphore_(std::move(semaphore)), proxy_(std::move(proxy)) {
  if (!semaphore_) {
    THROW(CONN, Error, ErrorCode::InvalidUsage, "BasePortChannel requires a non-null Host2DeviceSemaphore");
  }
  if (BaseConnection::getImpl(semaphore_->connection())->isDeviceBackend()) {
    THROW(CONN, Error, ErrorCode::InvalidUsage,
          "PortChannel device-mode connections do not use the host proxy; construct PortChannel without ProxyService");
  }
  if (!proxy_) {
    THROW(CONN, Error, ErrorCode::InvalidUsage, "BasePortChannel requires a non-null host proxy");
  }
}

template <PortChannelBackend Backend>
MSCCLPP_API_CPP BasePortChannel<Backend>::BasePortChannel(std::shared_ptr<PortDevice2DeviceSemaphore> semaphore)
  requires(Backend == PortChannelBackend::Device)
    : semaphoreId_(0), semaphore_(std::move(semaphore)) {
  if (!semaphore_) {
    THROW(CONN, Error, ErrorCode::InvalidUsage, "BasePortChannel requires a non-null PortDevice2DeviceSemaphore");
  }
  semaphore_->deviceHandle();  // Reject a moved-from semaphore before retaining a usable-looking channel.
}

template <PortChannelBackend Backend>
MSCCLPP_API_CPP BasePortChannel<Backend>::BasePortChannel(SemaphoreId semaphoreId, const Semaphore& semaphore,
                                                          std::shared_ptr<Proxy> proxy)
  requires(Backend == PortChannelBackend::Host)
    : BasePortChannel(semaphoreId, std::make_shared<Host2DeviceSemaphore>(semaphore), std::move(proxy)) {}

template <PortChannelBackend Backend>
MSCCLPP_API_CPP PortChannel<Backend>::PortChannel(SemaphoreId semaphoreId,
                                                  std::shared_ptr<Host2DeviceSemaphore> semaphore,
                                                  std::shared_ptr<Proxy> proxy, MemoryId dst, MemoryId src)
  requires(Backend == PortChannelBackend::Host)
    : BasePortChannel<Backend>(semaphoreId, std::move(semaphore), std::move(proxy)), dst_(dst), src_(src) {}

template <PortChannelBackend Backend>
MSCCLPP_API_CPP PortChannel<Backend>::PortChannel(std::shared_ptr<PortDevice2DeviceSemaphore> semaphore,
                                                  RegisteredMemory dst, RegisteredMemory src)
  requires(Backend == PortChannelBackend::Device)
    : BasePortChannel<Backend>(std::move(semaphore)),
      dst_(0),
      src_(0),
      dstMemory_(std::move(dst)),
      srcMemory_(std::move(src)) {
#ifdef MSCCLPP_USE_DOCA_RCX
  auto connection = BaseConnection::getImpl(this->semaphore_->connection());
  connection->getDeviceMemoryInfo(dstMemory_);
  connection->getDeviceMemoryInfo(srcMemory_);
#else
  deviceHandle();  // Resolve and validate both registrations before publishing the channel.
#endif
}

template <PortChannelBackend Backend>
MSCCLPP_API_CPP PortChannel<Backend>::PortChannel(SemaphoreId semaphoreId, const Semaphore& semaphore,
                                                  std::shared_ptr<Proxy> proxy, MemoryId dst, MemoryId src)
  requires(Backend == PortChannelBackend::Host)
    : BasePortChannel<Backend>(semaphoreId, semaphore, std::move(proxy)), dst_(dst), src_(src) {}

MSCCLPP_API_CPP ProxyService::ProxyService(int fifoSize) {
  int cudaDevice;
  MSCCLPP_CUDATHROW(cudaGetDevice(&cudaDevice));
  int deviceNumaNode = getDeviceNumaNode(cudaDevice);
  auto initFunc = [cudaDevice, deviceNumaNode]() {
    MSCCLPP_CUDATHROW(cudaSetDevice(cudaDevice));
    if (deviceNumaNode >= 0) {
      numaBind(deviceNumaNode);
      INFO(CONN, "NUMA node of ProxyService proxy thread is set to ", deviceNumaNode);
    }
  };
  auto handlerFunc = [&](ProxyTrigger triggerRaw) { return handleTrigger(triggerRaw); };
  proxy_ = std::make_shared<Proxy>(handlerFunc, initFunc, fifoSize);
  proxy_->pimpl_->setProgressHandler([this]() { progressFlushes(); });
}

MSCCLPP_API_CPP ProxyService::~ProxyService() noexcept {
  // Joining must succeed before any callback state can be destroyed.
  proxy_->stop();
  try {
    drainPendingOperations();
  } catch (const std::exception& e) {
    warnNoexcept("ProxyService teardown could not drain pending operations: ", e.what());
  } catch (...) {
    warnNoexcept("ProxyService teardown could not drain pending operations: unknown error");
  }
}

MSCCLPP_API_CPP SemaphoreId ProxyService::buildAndAddSemaphore(Communicator& communicator,
                                                               const Connection& connection) {
  semaphores_.push_back(std::make_shared<Host2DeviceSemaphore>(communicator, connection));
  return semaphores_.size() - 1;
}

MSCCLPP_API_CPP SemaphoreId ProxyService::addSemaphore(const Semaphore& semaphore) {
  semaphores_.push_back(std::make_shared<Host2DeviceSemaphore>(semaphore));
  return semaphores_.size() - 1;
}

MSCCLPP_API_CPP SemaphoreId ProxyService::addSemaphore(std::shared_ptr<Host2DeviceSemaphore> semaphore) {
  semaphores_.push_back(semaphore);
  return semaphores_.size() - 1;
}

MSCCLPP_API_CPP MemoryId ProxyService::addMemory(RegisteredMemory memory) {
  memories_.push_back(memory);
  return memories_.size() - 1;
}

MSCCLPP_API_CPP MemoryId ProxyService::nextMemoryId([[maybe_unused]] uint32_t count) const {
  if (count == 0) {
    throw Error("count must be greater than 0", ErrorCode::InvalidUsage);
  }
  MemoryId firstId = memories_.size();
  return firstId;
}

MSCCLPP_API_CPP std::shared_ptr<Host2DeviceSemaphore> ProxyService::semaphore(SemaphoreId id) const {
  return semaphores_[id];
}

MSCCLPP_API_CPP BasePortChannel<> ProxyService::basePortChannel(SemaphoreId id) {
  return BasePortChannel<>(id, semaphores_[id], proxy_);
}

MSCCLPP_API_CPP PortChannel<> ProxyService::portChannel(SemaphoreId id, MemoryId dst, MemoryId src) {
  return PortChannel<>(id, semaphores_[id], proxy_, dst, src);
}

MSCCLPP_API_CPP void ProxyService::startProxy(bool blocking) { proxy_->start(blocking); }

MSCCLPP_API_CPP void ProxyService::stopProxy() {
  proxy_->stop();
  drainPendingOperations();
}

void ProxyService::drainPendingOperations() {
  // Drain pending TriggerFlush operations. After a bounded loop, force-unblock any still-pending
  // GPU waiters with a sentinel write (UINT64_MAX > any FIFO position).
  for (int i = 0; i < 1000 && !pendingFlushPos_.empty(); ++i) {
    progressFlushes();
  }
  if (!pendingFlushPos_.empty()) {
    WARN(CONN, "stopProxy: ", pendingFlushPos_.size(), " connections still pending; writing sentinel");
    for (auto& [conn, pos] : pendingFlushPos_) {
      if (uint64_t* ptr = conn->getFlushDonePtr()) atomicStore(ptr, UINT64_MAX, memoryOrderRelease);
    }
    pendingFlushPos_.clear();
  }
  // Drain any remaining in-flight signaled posts that the proxy issued but never sync-flushed.
  for (auto& [conn, count] : inflightRequests_) {
    if (count <= 0) continue;
    try {
      conn->flush(/*timeoutUsec=*/5'000'000);
    } catch (const std::exception& e) {
      WARN(CONN, "stopProxy: flush failed for a connection (continuing): ", e.what());
    }
  }
  inflightRequests_.clear();
}

ProxyHandlerResult ProxyService::handleTrigger(ProxyTrigger trigger) {
  // The proxy is the sole FIFO consumer and processes in strict push order, so the FIFO's
  // tail (between poll() and pop()) matches the value GPU's fifo_.push() returned for this
  // trigger — use it directly as our per-trigger sequence number.
  uint64_t pos = proxy_->fifo()->tail();

  std::shared_ptr<Host2DeviceSemaphore> semaphore = semaphores_[trigger.fields.semaphoreId];

  auto& conn = semaphore->connection();
  int maxWriteQueueSize = conn.getMaxWriteQueueSize();
  auto& numRequests = inflightRequests_[conn.impl_];

  auto put = [&]() {
    RegisteredMemory& dst = memories_[trigger.fields.dstMemoryId];
    RegisteredMemory& src = memories_[trigger.fields.srcMemoryId];
    conn.write(dst, trigger.fields.dstOffset, src, trigger.fields.srcOffset, trigger.fields.size);
    numRequests++;
  };
  auto signal = [&]() {
    semaphore->signal();
    numRequests++;
  };
  auto accumulate = [&]() {
    RegisteredMemory& dst = memories_[trigger.fields.dstMemoryId];
    // The operand is the full fst word, spanning the size and srcOffset fields.
    conn.accumulate(dst, trigger.fields.dstOffset, static_cast<int64_t>(trigger.fst));
    numRequests++;
  };

  bool flushRequested = false;
  switch (trigger.fields.type) {
    case TriggerPut:
      put();
      break;
    case TriggerSignal:
      signal();
      break;
    case TriggerFlush:
      flushRequested = true;
      break;
    case TriggerPutWithSignal:
      put();
      signal();
      break;
    case TriggerPutWithSignalAndFlush:
      put();
      signal();
      flushRequested = true;
      break;
    case TriggerAccumulate:
      accumulate();
      break;
    default:
      WARN(CONN, "unknown trigger opcode ", uint64_t(trigger.fields.type), ", ignoring the trigger");
      return ProxyHandlerResult::Continue;
  }

  if (flushRequested) {
    // Record this flush's FIFO position. The GPU caller is spinning on flushDonePos_ > pos;
    // progressFlushes() publishes pos+1 once the CQ drains. A later flush on the same connection
    // overwrites this entry, and the CQ drain completes them all at once.
    conn.impl_->requestFlush();
    pendingFlushPos_[conn.impl_] = pos;
    numRequests = 0;
  } else if (maxWriteQueueSize != -1 && numRequests >= maxWriteQueueSize) {
    conn.flush();  // flow-control flush stays blocking
    numRequests = 0;
  }

  return ProxyHandlerResult::Continue;
}

template <PortChannelBackend Backend>
MSCCLPP_API_CPP BasePortChannelDeviceHandle<Backend> BasePortChannel<Backend>::deviceHandle() const {
  if constexpr (Backend == PortChannelBackend::Device) {
    if (!semaphore_) {
      THROW(CONN, Error, ErrorCode::InvalidUsage,
            "BasePortChannel::deviceHandle() requires a PortDevice2DeviceSemaphore");
    }
    const auto semaphoreHandle = semaphore_->deviceHandle();
    auto& conn = BaseConnection::getImpl(semaphore_->connection());
    return BasePortChannelDeviceHandle<Backend>(semaphoreHandle, conn->getDeviceBackendInfo());
  } else {
    if (!semaphore_) {
      THROW(CONN, Error, ErrorCode::InvalidUsage, "BasePortChannel::deviceHandle() requires a Host2DeviceSemaphore");
    }
    auto& conn = BaseConnection::getImpl(semaphore_->connection());
    return BasePortChannelDeviceHandle<Backend>(semaphoreId_, semaphore_->deviceHandle(),
                                                proxy_->fifo()->deviceHandle(), conn->getFlushDonePtr());
  }
}

template <PortChannelBackend Backend>
MSCCLPP_API_CPP PortChannelDeviceHandle<Backend> PortChannel<Backend>::deviceHandle() const {
  BasePortChannelDeviceHandle<Backend> base = BasePortChannel<Backend>::deviceHandle();
  if constexpr (Backend == PortChannelBackend::Device) {
    auto& conn = BaseConnection::getImpl(this->semaphore_->connection());
    return PortChannelDeviceHandle<Backend>(base.semaphore_, base.device_, conn->getDeviceMemoryInfo(dstMemory_),
                                            conn->getDeviceMemoryInfo(srcMemory_));
  } else {
    return PortChannelDeviceHandle<Backend>(base.semaphoreId_, base.semaphore_, base.fifo_, dst_, src_,
                                            base.flushDonePos_);
  }
}

template struct BasePortChannel<PortChannelBackend::Host>;
template struct BasePortChannel<PortChannelBackend::Device>;
template struct PortChannel<PortChannelBackend::Host>;
template struct PortChannel<PortChannelBackend::Device>;

void ProxyService::progressFlushes() {
  for (auto it = pendingFlushPos_.begin(); it != pendingFlushPos_.end();) {
    if (it->first->progressFlush()) {
      // CQ drained: publish pos+1 to unblock GPU waiters whose own pos <= recorded pos.
      atomicStore(it->first->getFlushDonePtr(), it->second + 1, memoryOrderRelease);
      it = pendingFlushPos_.erase(it);
    } else {
      ++it;
    }
  }
}

}  // namespace mscclpp
