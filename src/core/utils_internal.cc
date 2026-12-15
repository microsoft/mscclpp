// Copyright (c) Microsoft Corporation.
// Licensed under the MIT license.

#include "utils_internal.hpp"

#include <signal.h>
#include <unistd.h>

#if defined(MSCCLPP_USE_CUDA)
#include <nvml.h>
#endif

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <mscclpp/env.hpp>
#include <mscclpp/errors.hpp>
#include <mscclpp/gpu_utils.hpp>
#include <sstream>
#include <string>

#include "debug.h"

// Throw upon SIGALRM.
static void sigalrmTimeoutHandler(int) {
  signal(SIGALRM, SIG_IGN);
  throw mscclpp::Error("Timer timed out", mscclpp::ErrorCode::Timeout);
}

constexpr char HOSTID_FILE[32] = "/proc/sys/kernel/random/boot_id";

static bool matchIf(std::string_view name, std::string_view prefix, bool matchExact) {
  return matchExact ? (name == prefix) : name.starts_with(prefix);
}

static bool matchPort(const int port1, const int port2) {
  if (port1 == -1) return true;
  if (port2 == -1) return true;
  if (port1 == port2) return true;
  return false;
}

namespace mscclpp {

Timer::Timer(int timeout) { set(timeout); }

Timer::~Timer() {
  if (timeout_ > 0) {
    alarm(0);
    signal(SIGALRM, SIG_DFL);
  }
}

int64_t Timer::elapsed() const {
  auto end = std::chrono::steady_clock::now();
  return std::chrono::duration_cast<std::chrono::microseconds>(end - start_).count();
}

void Timer::set(int timeout) {
  timeout_ = timeout;
  if (timeout > 0) {
    signal(SIGALRM, sigalrmTimeoutHandler);
    alarm(timeout);
  }
  start_ = std::chrono::steady_clock::now();
}

void Timer::reset() { set(timeout_); }

void Timer::print(const std::string& name) {
  auto us = elapsed();
  std::stringstream ss;
  ss << name << ": " << us << " us\n";
  std::cout << ss.str();
}

std::string int64ToBusId(int64_t id) {
  char busId[20];
  std::snprintf(busId, sizeof(busId), "%04lx:%02lx:%02lx.%01lx", (id) >> 20, (id & 0xff000) >> 12, (id & 0xff0) >> 4,
                (id & 0xf));
  return std::string(busId);
}

int64_t busIdToInt64(const std::string busId) {
  char hexStr[17];  // Longest possible int64 hex string + null terminator.
  size_t hexOffset = 0;
  for (size_t i = 0; hexOffset < sizeof(hexStr) - 1 && i < busId.length(); ++i) {
    char c = busId[i];
    if (c == '.' || c == ':') continue;
    if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'F') || (c >= 'a' && c <= 'f')) {
      hexStr[hexOffset++] = busId[i];
    } else
      break;
  }
  hexStr[hexOffset] = '\0';
  return std::strtol(hexStr, NULL, 16);
}

uint64_t getHash(const char* string, int n) {
  // Based on DJB2a, result = result * 33 ^ char
  uint64_t result = 5381;
  for (int c = 0; c < n; c++) {
    result = ((result << 5) + result) ^ string[c];
  }
  return result;
}

/* Generate a hash of the unique identifying string for this host
 * that will be unique for both bare-metal and container instances
 * Equivalent of a hash of;
 *
 * $(hostname)$(cat /proc/sys/kernel/random/boot_id)
 *
 * This string can be overridden by using the MSCCLPP_HOSTID env var.
 */
uint64_t computeHostHash(void) {
  const size_t hashLen = 1024;
  char hostHash[hashLen];

  memset(hostHash, 0, hashLen);

  std::string hostName = getHostName(hashLen, '\0');
  strncpy(hostHash, hostName.c_str(), hostName.size());

  std::string hostid = env()->hostid;
  if (hostid != "") {
    strncpy(hostHash, hostid.c_str(), hashLen);
  } else if (hostName.size() < hashLen) {
    std::ifstream file(HOSTID_FILE, std::ios::binary);
    if (file.is_open()) {
      file.read(hostHash + hostName.size(), hashLen - hostName.size());
    }
  }

  // Make sure the string is terminated
  hostHash[sizeof(hostHash) - 1] = '\0';
  TRACE(MSCCLPP_INIT, "unique hostname '%s'", hostHash);
  return getHash(hostHash, strlen(hostHash));
}

uint64_t getHostHash(void) {
  thread_local std::unique_ptr<uint64_t> hostHash = std::make_unique<uint64_t>(computeHostHash());
  // avoid crash on static destruction
  if (hostHash == nullptr) {
    hostHash = std::make_unique<uint64_t>(computeHostHash());
  }
  return *hostHash;
}

/* Generate a hash of the unique identifying string for this process
 * that will be unique for both bare-metal and container instances
 * Equivalent of a hash of;
 *
 * $$ $(readlink /proc/self/ns/pid)
 */
uint64_t computePidHash(void) {
  char pname[1024];
  // Start off with our pid ($$)
  std::snprintf(pname, sizeof(pname), "%ld", (long)getpid());
  int plen = strlen(pname);
  int len = readlink("/proc/self/ns/pid", pname + plen, sizeof(pname) - 1 - plen);
  if (len < 0) len = 0;

  pname[plen + len] = '\0';
  TRACE(MSCCLPP_INIT, "unique PID '%s'", pname);

  return getHash(pname, strlen(pname));
}

uint64_t getPidHash(void) {
  thread_local std::unique_ptr<uint64_t> pidHash = std::make_unique<uint64_t>(computePidHash());
  // avoid crash on static destruction
  if (pidHash == nullptr) {
    pidHash = std::make_unique<uint64_t>(computePidHash());
  }
  return *pidHash;
}

#if defined(MSCCLPP_USE_CUDA) && defined(NVML_GPU_FABRIC_UUID_LEN)
namespace {

class NvmlState {
 public:
  NvmlState() : initialized_(nvmlInit_v2() == NVML_SUCCESS) {}

  NvmlState(const NvmlState&) = delete;
  NvmlState& operator=(const NvmlState&) = delete;
  NvmlState(NvmlState&&) = delete;
  NvmlState& operator=(NvmlState&&) = delete;

  ~NvmlState() {
    if (initialized_) {
      (void)nvmlShutdown();
    }
  }

  bool isInitialized() const { return initialized_; }

 private:
  bool initialized_ = false;
};

template <typename FabricInfo>
uint64_t getFabricHash(const FabricInfo& fabricInfo) {
  char hashData[NVML_GPU_FABRIC_UUID_LEN + sizeof(fabricInfo.cliqueId)];
  std::memcpy(hashData, fabricInfo.clusterUuid, NVML_GPU_FABRIC_UUID_LEN);
  std::memcpy(hashData + NVML_GPU_FABRIC_UUID_LEN, &fabricInfo.cliqueId, sizeof(fabricInfo.cliqueId));
  return getHash(hashData, sizeof(hashData));
}

bool tryGetNvmlIpcDomainHash(uint64_t& ipcDomainHash) {
  // Use the current CUDA device; callers must set the rank's device before querying.
  int deviceId;
  char pciBusId[] = "00000000:00:00.0";
  if (cudaGetDevice(&deviceId) != cudaSuccess ||
      cudaDeviceGetPCIBusId(pciBusId, sizeof(pciBusId), deviceId) != cudaSuccess) {
    return false;
  }

  static NvmlState nvml;
  nvmlDevice_t nvmlDevice;
  if (!nvml.isInitialized() || nvmlDeviceGetHandleByPciBusId_v2(pciBusId, &nvmlDevice) != NVML_SUCCESS) {
    return false;
  }

#if defined(nvmlGpuFabricInfo_v2)
  nvmlGpuFabricInfoV_t fabricInfo = {};
  fabricInfo.version = nvmlGpuFabricInfo_v2;
  nvmlReturn_t result = nvmlDeviceGetGpuFabricInfoV(nvmlDevice, &fabricInfo);
#else
  nvmlGpuFabricInfo_t fabricInfo = {};
  nvmlReturn_t result = nvmlDeviceGetGpuFabricInfo(nvmlDevice, &fabricInfo);
#endif
  if (result != NVML_SUCCESS || fabricInfo.state != NVML_GPU_FABRIC_STATE_COMPLETED ||
      fabricInfo.status != NVML_SUCCESS) {
    return false;
  }
  const char emptyClusterUuid[NVML_GPU_FABRIC_UUID_LEN] = {};
  if (std::memcmp(fabricInfo.clusterUuid, emptyClusterUuid, sizeof(emptyClusterUuid)) == 0) {
    return false;
  }

  ipcDomainHash = getFabricHash(fabricInfo);
  return true;
}

}  // namespace
#endif

uint64_t getIpcDomainHash(void) {
#if defined(MSCCLPP_USE_CUDA) && defined(NVML_GPU_FABRIC_UUID_LEN)
  uint64_t ipcDomainHash;
  if (tryGetNvmlIpcDomainHash(ipcDomainHash)) {
    return ipcDomainHash;
  }
#endif
  return getHostHash();
}

int parsePort(std::string_view portStr) {
  while (!portStr.empty() && std::isspace(static_cast<unsigned char>(portStr.front()))) {
    portStr.remove_prefix(1);
  }
  if (portStr.starts_with('+')) portStr.remove_prefix(1);
  int port = 0;
  std::from_chars(portStr.data(), portStr.data() + portStr.size(), port);
  return port;
}

std::vector<netIf> parseStringList(std::string_view input, size_t maxList) {
  std::vector<netIf> ifList;
  if (input.empty() || maxList == 0) return ifList;

  size_t pos = 0;
  while (pos <= input.size() && ifList.size() < maxList) {
    const size_t comma = input.find(',', pos);
    const std::string_view token =
        (comma == std::string_view::npos) ? input.substr(pos) : input.substr(pos, comma - pos);

    const size_t colon = token.find(':');
    const std::string_view prefix = token.substr(0, colon);
    if (!prefix.empty()) {
      const int port = (colon == std::string_view::npos) ? -1 : parsePort(token.substr(colon + 1));
      ifList.push_back({std::string(prefix), port});
    }

    if (comma == std::string_view::npos) break;
    pos = comma + 1;
  }
  return ifList;
}

bool matchIfList(std::string_view name, int port, const std::vector<netIf>& ifList, bool matchExact) {
  // Make an exception for the case where no user list is defined
  if (ifList.empty()) return true;

  return std::any_of(ifList.begin(), ifList.end(), [&](const netIf& entry) {
    return matchIf(name, entry.prefix, matchExact) && matchPort(port, entry.port);
  });
}

/* get any bytes of random data from /dev/urandom */
void getRandomData(void* buffer, size_t bytes) {
  if (bytes > 0) {
    const size_t one = 1UL;
    FILE* fp = fopen("/dev/urandom", "r");
    if (buffer == NULL || fp == NULL || fread(buffer, bytes, one, fp) != one) {
      throw Error("Failed to read random data", ErrorCode::SystemError);
    }
    if (fp) fclose(fp);
  }
}

TokenPool::TokenPool(size_t nToken) : nToken_(nToken) {
#if (CUDA_NVLS_API_AVAILABLE)
  tokens_ = detail::gpuCallocPhysicalShared<uint64_t>(
      nToken, detail::getCuAllocationGranularity(CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  MSCCLPP_CUTHROW(cuMemGetAddressRange((CUdeviceptr*)(&baseAddr_), NULL, (CUdeviceptr)tokens_.get()));
  size_t nElems = (nToken + (UINT64_WIDTH - 1)) / UINT64_WIDTH;
  allocationMap_.resize(nElems, 0);
  tailMask_ = (nToken % UINT64_WIDTH) ? ((1UL << (nToken % UINT64_WIDTH)) - 1) : ~0UL;
#else
  throw Error("TokenPool only available on GPUs with NVLS support", ErrorCode::InvalidUsage);
#endif
}

std::shared_ptr<uint64_t> TokenPool::getToken() {
  auto deleter = [self = shared_from_this()](uint64_t* token) {
    // Zero the slot on release so the next allocator hands out a clean
    // semaphore counter (matches a freshly-allocated slot).
    mscclpp::gpuMemset(token, 0, sizeof(uint64_t));
    size_t index = (token - self->baseAddr_) / UINT64_WIDTH;
    size_t bit = (token - self->baseAddr_) % UINT64_WIDTH;
    uint64_t mask = 1UL << bit;
    self->allocationMap_[index] &= ~mask;
  };

  size_t size = allocationMap_.size();
  for (size_t i = 0; i < size; i++) {
    uint64_t ullong = allocationMap_[i].to_ullong();
    uint64_t mask = (i + 1 == size) ? tailMask_ : ~0ULL;
    uint64_t holes = (~ullong) & mask;
    if (!holes) continue;
    for (int bit = 0; bit < UINT64_WIDTH; bit++) {
      if (holes & (1UL << bit)) {
        allocationMap_[i].set(bit);
        INFO(MSCCLPP_ALLOC, "TokenPool allocated token at addr %p", baseAddr_ + i * UINT64_WIDTH + bit);
        return std::shared_ptr<uint64_t>(baseAddr_ + i * UINT64_WIDTH + bit, deleter);
      }
    }
  }
  throw Error("TokenPool is exhausted", ErrorCode::InternalError);
}

}  // namespace mscclpp
