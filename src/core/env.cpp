// Copyright (c) Microsoft Corporation.
// Licensed under the MIT license.

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

// clang-format off
#include <mscclpp/env.hpp>
#include <mscclpp/errors.hpp>
// clang-format on

#include "logger.hpp"

namespace {

bool parseEnvInt64(const char* envCstr, int64_t& parsedOut) {
  if (envCstr == nullptr || *envCstr == '\0') return false;
  errno = 0;
  char* endptr = nullptr;
  long long parsed = std::strtoll(envCstr, &endptr, 10);
  if (errno == ERANGE || endptr == envCstr || *endptr != '\0') return false;
  parsedOut = static_cast<int64_t>(parsed);
  return true;
}

}  // namespace

template <typename T>
T readEnv(const std::string& envName, const T& defaultValue) {
  const char* envCstr = getenv(envName.c_str());
  if (envCstr == nullptr) return defaultValue;
  if constexpr (std::is_same_v<T, int>) {
    return atoi(envCstr);
  } else if constexpr (std::is_same_v<T, int64_t>) {
    int64_t parsed = defaultValue;
    return parseEnvInt64(envCstr, parsed) ? parsed : defaultValue;
  } else if constexpr (std::is_same_v<T, bool>) {
    return (std::string(envCstr) != "0");
  } else {
    return T(envCstr);
  }
}

template <typename T>
void readAndSetEnv(const std::string& envName, T& env) {
  const char* envCstr = getenv(envName.c_str());
  if (envCstr == nullptr) return;
  if constexpr (std::is_same_v<T, int>) {
    env = atoi(envCstr);
  } else if constexpr (std::is_same_v<T, bool>) {
    env = (std::string(envCstr) != "0");
  } else {
    env = std::string(envCstr);
  }
}

template <typename T>
void logEnv(const std::string& envName, const T& env) {
  if (!getenv(envName.c_str())) return;
  INFO(mscclpp::ENV, envName, "=", env);
}

namespace mscclpp {

Env::Env()
    : debug(readEnv<std::string>("MSCCLPP_DEBUG", "")),
      debugSubsys(readEnv<std::string>("MSCCLPP_DEBUG_SUBSYS", "")),
      debugFile(readEnv<std::string>("MSCCLPP_DEBUG_FILE", "")),
      logLevel(readEnv<std::string>("MSCCLPP_LOG_LEVEL", "ERROR")),
      logSubsys(readEnv<std::string>("MSCCLPP_LOG_SUBSYS", "ALL")),
      logFile(readEnv<std::string>("MSCCLPP_LOG_FILE", "")),
      hcaDevices(readEnv<std::string>("MSCCLPP_HCA_DEVICES", "")),
      ibvSo(readEnv<std::string>("MSCCLPP_IBV_SO", "")),
      ibvMode(readEnv<std::string>("MSCCLPP_IBV_MODE", "host")),
      hostid(readEnv<std::string>("MSCCLPP_HOSTID", "")),
      socketFamily(readEnv<std::string>("MSCCLPP_SOCKET_FAMILY", "")),
      socketIfname(readEnv<std::string>("MSCCLPP_SOCKET_IFNAME", "")),
      commId(readEnv<std::string>("MSCCLPP_COMM_ID", "")),
      cacheDir(readEnv<std::string>("MSCCLPP_CACHE_DIR", readEnv<std::string>("HOME", "~") + "/.cache/mscclpp")),
      npkitDumpDir(readEnv<std::string>("MSCCLPP_NPKIT_DUMP_DIR", "")),
      cudaIpcUseDefaultStream(readEnv<bool>("MSCCLPP_CUDAIPC_USE_DEFAULT_STREAM", false)),
      ncclSharedLibPath(readEnv<std::string>("MSCCLPP_NCCL_LIB_PATH", "")),
      forceNcclFallbackOperation(readEnv<std::string>("MSCCLPP_FORCE_NCCL_FALLBACK_OPERATION", "")),
      ncclSymmetricMemory(readEnv<bool>("MSCCLPP_NCCL_SYMMETRIC_MEMORY", false)),
      forceDisableNvls(readEnv<bool>("MSCCLPP_FORCE_DISABLE_NVLS", false)),
      forceDisableGdr(readEnv<bool>("MSCCLPP_FORCE_DISABLE_GDR", false)),
      ibGidIndex(readEnv<int>("MSCCLPP_IB_GID_INDEX", 0)),
      gpunetioLl16Threshold(readEnv<int64_t>("MSCCLPP_GPUNETIO_LL16_THRESHOLD", -1)) {}

std::shared_ptr<Env> env() {
  static std::shared_ptr<Env> globalEnv = std::shared_ptr<Env>(new Env());
  static bool logged = false;
  if (!logged) {
    logged = true;
    // cannot log inside the constructor because of circular dependency
    logEnv("MSCCLPP_DEBUG", globalEnv->debug);
    logEnv("MSCCLPP_DEBUG_SUBSYS", globalEnv->debugSubsys);
    logEnv("MSCCLPP_DEBUG_FILE", globalEnv->debugFile);
    logEnv("MSCCLPP_LOG_LEVEL", globalEnv->logLevel);
    logEnv("MSCCLPP_LOG_SUBSYS", globalEnv->logSubsys);
    logEnv("MSCCLPP_LOG_FILE", globalEnv->logFile);
    logEnv("MSCCLPP_HCA_DEVICES", globalEnv->hcaDevices);
    logEnv("MSCCLPP_IBV_SO", globalEnv->ibvSo);
    logEnv("MSCCLPP_IBV_MODE", globalEnv->ibvMode);
    logEnv("MSCCLPP_HOSTID", globalEnv->hostid);
    logEnv("MSCCLPP_SOCKET_FAMILY", globalEnv->socketFamily);
    logEnv("MSCCLPP_SOCKET_IFNAME", globalEnv->socketIfname);
    logEnv("MSCCLPP_COMM_ID", globalEnv->commId);
    logEnv("MSCCLPP_CACHE_DIR", globalEnv->cacheDir);
    logEnv("MSCCLPP_NPKIT_DUMP_DIR", globalEnv->npkitDumpDir);
    logEnv("MSCCLPP_CUDAIPC_USE_DEFAULT_STREAM", globalEnv->cudaIpcUseDefaultStream);
    logEnv("MSCCLPP_NCCL_LIB_PATH", globalEnv->ncclSharedLibPath);
    logEnv("MSCCLPP_FORCE_NCCL_FALLBACK_OPERATION", globalEnv->forceNcclFallbackOperation);
    logEnv("MSCCLPP_NCCL_SYMMETRIC_MEMORY", globalEnv->ncclSymmetricMemory);
    logEnv("MSCCLPP_FORCE_DISABLE_NVLS", globalEnv->forceDisableNvls);
    logEnv("MSCCLPP_FORCE_DISABLE_GDR", globalEnv->forceDisableGdr);
    logEnv("MSCCLPP_IB_GID_INDEX", globalEnv->ibGidIndex);
    if (const char* rawLl16 = getenv("MSCCLPP_GPUNETIO_LL16_THRESHOLD")) {
      int64_t parsed = 0;
      if (!parseEnvInt64(rawLl16, parsed)) {
        WARN(mscclpp::ENV, "Invalid MSCCLPP_GPUNETIO_LL16_THRESHOLD='", rawLl16, "'; using default ",
             globalEnv->gpunetioLl16Threshold);
      }
    }
    logEnv("MSCCLPP_GPUNETIO_LL16_THRESHOLD", globalEnv->gpunetioLl16Threshold);
  }
  return globalEnv;
}

}  // namespace mscclpp
