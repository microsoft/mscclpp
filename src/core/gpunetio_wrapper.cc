// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#if defined(MSCCLPP_USE_CUDA) && defined(USE_IBVERBS)

#include "gpunetio_wrapper.hpp"

#include <dlfcn.h>

#include <mutex>
#include <string>

#include "logger.hpp"

#if !defined(MSCCLPP_GPUNETIO_LIB_NAME)
#error "MSCCLPP_GPUNETIO_LIB_NAME must be defined by the build system"
#endif

namespace mscclpp {

namespace {

std::string dlerrorString() {
  const char* err = ::dlerror();
  return err ? std::string(err) : std::string("unknown error");
}

// RTLD_LOCAL keeps the library's doca_* symbols out of the global scope, so they cannot interpose (or be interposed by)
// another DOCA library loaded in the process. The handle is intentionally never closed: GPUNetIO objects may be
// released during static destruction.
void* tryOpen(const std::string& path, std::string& errors) {
  void* handle = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle) {
    INFO(NET, "Loaded DOCA GPUNetIO host library ", path);
  } else {
    errors += "\n  " + path + ": " + dlerrorString();
  }
  return handle;
}

void* openGpuNetIoLibrary() {
  std::string errors;
  // Prefer the copy installed next to libmscclpp, so a GPUNetIO library elsewhere in the loader path is not used by
  // accident. When libmscclpp is linked statically, this is the directory of the consumer binary instead.
  Dl_info info;
  if (::dladdr(reinterpret_cast<void*>(&openGpuNetIoLibrary), &info) && info.dli_fname) {
    std::string self(info.dli_fname);
    auto pos = self.find_last_of('/');
    if (pos != std::string::npos) {
      void* handle = tryOpen(self.substr(0, pos + 1) + MSCCLPP_GPUNETIO_LIB_NAME, errors);
      if (handle) return handle;
    }
  }
  // Only the versioned name: an unversioned one could pick up an ABI-incompatible copy from another installation.
  void* handle = tryOpen(MSCCLPP_GPUNETIO_LIB_NAME, errors);
  if (handle) return handle;
  THROW(NET, Error, ErrorCode::SystemError,
        "IB Device mode requires the DOCA GPUNetIO host library, which could not be loaded. Install ",
        MSCCLPP_GPUNETIO_LIB_NAME,
        " next to libmscclpp, or add its directory to RPATH or LD_LIBRARY_PATH. Tried:", errors);
}

}  // namespace

const GpuNetIo::Table& GpuNetIo::table() {
  static std::once_flag once;
  static Table table;
  std::call_once(once, [] {
    void* handle = openGpuNetIoLibrary();
    Table resolved;
    std::string missing;
#define MSCCLPP_GPUNETIO_RESOLVE(func__)                                             \
  resolved.func__ = reinterpret_cast<decltype(&::func__)>(::dlsym(handle, #func__)); \
  if (!resolved.func__) missing += std::string(missing.empty() ? "" : ", ") + #func__;
    MSCCLPP_GPUNETIO_FUNCS(MSCCLPP_GPUNETIO_RESOLVE)
#undef MSCCLPP_GPUNETIO_RESOLVE
    if (!missing.empty()) {
      ::dlclose(handle);
      THROW(NET, Error, ErrorCode::SystemError,
            "The DOCA GPUNetIO library does not provide the API that MSCCL++ requires. Missing symbols: ", missing);
    }
    table = resolved;
  });
  return table;
}

}  // namespace mscclpp

#endif  // defined(MSCCLPP_USE_CUDA) && defined(USE_IBVERBS)
