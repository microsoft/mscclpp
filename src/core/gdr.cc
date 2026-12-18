// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include "gdr.hpp"

#if defined(MSCCLPP_USE_GDRCOPY)

#include <gdrapi.h>
#include <unistd.h>

#include <mscclpp/env.hpp>
#include <mscclpp/gpu_utils.hpp>

#include "logger.hpp"

#ifndef GPU_PAGE_SHIFT
#define GPU_PAGE_SHIFT 16
#define GPU_PAGE_SIZE (1UL << GPU_PAGE_SHIFT)
#define GPU_PAGE_MASK (~(GPU_PAGE_SIZE - 1))
#endif

// mscclpp's GDRCopy path uses gdr_pin_buffer_v2, which was added to the gdrdrv kernel module
// in 2.5. Older modules return ENOTTY for the v2 ioctl, surfacing as a confusing "ret=25"
// failure deep inside GdrMap. Refuse early with a clear status when the loaded module is older.
#define MSCCLPP_GDRDRV_MIN_MAJOR 2
#define MSCCLPP_GDRDRV_MIN_MINOR 5

namespace mscclpp {

// GdrContext

class GdrContext {
 public:
  GdrContext();
  ~GdrContext();

  GdrContext(const GdrContext&) = delete;
  GdrContext& operator=(const GdrContext&) = delete;

  GdrStatus status() const { return status_; }
  gdr_t handle() const { return handle_; }
  int driverMajor() const { return driverMajor_; }
  int driverMinor() const { return driverMinor_; }

 private:
  GdrStatus status_;
  gdr_t handle_;
  int driverMajor_;
  int driverMinor_;
};

static std::shared_ptr<GdrContext> gdrContext() {
  static auto instance = std::make_shared<GdrContext>();
  return instance;
}

GdrStatus gdrStatus() { return gdrContext()->status(); }

bool gdrEnabled() { return gdrStatus() == GdrStatus::Ok; }

std::string gdrStatusMessage() {
  auto ctx = gdrContext();
  switch (ctx->status()) {
    case GdrStatus::Ok:
      return "GDRCopy initialized successfully";
    case GdrStatus::NotBuilt:
      return "mscclpp was not built with GDRCopy support (MSCCLPP_USE_GDRCOPY not set)";
    case GdrStatus::Disabled:
      return "GDRCopy is disabled via MSCCLPP_FORCE_DISABLE_GDR environment variable";
    case GdrStatus::DriverMissing:
      return "GDRCopy kernel driver is not loaded (/dev/gdrdrv not found)";
    case GdrStatus::OpenFailed:
      return "gdr_open() failed; GDRCopy driver may be misconfigured";
    case GdrStatus::KernelTooOld:
      return "gdrdrv kernel module " + std::to_string(ctx->driverMajor()) + "." + std::to_string(ctx->driverMinor()) +
             " is older than the required minimum (" + std::to_string(MSCCLPP_GDRDRV_MIN_MAJOR) + "." +
             std::to_string(MSCCLPP_GDRDRV_MIN_MINOR) + "); reinstall gdrcopy (e.g. v2.5.2) on the host";
    default:
      return "unknown GDRCopy status";
  }
}

GdrContext::GdrContext() : status_(GdrStatus::Disabled), handle_(nullptr), driverMajor_(0), driverMinor_(0) {
  if (env()->forceDisableGdr) {
    INFO(GPU, "GDRCopy disabled via MSCCLPP_FORCE_DISABLE_GDR");
    status_ = GdrStatus::Disabled;
    return;
  }

  // Auto-detect: check if driver is available
  if (access("/dev/gdrdrv", F_OK) != 0) {
    INFO(GPU, "GDRCopy driver not detected, disabling GDRCopy");
    status_ = GdrStatus::DriverMissing;
    return;
  }

  handle_ = gdr_open();
  if (handle_ == nullptr) {
    INFO(GPU, "gdr_open() failed, disabling GDRCopy");
    status_ = GdrStatus::OpenFailed;
    return;
  }

  // Reject kernel modules older than the minimum required for gdr_pin_buffer_v2.
  // Without this, GdrMap would later fail deep inside the v2 ioctl with ENOTTY (ret=25).
  if (gdr_driver_get_version(handle_, &driverMajor_, &driverMinor_) != 0) {
    INFO(GPU, "gdr_driver_get_version() failed; cannot verify kernel module version, disabling GDRCopy");
    gdr_close(handle_);
    handle_ = nullptr;
    status_ = GdrStatus::KernelTooOld;
    return;
  }
  if (driverMajor_ < MSCCLPP_GDRDRV_MIN_MAJOR ||
      (driverMajor_ == MSCCLPP_GDRDRV_MIN_MAJOR && driverMinor_ < MSCCLPP_GDRDRV_MIN_MINOR)) {
    WARN(GPU, "gdrdrv kernel module ", driverMajor_, ".", driverMinor_, " predates the v2 pin-buffer ioctl (need ",
         MSCCLPP_GDRDRV_MIN_MAJOR, ".", MSCCLPP_GDRDRV_MIN_MINOR, "+); disabling GDRCopy");
    gdr_close(handle_);
    handle_ = nullptr;
    status_ = GdrStatus::KernelTooOld;
    return;
  }

  int libMajor = 0, libMinor = 0;
  gdr_runtime_get_version(&libMajor, &libMinor);
  status_ = GdrStatus::Ok;
  INFO(GPU, "GDRCopy initialized: libgdrapi ", libMajor, ".", libMinor, ", gdrdrv ", driverMajor_, ".", driverMinor_);
}

GdrContext::~GdrContext() {
  if (handle_ != nullptr) {
    gdr_close(handle_);
    handle_ = nullptr;
  }
}

// GdrMap::Impl — real implementation with GDRCopy

static GdrMappingType toGdrMappingType(gdr_mapping_type_t type) {
  switch (type) {
    case GDR_MAPPING_TYPE_WC:
      return GdrMappingType::Wc;
    case GDR_MAPPING_TYPE_CACHING:
      return GdrMappingType::Caching;
    case GDR_MAPPING_TYPE_DEVICE:
      return GdrMappingType::Device;
    default:
      return GdrMappingType::None;
  }
}

struct GdrMap::Impl {
  std::shared_ptr<GdrContext> ctx;
  std::shared_ptr<void> gpuMem;
  gdr_mh_t mh;
  void* barPtr;
  uint64_t* hostDstPtr;
  size_t mappedSize;
  GdrMappingType mappingType;
};

GdrMap::GdrMap(std::shared_ptr<void> gpuMem, int deviceId) : pimpl_(std::make_unique<Impl>()) {
  pimpl_->ctx = gdrContext();
  pimpl_->gpuMem = std::move(gpuMem);
  pimpl_->mh = {};
  pimpl_->barPtr = nullptr;
  pimpl_->hostDstPtr = nullptr;
  pimpl_->mappedSize = 0;
  pimpl_->mappingType = GdrMappingType::None;

  if (!pimpl_->ctx->handle()) {
    THROW(GPU, Error, ErrorCode::InvalidUsage, "GDRCopy is not enabled: ", gdrStatusMessage());
  }
  if (!pimpl_->gpuMem) {
    THROW(GPU, Error, ErrorCode::InvalidUsage, "Cannot create GDRCopy mapping for null GPU memory pointer");
  }

  // Ensure CUDA device context is active for gdr_pin_buffer
  CudaDeviceGuard deviceGuard(deviceId);

  uint64_t gpuAddr = reinterpret_cast<uint64_t>(pimpl_->gpuMem.get());
  // Align to GPU page boundary and pin one page around the target address
  unsigned long alignedAddr = gpuAddr & GPU_PAGE_MASK;
  unsigned long pageOffset = gpuAddr - alignedAddr;
  pimpl_->mappedSize = GPU_PAGE_SIZE;

  // Pin the GPU memory for a PCIe BAR1 mapping.
  // On coherent CPU-GPU platforms (e.g., Grace-Blackwell GB200 / Grace-Hopper GH200),
  // GDR_PIN_FLAG_DEFAULT (0) maps GPU memory over NVLink-C2C (GDR_MAPPING_TYPE_CACHING), which
  // bypasses PCIe ordering with NIC RDMA writes and causes silent data corruption. We must
  // require GDR_PIN_FLAG_FORCE_PCIE and fail loudly if it cannot be honored (never fall back to
  // flags=0). On non-coherent PCIe platforms (e.g., x86), default mappings already use PCIe BAR1
  // (GDR_MAPPING_TYPE_WC/DEVICE), whereas GDR_PIN_FLAG_FORCE_PCIE is rejected by the NVIDIA
  // driver with NV_ERR_NOT_SUPPORTED.
  int isCoherent = 0;
  MSCCLPP_CUDATHROW(cudaDeviceGetAttribute(&isCoherent, cudaDevAttrPageableMemoryAccessUsesHostPageTables, deviceId));
  uint32_t pinFlags = isCoherent ? GDR_PIN_FLAG_FORCE_PCIE : GDR_PIN_FLAG_DEFAULT;

  int ret = gdr_pin_buffer_v2(pimpl_->ctx->handle(), alignedAddr, pimpl_->mappedSize, pinFlags, &pimpl_->mh);
  if (ret != 0) {
    if (isCoherent) {
      THROW(GPU, Error, ErrorCode::InternalError, "gdr_pin_buffer_v2 with GDR_PIN_FLAG_FORCE_PCIE failed (ret=", ret,
            ") for addr ", (void*)gpuAddr, "; gdrdrv ", pimpl_->ctx->driverMajor(), ".", pimpl_->ctx->driverMinor(),
            ". On coherent C2C platforms (e.g., GB200/GH200), a forced PCIe BAR1 mapping is required for ordering "
            "with NIC RDMA writes and falling back to NVLink-C2C (flags=0) is unsafe. "
            "Common causes: ret==12 (ENOMEM) if PCIe BAR1 P2P mapping space is exhausted; "
            "ret==22 (EINVAL), 524 (ENOTSUPP), or 95 (EOPNOTSUPP) if the GPU driver (< r570), gdrdrv build "
            "(e.g., use_persistent_mapping=0), MIG configuration, or platform does not support forced BAR1 mappings; "
            "or GPU memory not allocated with cudaMalloc.");
    }
    // ENOTTY (25) here means the loaded gdrdrv kernel module doesn't recognise the v2 ioctl
    // — GdrContext's version gate normally catches that earlier, so reaching here implies
    // a real allocator or driver problem.
    THROW(GPU, Error, ErrorCode::InternalError, "gdr_pin_buffer_v2 failed (ret=", ret, ") for addr ", (void*)gpuAddr,
          "; gdrdrv ", pimpl_->ctx->driverMajor(), ".", pimpl_->ctx->driverMinor(),
          ". If ret==25 (ENOTTY), the kernel module is too old; otherwise ensure the GPU memory is "
          "allocated with cudaMalloc (not cuMemCreate/cuMemMap).");
  }

  ret = gdr_map(pimpl_->ctx->handle(), pimpl_->mh, &pimpl_->barPtr, pimpl_->mappedSize);
  if (ret != 0) {
    (void)gdr_unpin_buffer(pimpl_->ctx->handle(), pimpl_->mh);
    THROW(GPU, Error, ErrorCode::InternalError, "gdr_map failed (ret=", ret, ") for addr ", (void*)gpuAddr);
  }

  // Verify that the established mapping is a PCIe BAR1 mapping (WC or DEVICE), never a coherent
  // CPU-cacheable mapping (CACHING / NVLink-C2C), which would break ordering with NIC RDMA writes.
  gdr_info_v2_t info = {};
  ret = gdr_get_info_v2(pimpl_->ctx->handle(), pimpl_->mh, &info);
  if (ret != 0) {
    (void)gdr_unmap(pimpl_->ctx->handle(), pimpl_->mh, pimpl_->barPtr, pimpl_->mappedSize);
    (void)gdr_unpin_buffer(pimpl_->ctx->handle(), pimpl_->mh);
    THROW(GPU, Error, ErrorCode::InternalError, "gdr_get_info_v2 failed (ret=", ret, ") for addr ", (void*)gpuAddr);
  }

  const char* mappingTypeStr = nullptr;
  if (gdr_get_mapping_type_string(info.mapping_type, &mappingTypeStr) != 0 || mappingTypeStr == nullptr) {
    mappingTypeStr = "unknown";
  }
  if (info.mapping_type != GDR_MAPPING_TYPE_WC && info.mapping_type != GDR_MAPPING_TYPE_DEVICE) {
    (void)gdr_unmap(pimpl_->ctx->handle(), pimpl_->mh, pimpl_->barPtr, pimpl_->mappedSize);
    (void)gdr_unpin_buffer(pimpl_->ctx->handle(), pimpl_->mh);
    THROW(GPU, Error, ErrorCode::InternalError, "GDRCopy produced non-PCIe mapping type '", mappingTypeStr, "' (",
          static_cast<int>(info.mapping_type), ") for addr ", (void*)gpuAddr,
          "; a PCIe BAR1 mapping (WC/DEVICE) is required for ordering with NIC RDMA writes.");
  }

  pimpl_->mappingType = toGdrMappingType(info.mapping_type);
  pimpl_->hostDstPtr = reinterpret_cast<uint64_t*>(reinterpret_cast<char*>(pimpl_->barPtr) + pageOffset);

  INFO(GPU, "GDRCopy mapping established: GPU addr ", (void*)gpuAddr, " -> host ptr ", (const void*)pimpl_->hostDstPtr,
       " (mapping_type=", mappingTypeStr, ", force_pcie=", isCoherent ? 1 : 0, ")");
}

GdrMap::~GdrMap() {
  if (pimpl_) {
    if (pimpl_->barPtr != nullptr) {
      (void)gdr_unmap(pimpl_->ctx->handle(), pimpl_->mh, pimpl_->barPtr, pimpl_->mappedSize);
    }
    if (pimpl_->hostDstPtr != nullptr) {
      (void)gdr_unpin_buffer(pimpl_->ctx->handle(), pimpl_->mh);
    }
  }
}

bool GdrMap::valid() const { return pimpl_ && pimpl_->hostDstPtr != nullptr; }

uint64_t* GdrMap::hostPtr() const { return pimpl_ ? pimpl_->hostDstPtr : nullptr; }

GdrMappingType GdrMap::mappingType() const { return pimpl_ ? pimpl_->mappingType : GdrMappingType::None; }

void GdrMap::copyTo(const void* src, size_t size) { gdr_copy_to_mapping(pimpl_->mh, pimpl_->hostDstPtr, src, size); }

void GdrMap::copyFrom(void* dst, size_t size) const {
  gdr_copy_from_mapping(pimpl_->mh, dst, pimpl_->hostDstPtr, size);
}

}  // namespace mscclpp

#else  // !defined(MSCCLPP_USE_GDRCOPY)

namespace mscclpp {

GdrStatus gdrStatus() { return GdrStatus::NotBuilt; }

bool gdrEnabled() { return false; }

std::string gdrStatusMessage() { return "mscclpp was not built with GDRCopy support (MSCCLPP_USE_GDRCOPY not set)"; }

// GdrMap::Impl — stub (no GDRCopy)

struct GdrMap::Impl {};

GdrMap::GdrMap(std::shared_ptr<void> /*gpuMem*/, int /*deviceId*/) {}

GdrMap::~GdrMap() = default;

bool GdrMap::valid() const { return false; }

uint64_t* GdrMap::hostPtr() const { return nullptr; }

GdrMappingType GdrMap::mappingType() const { return GdrMappingType::None; }

void GdrMap::copyTo(const void* /*src*/, size_t /*size*/) {}

void GdrMap::copyFrom(void* /*dst*/, size_t /*size*/) const {}

}  // namespace mscclpp

#endif  // !defined(MSCCLPP_USE_GDRCOPY)
