// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include "doca_rcx.hpp"

#ifdef MSCCLPP_DOCA_MRC_NATIVE_EXPORT
#include "doca_mrc_qp.hpp"
#endif

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <doca_dev.h>
#include <doca_gpunetio.h>
#include <doca_gpunetio_verbs_def.h>
#include <doca_uar.h>
#include <doca_umem.h>
#include <doca_verbs.h>
#include <doca_verbs_bridge.h>
#include <doca_verbs_mp.h>
#include <infiniband/mlx5dv.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <iterator>
#include <mscclpp/gpu_utils.hpp>
#include <string_view>
#include <utility>
#include <vector>

#include "doca_checks.hpp"

namespace mscclpp::detail {
namespace {

bool useNativeMrcQps() {
  if (std::getenv("MSCCLPP_DOCA_RCX_QP_FACTORY"))
    THROW(NET, Error, ErrorCode::InvalidUsage,
          "MSCCLPP_DOCA_RCX_QP_FACTORY was renamed to MSCCLPP_DOCA_MRC_QP_FACTORY");
  const char* factory = std::getenv("MSCCLPP_DOCA_MRC_QP_FACTORY");
  if (!factory || std::strcmp(factory, "doca") == 0) return false;
  if (std::strcmp(factory, "mrc") != 0)
    THROW(NET, Error, ErrorCode::InvalidUsage, "MSCCLPP_DOCA_MRC_QP_FACTORY must be doca or mrc");
#ifdef MSCCLPP_DOCA_MRC_NATIVE_EXPORT
  return true;
#else
  THROW(NET, Error, ErrorCode::InvalidUsage,
        "Native-MRC QP export was not built; enable MSCCLPP_DOCA_MRC_NATIVE_EXPORT");
#endif
}

#if CUDA_VERSION < 12080 || !defined(MLX5DV_REG_DMABUF_ACCESS_DATA_DIRECT)
#error "SDK RCX Data Direct requires CUDA >= 12.8 and Data Direct-capable mlx5 headers"
#endif

void check(doca_error_t status, const char* operation) {
  MSCCLPP_DOCA_THROW(status, std::string_view(operation), ": ", std::string_view(doca_error_get_descr(status)));
}

void checkSystem(int error, const char* operation) {
  if (error != 0) THROW(NET, SysError, error, std::string_view(operation));
}

void checkIb(int error, const char* operation) {
  if (error != 0) THROW(NET, IbError, error, std::string_view(operation));
}

template <typename T>
class Resource {
 public:
  Resource(const char* name, std::function<doca_error_t(T*)> destroy) : name_(name), destroy_(std::move(destroy)) {}
  ~Resource() {
    if (value_) {
      const auto status = destroy_(value_);
      if (status != DOCA_SUCCESS) {
        std::fprintf(stderr, "%s: %s; refusing to release dependent resources\n", name_, doca_error_get_descr(status));
        std::terminate();
      }
    }
  }
  Resource(const Resource&) = delete;
  Resource& operator=(const Resource&) = delete;
  T* get() const { return value_; }
  T** out() {
    if (value_) THROW(NET, Error, ErrorCode::InternalError, std::string_view(name_), ": resource already initialized");
    return &value_;
  }
  void close() {
    if (value_) {
      check(destroy_(value_), name_);
      value_ = nullptr;
    }
  }

 private:
  const char* name_;
  std::function<doca_error_t(T*)> destroy_;
  T* value_ = nullptr;
};

size_t pageSize() {
  const long page = sysconf(_SC_PAGESIZE);
  if (page <= 0) THROW(NET, Error, ErrorCode::SystemError, "sysconf(_SC_PAGESIZE) failed");
  return static_cast<size_t>(page);
}

doca_mtu_size mtuFromBytes(uint32_t bytes) {
  switch (bytes) {
    case 256:
      return DOCA_MTU_SIZE_256_BYTES;
    case 512:
      return DOCA_MTU_SIZE_512_BYTES;
    case 1024:
      return DOCA_MTU_SIZE_1K_BYTES;
    case 2048:
      return DOCA_MTU_SIZE_2K_BYTES;
    case 4096:
      return DOCA_MTU_SIZE_4K_BYTES;
    default:
      THROW(NET, Error, ErrorCode::InvalidUsage, "Invalid RCX path MTU");
  }
}

struct GpuRegion {
  doca_gpu* gpu = nullptr;
  Resource<void> memory{"doca_gpu_mem_free", [this](void* ptr) { return doca_gpu_mem_free(gpu, ptr); }};
  Resource<doca_umem> umem{"doca_umem_destroy", doca_umem_destroy};

  void allocate(doca_gpu* owner, doca_dev* device, size_t bytes) {
    gpu = owner;
    const size_t page = pageSize();
    const size_t size = ((bytes + page - 1) / page) * page;
    check(doca_gpu_mem_alloc(gpu, size, page, DOCA_GPU_MEM_TYPE_GPU, memory.out(), nullptr), "doca_gpu_mem_alloc");
    MSCCLPP_CUDATHROW(cudaMemset(memory.get(), 0, size));
    check(doca_umem_gpu_create(gpu, device, memory.get(), size, DOCA_ACCESS_FLAG_LOCAL_READ_WRITE, umem.out()),
          "doca_umem_gpu_create(queue)");
  }
  void close() {
    umem.close();
    memory.close();
  }
};

}  // namespace

struct DocaRcxMemory::Impl {
  std::shared_ptr<void> owner;
  uint64_t logicalAddress = 0;
  size_t logicalBytes = 0;
  int fd = -1;
  ibv_mr* mr = nullptr;

  ~Impl() {
    if (mr) {
      const int error = ibv_dereg_mr(mr);
      if (error != 0) {
        std::fprintf(stderr, "ibv_dereg_mr(Data Direct): %s; refusing to free allocation\n", std::strerror(error));
        std::terminate();
      }
    }
    if (fd >= 0 && ::close(fd) != 0) {
      std::perror("close(Data Direct DMA-BUF)");
      std::terminate();
    }
  }

  void initialize(ibv_pd* pd, size_t offset, size_t bytes) {
    char path[IBV_SYSFS_PATH_MAX + 1]{};
    checkSystem(mlx5dv_get_data_direct_sysfs_path(pd->context, path, sizeof(path)), "Data Direct device required");
    const auto ownerAddress = reinterpret_cast<CUdeviceptr>(owner.get());
    CUdeviceptr allocationBase = 0;
    size_t allocationBytes = 0;
    MSCCLPP_CUTHROW(cuMemGetAddressRange(&allocationBase, &allocationBytes, ownerAddress));
    if (ownerAddress < allocationBase || ownerAddress - allocationBase >= allocationBytes ||
        offset > allocationBytes - (ownerAddress - allocationBase) ||
        bytes > allocationBytes - (ownerAddress - allocationBase) - offset) {
      THROW(NET, Error, ErrorCode::InvalidUsage, "Logical Data Direct region exceeds its CUDA allocation");
    }
    logicalAddress = ownerAddress + offset;
    logicalBytes = bytes;
    const size_t page = pageSize();
    const auto registrationBase = logicalAddress - logicalAddress % page;
    const size_t registrationOffset = logicalAddress - registrationBase;
    if (registrationBase < allocationBase) {
      THROW(NET, Error, ErrorCode::InvalidUsage, "CUDA allocation does not contain the page-aligned Data Direct base");
    }
    const size_t available = allocationBytes - (registrationBase - allocationBase);
    if (registrationOffset > available || bytes > available - registrationOffset) {
      THROW(NET, Error, ErrorCode::InvalidUsage, "CUDA allocation does not contain the Data Direct region");
    }
    const size_t unroundedBytes = registrationOffset + bytes;
    const size_t padding = (page - unroundedBytes % page) % page;
    if (padding > available - unroundedBytes) {
      THROW(NET, Error, ErrorCode::InvalidUsage,
            "CUDA allocation does not contain the page-aligned Data Direct region");
    }
    const size_t registrationBytes = unroundedBytes + padding;
    MSCCLPP_CUTHROW(cuMemGetHandleForAddressRange(&fd, registrationBase, registrationBytes,
                                                  CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
                                                  CU_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE));
    mr = mlx5dv_reg_dmabuf_mr(pd, 0, registrationBytes, registrationBase, fd,
                              IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_RELAXED_ORDERING,
                              MLX5DV_REG_DMABUF_ACCESS_DATA_DIRECT);
    if (!mr) checkIb(errno ? errno : EIO, "mlx5dv_reg_dmabuf_mr(Data Direct required)");
  }

  void close() {
    if (mr) {
      checkIb(ibv_dereg_mr(mr), "ibv_dereg_mr(Data Direct)");
      mr = nullptr;
    }
    if (fd >= 0) {
      const int descriptor = std::exchange(fd, -1);
      if (::close(descriptor) != 0) checkSystem(errno, "close(Data Direct DMA-BUF)");
    }
    owner.reset();
  }
};

DocaRcxMemory::DocaRcxMemory(ibv_pd* pd, std::shared_ptr<void> allocationOwner, size_t offset, size_t bytes) {
  if (!pd || !pd->context || !allocationOwner || bytes == 0) {
    THROW(NET, Error, ErrorCode::InvalidUsage,
          "Data Direct requires a caller-owned PD, CUDA allocation owner and nonempty region");
  }
  impl_ = std::make_unique<Impl>();
  impl_->owner = std::move(allocationOwner);
  impl_->initialize(pd, offset, bytes);
}

DocaRcxMemory::~DocaRcxMemory() = default;

std::unique_ptr<DocaRcxMemory> DocaRcxMemory::borrow(ibv_pd* pd, void* address, size_t bytes) {
  return std::make_unique<DocaRcxMemory>(pd, std::shared_ptr<void>(address, [](void*) {}), 0, bytes);
}

std::shared_ptr<void> allocateDocaRcxBuffer(size_t bytes) {
  const size_t page = pageSize();
  if (!bytes || bytes > SIZE_MAX - 2 * page) THROW(NET, Error, ErrorCode::InvalidUsage, "Invalid SDK GPU buffer size");
  const size_t allocated = ((bytes + page - 1) / page + 1) * page;
  void* raw = nullptr;
  MSCCLPP_CUDATHROW(cudaMalloc(&raw, allocated));
  std::shared_ptr<void> owner(raw, [](void* ptr) {
    const auto status = cudaFree(ptr);
    if (status != cudaSuccess) {
      std::fprintf(stderr, "cudaFree(SDK buffer) failed: %s\n", cudaGetErrorString(status));
      std::terminate();
    }
  });
  MSCCLPP_CUDATHROW(cudaMemset(raw, 0, allocated));
  const auto aligned = (reinterpret_cast<uintptr_t>(raw) + page - 1) & ~(page - 1);
  return std::shared_ptr<void>(owner, reinterpret_cast<void*>(aligned));
}

DocaRcxMemoryView DocaRcxMemory::view(size_t offset, size_t bytes) const {
  if (!impl_ || !impl_->mr) THROW(NET, Error, ErrorCode::InvalidUsage, "Data Direct registration is closed");
  if (offset > impl_->logicalBytes || bytes > impl_->logicalBytes - offset) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "Data Direct view exceeds logical registration bounds");
  }
  return {impl_->logicalAddress + offset, bytes, impl_->mr->lkey, impl_->mr->rkey};
}

void DocaRcxMemory::close() {
  if (impl_) {
    impl_->close();
    impl_.reset();
  }
}

struct DocaRcxQp::Impl {
  DocaRcxConfig config;
  DocaRcxAddress local;
  bool connected = false;
  bool connectionAttempted = false;
  bool closing = false;
  const bool nativeFactory = useNativeMrcQps();
#ifdef MSCCLPP_DOCA_MRC_NATIVE_EXPORT
  std::unique_ptr<DocaMrcQp> nativeQp;
#endif
  Resource<doca_verbs_context> context{"doca_verbs_context_destroy", doca_verbs_context_destroy};
  Resource<doca_dev> device{"doca_dev_close", doca_dev_close};
  Resource<doca_verbs_pd> pd{"doca_verbs_pd_destroy", doca_verbs_pd_destroy};
  Resource<doca_gpu> gpu{"doca_gpu_destroy", doca_gpu_destroy};
  Resource<doca_uar> uar{"doca_uar_destroy", doca_uar_destroy};
  GpuRegion sendRing;
  Resource<doca_verbs_cq> sendCq{"doca_verbs_cq_destroy(send)", doca_verbs_cq_destroy};
  GpuRegion recvRing;
  Resource<doca_verbs_cq> recvCq{"doca_verbs_cq_destroy(recv)", doca_verbs_cq_destroy};
  GpuRegion qpRing;
  GpuRegion qpDbr;
  Resource<doca_verbs_qp> qp{"doca_verbs_qp_destroy", doca_verbs_qp_destroy};
  Resource<doca_gpu_verbs_qp> exported{"doca_gpu_verbs_unexport_qp", [this](doca_gpu_verbs_qp* ptr) {
                                         return doca_gpu_verbs_unexport_qp(gpu.get(), ptr);
                                       }};
  doca_gpu_dev_verbs_qp* gpuQp = nullptr;
  Resource<void> progressMemory{"doca_gpu_mem_free(progress)",
                                [this](void* ptr) { return doca_gpu_mem_free(gpu.get(), ptr); }};

  doca_verbs_qp* qpHandle() const {
#ifdef MSCCLPP_DOCA_MRC_NATIVE_EXPORT
    if (nativeQp) return nativeQp->captured().qp;
#endif
    return qp.get();
  }

  void initializeGpu() {
    int currentDevice = 0;
    char pci[32]{};
    MSCCLPP_CUDATHROW(cudaGetDevice(&currentDevice));
    MSCCLPP_CUDATHROW(cudaDeviceGetPCIBusId(pci, sizeof(pci), currentDevice));
    check(doca_gpu_create(pci, gpu.out()), "doca_gpu_create");
  }

  void initializeProgress() {
    check(doca_gpu_verbs_get_qp_dev(exported.get(), &gpuQp), "doca_gpu_verbs_get_qp_dev");
    if (!gpuQp) THROW(NET, Error, ErrorCode::InternalError, "SDK exported a null GPU QP handle");
    check(doca_gpu_mem_alloc(gpu.get(), pageSize(), pageSize(), DOCA_GPU_MEM_TYPE_GPU, progressMemory.out(), nullptr),
          "doca_gpu_mem_alloc(progress)");
    MSCCLPP_CUDATHROW(cudaMemset(progressMemory.get(), 0, sizeof(DocaRcxProgress)));
  }

  void createCq(GpuRegion& ring, Resource<doca_verbs_cq>& cq) {
    const size_t ringBytes = config.queueDepth * sizeof(mlx5_cqe64);
    ring.allocate(gpu.get(), device.get(), ringBytes + 2 * sizeof(uint32_t));
    std::vector<mlx5_cqe64> initial(config.queueDepth);
    for (auto& entry : initial) {
      entry.op_own = (MLX5_CQE_INVALID << DOCA_GPUNETIO_VERBS_MLX5_CQE_OPCODE_SHIFT) | MLX5_CQE_OWNER_MASK;
    }
    MSCCLPP_CUDATHROW(cudaMemcpy(ring.memory.get(), initial.data(), ringBytes, cudaMemcpyHostToDevice));
    Resource<doca_verbs_cq_attr> attr{"doca_verbs_cq_attr_destroy", doca_verbs_cq_attr_destroy};
    check(doca_verbs_cq_attr_create(attr.out()), "doca_verbs_cq_attr_create");
    check(doca_verbs_cq_attr_set_external_datapath_en(attr.get(), 1), "CQ external datapath");
    check(doca_verbs_cq_attr_set_external_umem(attr.get(), ring.umem.get(), 0), "CQ UMEM");
    check(doca_verbs_cq_attr_set_external_uar(attr.get(), uar.get()), "CQ UAR");
    check(doca_verbs_cq_attr_set_cq_size(attr.get(), config.queueDepth), "CQ depth");
    check(doca_verbs_cq_attr_set_cq_overrun(attr.get(), 0), "CQ reject overrun");
    check(doca_verbs_cq_create(context.get(), attr.get(), cq.out()), "doca_verbs_cq_create");
    attr.close();
  }

  void initialize(ibv_pd* callerPd, const DocaRcxConfig& settings) {
    config = settings;
    ibv_port_attr port{};
    if (ibv_query_port(callerPd->context, config.port, &port) != 0) checkIb(errno ? errno : EIO, "ibv_query_port(RCX)");
    if (port.state != IBV_PORT_ACTIVE) THROW(NET, Error, ErrorCode::InvalidUsage, "RCX port is not active");
    ibv_gid gid{};
    if (ibv_query_gid(callerPd->context, config.port, config.gidIndex, &gid) != 0) {
      checkIb(errno ? errno : EIO, "ibv_query_gid(RCX)");
    }
    std::copy(std::begin(gid.raw), std::end(gid.raw), local.gid.begin());
    if (std::all_of(local.gid.begin(), local.gid.end(), [](auto byte) { return byte == 0; })) {
      THROW(NET, Error, ErrorCode::InvalidUsage, "RCX GID is unassigned");
    }
    local.lid = port.lid;
    local.linkLayer = port.link_layer;
    switch (port.active_mtu) {
      case IBV_MTU_256:
        local.mtu = 256;
        break;
      case IBV_MTU_512:
        local.mtu = 512;
        break;
      case IBV_MTU_1024:
        local.mtu = 1024;
        break;
      case IBV_MTU_2048:
        local.mtu = 2048;
        break;
      case IBV_MTU_4096:
        local.mtu = 4096;
        break;
      default:
        THROW(NET, Error, ErrorCode::InvalidUsage, "Unsupported RCX active MTU");
    }
#ifdef MSCCLPP_DOCA_MRC_NATIVE_EXPORT
    if (nativeFactory) {
      nativeQp = std::make_unique<DocaMrcQp>(callerPd, config);
      const auto& captured = nativeQp->captured();
      local.qpn = captured.qpn;
      check(doca_verbs_bridge_verbs_context_get_default_doca_dev(captured.context, device.out()),
            "get native SDK device");
      initializeGpu();
      check(doca_gpu_verbs_export_qp(gpu.get(), device.get(), captured.qp, DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_DB,
                                     nullptr, captured.sendCq, captured.recvCq, exported.out()),
            "doca_gpu_verbs_export_qp(native MRC)");
      initializeProgress();
      return;
    }
#endif
    check(
        doca_verbs_bridge_verbs_context_import(callerPd->context, DOCA_VERBS_CONTEXT_CREATE_FLAGS_NONE, context.out()),
        "doca_verbs_bridge_verbs_context_import");
    Resource<doca_verbs_device_attr> attributes{"doca_verbs_device_attr_free", doca_verbs_device_attr_free};
    Resource<doca_verbs_device_advanced_transport_attr> advanced{"doca_verbs_device_advanced_transport_attr_destroy",
                                                                 doca_verbs_device_advanced_transport_attr_destroy};
    check(doca_verbs_query_device(context.get(), attributes.out()), "doca_verbs_query_device");
    check(doca_verbs_device_advanced_transport_attr_create(advanced.out()), "advanced transport attributes");
    check(doca_verbs_device_attr_extract_device_advanced_transport_attr(attributes.get(), advanced.get()),
          "extract advanced transport attributes");
    check(doca_verbs_device_advanced_transport_attr_get_is_rcx_supported(advanced.get(), 0), "RCX subtype 0 required");
    advanced.close();
    attributes.close();
    check(doca_verbs_bridge_verbs_context_get_default_doca_dev(context.get(), device.out()), "get SDK device");
    check(doca_verbs_bridge_verbs_pd_import(callerPd, pd.out()), "doca_verbs_bridge_verbs_pd_import");
    initializeGpu();
    check(doca_uar_create(device.get(), DOCA_UAR_ALLOCATION_TYPE_NONCACHE_DEDICATED, uar.out()), "doca_uar_create");
    createCq(sendRing, sendCq);
    createCq(recvRing, recvCq);
    const size_t queueBytes = config.queueDepth * (sizeof(mlx5_wqe_data_seg) + sizeof(doca_gpu_dev_verbs_wqe));
    qpRing.allocate(gpu.get(), device.get(), queueBytes);
    qpDbr.allocate(gpu.get(), device.get(), 2 * sizeof(uint32_t));
    Resource<doca_verbs_qp_init_attr> attr{"doca_verbs_qp_init_attr_destroy", doca_verbs_qp_init_attr_destroy};
    check(doca_verbs_qp_init_attr_create(attr.out()), "doca_verbs_qp_init_attr_create");
    check(doca_verbs_qp_init_attr_set_qp_type(attr.get(), DOCA_VERBS_QP_TYPE_RCX), "set RCX QP type");
    check(doca_verbs_qp_init_attr_set_rcx_type(attr.get(), 0), "set RCX subtype");
    check(doca_verbs_qp_init_attr_set_external_datapath_en(attr.get(), 1), "QP external datapath");
    check(doca_verbs_qp_init_attr_set_external_umem(attr.get(), qpRing.umem.get(), 0), "QP UMEM");
    check(doca_verbs_qp_init_attr_set_external_dbr_umem(attr.get(), qpDbr.umem.get(), 0), "QP DBR UMEM");
    check(doca_verbs_qp_init_attr_set_external_uar(attr.get(), uar.get()), "QP UAR");
    check(doca_verbs_qp_init_attr_set_pd(attr.get(), pd.get()), "QP PD");
    check(doca_verbs_qp_init_attr_set_send_cq(attr.get(), sendCq.get()), "QP send CQ");
    check(doca_verbs_qp_init_attr_set_receive_cq(attr.get(), recvCq.get()), "QP receive CQ");
    check(doca_verbs_qp_init_attr_set_sq_wr(attr.get(), config.queueDepth), "QP SQ depth");
    check(doca_verbs_qp_init_attr_set_rq_wr(attr.get(), config.queueDepth), "QP RQ depth");
    check(doca_verbs_qp_init_attr_set_send_max_sges(attr.get(), 1), "QP send SGE count");
    check(doca_verbs_qp_init_attr_set_receive_max_sges(attr.get(), 1), "QP receive SGE count");
    check(doca_verbs_qp_create(context.get(), attr.get(), qp.out()), "doca_verbs_qp_create(RCX)");
    attr.close();
    local.qpn = doca_verbs_qp_get_qpn(qp.get());
    check(doca_gpu_verbs_export_qp(gpu.get(), device.get(), qp.get(), DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_DB,
                                   qpRing.memory.get(), sendCq.get(), recvCq.get(), exported.out()),
          "doca_gpu_verbs_export_qp");
    initializeProgress();
  }

  void close() {
    closing = true;
    progressMemory.close();
    exported.close();
    gpuQp = nullptr;
    qp.close();
    qpDbr.close();
    qpRing.close();
    recvCq.close();
    recvRing.close();
    sendCq.close();
    sendRing.close();
    uar.close();
    gpu.close();
    pd.close();
    device.close();
    context.close();
#ifdef MSCCLPP_DOCA_MRC_NATIVE_EXPORT
    nativeQp.reset();
#endif
  }
};

DocaRcxQp::DocaRcxQp(ibv_pd* pd, const DocaRcxConfig& config) {
  if (!pd || !pd->context) THROW(NET, Error, ErrorCode::InvalidUsage, "RCX requires a caller-owned verbs PD/context");
  if (config.port == 0 || config.queueDepth < 64 || config.queueDepth > 32768 ||
      (config.queueDepth & (config.queueDepth - 1)) != 0) {
    THROW(NET, Error, ErrorCode::InvalidUsage,
          "RCX requires a nonzero port and a power-of-two queue depth in [64, 32768]");
  }
  if (!config.maxOutstanding || config.maxOutstanding > config.queueDepth) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "RCX outstanding window must be in [1, queueDepth]");
  }
  impl_ = std::make_unique<Impl>();
  impl_->initialize(pd, config);
}

DocaRcxQp::~DocaRcxQp() = default;

DocaRcxAddress DocaRcxQp::address() const {
  if (!impl_ || impl_->closing) THROW(NET, Error, ErrorCode::InvalidUsage, "RCX QP is closing or closed");
  return impl_->local;
}

doca_gpu_dev_verbs_qp* DocaRcxQp::gpuHandle() const {
  if (!impl_ || impl_->closing) THROW(NET, Error, ErrorCode::InvalidUsage, "RCX QP is closing or closed");
  return impl_->gpuQp;
}

DocaRcxDeviceHandle DocaRcxQp::deviceHandle() const {
  verifyReady();
  return {impl_->gpuQp, static_cast<DocaRcxProgress*>(impl_->progressMemory.get()), impl_->config.maxOutstanding};
}

DocaRcxProgress DocaRcxQp::progress() const {
  if (!impl_ || impl_->closing) THROW(NET, Error, ErrorCode::InvalidUsage, "RCX QP is closing or closed");
  DocaRcxProgress result{};
  MSCCLPP_CUDATHROW(cudaMemcpy(&result, impl_->progressMemory.get(), sizeof(result), cudaMemcpyDeviceToHost));
  return result;
}

void DocaRcxQp::connect(const DocaRcxAddress& remote) {
  if (!impl_ || impl_->closing || impl_->connectionAttempted) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "RCX QP is closed or connection was already attempted");
  }
  if (remote.qpn == 0 || remote.qpn > 0xffffff || remote.linkLayer != impl_->local.linkLayer ||
      std::all_of(remote.gid.begin(), remote.gid.end(), [](auto byte) { return byte == 0; })) {
    THROW(NET, Error, ErrorCode::InvalidUsage, "Invalid or incompatible RCX peer address");
  }
  const auto mtu = mtuFromBytes(remote.mtu);
  const auto localMtu = mtuFromBytes(impl_->local.mtu);
#ifdef MSCCLPP_DOCA_MRC_NATIVE_EXPORT
  if (impl_->nativeQp) {
    impl_->connectionAttempted = true;
    impl_->nativeQp->connect(impl_->local, remote);
    impl_->connected = true;
    verifyReady();
    return;
  }
#endif
  Resource<doca_verbs_ah_attr> ah{"doca_verbs_ah_attr_destroy", doca_verbs_ah_attr_destroy};
  check(doca_verbs_ah_attr_create(impl_->context.get(), ah.out()), "doca_verbs_ah_attr_create");
  const auto addressType =
      impl_->local.linkLayer == IBV_LINK_LAYER_INFINIBAND ? DOCA_VERBS_ADDR_TYPE_IB_GRH : DOCA_VERBS_ADDR_TYPE_IPv6;
  check(doca_verbs_ah_attr_set_addr_type(ah.get(), addressType), "AH address type");
  doca_verbs_gid gid{};
  std::copy(remote.gid.begin(), remote.gid.end(), std::begin(gid.raw));
  check(doca_verbs_ah_attr_set_gid(ah.get(), gid), "AH destination GID");
  check(doca_verbs_ah_attr_set_sgid_index(ah.get(), impl_->config.gidIndex), "AH source GID index");
  check(doca_verbs_ah_attr_set_hop_limit(ah.get(), 255), "AH hop limit");
  check(doca_verbs_ah_attr_set_sl(ah.get(), 0), "AH service level");
  if (impl_->local.linkLayer == IBV_LINK_LAYER_INFINIBAND) {
    check(doca_verbs_ah_attr_set_dlid(ah.get(), remote.lid), "AH destination LID");
  }
  Resource<doca_verbs_qp_attr> attr{"doca_verbs_qp_attr_destroy", doca_verbs_qp_attr_destroy};
  check(doca_verbs_qp_attr_create(attr.out()), "doca_verbs_qp_attr_create");
  check(doca_verbs_qp_attr_set_next_state(attr.get(), DOCA_VERBS_QP_STATE_INIT), "QP INIT");
  check(doca_verbs_qp_attr_set_port_num(attr.get(), impl_->config.port), "QP port");
  check(doca_verbs_qp_attr_set_pkey_index(attr.get(), 0), "QP PKey index");
  check(doca_verbs_qp_attr_set_allow_remote_write(attr.get(), 1), "QP enable write");
  check(doca_verbs_qp_attr_set_allow_remote_read(attr.get(), 0), "QP disable read");
  check(doca_verbs_qp_attr_set_atomic_mode(attr.get(), DOCA_VERBS_QP_ATOMIC_MODE_NONE), "QP disable atomics");
  impl_->connectionAttempted = true;
  check(doca_verbs_qp_modify(impl_->qp.get(), attr.get(),
                             DOCA_VERBS_QP_ATTR_NEXT_STATE | DOCA_VERBS_QP_ATTR_PORT_NUM |
                                 DOCA_VERBS_QP_ATTR_PKEY_INDEX | DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_WRITE |
                                 DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_READ | DOCA_VERBS_QP_ATTR_ATOMIC_MODE),
        "RCX RESET->INIT");
  check(doca_verbs_qp_attr_set_next_state(attr.get(), DOCA_VERBS_QP_STATE_RTR), "QP RTR");
  check(doca_verbs_qp_attr_set_dest_qp_num(attr.get(), remote.qpn), "QP destination");
  check(doca_verbs_qp_attr_set_rq_psn(attr.get(), 0), "QP receive PSN");
  check(doca_verbs_qp_attr_set_path_mtu(attr.get(), std::min(mtu, localMtu)), "QP path MTU");
  check(doca_verbs_qp_attr_set_ah_attr(attr.get(), ah.get()), "QP address handle");
  check(doca_verbs_qp_attr_set_min_rnr_timer(attr.get(), 1), "QP minimum RNR timer");
  // SDK 3.2 rejects zero capacity; access remains disabled by the INIT permissions.
  check(doca_verbs_qp_attr_set_max_dest_rd_atomic(attr.get(), 1), "QP destination read/atomic capacity");
  check(
      doca_verbs_qp_modify(impl_->qp.get(), attr.get(),
                           DOCA_VERBS_QP_ATTR_NEXT_STATE | DOCA_VERBS_QP_ATTR_RQ_PSN | DOCA_VERBS_QP_ATTR_DEST_QP_NUM |
                               DOCA_VERBS_QP_ATTR_PATH_MTU | DOCA_VERBS_QP_ATTR_AH_ATTR |
                               DOCA_VERBS_QP_ATTR_MIN_RNR_TIMER | DOCA_VERBS_QP_ATTR_MAX_DEST_RD_ATOMIC),
      "RCX INIT->RTR");
  check(doca_verbs_qp_attr_set_next_state(attr.get(), DOCA_VERBS_QP_STATE_RTS), "QP RTS");
  check(doca_verbs_qp_attr_set_sq_psn(attr.get(), 0), "QP send PSN");
  check(doca_verbs_qp_attr_set_ack_timeout(attr.get(), 14), "QP ACK timeout");
  check(doca_verbs_qp_attr_set_retry_cnt(attr.get(), 7), "QP retries");
  check(doca_verbs_qp_attr_set_rnr_retry(attr.get(), 1), "QP RNR retries");
  check(doca_verbs_qp_attr_set_max_rd_atomic(attr.get(), 1), "QP initiator read/atomic capacity");
  check(doca_verbs_qp_modify(impl_->qp.get(), attr.get(),
                             DOCA_VERBS_QP_ATTR_NEXT_STATE | DOCA_VERBS_QP_ATTR_SQ_PSN |
                                 DOCA_VERBS_QP_ATTR_ACK_TIMEOUT | DOCA_VERBS_QP_ATTR_RETRY_CNT |
                                 DOCA_VERBS_QP_ATTR_RNR_RETRY | DOCA_VERBS_QP_ATTR_MAX_QP_RD_ATOMIC),
        "RCX RTR->RTS");
  attr.close();
  ah.close();
  impl_->connected = true;
  verifyReady();
}

void DocaRcxQp::verifyReady() const {
  if (!impl_ || impl_->closing || !impl_->connected)
    THROW(NET, Error, ErrorCode::InvalidUsage, "RCX QP is not connected");
  Resource<doca_verbs_qp_attr> attr{"doca_verbs_qp_attr_destroy", doca_verbs_qp_attr_destroy};
  Resource<doca_verbs_qp_init_attr> init{"doca_verbs_qp_init_attr_destroy", doca_verbs_qp_init_attr_destroy};
  check(doca_verbs_qp_attr_create(attr.out()), "query QP attributes");
  check(doca_verbs_qp_init_attr_create(init.out()), "query QP initial attributes");
  int mask = 0;
  check(doca_verbs_qp_query(impl_->qpHandle(), attr.get(), init.get(), &mask), "doca_verbs_qp_query");
  const int required = DOCA_VERBS_QP_ATTR_CURRENT_STATE | DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_WRITE |
                       DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_READ | DOCA_VERBS_QP_ATTR_ATOMIC_MODE |
                       DOCA_VERBS_QP_ATTR_MAX_DEST_RD_ATOMIC | DOCA_VERBS_QP_ATTR_MAX_QP_RD_ATOMIC;
  if ((mask & required) != required || doca_verbs_qp_init_attr_get_qp_type(init.get()) != DOCA_VERBS_QP_TYPE_RCX ||
      doca_verbs_qp_attr_get_current_state(attr.get()) != DOCA_VERBS_QP_STATE_RTS ||
      !doca_verbs_qp_attr_get_allow_remote_write(attr.get()) || doca_verbs_qp_attr_get_allow_remote_read(attr.get()) ||
      doca_verbs_qp_attr_get_atomic_mode(attr.get()) != DOCA_VERBS_QP_ATOMIC_MODE_NONE ||
      (!impl_->nativeFactory && (doca_verbs_qp_attr_get_max_dest_rd_atomic(attr.get()) != 1 ||
                                 doca_verbs_qp_attr_get_max_rd_atomic(attr.get()) != 1))) {
    THROW(NET, Error, ErrorCode::InternalError, "SDK QP query did not confirm write-only RCX RTS state");
  }
  init.close();
  attr.close();
}

void DocaRcxQp::close() {
  if (impl_) {
    impl_->close();
    impl_.reset();
  }
}

}  // namespace mscclpp::detail
