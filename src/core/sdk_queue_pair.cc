// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#if defined(MSCCLPP_GPUNETIO_SDK)
#include "sdk_queue_pair.hpp"

#include <cuda.h>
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
#include <cstring>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "logger.hpp"

#if CUDA_VERSION < 12080 || !defined(MLX5DV_REG_DMABUF_ACCESS_DATA_DIRECT)
#error "MSCCLPP_GPUNETIO_SDK requires CUDA >= 12.8 and Data Direct-capable mlx5 headers"
#endif

namespace mscclpp::detail {
namespace {

template <typename... Args>
void warnNoexcept(Args&&... args) noexcept {
  try {
    WARN(NET, std::forward<Args>(args)...);
  } catch (...) {
  }
}

void check(doca_error_t status, const char* operation) {
  if (status != DOCA_SUCCESS) throw std::runtime_error(std::string(operation) + ": " + doca_error_get_descr(status));
}

void checkSystem(int status, const char* operation) {
  if (status != 0) throw std::runtime_error(std::string(operation) + ": " + std::strerror(status));
}

void checkDriver(CUresult status, const char* operation) {
  if (status != CUDA_SUCCESS) {
    const char* description = nullptr;
    cuGetErrorString(status, &description);
    throw std::runtime_error(std::string(operation) + ": " +
                             (description ? description : std::to_string(static_cast<int>(status))));
  }
}

template <typename T>
class Resource {
 public:
  Resource(const char* name, std::function<doca_error_t(T*)> destroy) : name_(name), destroy_(std::move(destroy)) {}
  ~Resource() noexcept {
    if (value_) {
      const auto status = destroy_(value_);
      if (status != DOCA_SUCCESS) {
        warnNoexcept(name_, " failed during teardown: ", doca_error_get_descr(status));
      }
    }
  }
  Resource(const Resource&) = delete;
  Resource& operator=(const Resource&) = delete;
  T* get() const { return value_; }
  T** out() {
    if (value_) throw std::logic_error(std::string(name_) + ": resource already initialized");
    return &value_;
  }

 private:
  const char* name_;
  std::function<doca_error_t(T*)> destroy_;
  T* value_ = nullptr;
};

size_t pageSize() {
  const long page = sysconf(_SC_PAGESIZE);
  if (page <= 0) throw std::runtime_error("sysconf(_SC_PAGESIZE) failed");
  return static_cast<size_t>(page);
}

struct Region {
  doca_gpu* gpu = nullptr;
  Resource<void> memory{"doca_gpu_mem_free", [this](void* ptr) { return doca_gpu_mem_free(gpu, ptr); }};
  Resource<doca_umem> umem{"doca_umem_destroy", doca_umem_destroy};

  void allocate(doca_gpu* owner, doca_dev* device, size_t bytes, bool hostBacked = false) {
    gpu = owner;
    const size_t page = pageSize();
    const size_t size = ((bytes + page - 1) / page) * page;
    void* cpu = nullptr;
    check(doca_gpu_mem_alloc(gpu, size, page, hostBacked ? DOCA_GPU_MEM_TYPE_CPU_GPU : DOCA_GPU_MEM_TYPE_GPU,
                             memory.out(), hostBacked ? &cpu : nullptr),
          "doca_gpu_mem_alloc");
    if (hostBacked) {
      std::memset(cpu, 0, size);
      check(doca_umem_create(device, cpu, size, DOCA_ACCESS_FLAG_LOCAL_READ_WRITE, umem.out()), "doca_umem_create");
    } else {
      checkCuda(cudaMemset(memory.get(), 0, size), "cudaMemset(queue)");
      checkCuda(cudaStreamSynchronize(nullptr), "cudaStreamSynchronize(queue)");
      check(doca_umem_gpu_create(gpu, device, memory.get(), size, DOCA_ACCESS_FLAG_LOCAL_READ_WRITE, umem.out()),
            "doca_umem_gpu_create");
    }
  }
};

struct Registration {
  std::shared_ptr<void> owner;
  int fd = -1;
  ibv_mr* mr = nullptr;

  ~Registration() noexcept {
    if (mr) {
      const int error = ibv_dereg_mr(mr);
      if (error != 0) {
        warnNoexcept("ibv_dereg_mr(Data Direct) failed during teardown: ", std::strerror(error));
      }
    }
    if (fd >= 0 && ::close(fd) != 0) {
      warnNoexcept("close(Data Direct DMA-BUF) failed during teardown: ", std::strerror(errno));
    }
  }

  void initialize(ibv_pd* pd, std::shared_ptr<void> buffer, size_t bytes, bool relaxedOrdering) {
    owner = std::move(buffer);
    char path[IBV_SYSFS_PATH_MAX + 1]{};
    checkSystem(mlx5dv_get_data_direct_sysfs_path(pd->context, path, sizeof(path)), "Data Direct device required");
    const auto address = reinterpret_cast<CUdeviceptr>(owner.get());
    CUdeviceptr base = 0;
    size_t capacity = 0;
    checkDriver(cuMemGetAddressRange(&base, &capacity, address), "cuMemGetAddressRange");
    const size_t page = pageSize();
    if (bytes == 0 || bytes > SIZE_MAX - (page - 1)) {
      throw std::invalid_argument("Invalid Data Direct region size");
    }
    const size_t rounded = ((bytes + page - 1) / page) * page;
    if (address % page || address < base || address - base > capacity || rounded > capacity - (address - base)) {
      throw std::invalid_argument("Data Direct region must be page aligned and contained in its CUDA allocation");
    }
    checkDriver(cuMemGetHandleForAddressRange(&fd, address, rounded, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
                                              CU_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE),
                "cuMemGetHandleForAddressRange(PCIE)");
    const int access =
        IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | (relaxedOrdering ? IBV_ACCESS_RELAXED_ORDERING : 0);
    mr = mlx5dv_reg_dmabuf_mr(pd, 0, rounded, address, fd, access, MLX5DV_REG_DMABUF_ACCESS_DATA_DIRECT);
    if (!mr) checkSystem(errno ? errno : EIO, "mlx5dv_reg_dmabuf_mr(Data Direct)");
  }
};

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
      throw std::invalid_argument("Unsupported RCX path MTU");
  }
}

}  // namespace

void checkCuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

std::shared_ptr<void> allocatePacketBuffer(size_t bytes) {
  const size_t page = pageSize();
  if (!bytes || bytes > SIZE_MAX - 2 * page) throw std::invalid_argument("Invalid packet buffer size");
  const size_t allocated = ((bytes + page - 1) / page + 1) * page;
  void* raw = nullptr;
  checkCuda(cudaMalloc(&raw, allocated), "cudaMalloc(packet)");
  std::shared_ptr<void> owner(raw, [](void* ptr) noexcept {
    const auto status = cudaFree(ptr);
    if (status != cudaSuccess) {
      warnNoexcept("cudaFree(packet) failed during teardown: ", cudaGetErrorString(status));
    }
  });
  checkCuda(cudaMemset(raw, 0, allocated), "cudaMemset(packet)");
  const auto aligned = (reinterpret_cast<uintptr_t>(raw) + page - 1) / page * page;
  return std::shared_ptr<void>(owner, reinterpret_cast<void*>(aligned));
}

struct SdkQueuePair::Impl {
  static constexpr uint32_t depth = 1024;
  int port = 0;
  int gidIndex = 0;
  bool blueFlame = false;
  bool hostBackedRing = true;
  bool connected = false;
  PacketPeer local;
  ibv_pd* domain = nullptr;
  int gpuId = -1;
  Resource<ibv_context> verbs{"ibv_close_device", [](ibv_context* ptr) {
                                return ibv_close_device(ptr) == 0 ? DOCA_SUCCESS : DOCA_ERROR_DRIVER;
                              }};
  Resource<ibv_pd> verbsPd{"ibv_dealloc_pd",
                           [](ibv_pd* ptr) { return ibv_dealloc_pd(ptr) == 0 ? DOCA_SUCCESS : DOCA_ERROR_DRIVER; }};
  Registration source;
  Registration destination;
  Resource<doca_verbs_context> context{"doca_verbs_context_destroy", doca_verbs_context_destroy};
  Resource<doca_dev> device{"doca_dev_close", doca_dev_close};
  Resource<doca_verbs_pd> pd{"doca_verbs_pd_destroy", doca_verbs_pd_destroy};
  Resource<doca_gpu> gpu{"doca_gpu_destroy", doca_gpu_destroy};
  Resource<doca_uar> uar{"doca_uar_destroy", doca_uar_destroy};
  Region sendRing;
  Resource<doca_verbs_cq> sendCq{"doca_verbs_cq_destroy(send)", doca_verbs_cq_destroy};
  Region recvRing;
  Resource<doca_verbs_cq> recvCq{"doca_verbs_cq_destroy(recv)", doca_verbs_cq_destroy};
  Region qpRing;
  Region qpDbr;
  Resource<doca_verbs_qp> qp{"doca_verbs_qp_destroy", doca_verbs_qp_destroy};
  Resource<doca_gpu_verbs_qp> exported{"doca_gpu_verbs_unexport_qp", [this](doca_gpu_verbs_qp* ptr) {
                                         return doca_gpu_verbs_unexport_qp(gpu.get(), ptr);
                                       }};
  doca_gpu_dev_verbs_qp* gpuQp = nullptr;

  void createCq(Region& ring, Resource<doca_verbs_cq>& cq) {
    const size_t bytes = depth * sizeof(mlx5_cqe64);
    ring.allocate(gpu.get(), device.get(), bytes + 2 * sizeof(uint32_t));
    std::vector<mlx5_cqe64> initial(depth);
    for (auto& entry : initial) {
      entry.op_own = (MLX5_CQE_INVALID << DOCA_GPUNETIO_VERBS_MLX5_CQE_OPCODE_SHIFT) | MLX5_CQE_OWNER_MASK;
    }
    checkCuda(cudaMemcpy(ring.memory.get(), initial.data(), bytes, cudaMemcpyHostToDevice), "initialize CQ");
    checkCuda(cudaStreamSynchronize(nullptr), "cudaStreamSynchronize(CQ)");
    Resource<doca_verbs_cq_attr> attr{"doca_verbs_cq_attr_destroy", doca_verbs_cq_attr_destroy};
    check(doca_verbs_cq_attr_create(attr.out()), "doca_verbs_cq_attr_create");
    check(doca_verbs_cq_attr_set_external_datapath_en(attr.get(), 1), "CQ external datapath");
    check(doca_verbs_cq_attr_set_external_umem(attr.get(), ring.umem.get(), 0), "CQ UMEM");
    check(doca_verbs_cq_attr_set_external_uar(attr.get(), uar.get()), "CQ UAR");
    check(doca_verbs_cq_attr_set_cq_size(attr.get(), depth), "CQ depth");
    check(doca_verbs_cq_attr_set_cq_overrun(attr.get(), 0), "CQ reject overrun");
    check(doca_verbs_cq_create(context.get(), attr.get(), cq.out()), "doca_verbs_cq_create");
  }

  void initialize(const std::string& nic, std::shared_ptr<void> send, std::shared_ptr<void> receive, size_t bytes,
                  bool relaxedOrdering) {
    if (!domain) {
      int count = 0;
      auto* list = ibv_get_device_list(&count);
      if (!list) checkSystem(errno ? errno : EIO, "ibv_get_device_list");
      for (int i = 0; i < count; ++i) {
        if (nic == ibv_get_device_name(list[i])) {
          *verbs.out() = ibv_open_device(list[i]);
          break;
        }
      }
      const int openError = errno;
      ibv_free_device_list(list);
      if (!verbs.get()) {
        throw std::runtime_error("Cannot open requested NIC " + nic + ": " +
                                 std::strerror(openError ? openError : ENODEV));
      }
      *verbsPd.out() = ibv_alloc_pd(verbs.get());
      if (!verbsPd.get()) checkSystem(errno ? errno : EIO, "ibv_alloc_pd");
      domain = verbsPd.get();
    }
    if (send && receive) {
      source.initialize(domain, std::move(send), bytes, relaxedOrdering);
      destination.initialize(domain, std::move(receive), bytes, relaxedOrdering);
      local.address = reinterpret_cast<uint64_t>(destination.owner.get());
      local.bytes = bytes;
      local.key = destination.mr->rkey;
    }
    ibv_port_attr portAttr{};
    if (ibv_query_port(domain->context, port, &portAttr) != 0) checkSystem(errno ? errno : EIO, "ibv_query_port");
    if (portAttr.state != IBV_PORT_ACTIVE) throw std::runtime_error("Requested NIC port is not active");
    if (portAttr.active_mtu < IBV_MTU_256 || portAttr.active_mtu > IBV_MTU_4096) {
      throw std::runtime_error("Unsupported active MTU");
    }
    local.mtu = 128U << portAttr.active_mtu;
    local.lid = portAttr.lid;
    local.linkLayer = portAttr.link_layer;
    ibv_gid gid{};
    if (ibv_query_gid(domain->context, port, gidIndex, &gid) != 0) checkSystem(errno ? errno : EIO, "ibv_query_gid");
    std::copy(std::begin(gid.raw), std::end(gid.raw), local.gid.begin());
    if (std::all_of(local.gid.begin(), local.gid.end(), [](auto byte) { return byte == 0; })) {
      throw std::runtime_error("Requested GID is unassigned");
    }
    check(doca_verbs_bridge_verbs_context_import(domain->context, DOCA_VERBS_CONTEXT_CREATE_FLAGS_NONE, context.out()),
          "doca_verbs_bridge_verbs_context_import");
    Resource<doca_verbs_device_attr> attributes{"doca_verbs_device_attr_free", doca_verbs_device_attr_free};
    Resource<doca_verbs_device_advanced_transport_attr> advanced{"advanced transport destroy",
                                                                 doca_verbs_device_advanced_transport_attr_destroy};
    check(doca_verbs_query_device(context.get(), attributes.out()), "doca_verbs_query_device");
    check(doca_verbs_device_advanced_transport_attr_create(advanced.out()), "advanced transport attributes");
    check(doca_verbs_device_attr_extract_device_advanced_transport_attr(attributes.get(), advanced.get()),
          "extract advanced transport attributes");
    check(doca_verbs_device_advanced_transport_attr_get_is_rcx_supported(advanced.get(), 0), "RCX subtype 0 required");
    check(doca_verbs_bridge_verbs_context_get_default_doca_dev(context.get(), device.out()), "get SDK device");
    check(doca_verbs_bridge_verbs_pd_import(domain, pd.out()), "doca_verbs_bridge_verbs_pd_import");
    int currentDevice = 0;
    char pci[32]{};
    checkCuda(cudaGetDevice(&currentDevice), "cudaGetDevice");
    if (gpuId >= 0 && gpuId != currentDevice)
      throw std::invalid_argument("SDK queue pair GPU does not match current GPU");
    checkCuda(cudaDeviceGetPCIBusId(pci, sizeof(pci), currentDevice), "cudaDeviceGetPCIBusId");
    check(doca_gpu_create(pci, gpu.out()), "doca_gpu_create");
    check(doca_uar_create(device.get(),
                          blueFlame ? DOCA_UAR_ALLOCATION_TYPE_BLUEFLAME : DOCA_UAR_ALLOCATION_TYPE_NONCACHE_DEDICATED,
                          uar.out()),
          "doca_uar_create");
    createCq(sendRing, sendCq);
    createCq(recvRing, recvCq);
    qpRing.allocate(gpu.get(), device.get(), depth * (sizeof(mlx5_wqe_data_seg) + sizeof(doca_gpu_dev_verbs_wqe)),
                    hostBackedRing);
    qpDbr.allocate(gpu.get(), device.get(), 2 * sizeof(uint32_t));
    Resource<doca_verbs_qp_init_attr> attr{"doca_verbs_qp_init_attr_destroy", doca_verbs_qp_init_attr_destroy};
    check(doca_verbs_qp_init_attr_create(attr.out()), "doca_verbs_qp_init_attr_create");
    check(doca_verbs_qp_init_attr_set_qp_type(attr.get(), DOCA_VERBS_QP_TYPE_RCX), "RCX QP type");
    check(doca_verbs_qp_init_attr_set_rcx_type(attr.get(), 0), "RCX subtype 0");
    check(doca_verbs_qp_init_attr_set_external_datapath_en(attr.get(), 1), "QP external datapath");
    check(doca_verbs_qp_init_attr_set_external_umem(attr.get(), qpRing.umem.get(), 0), "QP UMEM");
    check(doca_verbs_qp_init_attr_set_external_dbr_umem(attr.get(), qpDbr.umem.get(), 0), "QP DBR UMEM");
    check(doca_verbs_qp_init_attr_set_external_uar(attr.get(), uar.get()), "QP UAR");
    check(doca_verbs_qp_init_attr_set_pd(attr.get(), pd.get()), "QP PD");
    check(doca_verbs_qp_init_attr_set_send_cq(attr.get(), sendCq.get()), "QP send CQ");
    check(doca_verbs_qp_init_attr_set_receive_cq(attr.get(), recvCq.get()), "QP receive CQ");
    check(doca_verbs_qp_init_attr_set_sq_wr(attr.get(), depth), "QP SQ depth");
    check(doca_verbs_qp_init_attr_set_rq_wr(attr.get(), depth), "QP RQ depth");
    check(doca_verbs_qp_init_attr_set_send_max_sges(attr.get(), 1), "QP send SGE");
    check(doca_verbs_qp_init_attr_set_receive_max_sges(attr.get(), 1), "QP receive SGE");
    check(doca_verbs_qp_create(context.get(), attr.get(), qp.out()), "doca_verbs_qp_create(RCX)");
    local.qpn = doca_verbs_qp_get_qpn(qp.get());
    const auto handler =
        blueFlame ? DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_BF : DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_DB;
    check(doca_gpu_verbs_export_qp(gpu.get(), device.get(), qp.get(), handler, qpRing.memory.get(), sendCq.get(),
                                   recvCq.get(), exported.out()),
          "doca_gpu_verbs_export_qp");
    check(doca_gpu_verbs_get_qp_dev(exported.get(), &gpuQp), "doca_gpu_verbs_get_qp_dev");
    if (!gpuQp) throw std::runtime_error("SDK exported a null GPU QP");
  }
};

SdkQueuePair::SdkQueuePair(const std::string& nic, int port, int gidIndex, std::shared_ptr<void> source,
                           std::shared_ptr<void> destination, size_t bytes, bool blueFlame, bool relaxedOrdering)
    : impl_(std::make_unique<Impl>()) {
  if (port < 1 || port > 255 || gidIndex < 0 || gidIndex > 255 || !source || !destination || !bytes) {
    throw std::invalid_argument("Invalid packet factory configuration");
  }
  impl_->port = port;
  impl_->gidIndex = gidIndex;
  impl_->blueFlame = blueFlame;
  impl_->initialize(nic, std::move(source), std::move(destination), bytes, relaxedOrdering);
}

SdkQueuePair::SdkQueuePair(ibv_pd* pd, int gpuId, int port, int gidIndex, bool blueFlame, bool hostBackedRing)
    : impl_(std::make_unique<Impl>()) {
  if (!pd || gpuId < 0 || port < 1 || port > 255 || gidIndex < 0 || gidIndex > 255) {
    throw std::invalid_argument("Invalid borrowed SDK queue pair configuration");
  }
  impl_->domain = pd;
  impl_->gpuId = gpuId;
  impl_->port = port;
  impl_->gidIndex = gidIndex;
  impl_->blueFlame = blueFlame;
  impl_->hostBackedRing = hostBackedRing;
  impl_->initialize({}, {}, {}, 0, false);
}

SdkQueuePair::~SdkQueuePair() = default;

PacketPeer SdkQueuePair::peer() const { return impl_->local; }

PacketHandle SdkQueuePair::connect(const PacketPeer& remote) {
  auto& p = *impl_;
  if (p.connected || !remote.qpn || remote.qpn > 0xffffff || remote.linkLayer != p.local.linkLayer ||
      (p.source.owner && (!remote.address || remote.bytes != p.local.bytes)) ||
      std::all_of(remote.gid.begin(), remote.gid.end(), [](auto byte) { return byte == 0; })) {
    throw std::invalid_argument("Invalid RCX peer or repeated connection");
  }
  const auto pathMtu = mtuFromBytes(std::min(remote.mtu, p.local.mtu));
  Resource<doca_verbs_ah_attr> ah{"doca_verbs_ah_attr_destroy", doca_verbs_ah_attr_destroy};
  check(doca_verbs_ah_attr_create(p.context.get(), ah.out()), "doca_verbs_ah_attr_create");
  const auto type =
      p.local.linkLayer == IBV_LINK_LAYER_INFINIBAND ? DOCA_VERBS_ADDR_TYPE_IB_GRH : DOCA_VERBS_ADDR_TYPE_IPv6;
  check(doca_verbs_ah_attr_set_addr_type(ah.get(), type), "AH address type");
  doca_verbs_gid gid{};
  std::copy(remote.gid.begin(), remote.gid.end(), std::begin(gid.raw));
  check(doca_verbs_ah_attr_set_gid(ah.get(), gid), "AH destination GID");
  check(doca_verbs_ah_attr_set_sgid_index(ah.get(), p.gidIndex), "AH source GID");
  check(doca_verbs_ah_attr_set_hop_limit(ah.get(), 255), "AH hop limit");
  check(doca_verbs_ah_attr_set_sl(ah.get(), 0), "AH service level");
  if (p.local.linkLayer == IBV_LINK_LAYER_INFINIBAND)
    check(doca_verbs_ah_attr_set_dlid(ah.get(), remote.lid), "AH LID");
  Resource<doca_verbs_qp_attr> attr{"doca_verbs_qp_attr_destroy", doca_verbs_qp_attr_destroy};
  check(doca_verbs_qp_attr_create(attr.out()), "doca_verbs_qp_attr_create");
  check(doca_verbs_qp_attr_set_next_state(attr.get(), DOCA_VERBS_QP_STATE_INIT), "QP INIT");
  check(doca_verbs_qp_attr_set_port_num(attr.get(), p.port), "QP port");
  check(doca_verbs_qp_attr_set_pkey_index(attr.get(), 0), "QP PKey");
  check(doca_verbs_qp_attr_set_allow_remote_write(attr.get(), 1), "QP enable write");
  check(doca_verbs_qp_attr_set_allow_remote_read(attr.get(), 0), "QP disable read");
  check(doca_verbs_qp_attr_set_atomic_mode(attr.get(), DOCA_VERBS_QP_ATOMIC_MODE_NONE), "QP disable atomics");
  check(doca_verbs_qp_modify(p.qp.get(), attr.get(),
                             DOCA_VERBS_QP_ATTR_NEXT_STATE | DOCA_VERBS_QP_ATTR_PORT_NUM |
                                 DOCA_VERBS_QP_ATTR_PKEY_INDEX | DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_WRITE |
                                 DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_READ | DOCA_VERBS_QP_ATTR_ATOMIC_MODE),
        "RCX RESET->INIT");
  check(doca_verbs_qp_attr_set_next_state(attr.get(), DOCA_VERBS_QP_STATE_RTR), "QP RTR");
  check(doca_verbs_qp_attr_set_dest_qp_num(attr.get(), remote.qpn), "QP destination");
  check(doca_verbs_qp_attr_set_rq_psn(attr.get(), 0), "QP receive PSN");
  check(doca_verbs_qp_attr_set_path_mtu(attr.get(), pathMtu), "QP MTU");
  check(doca_verbs_qp_attr_set_ah_attr(attr.get(), ah.get()), "QP AH");
  check(doca_verbs_qp_attr_set_min_rnr_timer(attr.get(), 12), "QP RNR timer");
  // SDK 3.2 requires nonzero capacity even though INIT disables reads and atomics.
  check(doca_verbs_qp_attr_set_max_dest_rd_atomic(attr.get(), 1), "QP destination read/atomic capacity");
  check(
      doca_verbs_qp_modify(p.qp.get(), attr.get(),
                           DOCA_VERBS_QP_ATTR_NEXT_STATE | DOCA_VERBS_QP_ATTR_RQ_PSN | DOCA_VERBS_QP_ATTR_DEST_QP_NUM |
                               DOCA_VERBS_QP_ATTR_PATH_MTU | DOCA_VERBS_QP_ATTR_AH_ATTR |
                               DOCA_VERBS_QP_ATTR_MIN_RNR_TIMER | DOCA_VERBS_QP_ATTR_MAX_DEST_RD_ATOMIC),
      "RCX INIT->RTR");
  check(doca_verbs_qp_attr_set_next_state(attr.get(), DOCA_VERBS_QP_STATE_RTS), "QP RTS");
  check(doca_verbs_qp_attr_set_sq_psn(attr.get(), 0), "QP send PSN");
  check(doca_verbs_qp_attr_set_ack_timeout(attr.get(), 14), "QP ACK timeout");
  check(doca_verbs_qp_attr_set_retry_cnt(attr.get(), 7), "QP retries");
  check(doca_verbs_qp_attr_set_rnr_retry(attr.get(), 7), "QP RNR retries");
  check(doca_verbs_qp_attr_set_max_rd_atomic(attr.get(), 1), "QP initiator read/atomic capacity");
  check(doca_verbs_qp_modify(p.qp.get(), attr.get(),
                             DOCA_VERBS_QP_ATTR_NEXT_STATE | DOCA_VERBS_QP_ATTR_SQ_PSN |
                                 DOCA_VERBS_QP_ATTR_ACK_TIMEOUT | DOCA_VERBS_QP_ATTR_RETRY_CNT |
                                 DOCA_VERBS_QP_ATTR_RNR_RETRY | DOCA_VERBS_QP_ATTR_MAX_QP_RD_ATOMIC),
        "RCX RTR->RTS");
  Resource<doca_verbs_qp_init_attr> init{"doca_verbs_qp_init_attr_destroy", doca_verbs_qp_init_attr_destroy};
  check(doca_verbs_qp_init_attr_create(init.out()), "query QP initial attributes");
  int mask = 0;
  check(doca_verbs_qp_query(p.qp.get(), attr.get(), init.get(), &mask), "doca_verbs_qp_query");
  const int required = DOCA_VERBS_QP_ATTR_CURRENT_STATE | DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_WRITE |
                       DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_READ | DOCA_VERBS_QP_ATTR_ATOMIC_MODE;
  if ((mask & required) != required || doca_verbs_qp_init_attr_get_qp_type(init.get()) != DOCA_VERBS_QP_TYPE_RCX ||
      doca_verbs_qp_attr_get_current_state(attr.get()) != DOCA_VERBS_QP_STATE_RTS ||
      !doca_verbs_qp_attr_get_allow_remote_write(attr.get()) || doca_verbs_qp_attr_get_allow_remote_read(attr.get()) ||
      doca_verbs_qp_attr_get_atomic_mode(attr.get()) != DOCA_VERBS_QP_ATOMIC_MODE_NONE) {
    throw std::runtime_error("SDK query did not confirm write-only RCX RTS");
  }
  p.connected = true;
  return {p.gpuQp,
          reinterpret_cast<uint64_t>(p.source.owner.get()),
          remote.address,
          remote.bytes,
          p.source.mr ? p.source.mr->lkey : 0,
          remote.key,
          p.blueFlame};
}

}  // namespace mscclpp::detail
#endif
