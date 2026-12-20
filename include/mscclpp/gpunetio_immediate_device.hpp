// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_GPUNETIO_IMMEDIATE_DEVICE_HPP_
#define MSCCLPP_GPUNETIO_IMMEDIATE_DEVICE_HPP_

#include <cstddef>
#include <cstdio>
#include <type_traits>

#include "gpunetio_device.hpp"

#if defined(MSCCLPP_DEVICE_CUDA) && defined(USE_IBVERBS) && defined(MSCCLPP_GPUNETIO_SDK)
#include <doca_gpunetio_dev_verbs_qp.cuh>

#include "bulk_device.hpp"
#endif

namespace mscclpp::detail {

#if defined(MSCCLPP_DEVICE_COMPILE)
__device__ __noinline__ inline void immediateFail(const char* message) {
  printf("%s\n", message);
#if defined(MSCCLPP_DEVICE_CUDA)
  __trap();
#else
  __builtin_trap();
#endif
}

MSCCLPP_DEVICE_INLINE void immediateRequire(bool condition, const char* message) {
  if (__builtin_expect(!condition, 0)) immediateFail(message);
}
#endif

struct alignas(32) ImmediateCommand {
  uint64_t sequence;
  uint64_t target;
  uint64_t delta;
  uint32_t key;
};

static constexpr uint32_t immediateCommandWireBytes = 28;
static_assert(offsetof(ImmediateCommand, sequence) == 0);
static_assert(offsetof(ImmediateCommand, target) == 8);
static_assert(offsetof(ImmediateCommand, delta) == 16);
static_assert(offsetof(ImmediateCommand, key) == 24);
static_assert(sizeof(ImmediateCommand) == 32);

struct alignas(64) ImmediateMailbox {
  static constexpr uint64_t commandWindow = 64;
  // Hot per-iteration mutable state packed into the first 64-byte cache line.
  uint64_t dmaVerifiedCi;
  uint64_t payloadSinceNotify;
  uint64_t pendingSignals;
  uint64_t received;
  uint64_t acknowledgmentSent;
  uint64_t pendingVisibilityFlush;
  uint64_t transmitted;
  uint64_t acknowledged;
  // Warm/setup accumulation routing fields in the second cache line.
  alignas(64) uint64_t transmitTarget;
  uint64_t receiveTarget;
  uint32_t transmitKey;
  // NIC DMA command ring isolated on its own 64-byte cache-line boundary.
  alignas(64) ImmediateCommand receive[commandWindow];
};
static_assert(offsetof(ImmediateMailbox, dmaVerifiedCi) == 0);
static_assert(offsetof(ImmediateMailbox, acknowledged) + sizeof(uint64_t) == 64);
static_assert(offsetof(ImmediateMailbox, receive) % 64 == 0);
static_assert(sizeof(ImmediateMailbox) % sizeof(uint64_t) == 0);

struct ImmediateRegion {
  uint64_t address;
  uint64_t bytes;
  uint32_t key;
  bool operator==(const ImmediateRegion&) const = default;
};

struct alignas(64) ImmediateConsistencyState {
  uint64_t rsvdIndex;
  uint64_t cqeCi;
  // Monotonic 0 -> 1 host setup-time flag: all QPs sharing a (pd, gpuId, port, gidIndex)
  // must be constructed before launching kernels on them.
  uint32_t shared;
  uint32_t lock;
};
static_assert(offsetof(ImmediateConsistencyState, rsvdIndex) == 0);
static_assert(offsetof(ImmediateConsistencyState, cqeCi) == 8);
static_assert(sizeof(ImmediateConsistencyState) == 64);

struct GpuNetIoImmediateDeviceHandle {
  static constexpr uint32_t kDefaultBlueFlameLimit = 512 * 1024;
  static constexpr uint32_t blueFlameSlotCount = 64;

  void* qp = nullptr;
  void* consistencyQp = nullptr;
  ImmediateConsistencyState* consistencyState = nullptr;
  uint64_t* counters = nullptr;
  GpuNetIoMemoryDeviceHandle scratch{};
  GpuNetIoMemoryDeviceHandle localControl{};
  GpuNetIoMemoryDeviceHandle remoteControl{};
  const ImmediateRegion* regions = nullptr;
  uint32_t regionCount = 0;
  uint32_t blueFlameLimit = kDefaultBlueFlameLimit;
  bool implicitVisibility = false;

  // Cached immutable data-QP and consistency-QP fields populated once on the host so device
  // hot paths read them from constant memory instead of chasing global-memory QP pointers.
  uint64_t* qpSqDb = nullptr;
  uint32_t* qpSqDbrec = nullptr;
  uint8_t* qpSqWqeDaddr = nullptr;
  uint8_t* qpRqCqeDaddr = nullptr;
  uint8_t* qpSqCqeDaddr = nullptr;
  uint64_t* cqpSqDb = nullptr;
  uint32_t* cqpSqDbrec = nullptr;
  uint8_t* cqpSqWqeDaddr = nullptr;
  uint8_t* cqpSqCqeDaddr = nullptr;
  uint32_t qpSqNumShift8Be = 0;
  uint32_t qpSqNumShift8Be2ds = 0;
  uint32_t qpSqNumShift8Be3ds = 0;
  uint32_t qpSqNumShift8Be4ds = 0;
  uint32_t qpSqCqeNum = 0;
  uint32_t qpSqCqeMask = 0;
  uint32_t qpRqCqeNum = 0;
  uint32_t qpRqCqeMask = 0;
  uint32_t qpRqWqeNum = 0;
  uint32_t cqpSqNumShift8Be = 0;
  uint32_t cqpSqNumShift8Be2ds = 0;
  uint32_t cqpSqCqeNum = 0;
  uint32_t cqpSqCqeMask = 0;
  uint16_t qpSqWqeNum = 0;
  uint16_t qpSqWqeMask = 0;
  uint16_t cqpSqWqeNum = 0;
  uint16_t cqpSqWqeMask = 0;

  static constexpr uint32_t sequenceMask = 0x3fffffff;
  static constexpr uint32_t commandTag = 0x80000000;
  static constexpr uint32_t acknowledgmentTag = 0x40000000;
  static constexpr uint32_t compactTag = 0xc0000000;
  static constexpr uint32_t tagMask = 0xc0000000;
  static constexpr uint32_t noPayloadFlag = 0x20000000;
  static constexpr uint32_t signalSequenceMask = 0x1fffffff;
  static constexpr uint64_t compactWindow = ImmediateMailbox::commandWindow;
  static constexpr uint64_t commandWindow = ImmediateMailbox::commandWindow;
  static constexpr uint64_t acknowledgmentCreditBatch = commandWindow / 2;

  MSCCLPP_HOST_DEVICE_INLINE static bool shouldAcknowledgeProgress(uint64_t received, uint64_t acknowledgmentSent) {
    return received != acknowledgmentSent && received - acknowledgmentSent >= acknowledgmentCreditBatch;
  }

  MSCCLPP_HOST_DEVICE_INLINE static bool decodeAcknowledgment(uint32_t immediate, uint64_t acknowledged,
                                                              uint64_t transmitted, uint64_t& next) {
    if ((immediate & ~sequenceMask) != acknowledgmentTag || transmitted < acknowledged ||
        transmitted - acknowledged > compactWindow)
      return false;
    const uint64_t advance = (immediate - static_cast<uint32_t>(acknowledged & sequenceMask)) & sequenceMask;
    if (advance == 0 || advance > transmitted - acknowledged) return false;
    next = acknowledged + advance;
    return true;
  }

  MSCCLPP_HOST_DEVICE_INLINE static uint64_t sendCqPublishBatch(uint32_t cqeNum) {
    const uint32_t quarter = cqeNum >> 2;
    if (quarter >= 64U) return 64ULL;
    if (quarter == 0U) return 1ULL;
#if defined(__CUDA_ARCH__)
    return 1ULL << (31 - __clz(static_cast<int>(quarter)));
#else
    return 1ULL << (31 - __builtin_clz(quarter));
#endif
  }

  MSCCLPP_HOST_DEVICE_INLINE static bool shouldPublishSendCq(uint64_t prevCi, uint64_t newCi, uint32_t cqeNum,
                                                             bool forcePublish) {
    if (forcePublish) return true;
    const uint64_t batch = sendCqPublishBatch(cqeNum);
    return (prevCi & ~(batch - 1)) != (newCi & ~(batch - 1));
  }

  MSCCLPP_HOST_DEVICE_INLINE static uint64_t sendSqBackpressureLimit(uint32_t sqWqeNum, uint32_t cqeNum) {
    const uint32_t depth = sqWqeNum < cqeNum ? sqWqeNum : cqeNum;
    const uint64_t batch = sendCqPublishBatch(cqeNum);
    return depth > batch ? static_cast<uint64_t>(depth) - batch : 1;
  }

  MSCCLPP_HOST_DEVICE_INLINE bool useBlueFlame(uint64_t size, uint32_t slot) const {
    return blueFlameLimit > 0 && slot < blueFlameSlotCount && size <= blueFlameLimit;
  }

#if defined(MSCCLPP_DEVICE_COMPILE)
#if defined(MSCCLPP_DEVICE_CUDA) && defined(USE_IBVERBS) && defined(MSCCLPP_GPUNETIO_SDK)
  static constexpr auto sharing = DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE;
  enum class ControlOwner { Exclusive };

  MSCCLPP_DEVICE_INLINE static uint32_t key(uint32_t networkKey) {
#if DOCA_GPUNETIO_VERBS_MKEY_SWAPPED == 1
    return networkKey;
#else
    return doca_gpu_dev_verbs_bswap32(networkKey);
#endif
  }

  template <typename T>
  MSCCLPP_DEVICE_INLINE static T ldgImmutable(const T* ptr) {
    if constexpr (std::is_pointer_v<T>) {
      return reinterpret_cast<T>(__ldg(reinterpret_cast<const uintptr_t*>(ptr)));
    } else {
      return __ldg(ptr);
    }
  }

  MSCCLPP_DEVICE_INLINE static uint8_t loadAcquireSysGlobal(const uint8_t* ptr) {
    uint32_t value;
    asm volatile("ld.acquire.sys.global.u8 %0, [%1];" : "=r"(value) : "l"(ptr) : "memory");
    return static_cast<uint8_t>(value);
  }

  MSCCLPP_DEVICE_INLINE static void fenceAcquireSys() {
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12080 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.acquire.sys;" ::: "memory");
#else
    asm volatile("fence.acq_rel.sys;" ::: "memory");
#endif
  }

  MSCCLPP_DEVICE_INLINE static void fenceReleaseSys() {
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12080 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.release.sys;" ::: "memory");
#else
    asm volatile("fence.acq_rel.sys;" ::: "memory");
#endif
  }

  MSCCLPP_DEVICE_INLINE doca_gpu_dev_verbs_wqe* qpSqWqePtr(uint64_t index) const {
    return reinterpret_cast<doca_gpu_dev_verbs_wqe*>(
        qpSqWqeDaddr +
        (static_cast<uint32_t>(static_cast<uint16_t>(index) & qpSqWqeMask) << DOCA_GPUNETIO_MLX5_WQE_SQ_SHIFT));
  }

  MSCCLPP_DEVICE_INLINE doca_gpu_dev_verbs_wqe* cqpSqWqePtr(uint64_t index) const {
    return reinterpret_cast<doca_gpu_dev_verbs_wqe*>(
        cqpSqWqeDaddr +
        (static_cast<uint32_t>(static_cast<uint16_t>(index) & cqpSqWqeMask) << DOCA_GPUNETIO_MLX5_WQE_SQ_SHIFT));
  }

  MSCCLPP_DEVICE_INLINE static uint64_t prepareSqDb(uint32_t sqNumShift8Be, uint64_t prodIndex) {
    doca_gpu_dev_verbs_wqe_ctrl_seg ctrlSeg = {};
    ctrlSeg.qpn_ds = sqNumShift8Be;
    ctrlSeg.opmod_idx_opcode = doca_gpu_dev_verbs_bswap32(static_cast<uint32_t>(static_cast<uint16_t>(prodIndex))
                                                          << DOCA_GPUNETIO_VERBS_WQE_IDX_SHIFT);
    return *reinterpret_cast<const uint64_t*>(&ctrlSeg);
  }

  MSCCLPP_DEVICE_INLINE static void updateSqDbr(uint32_t* dbrecPtr, uint32_t prodIndex) {
    const uint32_t dbrecVal = static_cast<uint32_t>(doca_gpu_dev_verbs_prepare_dbr(prodIndex));
    cuda::atomic_ref<uint32_t, cuda::thread_scope_system> dbrecRef(*dbrecPtr);
    dbrecRef.store(dbrecVal, cuda::memory_order_relaxed);
  }

  MSCCLPP_DEVICE_INLINE static void ringSqDb(uint64_t* dbPtr, uint64_t dbVal) {
#ifdef DOCA_GPUNETIO_VERBS_HAS_ASYNC_STORE_RELEASE
    doca_gpu_dev_verbs_async_store_release<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>(dbPtr, dbVal);
#elif defined(DOCA_GPUNETIO_VERBS_HAS_STORE_RELAXED_MMIO)
    doca_gpu_dev_verbs_fence_release<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>();
    doca_gpu_dev_verbs_store_relaxed_mmio(dbPtr, dbVal);
#else
    cuda::atomic_ref<uint64_t, cuda::thread_scope_system> dbRef(*dbPtr);
    doca_gpu_dev_verbs_fence_release<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>();
    dbRef.store(dbVal, cuda::memory_order_relaxed);
#endif
  }

  MSCCLPP_DEVICE_INLINE static void storeWqeSegGlobal(void* ptr, const uint4& seg) {
    asm volatile("st.weak.cs.global.v4.u32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(ptr), "r"(seg.x), "r"(seg.y), "r"(seg.z), "r"(seg.w));
  }

  MSCCLPP_DEVICE_INLINE void buildDumpWqe(uint64_t index, uint4& cseg, uint4& dseg) const {
    cseg = make_uint4(doca_gpu_dev_verbs_bswap32(
                          (static_cast<uint32_t>(static_cast<uint16_t>(index)) << DOCA_GPUNETIO_VERBS_WQE_IDX_SHIFT) |
                          DOCA_GPUNETIO_MLX5_OPCODE_DUMP),
                      cqpSqNumShift8Be2ds, static_cast<uint32_t>(DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE) << 24, 0U);
    const uint64_t addrBe = doca_gpu_dev_verbs_bswap64(scratch.addr);
    dseg = make_uint4(doca_gpu_dev_verbs_bswap32(1U), scratch.key, static_cast<uint32_t>(addrBe),
                      static_cast<uint32_t>(addrBe >> 32));
  }

  MSCCLPP_DEVICE_INLINE void flushQp(doca_gpu_dev_verbs_qp* q, int64_t maxSpinCount) const {
    const uint64_t ticket = q->sq_rsvd_index;
    if (ticket == 0) return;
    const uint64_t target = ticket - 1;
    const uint64_t prevCi = q->cq_sq.cqe_ci;
    const uint32_t cqeNum = qpSqCqeNum;
    if (target < prevCi) {
      fenceAcquireSys();
      return;
    }
    immediateRequire(target - prevCi < cqeNum, "Immediate send CQ overrun");
    auto* entry = reinterpret_cast<mlx5_cqe64*>(qpSqCqeDaddr) + (target & qpSqCqeMask);
    const uint8_t expectedOwner = static_cast<uint8_t>((target & cqeNum) != 0);
    int64_t spins = 0;
    uint8_t opOwn = 0;
    while (true) {
      opOwn = loadAcquireSysGlobal(&entry->op_own);
      if ((opOwn & MLX5_CQE_OWNER_MASK) == expectedOwner) break;
      immediateRequire(maxSpinCount < 0 || spins++ < maxSpinCount, "Immediate send CQ timeout");
    }
    const uint8_t opcode = opOwn >> DOCA_GPUNETIO_VERBS_MLX5_CQE_OPCODE_SHIFT;
    immediateRequire(opcode != MLX5_CQE_REQ_ERR && opcode != MLX5_CQE_INVALID, "Immediate send CQ error");
    q->cq_sq.cqe_ci = ticket;
  }

  __device__ __noinline__ void flushQpSlow(doca_gpu_dev_verbs_qp* q, int64_t maxSpinCount) const {
    flushQp(q, maxSpinCount);
  }

  MSCCLPP_DEVICE_INLINE uint64_t receivePublishBatch() const {
    const uint64_t rqLimit = qpRqWqeNum / 2;
    const uint64_t cqLimit = (static_cast<uint64_t>(qpRqCqeMask) + 1) / 2;
    const uint64_t limit = rqLimit < cqLimit ? rqLimit : cqLimit;
    if (limit >= 64) return 64;
    if (limit >= 16) return 16;
    return 1;
  }

  __device__ __noinline__ static void publishReceives(doca_gpu_dev_verbs_qp* q) {
    const uint64_t received = q->cq_rq.cqe_ci;
    cuda::atomic_ref<uint32_t, cuda::thread_scope_system> consumer(*q->cq_rq.dbrec);
    consumer.store(doca_gpu_dev_verbs_bswap32(static_cast<uint32_t>(received) & DOCA_GPUNETIO_VERBS_CQE_CI_MASK),
                   cuda::memory_order_release);
    doca_gpu_dev_verbs_update_dbr<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS, DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_DEFAULT,
                                  DOCA_GPUNETIO_VERBS_QP_RQ>(q, static_cast<uint32_t>(received + q->rq_wqe_num));
  }

  __device__ __noinline__ void initializeReceives() {
    auto* q = static_cast<doca_gpu_dev_verbs_qp*>(qp);
    const auto first = doca_gpu_dev_verbs_reserve_wq_slots<sharing, DOCA_GPUNETIO_VERBS_QP_RQ, false>(q, q->rq_wqe_num);
    immediateRequire(first == 0, "Immediate receive queue already initialized");
    for (uint32_t index = 0; index < q->rq_wqe_num; ++index) {
      doca_gpu_dev_verbs_wqe_prepare_recv(q, doca_gpu_dev_verbs_get_rwqe_ptr(q, index), 0,
                                          doca_gpu_dev_verbs_bswap32(0x100), 0);
    }
    doca_gpu_dev_verbs_mark_wqes_ready<sharing, DOCA_GPUNETIO_VERBS_QP_RQ>(q, 0, q->rq_wqe_num - 1);
    asm volatile("" ::: "memory");
    publishReceives(q);
  }

  struct ReceiveDmaTicket {
    uint64_t ticket = 0;
    bool bfPending = false;
  };

  MSCCLPP_DEVICE_INLINE static bool tryAcquireConsistencyLock(uint32_t* lock) {
    uint32_t old;
    asm volatile("atom.acquire.gpu.global.cas.b32 %0, [%1], 0, 1;" : "=r"(old) : "l"(lock) : "memory");
    return old == 0;
  }

  MSCCLPP_DEVICE_INLINE static void releaseConsistencyLock(uint32_t* lock) {
    asm volatile("st.release.gpu.global.b32 [%0], 0;" : : "l"(lock) : "memory");
  }

  MSCCLPP_DEVICE_INLINE static uint64_t loadRelaxedGpuGlobal(const uint64_t* ptr) {
    uint64_t value;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(value) : "l"(ptr) : "memory");
    return value;
  }

  MSCCLPP_DEVICE_INLINE static uint64_t atomicMaxReleaseGpuGlobal(uint64_t* ptr, uint64_t value) {
    uint64_t old;
    asm volatile("atom.release.gpu.global.max.u64 %0, [%1], %2;" : "=l"(old) : "l"(ptr), "l"(value) : "memory");
    return old;
  }

  __device__ __noinline__ void drainConsistencyCqLocked(ImmediateConsistencyState* cState, uint64_t ticket,
                                                        int64_t maxSpinCount) const {
    if (ticket == 0) return;
    const uint64_t target = ticket - 1;
    const uint64_t prevCi = loadRelaxedGpuGlobal(&cState->cqeCi);
    const uint32_t cqeNum = cqpSqCqeNum;
    if (target < prevCi) {
      fenceAcquireSys();
      return;
    }
    immediateRequire(target - prevCi < cqeNum, "Immediate send CQ overrun");
    auto* entry = reinterpret_cast<mlx5_cqe64*>(cqpSqCqeDaddr) + (target & cqpSqCqeMask);
    const uint8_t expectedOwner = static_cast<uint8_t>((target & cqeNum) != 0);
    int64_t spins = 0;
    uint8_t opOwn = 0;
    while (true) {
      opOwn = loadAcquireSysGlobal(&entry->op_own);
      if ((opOwn & MLX5_CQE_OWNER_MASK) == expectedOwner) break;
      immediateRequire(maxSpinCount < 0 || spins++ < maxSpinCount, "Immediate send CQ timeout");
    }
    const uint8_t opcode = opOwn >> DOCA_GPUNETIO_VERBS_MLX5_CQE_OPCODE_SHIFT;
    immediateRequire(opcode != MLX5_CQE_REQ_ERR && opcode != MLX5_CQE_INVALID, "Immediate send CQ error");
    (void)atomicMaxReleaseGpuGlobal(&cState->cqeCi, ticket);
  }

#if MSCCLPP_BULK_AVAILABLE && defined(DOCA_GPUNETIO_VERBS_HAS_TMA_COPY)
  MSCCLPP_DEVICE_INLINE static void bulkFenceGlobal() { asm volatile("fence.proxy.async.global;" ::: "memory"); }

  MSCCLPP_DEVICE_INLINE static uint32_t blueFlameSlot() {
    const uint32_t tid = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    if (tid < 32U) return tid;
    if ((tid & 31U) == 0U) {
      const uint32_t warpIdx = tid >> 5;
      if (warpIdx <= 32U) return 31U + warpIdx;
    }
    return blueFlameSlotCount;
  }

  MSCCLPP_DEVICE_INLINE static doca_gpu_dev_verbs_wqe* blueFlameWqeSlot(uint32_t slot) {
    static_assert(sizeof(GpuNetIoWqeSlot) == sizeof(doca_gpu_dev_verbs_wqe));
    __shared__ GpuNetIoWqeSlot slots[blueFlameSlotCount];
    return reinterpret_cast<doca_gpu_dev_verbs_wqe*>(slots[slot].storage);
  }
#endif

  MSCCLPP_DEVICE_INLINE ReceiveDmaTicket submitReceiveDmaSlot(uint64_t index) {
    auto* globalWqe = cqpSqWqePtr(index);
    uint4 cseg, dseg;
    buildDumpWqe(index, cseg, dseg);
#if MSCCLPP_BULK_AVAILABLE && defined(DOCA_GPUNETIO_VERBS_HAS_TMA_COPY)
    const uint32_t slot = blueFlameSlot();
    if (useBlueFlame(1, slot)) {
      auto* staged = blueFlameWqeSlot(slot);
      auto* s4 = reinterpret_cast<uint4*>(staged);
      auto* g4 = reinterpret_cast<uint4*>(globalWqe);
      s4[0] = cseg;
      s4[1] = dseg;
      storeWqeSegGlobal(g4 + 0, cseg);
      storeWqeSegGlobal(g4 + 1, dseg);
      asm volatile("" ::: "memory");
      fenceReleaseSys();
      bulkFence();
      bulkStore(cqpSqDb, staged, 64);
      bulkStoreCommit();
      updateSqDbr(cqpSqDbrec, static_cast<uint32_t>(index + 1));
      ringSqDb(cqpSqDb, prepareSqDb(cqpSqNumShift8Be, index + 1));
      return {index + 1, true};
    }
#endif
    auto* g4 = reinterpret_cast<uint4*>(globalWqe);
    storeWqeSegGlobal(g4 + 0, cseg);
    storeWqeSegGlobal(g4 + 1, dseg);
    asm volatile("" ::: "memory");
    fenceReleaseSys();
    updateSqDbr(cqpSqDbrec, static_cast<uint32_t>(index + 1));
    ringSqDb(cqpSqDb, prepareSqDb(cqpSqNumShift8Be, index + 1));
    return {index + 1, false};
  }

  __device__ __noinline__ ReceiveDmaTicket postReceiveDma(int64_t maxSpinCount = 100000000) {
    auto* cState = consistencyState;
    const uint64_t sqLimit = sendSqBackpressureLimit(cqpSqWqeNum, cqpSqCqeNum);
    if (__builtin_expect(ldgImmutable(&cState->shared) == 0, 1)) {
      const uint64_t index = cState->rsvdIndex;
      if (__builtin_expect(index - cState->cqeCi >= sqLimit, 0)) {
        drainConsistencyCqLocked(cState, index, maxSpinCount);
      }
      cState->rsvdIndex = index + 1;
      return submitReceiveDmaSlot(index);
    }
    ReceiveDmaTicket result{};
    // Warp-safe GPU spinlock in GPU HBM; consistencyQp is shared per (pd, gpu, port, gidIndex).
    int64_t spins = 0;
    bool done = false;
    while (!done) {
      if (tryAcquireConsistencyLock(&cState->lock)) {
        const uint64_t index = cState->rsvdIndex;
        const uint64_t ci = loadRelaxedGpuGlobal(&cState->cqeCi);
        if (__builtin_expect(index - ci >= sqLimit, 0)) {
          drainConsistencyCqLocked(cState, index, maxSpinCount);
        }
        cState->rsvdIndex = index + 1;
        result = submitReceiveDmaSlot(index);
#if MSCCLPP_BULK_AVAILABLE && defined(DOCA_GPUNETIO_VERBS_HAS_TMA_COPY)
        if (result.bfPending) {
          bulkStoreWait();
        } else {
          fenceReleaseSys();
        }
#else
        fenceReleaseSys();
#endif
        releaseConsistencyLock(&cState->lock);
        done = true;
      } else {
        immediateRequire(maxSpinCount < 0 || spins++ < maxSpinCount, "Immediate consistency lock timeout");
        __nanosleep(64);
      }
    }
    result.bfPending = false;
    return result;
  }

  __device__ __noinline__ void waitReceiveDmaShared(ImmediateConsistencyState* cState, uint64_t ticket,
                                                    int64_t maxSpinCount) const {
    const uint64_t target = ticket - 1;
    const uint32_t cqeNum = cqpSqCqeNum;
    if (target < loadRelaxedGpuGlobal(&cState->cqeCi)) {
      fenceAcquireSys();
      return;
    }
    auto* entry = reinterpret_cast<mlx5_cqe64*>(cqpSqCqeDaddr) + (target & cqpSqCqeMask);
    const uint8_t expectedOwner = static_cast<uint8_t>((target & cqeNum) != 0);
    int64_t spins = 0;
    uint8_t opOwn = 0;
    while (true) {
      opOwn = loadAcquireSysGlobal(&entry->op_own);
      if ((opOwn & MLX5_CQE_OWNER_MASK) == expectedOwner) break;
      if ((spins & 63) == 63 && target < loadRelaxedGpuGlobal(&cState->cqeCi)) {
        fenceAcquireSys();
        return;
      }
      if (maxSpinCount >= 0 && spins >= maxSpinCount) {
        if (target < loadRelaxedGpuGlobal(&cState->cqeCi)) {
          fenceAcquireSys();
          return;
        }
        immediateRequire(false, "Immediate send CQ timeout");
      }
      ++spins;
    }
    const uint8_t opcode = opOwn >> DOCA_GPUNETIO_VERBS_MLX5_CQE_OPCODE_SHIFT;
    immediateRequire(opcode != MLX5_CQE_REQ_ERR && opcode != MLX5_CQE_INVALID, "Immediate send CQ error");
    (void)atomicMaxReleaseGpuGlobal(&cState->cqeCi, ticket);
  }

  __device__ __noinline__ void waitReceiveDma(ReceiveDmaTicket dmaTicket, int64_t maxSpinCount = 100000000) {
    const uint64_t ticket = dmaTicket.ticket;
    if (ticket > 0) {
      auto* cState = consistencyState;
      if (__builtin_expect(ldgImmutable(&cState->shared) == 0, 1)) {
        const uint64_t target = ticket - 1;
        const uint32_t cqeNum = cqpSqCqeNum;
        auto* entry = reinterpret_cast<mlx5_cqe64*>(cqpSqCqeDaddr) + (target & cqpSqCqeMask);
        const uint8_t expectedOwner = static_cast<uint8_t>((target & cqeNum) != 0);
        int64_t spins = 0;
        uint8_t opOwn = 0;
        while (true) {
          opOwn = loadAcquireSysGlobal(&entry->op_own);
          if ((opOwn & MLX5_CQE_OWNER_MASK) == expectedOwner) break;
          immediateRequire(maxSpinCount < 0 || spins++ < maxSpinCount, "Immediate send CQ timeout");
        }
        const uint8_t opcode = opOwn >> DOCA_GPUNETIO_VERBS_MLX5_CQE_OPCODE_SHIFT;
        immediateRequire(opcode != MLX5_CQE_REQ_ERR && opcode != MLX5_CQE_INVALID, "Immediate send CQ error");
        cState->cqeCi = ticket;
      } else {
        waitReceiveDmaShared(cState, ticket, maxSpinCount);
      }
#if MSCCLPP_BULK_AVAILABLE && defined(DOCA_GPUNETIO_VERBS_HAS_TMA_COPY)
      if (dmaTicket.bfPending) bulkStoreWaitSource();
#endif
    }
    if (localControl.addr != 0) {
      auto* state = reinterpret_cast<ImmediateMailbox*>(localControl.addr);
      if (__builtin_expect(state->pendingVisibilityFlush != 0, 0)) state->pendingVisibilityFlush = 0;
    }
  }

  __device__ __noinline__ void completeReceiveDma(int64_t maxSpinCount = 100000000) {
    const ReceiveDmaTicket ticket = postReceiveDma(maxSpinCount);
    waitReceiveDma(ticket, maxSpinCount);
  }

  __device__ __noinline__ uint64_t scanArrivedReceiveCqes(uint64_t ticket) const {
    auto* entries = reinterpret_cast<mlx5_cqe64*>(qpRqCqeDaddr);
    const uint32_t cqeNum = qpRqCqeNum;
    const uint32_t cqeMask = qpRqCqeMask;
    uint64_t scan = ticket + 1;
    const uint64_t limit = ticket + commandWindow;
    while (scan < limit) {
      auto* nextEntry = entries + (scan & cqeMask);
      const uint8_t nextOpOwn = loadAcquireSysGlobal(&nextEntry->op_own);
      if ((nextOpOwn & MLX5_CQE_OWNER_MASK) != static_cast<uint8_t>((scan & cqeNum) != 0)) break;
      ++scan;
    }
    return scan;
  }

  __device__ __noinline__ void ensureReceiveDmaVisible(doca_gpu_dev_verbs_qp* q, uint64_t ticket,
                                                       ImmediateMailbox* state, bool shouldPublish,
                                                       int64_t maxSpinCount = 100000000) {
    const bool needFlush = ticket >= state->dmaVerifiedCi;
    const uint64_t scan = needFlush ? scanArrivedReceiveCqes(ticket) : 0;
    const ReceiveDmaTicket dmaTicket = needFlush ? postReceiveDma(maxSpinCount) : ReceiveDmaTicket{};
    if (__builtin_expect(shouldPublish, 0)) publishReceives(q);
    if (needFlush) {
      waitReceiveDma(dmaTicket, maxSpinCount);
      state->dmaVerifiedCi = scan;
    }
  }

  MSCCLPP_DEVICE_INLINE ImmediateMailbox* mailbox() const {
    immediateRequire(localControl.addr != 0 && remoteControl.addr != 0, "Immediate control mailbox is unbound");
    return reinterpret_cast<ImmediateMailbox*>(localControl.addr);
  }

  __device__ __noinline__ void sendAcknowledgment(ImmediateMailbox* state, int64_t maxSpinCount = 100000000) {
    write<ControlOwner::Exclusive>(remoteControl, 0, scratch, 0, 0, true,
                                   acknowledgmentTag | static_cast<uint32_t>(state->received & sequenceMask),
                                   maxSpinCount);
    state->acknowledgmentSent = state->received;
  }

  MSCCLPP_DEVICE_INLINE void acknowledgeReceived(ImmediateMailbox* state, int64_t maxSpinCount = 100000000) {
    const uint64_t received = state->received;
    if (__builtin_expect(received != 0 && state->acknowledgmentSent != received, 0)) {
      sendAcknowledgment(state, maxSpinCount);
    }
  }

  MSCCLPP_DEVICE_INLINE void acknowledgeReceived(int64_t maxSpinCount = 100000000) {
    acknowledgeReceived(mailbox(), maxSpinCount);
  }

  MSCCLPP_DEVICE_INLINE void applyAccumulation(ImmediateMailbox* state, uint64_t target, uint64_t delta,
                                               uint64_t sequence, int64_t maxSpinCount = 100000000) {
    // Explicit global-space atomic avoids generic-space atom.add.release.sys PTX that trips
    // compute-sanitizer memcheck on sm_100 when inlined alongside __shared__ TMA staging.
    asm volatile("{\n\t.reg .u64 _unused;\n\tatom.release.sys.global.add.u64 _unused, [%0], %1;\n}"
                 :
                 : "l"(target), "l"(delta)
                 : "memory");
    state->received = sequence;
    if (__builtin_expect(shouldAcknowledgeProgress(state->received, state->acknowledgmentSent), 0)) {
      sendAcknowledgment(state, maxSpinCount);
    }
  }

  __device__ __noinline__ void receiveCommand(doca_gpu_dev_verbs_qp* q, uint64_t ticket, uint32_t immediate,
                                              bool shouldPublish, int64_t maxSpinCount = 100000000) {
    auto* state = mailbox();
    // Command metadata is DMA-written even with Implicit payload visibility; keep its visibility conservative.
    ensureReceiveDmaVisible(q, ticket, state, shouldPublish, maxSpinCount);
    const uint64_t expectedSequence = state->received + 1;
    auto* command = &state->receive[expectedSequence & (commandWindow - 1)];
    const uint64_t sequence = doca_gpu_dev_verbs_load_relaxed_sys_global(&command->sequence);
    const uint64_t target = doca_gpu_dev_verbs_load_relaxed_sys_global(&command->target);
    const uint64_t delta = doca_gpu_dev_verbs_load_relaxed_sys_global(&command->delta);
    const uint32_t targetKey = doca_gpu_dev_verbs_load_relaxed_sys_global(&command->key);
    immediateRequire(state->received != UINT64_MAX && sequence == expectedSequence &&
                         (immediate & sequenceMask) == (sequence & sequenceMask) && target % sizeof(uint64_t) == 0,
                     "Immediate accumulation command sequence/alignment mismatch");
    bool allowed = false;
    for (uint32_t index = 0; index < regionCount; ++index) {
      const auto region = regions[index];
      if (region.key == targetKey && target >= region.address && target - region.address <= region.bytes &&
          sizeof(uint64_t) <= region.bytes - (target - region.address)) {
        allowed = true;
        break;
      }
    }
    immediateRequire(allowed, "Immediate accumulation target is not registered");
    if (delta == 1) state->receiveTarget = target;
    applyAccumulation(state, target, delta, sequence, maxSpinCount);
  }

  __device__ __noinline__ void consumeNonSignalCqe(doca_gpu_dev_verbs_qp* q, uint64_t ticket, uint32_t immediate,
                                                   uint32_t tag, bool shouldPublish, int64_t maxSpinCount = 100000000) {
    auto* state = mailbox();
    if (tag == commandTag) {
      receiveCommand(q, ticket, immediate, shouldPublish, maxSpinCount);
    } else if (tag == compactTag) {
      const bool hasPayload = (immediate & noPayloadFlag) == 0;
      immediateRequire(state->receiveTarget != 0 && state->received != UINT64_MAX &&
                           (immediate & signalSequenceMask) == ((state->received + 1) & signalSequenceMask),
                       "Immediate compact accumulation sequence/binding mismatch");
      if (!implicitVisibility && hasPayload) {
        ensureReceiveDmaVisible(q, ticket, state, shouldPublish, maxSpinCount);
      } else if (__builtin_expect(shouldPublish, 0)) {
        publishReceives(q);
      }
      applyAccumulation(state, state->receiveTarget, 1, state->received + 1, maxSpinCount);
    } else {
      if (__builtin_expect(shouldPublish, 0)) publishReceives(q);
      immediateRequire(tag == acknowledgmentTag, "Immediate receive sequence mismatch");
      uint64_t acknowledged = 0;
      immediateRequire(decodeAcknowledgment(immediate, state->acknowledged, state->transmitted, acknowledged),
                       "Immediate accumulation acknowledgment mismatch");
      state->acknowledged = acknowledged;
    }
  }

  template <bool FlushVisibility = true>
  MSCCLPP_DEVICE_INLINE bool consumeReceiveCqe(doca_gpu_dev_verbs_qp* q, uint64_t ticket, mlx5_cqe64* entry,
                                               uint8_t opOwn, bool directConsumeSignal, bool* needsFlushOut = nullptr,
                                               int64_t maxSpinCount = 100000000) {
    const auto opcode = opOwn >> DOCA_GPUNETIO_VERBS_MLX5_CQE_OPCODE_SHIFT;
    immediateRequire(opcode == MLX5_CQE_RESP_WR_IMM, "Immediate receive opcode mismatch");
    const auto immediate =
        doca_gpu_dev_verbs_bswap32(doca_gpu_dev_verbs_load_relaxed_sys_global(&entry->imm_inval_pkey));
    const uint64_t batch = receivePublishBatch();
    const bool shouldPublish = (q->cq_rq.cqe_ci & (batch - 1)) == 0;
    const auto tag = immediate & tagMask;
    if (__builtin_expect(tag == 0, 1)) {
      const bool hasPayload = (immediate & noPayloadFlag) == 0;
      auto* state = mailbox();
      if (directConsumeSignal) {
        const uint64_t nextCounter = counters[0] + 1;
        immediateRequire((immediate & signalSequenceMask) == (nextCounter & signalSequenceMask),
                         "Immediate receive sequence mismatch");
        if constexpr (FlushVisibility) {
          const bool needFlush = !implicitVisibility && hasPayload && ticket >= state->dmaVerifiedCi;
          const uint64_t scan = needFlush ? scanArrivedReceiveCqes(ticket) : 0;
          const ReceiveDmaTicket dmaTicket = needFlush ? postReceiveDma(maxSpinCount) : ReceiveDmaTicket{};
          if (__builtin_expect(shouldPublish, 0)) publishReceives(q);
          counters[0] = nextCounter;
          if (needFlush) {
            waitReceiveDma(dmaTicket, maxSpinCount);
            state->dmaVerifiedCi = scan;
          }
        } else {
          if (__builtin_expect(shouldPublish, 0)) publishReceives(q);
          if (needsFlushOut != nullptr) {
            *needsFlushOut = (!implicitVisibility && hasPayload && ticket >= state->dmaVerifiedCi);
          }
          counters[0] = nextCounter;
        }
        return true;
      }
      if (__builtin_expect(shouldPublish, 0)) publishReceives(q);
      immediateRequire(
          (immediate & signalSequenceMask) == ((counters[0] + state->pendingSignals + 1) & signalSequenceMask),
          "Immediate receive sequence mismatch");
      if (!implicitVisibility && hasPayload && ticket >= state->dmaVerifiedCi) state->pendingVisibilityFlush = 1;
      ++state->pendingSignals;
      return true;
    }
    consumeNonSignalCqe(q, ticket, immediate, tag, shouldPublish, maxSpinCount);
    return false;
  }

  __device__ __noinline__ bool progress(int64_t maxSpinCount = 100000000) {
    auto* q = static_cast<doca_gpu_dev_verbs_qp*>(qp);
    const uint64_t ticket = q->cq_rq.cqe_ci;
    const uint32_t cqeNum = qpRqCqeNum;
    auto* entry = reinterpret_cast<mlx5_cqe64*>(qpRqCqeDaddr) + (ticket & qpRqCqeMask);
    const uint8_t opOwn = loadAcquireSysGlobal(&entry->op_own);
    if ((opOwn & MLX5_CQE_OWNER_MASK) != static_cast<uint8_t>((ticket & cqeNum) != 0)) {
      acknowledgeReceived(maxSpinCount);
      return false;
    }
    const uint8_t opcode = opOwn >> DOCA_GPUNETIO_VERBS_MLX5_CQE_OPCODE_SHIFT;
    immediateRequire(opcode != MLX5_CQE_RESP_ERR && opcode != MLX5_CQE_INVALID, "Immediate receive CQ error");
    q->cq_rq.cqe_ci = ticket + 1;
    consumeReceiveCqe(q, ticket, entry, opOwn, /*directConsumeSignal=*/false, nullptr, maxSpinCount);
    return true;
  }

  __device__ __noinline__ bool poll() {
    auto* state = mailbox();
    if (state->pendingSignals != 0) {
      const bool needFlush = state->pendingVisibilityFlush != 0;
      const ReceiveDmaTicket dmaTicket = needFlush ? postReceiveDma() : ReceiveDmaTicket{};
      --state->pendingSignals;
      ++counters[0];
      if (needFlush) waitReceiveDma(dmaTicket);
      acknowledgeReceived(state);
      return true;
    }
    auto* q = static_cast<doca_gpu_dev_verbs_qp*>(qp);
    const uint64_t ticket = q->cq_rq.cqe_ci;
    const uint32_t cqeNum = qpRqCqeNum;
    auto* entry = reinterpret_cast<mlx5_cqe64*>(qpRqCqeDaddr) + (ticket & qpRqCqeMask);
    const uint8_t opOwn = loadAcquireSysGlobal(&entry->op_own);
    if ((opOwn & MLX5_CQE_OWNER_MASK) != static_cast<uint8_t>((ticket & cqeNum) != 0)) {
      acknowledgeReceived(state);
      return false;
    }
    const uint8_t opcode = opOwn >> DOCA_GPUNETIO_VERBS_MLX5_CQE_OPCODE_SHIFT;
    immediateRequire(opcode != MLX5_CQE_RESP_ERR && opcode != MLX5_CQE_INVALID, "Immediate receive CQ error");
    q->cq_rq.cqe_ci = ticket + 1;
    if (consumeReceiveCqe(q, ticket, entry, opOwn, /*directConsumeSignal=*/true)) {
      acknowledgeReceived(state);
      return true;
    }
    return false;
  }

  template <bool FlushVisibility>
  __device__ __noinline__ bool waitPendingSignals(ImmediateMailbox* state, int64_t maxSpinCount) {
    const bool needFlush = state->pendingVisibilityFlush != 0;
    if constexpr (FlushVisibility) {
      const ReceiveDmaTicket dmaTicket = needFlush ? postReceiveDma(maxSpinCount) : ReceiveDmaTicket{};
      --state->pendingSignals;
      ++counters[0];
      if (needFlush) waitReceiveDma(dmaTicket, maxSpinCount);
      acknowledgeReceived(state, maxSpinCount);
      return false;
    } else {
      const bool needsFlush = !implicitVisibility && needFlush;
      --state->pendingSignals;
      if (state->pendingSignals == 0) state->pendingVisibilityFlush = 0;
      ++counters[0];
      acknowledgeReceived(state, maxSpinCount);
      return needsFlush;
    }
  }

  __device__ __noinline__ void prepareDumpFallback(doca_gpu_dev_verbs_wqe* globalWqe, uint64_t dumpIndex) const {
    uint4 cseg, dseg;
    buildDumpWqe(dumpIndex, cseg, dseg);
    auto* g4 = reinterpret_cast<uint4*>(globalWqe);
    storeWqeSegGlobal(g4 + 0, cseg);
    storeWqeSegGlobal(g4 + 1, dseg);
    asm volatile("" ::: "memory");
    fenceReleaseSys();
  }

  template <bool FlushVisibility>
  MSCCLPP_DEVICE_INLINE bool waitImpl(int64_t maxSpinCount) {
    auto* state = mailbox();
    if (__builtin_expect(state->pendingSignals != 0, 0)) {
      return waitPendingSignals<FlushVisibility>(state, maxSpinCount);
    }
    auto* q = static_cast<doca_gpu_dev_verbs_qp*>(qp);
    auto* entries = reinterpret_cast<mlx5_cqe64*>(qpRqCqeDaddr);
    const uint32_t cqeNum = qpRqCqeNum;
    const uint32_t cqeMask = qpRqCqeMask;
    int64_t spins = 0;
    while (true) {
      const uint64_t ticket = q->cq_rq.cqe_ci;
      auto* entry = entries + (ticket & cqeMask);
      const uint8_t expectedOwner = static_cast<uint8_t>((ticket & cqeNum) != 0);
      uint8_t opOwn = loadAcquireSysGlobal(&entry->op_own);
      bool specDumpReady = false;
      ImmediateConsistencyState* cState = nullptr;
      uint64_t dumpIndex = 0;
      uint64_t nextCounter = 0;
      bool shouldPublishRq = false;
      mlx5_cqe64* dumpCqeEntry = nullptr;
      uint8_t dumpExpectedOwner = 0;
      uint32_t dumpDbrVal = 0;
      uint64_t dumpDbVal = 0;
#if MSCCLPP_BULK_AVAILABLE && defined(DOCA_GPUNETIO_VERBS_HAS_TMA_COPY)
      doca_gpu_dev_verbs_wqe* dumpStaged = nullptr;
      bool dumpUseBf = false;
#endif
      if ((opOwn & MLX5_CQE_OWNER_MASK) != expectedOwner) {
        acknowledgeReceived(state, maxSpinCount);
        if constexpr (FlushVisibility) {
          if (!implicitVisibility && ticket >= state->dmaVerifiedCi) {
            cState = consistencyState;
            if (__builtin_expect(ldgImmutable(&cState->shared) == 0, 1)) {
              dumpIndex = cState->rsvdIndex;
              const uint64_t sqLimit = sendSqBackpressureLimit(cqpSqWqeNum, cqpSqCqeNum);
              if (__builtin_expect(dumpIndex - cState->cqeCi >= sqLimit, 0)) {
                drainConsistencyCqLocked(cState, dumpIndex, maxSpinCount);
              }
              auto* globalWqe = cqpSqWqePtr(dumpIndex);
#if MSCCLPP_BULK_AVAILABLE && defined(DOCA_GPUNETIO_VERBS_HAS_TMA_COPY)
              const uint32_t slot = blueFlameSlot();
              if (useBlueFlame(1, slot)) {
                dumpStaged = blueFlameWqeSlot(slot);
                uint4 cseg, dseg;
                buildDumpWqe(dumpIndex, cseg, dseg);
                auto* s4 = reinterpret_cast<uint4*>(dumpStaged);
                auto* g4 = reinterpret_cast<uint4*>(globalWqe);
                s4[0] = cseg;
                s4[1] = dseg;
                storeWqeSegGlobal(g4 + 0, cseg);
                storeWqeSegGlobal(g4 + 1, dseg);
                asm volatile("" ::: "memory");
                fenceReleaseSys();
                bulkFence();
                dumpUseBf = true;
              } else {
                prepareDumpFallback(globalWqe, dumpIndex);
                dumpUseBf = false;
              }
#else
              prepareDumpFallback(globalWqe, dumpIndex);
#endif
              dumpDbrVal = static_cast<uint32_t>(doca_gpu_dev_verbs_prepare_dbr(static_cast<uint32_t>(dumpIndex + 1)));
              dumpDbVal = prepareSqDb(cqpSqNumShift8Be, dumpIndex + 1);
              nextCounter = counters[0] + 1;
              const uint64_t rqBatch = receivePublishBatch();
              shouldPublishRq = ((ticket + 1) & (rqBatch - 1)) == 0;
              dumpCqeEntry = reinterpret_cast<mlx5_cqe64*>(cqpSqCqeDaddr) + (dumpIndex & cqpSqCqeMask);
              dumpExpectedOwner = static_cast<uint8_t>((dumpIndex & cqpSqCqeNum) != 0);
              specDumpReady = true;
            }
          }
        }
        while (true) {
          immediateRequire(maxSpinCount < 0 || spins++ < maxSpinCount, "Immediate receive timeout");
          opOwn = loadAcquireSysGlobal(&entry->op_own);
          if ((opOwn & MLX5_CQE_OWNER_MASK) == expectedOwner) break;
        }
      }
      const uint8_t opcode = opOwn >> DOCA_GPUNETIO_VERBS_MLX5_CQE_OPCODE_SHIFT;
      immediateRequire(opcode != MLX5_CQE_RESP_ERR && opcode != MLX5_CQE_INVALID, "Immediate receive CQ error");
      if constexpr (FlushVisibility) {
        if (specDumpReady && __builtin_expect(opcode == MLX5_CQE_RESP_WR_IMM, 1)) {
#if MSCCLPP_BULK_AVAILABLE && defined(DOCA_GPUNETIO_VERBS_HAS_TMA_COPY)
          if (dumpUseBf) {
            bulkStore(cqpSqDb, dumpStaged, 64);
            bulkStoreCommit();
          }
#endif
          {
            cuda::atomic_ref<uint32_t, cuda::thread_scope_system> dbrecRef(*cqpSqDbrec);
            dbrecRef.store(dumpDbrVal, cuda::memory_order_relaxed);
          }
          ringSqDb(cqpSqDb, dumpDbVal);
          const uint32_t immediate =
              doca_gpu_dev_verbs_bswap32(doca_gpu_dev_verbs_load_relaxed_sys_global(&entry->imm_inval_pkey));
          cState->rsvdIndex = dumpIndex + 1;
          if (__builtin_expect((immediate & (tagMask | noPayloadFlag)) == 0, 1)) {
            immediateRequire((immediate & signalSequenceMask) == (nextCounter & signalSequenceMask),
                             "Immediate receive sequence mismatch");
            q->cq_rq.cqe_ci = ticket + 1;
            counters[0] = nextCounter;
            state->dmaVerifiedCi = ticket + 1;
            if (__builtin_expect(shouldPublishRq, 0)) publishReceives(q);
#if MSCCLPP_BULK_AVAILABLE && defined(DOCA_GPUNETIO_VERBS_HAS_TMA_COPY)
            if (dumpUseBf) bulkStoreWaitSource();
#endif
            int64_t dumpSpins = 0;
            uint8_t dumpOpOwn = 0;
            while (true) {
              dumpOpOwn = loadAcquireSysGlobal(&dumpCqeEntry->op_own);
              if ((dumpOpOwn & MLX5_CQE_OWNER_MASK) == dumpExpectedOwner) break;
              immediateRequire(maxSpinCount < 0 || dumpSpins++ < maxSpinCount, "Immediate send CQ timeout");
            }
            const uint8_t dumpOpcode = dumpOpOwn >> DOCA_GPUNETIO_VERBS_MLX5_CQE_OPCODE_SHIFT;
            immediateRequire(dumpOpcode != MLX5_CQE_REQ_ERR && dumpOpcode != MLX5_CQE_INVALID,
                             "Immediate send CQ error");
            cState->cqeCi = dumpIndex + 1;
            return false;
          }
#if MSCCLPP_BULK_AVAILABLE && defined(DOCA_GPUNETIO_VERBS_HAS_TMA_COPY)
          if (dumpUseBf) bulkStoreWaitSource();
#endif
          {
            int64_t dumpSpins = 0;
            uint8_t dumpOpOwn = 0;
            while (true) {
              dumpOpOwn = loadAcquireSysGlobal(&dumpCqeEntry->op_own);
              if ((dumpOpOwn & MLX5_CQE_OWNER_MASK) == dumpExpectedOwner) break;
              immediateRequire(maxSpinCount < 0 || dumpSpins++ < maxSpinCount, "Immediate send CQ timeout");
            }
            const uint8_t dumpOpcode = dumpOpOwn >> DOCA_GPUNETIO_VERBS_MLX5_CQE_OPCODE_SHIFT;
            immediateRequire(dumpOpcode != MLX5_CQE_REQ_ERR && dumpOpcode != MLX5_CQE_INVALID,
                             "Immediate send CQ error");
            cState->cqeCi = dumpIndex + 1;
            state->dmaVerifiedCi = ticket + 1;
          }
        }
      }
      q->cq_rq.cqe_ci = ticket + 1;
      bool needsFlush = false;
      if (__builtin_expect(consumeReceiveCqe<FlushVisibility>(q, ticket, entry, opOwn, /*directConsumeSignal=*/true,
                                                              FlushVisibility ? nullptr : &needsFlush, maxSpinCount),
                           1)) {
        acknowledgeReceived(state, maxSpinCount);
        return needsFlush;
      }
    }
  }

  MSCCLPP_DEVICE_INLINE void wait(int64_t maxSpinCount = 100000000) { waitImpl<true>(maxSpinCount); }

  MSCCLPP_DEVICE_INLINE bool waitWithoutFlush(int64_t maxSpinCount = 100000000) {
    return waitImpl<false>(maxSpinCount);
  }

  MSCCLPP_DEVICE_INLINE void completeReceiveVisibility(int64_t maxSpinCount = 100000000) {
    if (!implicitVisibility) completeReceiveDma(maxSpinCount);
  }

  __device__ __noinline__ static void prepareNonInline(doca_gpu_dev_verbs_qp* q, doca_gpu_dev_verbs_wqe* wqe,
                                                       uint64_t index, uint64_t destination, uint32_t destinationKey,
                                                       uint64_t source, uint32_t sourceKey, uint32_t bytes) {
    doca_gpu_dev_verbs_wqe_prepare_write(q, wqe, static_cast<uint16_t>(index), DOCA_GPUNETIO_MLX5_OPCODE_RDMA_WRITE,
                                         DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE, 0, destination, key(destinationKey),
                                         source, key(sourceKey), bytes);
  }

  MSCCLPP_DEVICE_INLINE static void prepare(doca_gpu_dev_verbs_qp* q, doca_gpu_dev_verbs_wqe* wqe, uint64_t index,
                                            uint64_t destination, uint32_t destinationKey, uint64_t source,
                                            uint32_t sourceKey, uint32_t bytes, bool allowInline, bool notify,
                                            uint32_t sequence) {
    if (allowInline && bytes > 0 && bytes <= 16 && bytes % 4 == 0 && source % 4 == 0) {
      doca_gpu_dev_verbs_prepare_inl_rdma_write_wqe_header(q, wqe, static_cast<uint16_t>(index),
                                                           DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE, destination,
                                                           key(destinationKey), bytes);
      auto* data = reinterpret_cast<uint32_t*>(wqe) + 8;
      data[0] = doca_gpu_dev_verbs_bswap32(bytes | MLX5_INLINE_SEG);
      if (bytes == 16 && source % 16 == 0) {
        uint4 packet;
        asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(packet.x), "=r"(packet.y), "=r"(packet.z), "=r"(packet.w)
                     : "l"(source)
                     : "memory");
        data[1] = packet.x;
        data[2] = packet.y;
        data[3] = packet.z;
        data[4] = packet.w;
      } else {
        for (uint32_t word = 0; word < bytes / 4; ++word) {
          uint32_t value;
          asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(value) : "l"(source + word * 4) : "memory");
          data[1 + word] = value;
        }
      }
    } else {
      prepareNonInline(q, wqe, index, destination, destinationKey, source, sourceKey, bytes);
    }
    asm volatile("" ::: "memory");
    auto* control = reinterpret_cast<doca_gpu_dev_verbs_wqe_ctrl_seg*>(&wqe->dseg0);
    if (bytes == 0) {
      // A zero-length data segment encodes 2 GiB; an empty notification must omit the segment.
      control->qpn_ds = __ldg(&q->sq_num_shift8_be) | doca_gpu_dev_verbs_bswap32(2U);
    }
    if (notify) {
      control->opmod_idx_opcode = doca_gpu_dev_verbs_bswap32(
          (static_cast<uint32_t>(static_cast<uint16_t>(index)) << DOCA_GPUNETIO_VERBS_WQE_IDX_SHIFT) |
          DOCA_GPUNETIO_MLX5_OPCODE_RDMA_WRITE_IMM);
      control->imm = doca_gpu_dev_verbs_bswap32(sequence);
    }
  }

  MSCCLPP_DEVICE_INLINE void buildEmptyWriteWqe(uint64_t index, uint64_t destination, uint32_t destinationKey,
                                                uint32_t sequence, uint4& cseg, uint4& rseg) const {
    cseg = make_uint4(doca_gpu_dev_verbs_bswap32(
                          (static_cast<uint32_t>(static_cast<uint16_t>(index)) << DOCA_GPUNETIO_VERBS_WQE_IDX_SHIFT) |
                          DOCA_GPUNETIO_MLX5_OPCODE_RDMA_WRITE_IMM),
                      qpSqNumShift8Be2ds, static_cast<uint32_t>(DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE) << 24,
                      doca_gpu_dev_verbs_bswap32(sequence));
    const uint64_t raddrBe = doca_gpu_dev_verbs_bswap64(destination);
    rseg = make_uint4(static_cast<uint32_t>(raddrBe), static_cast<uint32_t>(raddrBe >> 32), destinationKey, 0U);
  }

  MSCCLPP_DEVICE_INLINE void buildInlineWqe(uint64_t index, uint64_t destination, uint32_t destinationKey,
                                            uint64_t source, uint32_t bytes, bool notify, uint32_t sequence,
                                            uint4& cseg, uint4& rseg, uint4& dseg2, uint4& dseg3) const {
    const uint32_t opcode = notify ? DOCA_GPUNETIO_MLX5_OPCODE_RDMA_WRITE_IMM : DOCA_GPUNETIO_MLX5_OPCODE_RDMA_WRITE;
    cseg = make_uint4(
        doca_gpu_dev_verbs_bswap32(
            (static_cast<uint32_t>(static_cast<uint16_t>(index)) << DOCA_GPUNETIO_VERBS_WQE_IDX_SHIFT) | opcode),
        bytes <= 12 ? qpSqNumShift8Be3ds : qpSqNumShift8Be4ds,
        static_cast<uint32_t>(DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE) << 24,
        notify ? doca_gpu_dev_verbs_bswap32(sequence) : 0U);
    const uint64_t raddrBe = doca_gpu_dev_verbs_bswap64(destination);
    rseg = make_uint4(static_cast<uint32_t>(raddrBe), static_cast<uint32_t>(raddrBe >> 32), destinationKey, 0U);
    const uint32_t inlHdr = doca_gpu_dev_verbs_bswap32(bytes | MLX5_INLINE_SEG);
    if (bytes == 16 && source % 16 == 0) {
      uint4 packet;
      asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                   : "=r"(packet.x), "=r"(packet.y), "=r"(packet.z), "=r"(packet.w)
                   : "l"(source)
                   : "memory");
      dseg2 = make_uint4(inlHdr, packet.x, packet.y, packet.z);
      dseg3 = make_uint4(packet.w, 0U, 0U, 0U);
    } else if (bytes == 8 && source % 8 == 0) {
      uint2 pair;
      asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(pair.x), "=r"(pair.y) : "l"(source) : "memory");
      dseg2 = make_uint4(inlHdr, pair.x, pair.y, 0U);
      dseg3 = make_uint4(0U, 0U, 0U, 0U);
    } else {
      uint32_t w0 = 0U, w1 = 0U, w2 = 0U, w3 = 0U;
      asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(w0) : "l"(source) : "memory");
      if (bytes >= 8) asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(w1) : "l"(source + 4) : "memory");
      if (bytes >= 12) asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(w2) : "l"(source + 8) : "memory");
      if (bytes == 16) asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(w3) : "l"(source + 12) : "memory");
      dseg2 = make_uint4(inlHdr, w0, w1, w2);
      dseg3 = make_uint4(w3, 0U, 0U, 0U);
    }
  }

  __device__ __noinline__ static void prepareAndMirrorNonInline(doca_gpu_dev_verbs_qp* q,
                                                                doca_gpu_dev_verbs_wqe* staged,
                                                                doca_gpu_dev_verbs_wqe* globalWqe, uint64_t index,
                                                                uint64_t destination, uint32_t destinationKey,
                                                                uint64_t source, uint32_t sourceKey, uint32_t bytes,
                                                                bool notify, uint32_t sequence) {
    prepare(q, staged, index, destination, destinationKey, source, sourceKey, bytes, /*allowInline=*/false, notify,
            sequence);
    const int mirrorEnd = bytes == 0 ? 4 : 6;
    auto* d = reinterpret_cast<uint64_t*>(globalWqe);
    auto* s = reinterpret_cast<uint64_t*>(staged);
    for (int segment = 0; segment < mirrorEnd; segment += 2) doca_gpu_dev_verbs_store_wqe_seg(d + segment, s + segment);
  }

  __device__ __noinline__ static void submitWriteFallback(doca_gpu_dev_verbs_qp* q, doca_gpu_dev_verbs_wqe* globalWqe,
                                                          uint64_t index, uint64_t destination, uint32_t destinationKey,
                                                          uint64_t source, uint32_t sourceKey, uint32_t bytes,
                                                          bool allowInline, bool notify, uint32_t sequence,
                                                          int mirrorEnd) {
    alignas(16) doca_gpu_dev_verbs_wqe localWqe;
    prepare(q, &localWqe, index, destination, destinationKey, source, sourceKey, bytes, allowInline, notify, sequence);
    auto* d = reinterpret_cast<uint64_t*>(globalWqe);
    auto* s = reinterpret_cast<uint64_t*>(&localWqe);
    for (int segment = 0; segment < mirrorEnd; segment += 2) doca_gpu_dev_verbs_store_wqe_seg(d + segment, s + segment);
    asm volatile("" ::: "memory");
    doca_gpu_dev_verbs_submit_db<sharing, DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS,
                                 DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_ASYNC_STORE_RELEASE, DOCA_GPUNETIO_VERBS_QP_SQ>(
        q, index + 1);
  }

  template <auto Mode, bool WaitBlueFlameSource = true>
  MSCCLPP_DEVICE_INLINE bool write(const GpuNetIoMemoryDeviceHandle& dst, uint64_t dstOffset,
                                   const GpuNetIoMemoryDeviceHandle& src, uint64_t srcOffset, uint64_t size,
                                   bool notify, uint32_t controlImmediate = 0, int64_t maxSpinCount = 100000000) {
    static_assert(Mode == decltype(Mode)::Exclusive, "DeviceNoAtomic requires one exclusive GPU owner per QP");
#if defined(DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE)
    constexpr uint64_t maxWriteSize = DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE;
#else
    constexpr uint64_t maxWriteSize = 0x40000000ULL;
#endif
    static_assert(maxWriteSize < MLX5_INLINE_SEG);
    immediateRequire(size <= maxWriteSize, "Immediate WRITE exceeds one work request");
    if (!notify && size == 0) return false;
    auto* q = static_cast<doca_gpu_dev_verbs_qp*>(qp);
    const uint64_t sqLimit = sendSqBackpressureLimit(qpSqWqeNum, qpSqCqeNum);
    if (__builtin_expect(q->sq_rsvd_index - q->cq_sq.cqe_ci >= sqLimit, 0)) flushQpSlow(q, maxSpinCount);
    uint32_t sequence = controlImmediate;
    if (controlImmediate == 0) {
      if (notify) {
        auto* state = mailbox();
        bool hasPayload = (size > 0);
        if (__builtin_expect(state->payloadSinceNotify != 0, 0)) {
          state->payloadSinceNotify = 0;
          hasPayload = true;
        }
        sequence = static_cast<uint32_t>(++counters[1] & signalSequenceMask) | (hasPayload ? 0U : noPayloadFlag);
      } else {
        mailbox()->payloadSinceNotify = 1;
      }
    }
    const auto index = doca_gpu_dev_verbs_reserve_wq_slots<sharing, DOCA_GPUNETIO_VERBS_QP_SQ, false>(q, 1);
    auto* globalWqe = qpSqWqePtr(index);
    const uint32_t bytes = static_cast<uint32_t>(size);
    const bool allowInline = src.inlineable != 0;
    const bool isInline = allowInline && bytes > 0 && bytes <= 16 && bytes % 4 == 0 && (src.addr + srcOffset) % 4 == 0;
#if MSCCLPP_BULK_AVAILABLE && defined(DOCA_GPUNETIO_VERBS_HAS_TMA_COPY)
    const uint32_t slot = blueFlameSlot();
    if (__builtin_expect(useBlueFlame(size, slot), 1)) {
      auto* staged = blueFlameWqeSlot(slot);
      if (__builtin_expect(isInline, 1)) {
        uint4 cseg, rseg, dseg2, dseg3;
        buildInlineWqe(index, dst.addr + dstOffset, dst.key, src.addr + srcOffset, bytes, notify, sequence, cseg, rseg,
                       dseg2, dseg3);
        auto* s4 = reinterpret_cast<uint4*>(staged);
        auto* g4 = reinterpret_cast<uint4*>(globalWqe);
        s4[0] = cseg;
        s4[1] = rseg;
        s4[2] = dseg2;
        storeWqeSegGlobal(g4 + 0, cseg);
        storeWqeSegGlobal(g4 + 1, rseg);
        storeWqeSegGlobal(g4 + 2, dseg2);
        if (bytes == 16) {
          s4[3] = dseg3;
          storeWqeSegGlobal(g4 + 3, dseg3);
        }
      } else if (bytes == 0) {
        uint4 cseg, rseg;
        buildEmptyWriteWqe(index, dst.addr + dstOffset, dst.key, sequence, cseg, rseg);
        auto* s4 = reinterpret_cast<uint4*>(staged);
        auto* g4 = reinterpret_cast<uint4*>(globalWqe);
        s4[0] = cseg;
        s4[1] = rseg;
        storeWqeSegGlobal(g4 + 0, cseg);
        storeWqeSegGlobal(g4 + 1, rseg);
      } else {
        prepareAndMirrorNonInline(q, staged, globalWqe, index, dst.addr + dstOffset, dst.key, src.addr + srcOffset,
                                  src.key, bytes, notify, sequence);
      }
      asm volatile("" ::: "memory");
      fenceReleaseSys();
      if (!isInline && bytes > 0) bulkFenceGlobal();
      bulkFence();
      bulkStore(qpSqDb, staged, 64);
      bulkStoreCommit();
      updateSqDbr(qpSqDbrec, static_cast<uint32_t>(index + 1));
      ringSqDb(qpSqDb, prepareSqDb(qpSqNumShift8Be, index + 1));
      if constexpr (WaitBlueFlameSource) {
        bulkStoreWaitSource();
        return false;
      } else {
        return true;
      }
    }
#endif
    const int mirrorEnd = isInline ? 8 : (bytes == 0 ? 4 : 6);
    submitWriteFallback(q, globalWqe, index, dst.addr + dstOffset, dst.key, src.addr + srcOffset, src.key, bytes,
                        allowInline, notify, sequence, mirrorEnd);
    return false;
  }

  template <auto Mode>
  MSCCLPP_DEVICE_INLINE void writeAndFlush(const GpuNetIoMemoryDeviceHandle& dst, uint64_t dstOffset,
                                           const GpuNetIoMemoryDeviceHandle& src, uint64_t srcOffset, uint64_t size,
                                           bool notify, int64_t maxSpinCount = 100000000) {
    static_assert(Mode == decltype(Mode)::Exclusive, "DeviceNoAtomic requires one exclusive GPU owner per QP");
    acknowledgeReceived(maxSpinCount);
    [[maybe_unused]] const bool bfPending =
        write<Mode, /*WaitBlueFlameSource=*/false>(dst, dstOffset, src, srcOffset, size, notify, 0, maxSpinCount);
    flushQp(static_cast<doca_gpu_dev_verbs_qp*>(qp), maxSpinCount);
#if MSCCLPP_BULK_AVAILABLE && defined(DOCA_GPUNETIO_VERBS_HAS_TMA_COPY)
    if (bfPending) bulkStoreWaitSource();
#endif
  }

  MSCCLPP_DEVICE_INLINE bool useCompact(const GpuNetIoMemoryDeviceHandle& dst, uint64_t offset, int64_t delta) const {
    const auto* state = mailbox();
    return delta == 1 && state->transmitTarget == dst.addr + offset && state->transmitKey == dst.key;
  }

  MSCCLPP_DEVICE_INLINE static void prepareInlineCommand(doca_gpu_dev_verbs_qp* q, doca_gpu_dev_verbs_wqe* wqe,
                                                         uint64_t index, uint64_t destination, uint32_t destinationKey,
                                                         const ImmediateCommand& command, uint32_t immediate) {
    doca_gpu_dev_verbs_prepare_inl_rdma_write_wqe_header(q, wqe, static_cast<uint16_t>(index),
                                                         DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE, destination,
                                                         key(destinationKey), immediateCommandWireBytes);
    auto* data = reinterpret_cast<uint32_t*>(wqe) + 8;
    data[0] = doca_gpu_dev_verbs_bswap32(immediateCommandWireBytes | MLX5_INLINE_SEG);
    data[1] = static_cast<uint32_t>(command.sequence);
    data[2] = static_cast<uint32_t>(command.sequence >> 32);
    data[3] = static_cast<uint32_t>(command.target);
    data[4] = static_cast<uint32_t>(command.target >> 32);
    data[5] = static_cast<uint32_t>(command.delta);
    data[6] = static_cast<uint32_t>(command.delta >> 32);
    data[7] = command.key;
    auto* control = reinterpret_cast<doca_gpu_dev_verbs_wqe_ctrl_seg*>(&wqe->dseg0);
    asm volatile("" ::: "memory");
    control->opmod_idx_opcode = doca_gpu_dev_verbs_bswap32(
        (static_cast<uint32_t>(static_cast<uint16_t>(index)) << DOCA_GPUNETIO_VERBS_WQE_IDX_SHIFT) |
        DOCA_GPUNETIO_MLX5_OPCODE_RDMA_WRITE_IMM);
    control->imm = doca_gpu_dev_verbs_bswap32(immediate);
  }

  template <auto Mode>
  MSCCLPP_DEVICE_INLINE void writeInlineCommand(uint64_t dstOffset, const ImmediateCommand& command, uint32_t immediate,
                                                int64_t maxSpinCount = 100000000) {
    static_assert(Mode == decltype(Mode)::Exclusive, "DeviceNoAtomic requires one exclusive GPU owner per QP");
    auto* q = static_cast<doca_gpu_dev_verbs_qp*>(qp);
    const uint64_t sqLimit = sendSqBackpressureLimit(qpSqWqeNum, qpSqCqeNum);
    if (__builtin_expect(q->sq_rsvd_index - q->cq_sq.cqe_ci >= sqLimit, 0)) flushQpSlow(q, maxSpinCount);
    const auto index = doca_gpu_dev_verbs_reserve_wq_slots<sharing, DOCA_GPUNETIO_VERBS_QP_SQ, false>(q, 1);
    auto* globalWqe = qpSqWqePtr(index);
#if MSCCLPP_BULK_AVAILABLE && defined(DOCA_GPUNETIO_VERBS_HAS_TMA_COPY)
    const uint32_t slot = blueFlameSlot();
    if (useBlueFlame(immediateCommandWireBytes, slot)) {
      auto* staged = blueFlameWqeSlot(slot);
      prepareInlineCommand(q, staged, index, remoteControl.addr + dstOffset, remoteControl.key, command, immediate);
      auto* d = reinterpret_cast<uint64_t*>(globalWqe);
      auto* s = reinterpret_cast<uint64_t*>(staged);
      for (int segment = 0; segment < 8; segment += 2) doca_gpu_dev_verbs_store_wqe_seg(d + segment, s + segment);
      asm volatile("" ::: "memory");
      fenceReleaseSys();
      bulkFence();
      bulkStore(qpSqDb, staged, 64);
      bulkStoreCommit();
      updateSqDbr(qpSqDbrec, static_cast<uint32_t>(index + 1));
      ringSqDb(qpSqDb, prepareSqDb(qpSqNumShift8Be, index + 1));
      bulkStoreWaitSource();
      return;
    }
#endif
    alignas(16) doca_gpu_dev_verbs_wqe localWqe;
    prepareInlineCommand(q, &localWqe, index, remoteControl.addr + dstOffset, remoteControl.key, command, immediate);
    auto* d = reinterpret_cast<uint64_t*>(globalWqe);
    auto* s = reinterpret_cast<uint64_t*>(&localWqe);
    for (int segment = 0; segment < 8; segment += 2) doca_gpu_dev_verbs_store_wqe_seg(d + segment, s + segment);
    asm volatile("" ::: "memory");
    doca_gpu_dev_verbs_submit_db<sharing, DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS,
                                 DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_ASYNC_STORE_RELEASE, DOCA_GPUNETIO_VERBS_QP_SQ>(
        q, index + 1);
  }

  MSCCLPP_DEVICE_INLINE void reserveAccumulate(int64_t maxSpinCount = 100000000) {
    auto* state = mailbox();
    int64_t spins = 0;
    while (state->transmitted - state->acknowledged >= commandWindow) {
      progress(maxSpinCount);
      immediateRequire(maxSpinCount < 0 || spins++ < maxSpinCount, "Immediate accumulation acknowledgment timeout");
    }
    immediateRequire(state->transmitted != UINT64_MAX, "Immediate accumulation sequence exhausted");
  }

  template <auto Mode>
  MSCCLPP_DEVICE_INLINE void submitCompact(const GpuNetIoMemoryDeviceHandle& dst, uint64_t dstOffset,
                                           const GpuNetIoMemoryDeviceHandle& src, uint64_t srcOffset, uint64_t size,
                                           int64_t maxSpinCount = 100000000) {
    auto* state = mailbox();
    bool hasPayload = (size > 0);
    if (__builtin_expect(state->payloadSinceNotify != 0, 0)) {
      state->payloadSinceNotify = 0;
      hasPayload = true;
    }
    const auto sequence = ++state->transmitted;
    write<Mode>(dst, dstOffset, src, srcOffset, size, true,
                compactTag | (hasPayload ? 0U : noPayloadFlag) | static_cast<uint32_t>(sequence & signalSequenceMask),
                maxSpinCount);
  }

  template <auto Mode>
  MSCCLPP_DEVICE_INLINE void submitCommand(const GpuNetIoMemoryDeviceHandle& dst, uint64_t offset, int64_t delta,
                                           int64_t maxSpinCount = 100000000) {
    static_assert(Mode == decltype(Mode)::Exclusive, "DeviceNoAtomic requires one exclusive GPU owner per QP");
    auto* state = mailbox();
    if (useCompact(dst, offset, delta)) {
      submitCompact<Mode>(remoteControl, 0, scratch, 0, 0, maxSpinCount);
      return;
    }
    const uint64_t sequence = ++state->transmitted;
    state->payloadSinceNotify = 0;
    const ImmediateCommand command{sequence, dst.addr + offset, static_cast<uint64_t>(delta), dst.key};
    const uint64_t dstOffset =
        offsetof(ImmediateMailbox, receive) + (sequence & (commandWindow - 1)) * sizeof(ImmediateCommand);
    writeInlineCommand<Mode>(dstOffset, command, commandTag | static_cast<uint32_t>(sequence & sequenceMask),
                             maxSpinCount);
    if (delta == 1) {
      state->transmitTarget = dst.addr + offset;
      state->transmitKey = dst.key;
    }
  }

  template <auto Mode>
  MSCCLPP_DEVICE_INLINE void flushAccumulates(int64_t maxSpinCount = 100000000) {
    static_assert(Mode == decltype(Mode)::Exclusive, "DeviceNoAtomic requires one exclusive GPU owner per QP");
    auto* state = mailbox();
    int64_t spins = 0;
    while (state->acknowledged != state->transmitted) {
      progress(maxSpinCount);
      immediateRequire(maxSpinCount < 0 || spins++ < maxSpinCount, "Immediate accumulation acknowledgment timeout");
    }
    acknowledgeReceived(maxSpinCount);
    flushQp(static_cast<doca_gpu_dev_verbs_qp*>(qp), maxSpinCount);
  }

  template <auto Mode>
  MSCCLPP_DEVICE_INLINE void flush(int64_t maxSpinCount = 100000000) {
    static_assert(Mode == decltype(Mode)::Exclusive, "DeviceNoAtomic requires one exclusive GPU owner per QP");
    acknowledgeReceived(maxSpinCount);
    flushQp(static_cast<doca_gpu_dev_verbs_qp*>(qp), maxSpinCount);
  }
#else
  template <auto Mode, bool WaitBlueFlameSource = true>
  MSCCLPP_DEVICE_INLINE bool write(const GpuNetIoMemoryDeviceHandle&, uint64_t, const GpuNetIoMemoryDeviceHandle&,
                                   uint64_t, uint64_t, bool, uint32_t = 0, int64_t = 100000000) {
    immediateRequire(false, "DeviceNoAtomic requires the SDK provider");
    return false;
  }
  template <auto Mode>
  MSCCLPP_DEVICE_INLINE void writeAndFlush(const GpuNetIoMemoryDeviceHandle&, uint64_t,
                                           const GpuNetIoMemoryDeviceHandle&, uint64_t, uint64_t, bool,
                                           int64_t = 100000000) {
    immediateRequire(false, "DeviceNoAtomic requires the SDK provider");
  }
  template <auto Mode>
  MSCCLPP_DEVICE_INLINE void flush(int64_t = 100000000) {
    immediateRequire(false, "DeviceNoAtomic requires the SDK provider");
  }
  MSCCLPP_DEVICE_INLINE bool poll() {
    immediateRequire(false, "DeviceNoAtomic requires the SDK provider");
    return false;
  }
  MSCCLPP_DEVICE_INLINE bool progress(int64_t = 100000000) {
    immediateRequire(false, "DeviceNoAtomic requires the SDK provider");
    return false;
  }
  MSCCLPP_DEVICE_INLINE void reserveAccumulate(int64_t = 100000000) {
    immediateRequire(false, "DeviceNoAtomic requires the SDK provider");
  }
  MSCCLPP_DEVICE_INLINE bool useCompact(const GpuNetIoMemoryDeviceHandle&, uint64_t, int64_t) const { return false; }
  template <auto Mode>
  MSCCLPP_DEVICE_INLINE void submitCompact(const GpuNetIoMemoryDeviceHandle&, uint64_t,
                                           const GpuNetIoMemoryDeviceHandle&, uint64_t, uint64_t, int64_t = 100000000) {
    immediateRequire(false, "DeviceNoAtomic requires the SDK provider");
  }
  template <auto Mode>
  MSCCLPP_DEVICE_INLINE void submitCommand(const GpuNetIoMemoryDeviceHandle&, uint64_t, int64_t, int64_t = 100000000) {
    immediateRequire(false, "DeviceNoAtomic requires the SDK provider");
  }
  template <auto Mode>
  MSCCLPP_DEVICE_INLINE void flushAccumulates(int64_t = 100000000) {
    immediateRequire(false, "DeviceNoAtomic requires the SDK provider");
  }
  MSCCLPP_DEVICE_INLINE void wait(int64_t = 100000000) {
    immediateRequire(false, "DeviceNoAtomic requires the SDK provider");
  }
  MSCCLPP_DEVICE_INLINE bool waitWithoutFlush(int64_t = 100000000) {
    immediateRequire(false, "DeviceNoAtomic requires the SDK provider");
    return false;
  }
  MSCCLPP_DEVICE_INLINE void completeReceiveVisibility(int64_t = 100000000) {
    immediateRequire(false, "DeviceNoAtomic requires the SDK provider");
  }
#endif
#endif
};

}  // namespace mscclpp::detail
#endif  // MSCCLPP_GPUNETIO_IMMEDIATE_DEVICE_HPP_
