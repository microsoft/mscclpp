// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_GPUNETIO_IMMEDIATE_DEVICE_HPP_
#define MSCCLPP_GPUNETIO_IMMEDIATE_DEVICE_HPP_

#include <cstddef>
#include <cstdio>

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

// BlueFlame TMA WQE staging slots per CTA:
// - Warp 0 lanes 0..31 map to slots 0..31 (preserving single-warp multi-lane callers).
// - Warps 1..32 lane 0 map to slots 32..63 (enabling multi-warp parallel QP posting without SIMT serialization).
// - All other threads return kGpuNetIoBlueFlameSlotCount and fall back to submit_db.
inline constexpr uint32_t kGpuNetIoBlueFlameSlotCount = 64u;

MSCCLPP_HOST_DEVICE_INLINE constexpr uint32_t gpuNetIoBlueFlameSlot(uint32_t linearTid) {
  if (linearTid < 32u) return linearTid;
  if ((linearTid & 31u) == 0u) {
    const uint32_t warpIdx = linearTid >> 5u;
    if (warpIdx <= 32u) return 31u + warpIdx;
  }
  return kGpuNetIoBlueFlameSlotCount;
}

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
  ImmediateCommand receive[commandWindow];
  uint64_t transmitted;
  uint64_t received;
  uint64_t acknowledged;
  uint64_t pendingSignals;
  uint64_t pendingVisibilityFlush;
  uint64_t transmitTarget;
  uint64_t receiveTarget;
  uint64_t acknowledgmentSent;
  uint64_t dmaVerifiedCi;
  uint64_t payloadSinceNotify;
  uint32_t transmitKey;
};
static_assert(sizeof(ImmediateMailbox) % sizeof(uint64_t) == 0);

struct ImmediateRegion {
  uint64_t address;
  uint64_t bytes;
  uint32_t key;
  bool operator==(const ImmediateRegion&) const = default;
};

struct alignas(64) ImmediateConsistencyState {
  uint32_t lock;
  // Monotonic 0 -> 1 host setup-time flag: all QPs sharing a (pd, gpuId, port, gidIndex)
  // must be constructed before launching kernels on them.
  uint32_t shared;
  uint64_t rsvdIndex;
  uint64_t cqeCi;
  uint64_t publishedCi;
};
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

  static constexpr uint32_t sequenceMask = 0x3fffffff;
  static constexpr uint32_t commandTag = 0x80000000;
  static constexpr uint32_t acknowledgmentTag = 0x40000000;
  static constexpr uint32_t compactTag = 0xc0000000;
  static constexpr uint32_t tagMask = 0xc0000000;
  static constexpr uint32_t noPayloadFlag = 0x20000000;
  static constexpr uint32_t signalMetaShift = 27;
  static constexpr uint32_t signalMetaValueMask = 0x3u;
  static constexpr uint32_t signalMetaMask = signalMetaValueMask << signalMetaShift;
  static constexpr uint32_t signalSequenceMask = 0x07ffffff;
  static_assert((tagMask & noPayloadFlag) == 0);
  static_assert(((tagMask | noPayloadFlag) & signalMetaMask) == 0);
  static_assert(((tagMask | noPayloadFlag | signalMetaMask) & signalSequenceMask) == 0);
  static_assert((tagMask | noPayloadFlag | signalMetaMask | signalSequenceMask) == 0xffffffffu);
  static constexpr uint64_t compactWindow = ImmediateMailbox::commandWindow;
  static constexpr uint64_t commandWindow = ImmediateMailbox::commandWindow;
  static constexpr uint64_t acknowledgmentCreditBatch = commandWindow / 2;

  MSCCLPP_HOST_DEVICE_INLINE static constexpr uint32_t encodeSignalImmediate(uint64_t sequence, bool hasPayload,
                                                                             uint32_t meta = 0) {
    return static_cast<uint32_t>(sequence & signalSequenceMask) | ((meta & signalMetaValueMask) << signalMetaShift) |
           (hasPayload ? 0U : noPayloadFlag);
  }

  MSCCLPP_HOST_DEVICE_INLINE static constexpr uint32_t decodeSignalMeta(uint32_t immediate) {
    return (immediate & signalMetaMask) >> signalMetaShift;
  }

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
    const uint64_t quarter = static_cast<uint64_t>(cqeNum) / 4;
    if (quarter >= 64) return 64;
    uint64_t batch = 1;
    while ((batch << 1) <= quarter) batch <<= 1;
    return batch;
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

  struct ReceiveDmaTicket {
    uint64_t ticket = 0;
    bool bfPending = false;
    uint64_t verifiedCi = 0;
  };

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

  MSCCLPP_DEVICE_INLINE static void publishSendCq(doca_gpu_dev_verbs_qp* q, uint64_t consumed) {
    cuda::atomic_ref<uint32_t, cuda::thread_scope_system> consumer(*q->cq_sq.dbrec);
    consumer.store(doca_gpu_dev_verbs_bswap32(static_cast<uint32_t>(consumed) & DOCA_GPUNETIO_VERBS_CQE_CI_MASK),
                   cuda::memory_order_release);
  }

  MSCCLPP_DEVICE_INLINE static void flushQp(doca_gpu_dev_verbs_qp* q, int64_t maxSpinCount, bool forcePublish = false) {
    const uint64_t ticket = q->sq_rsvd_index;
    if (ticket == 0) return;
    const uint64_t target = ticket - 1;
    const uint64_t prevCi = q->cq_sq.cqe_ci;
    const uint32_t cqeNum = q->cq_sq.cqe_num;
    if (target < prevCi) {
      fenceAcquireSys();
      if (forcePublish) publishSendCq(q, prevCi);
      return;
    }
    immediateRequire(target - prevCi < cqeNum, "Immediate send CQ overrun");
    auto* entry = reinterpret_cast<mlx5_cqe64*>(q->cq_sq.cqe_daddr) + (target & q->cq_sq.cqe_mask);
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
    if (shouldPublishSendCq(prevCi, ticket, cqeNum, forcePublish)) publishSendCq(q, ticket);
  }

  MSCCLPP_DEVICE_INLINE static uint64_t receivePublishBatch(const doca_gpu_dev_verbs_qp* q) {
    const uint64_t rqLimit = q->rq_wqe_num / 2;
    const uint64_t cqLimit = (static_cast<uint64_t>(q->cq_rq.cqe_mask) + 1) / 2;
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

  MSCCLPP_DEVICE_INLINE void initializeReceives() {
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

  __device__ __noinline__ static void drainConsistencyCqLocked(doca_gpu_dev_verbs_qp* q,
                                                               ImmediateConsistencyState* cState, uint64_t ticket,
                                                               int64_t maxSpinCount, bool forcePublish) {
    if (ticket == 0) return;
    const uint64_t target = ticket - 1;
    const uint64_t prevCi = loadRelaxedGpuGlobal(&cState->cqeCi);
    const uint32_t cqeNum = q->cq_sq.cqe_num;
    if (target < prevCi) {
      fenceAcquireSys();
      if (forcePublish) {
        publishSendCq(q, prevCi);
        cState->publishedCi = prevCi;
      }
      return;
    }
    immediateRequire(target - prevCi < cqeNum, "Immediate send CQ overrun");
    auto* entry = reinterpret_cast<mlx5_cqe64*>(q->cq_sq.cqe_daddr) + (target & q->cq_sq.cqe_mask);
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
    const uint64_t updatedCi = atomicMaxReleaseGpuGlobal(&cState->cqeCi, ticket);
    const uint64_t publishCi = ticket > updatedCi ? ticket : updatedCi;
    if (shouldPublishSendCq(cState->publishedCi, publishCi, cqeNum, forcePublish)) {
      publishSendCq(q, publishCi);
      cState->publishedCi = publishCi;
    }
  }

#if MSCCLPP_BULK_AVAILABLE && defined(DOCA_GPUNETIO_VERBS_HAS_TMA_COPY)
  MSCCLPP_DEVICE_INLINE static uint32_t blueFlameSlot() {
    const uint32_t tid = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    return detail::gpuNetIoBlueFlameSlot(tid);
  }

  MSCCLPP_DEVICE_INLINE static doca_gpu_dev_verbs_wqe* blueFlameWqeSlot(uint32_t slot) {
    static_assert(sizeof(GpuNetIoWqeSlot) == sizeof(doca_gpu_dev_verbs_wqe));
    __shared__ GpuNetIoWqeSlot slots[blueFlameSlotCount];
    return reinterpret_cast<doca_gpu_dev_verbs_wqe*>(slots[slot].storage);
  }
#endif

  MSCCLPP_DEVICE_INLINE static void bulkFenceGlobal() { asm volatile("fence.proxy.async.global;" ::: "memory"); }

  MSCCLPP_DEVICE_INLINE ReceiveDmaTicket submitReceiveDmaSlot(doca_gpu_dev_verbs_qp* q, uint64_t index) {
    auto* globalWqe = doca_gpu_dev_verbs_get_wqe_ptr(q, index);
#if MSCCLPP_BULK_AVAILABLE && defined(DOCA_GPUNETIO_VERBS_HAS_TMA_COPY)
    const uint32_t slot = blueFlameSlot();
    if (useBlueFlame(1, slot)) {
      auto* staged = blueFlameWqeSlot(slot);
      doca_gpu_dev_verbs_wqe_prepare_dump(q, staged, static_cast<uint16_t>(index),
                                          DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE, scratch.addr, key(scratch.key), 1);
      asm volatile("" ::: "memory");
      auto* d = reinterpret_cast<uint64_t*>(globalWqe);
      auto* s = reinterpret_cast<uint64_t*>(staged);
      doca_gpu_dev_verbs_store_wqe_seg(d + 0, s + 0);
      doca_gpu_dev_verbs_store_wqe_seg(d + 2, s + 2);
      asm volatile("" ::: "memory");
      fenceReleaseSys();
      bulkFenceGlobal();
      bulkFence();
      q->sq_wqe_pi = index + 1;
      bulkStore(q->sq_db, staged, 64);
      bulkStoreCommit();
      doca_priv_gpu_dev_verbs_update_dbr<DOCA_GPUNETIO_VERBS_QP_SQ>(q, index + 1);
      doca_gpu_dev_verbs_ring_db<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS,
                                 DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_ASYNC_STORE_RELEASE>(q, index + 1);
      return {index + 1, true};
    }
#endif
    doca_gpu_dev_verbs_wqe_prepare_dump(q, globalWqe, static_cast<uint16_t>(index),
                                        DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE, scratch.addr, key(scratch.key), 1);
    asm volatile("" ::: "memory");
    fenceReleaseSys();
    doca_priv_gpu_dev_verbs_update_dbr<DOCA_GPUNETIO_VERBS_QP_SQ>(q, index + 1);
    doca_gpu_dev_verbs_ring_db<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS,
                               DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_ASYNC_STORE_RELEASE>(q, index + 1);
    return {index + 1, false};
  }

  MSCCLPP_DEVICE_INLINE ReceiveDmaTicket postReceiveDma(int64_t maxSpinCount = 100000000) {
    auto* q = static_cast<doca_gpu_dev_verbs_qp*>(consistencyQp);
    auto* cState = consistencyState;
    if (__builtin_expect(cState->shared == 0, 1)) {
      const uint64_t index = cState->rsvdIndex;
      const uint64_t sqLimit = sendSqBackpressureLimit(q->sq_wqe_num, q->cq_sq.cqe_num);
      if (__builtin_expect(index - cState->publishedCi >= sqLimit, 0)) {
        drainConsistencyCqLocked(q, cState, index, maxSpinCount, /*forcePublish=*/true);
      }
      cState->rsvdIndex = index + 1;
      return submitReceiveDmaSlot(q, index);
    }
    ReceiveDmaTicket result{};
    // Warp-safe GPU spinlock in GPU HBM; consistencyQp is shared per (pd, gpu, port, gidIndex).
    int64_t spins = 0;
    bool done = false;
    while (!done) {
      if (tryAcquireConsistencyLock(&cState->lock)) {
        const uint64_t index = cState->rsvdIndex;
        const uint64_t sqLimit = sendSqBackpressureLimit(q->sq_wqe_num, q->cq_sq.cqe_num);
        const uint64_t ci = cState->publishedCi;
        if (__builtin_expect(index - ci >= sqLimit, 0)) {
          drainConsistencyCqLocked(q, cState, index, maxSpinCount, /*forcePublish=*/true);
        }
        cState->rsvdIndex = index + 1;
        result = submitReceiveDmaSlot(q, index);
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

  __device__ __noinline__ static void waitReceiveDmaShared(doca_gpu_dev_verbs_qp* q, ImmediateConsistencyState* cState,
                                                           uint64_t ticket, int64_t maxSpinCount) {
    const uint64_t target = ticket - 1;
    const uint32_t cqeNum = q->cq_sq.cqe_num;
    if (target < loadRelaxedGpuGlobal(&cState->cqeCi)) {
      fenceAcquireSys();
      return;
    }
    auto* entry = reinterpret_cast<mlx5_cqe64*>(q->cq_sq.cqe_daddr) + (target & q->cq_sq.cqe_mask);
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
    const uint64_t prevCi = atomicMaxReleaseGpuGlobal(&cState->cqeCi, ticket);
    if (ticket > prevCi && shouldPublishSendCq(prevCi, ticket, cqeNum, /*forcePublish=*/false)) {
      int64_t lockSpins = 0;
      bool done = false;
      while (!done) {
        if (tryAcquireConsistencyLock(&cState->lock)) {
          const uint64_t ci = loadRelaxedGpuGlobal(&cState->cqeCi);
          if (ci > cState->publishedCi) {
            publishSendCq(q, ci);
            cState->publishedCi = ci;
          }
          releaseConsistencyLock(&cState->lock);
          done = true;
        } else {
          immediateRequire(maxSpinCount < 0 || lockSpins++ < maxSpinCount, "Immediate consistency lock timeout");
          __nanosleep(64);
        }
      }
    }
  }

  MSCCLPP_DEVICE_INLINE void waitReceiveDma(ReceiveDmaTicket dmaTicket, int64_t maxSpinCount = 100000000) {
    const uint64_t ticket = dmaTicket.ticket;
    if (ticket > 0) {
      auto* q = static_cast<doca_gpu_dev_verbs_qp*>(consistencyQp);
      auto* cState = consistencyState;
      if (__builtin_expect(cState->shared == 0, 1)) {
        const uint64_t target = ticket - 1;
        const uint32_t cqeNum = q->cq_sq.cqe_num;
        auto* entry = reinterpret_cast<mlx5_cqe64*>(q->cq_sq.cqe_daddr) + (target & q->cq_sq.cqe_mask);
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
        const uint64_t prevCi = cState->cqeCi;
        cState->cqeCi = ticket;
        if (__builtin_expect(shouldPublishSendCq(prevCi, ticket, cqeNum, /*forcePublish=*/false), 0)) {
          publishSendCq(q, ticket);
          cState->publishedCi = ticket;
        }
      } else {
        waitReceiveDmaShared(q, cState, ticket, maxSpinCount);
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

  MSCCLPP_DEVICE_INLINE void completeReceiveDma(int64_t maxSpinCount = 100000000) {
    const ReceiveDmaTicket ticket = postReceiveDma(maxSpinCount);
    waitReceiveDma(ticket, maxSpinCount);
  }

  MSCCLPP_DEVICE_INLINE static uint64_t scanArrivedReceiveCqes(doca_gpu_dev_verbs_qp* q, uint64_t ticket) {
    auto* entries = reinterpret_cast<mlx5_cqe64*>(q->cq_rq.cqe_daddr);
    const uint32_t cqeNum = q->cq_rq.cqe_num;
    const uint32_t cqeMask = q->cq_rq.cqe_mask;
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

  MSCCLPP_DEVICE_INLINE void ensureReceiveDmaVisible(doca_gpu_dev_verbs_qp* q, uint64_t ticket, ImmediateMailbox* state,
                                                     bool shouldPublish, int64_t maxSpinCount = 100000000) {
    const bool needFlush = ticket >= state->dmaVerifiedCi;
    const uint64_t scan = needFlush ? scanArrivedReceiveCqes(q, ticket) : 0;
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

  MSCCLPP_DEVICE_INLINE void sendAcknowledgment(ImmediateMailbox* state, int64_t maxSpinCount = 100000000) {
    write<ControlOwner::Exclusive>(remoteControl, 0, scratch, 0, 0, true,
                                   acknowledgmentTag | static_cast<uint32_t>(state->received & sequenceMask), 0,
                                   maxSpinCount);
    state->acknowledgmentSent = state->received;
  }

  MSCCLPP_DEVICE_INLINE void acknowledgeReceived(ImmediateMailbox* state, int64_t maxSpinCount = 100000000) {
    if (__builtin_expect(state->acknowledgmentSent != state->received, 0)) sendAcknowledgment(state, maxSpinCount);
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

  MSCCLPP_DEVICE_INLINE void receiveCommand(doca_gpu_dev_verbs_qp* q, uint64_t ticket, uint32_t immediate,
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

  MSCCLPP_DEVICE_INLINE void consumeNonSignalCqe(doca_gpu_dev_verbs_qp* q, uint64_t ticket, uint32_t immediate,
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
                                               int64_t maxSpinCount = 100000000, uint32_t* metaOut = nullptr) {
    const auto opcode = opOwn >> DOCA_GPUNETIO_VERBS_MLX5_CQE_OPCODE_SHIFT;
    immediateRequire(opcode == MLX5_CQE_RESP_WR_IMM, "Immediate receive opcode mismatch");
    const auto immediate =
        doca_gpu_dev_verbs_bswap32(doca_gpu_dev_verbs_load_relaxed_sys_global(&entry->imm_inval_pkey));
    const uint64_t batch = receivePublishBatch(q);
    const bool shouldPublish = (q->cq_rq.cqe_ci & (batch - 1)) == 0;
    const auto tag = immediate & tagMask;
    if (__builtin_expect(tag == 0, 1)) {
      const bool hasPayload = (immediate & noPayloadFlag) == 0;
      auto* state = mailbox();
      if (directConsumeSignal) {
        const uint64_t nextCounter = counters[0] + 1;
        immediateRequire((immediate & signalSequenceMask) == (nextCounter & signalSequenceMask),
                         "Immediate receive sequence mismatch");
        if (metaOut != nullptr) *metaOut = decodeSignalMeta(immediate);
        if constexpr (FlushVisibility) {
          const bool needFlush = !implicitVisibility && hasPayload && ticket >= state->dmaVerifiedCi;
          const uint64_t scan = needFlush ? scanArrivedReceiveCqes(q, ticket) : 0;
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
      immediateRequire(decodeSignalMeta(immediate) == 0u, "Buffered immediate signal metadata is unsupported");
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

  MSCCLPP_DEVICE_INLINE bool progress(int64_t maxSpinCount = 100000000) {
    auto* q = static_cast<doca_gpu_dev_verbs_qp*>(qp);
    const uint64_t ticket = q->cq_rq.cqe_ci;
    const uint32_t cqeNum = q->cq_rq.cqe_num;
    auto* entry = reinterpret_cast<mlx5_cqe64*>(q->cq_rq.cqe_daddr) + (ticket & q->cq_rq.cqe_mask);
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

  MSCCLPP_DEVICE_INLINE bool poll() {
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
    const uint32_t cqeNum = q->cq_rq.cqe_num;
    auto* entry = reinterpret_cast<mlx5_cqe64*>(q->cq_rq.cqe_daddr) + (ticket & q->cq_rq.cqe_mask);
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
  MSCCLPP_DEVICE_INLINE bool waitImpl(int64_t maxSpinCount, uint32_t* metaOut = nullptr) {
    auto* state = mailbox();
    if (__builtin_expect(state->pendingSignals != 0, 0)) {
      if (metaOut != nullptr) *metaOut = 0u;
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
    auto* q = static_cast<doca_gpu_dev_verbs_qp*>(qp);
    auto* entries = reinterpret_cast<mlx5_cqe64*>(q->cq_rq.cqe_daddr);
    const uint32_t cqeNum = q->cq_rq.cqe_num;
    const uint32_t cqeMask = q->cq_rq.cqe_mask;
    int64_t spins = 0;
    while (true) {
      const uint64_t ticket = q->cq_rq.cqe_ci;
      auto* entry = entries + (ticket & cqeMask);
      const uint8_t expectedOwner = static_cast<uint8_t>((ticket & cqeNum) != 0);
      uint8_t opOwn = loadAcquireSysGlobal(&entry->op_own);
      bool specDumpReady = false;
      doca_gpu_dev_verbs_qp* cq = nullptr;
      ImmediateConsistencyState* cState = nullptr;
      uint64_t dumpIndex = 0;
      uint64_t nextCounter = 0;
      bool shouldPublishRq = false;
      mlx5_cqe64* dumpCqeEntry = nullptr;
      uint8_t dumpExpectedOwner = 0;
      bool needPublishDumpCq = false;
#if MSCCLPP_BULK_AVAILABLE && defined(DOCA_GPUNETIO_VERBS_HAS_TMA_COPY)
      doca_gpu_dev_verbs_wqe* dumpStaged = nullptr;
      bool dumpUseBf = false;
#endif
      if ((opOwn & MLX5_CQE_OWNER_MASK) != expectedOwner) {
        acknowledgeReceived(state, maxSpinCount);
        if constexpr (FlushVisibility) {
          if (!implicitVisibility && ticket >= state->dmaVerifiedCi) {
            cq = static_cast<doca_gpu_dev_verbs_qp*>(consistencyQp);
            cState = consistencyState;
            if (__builtin_expect(cState->shared == 0, 1)) {
              dumpIndex = cState->rsvdIndex;
              const uint64_t sqLimit = sendSqBackpressureLimit(cq->sq_wqe_num, cq->cq_sq.cqe_num);
              if (__builtin_expect(dumpIndex - cState->publishedCi >= sqLimit, 0)) {
                drainConsistencyCqLocked(cq, cState, dumpIndex, maxSpinCount, /*forcePublish=*/true);
              }
              auto* globalWqe = doca_gpu_dev_verbs_get_wqe_ptr(cq, dumpIndex);
#if MSCCLPP_BULK_AVAILABLE && defined(DOCA_GPUNETIO_VERBS_HAS_TMA_COPY)
              const uint32_t slot = blueFlameSlot();
              if (useBlueFlame(1, slot)) {
                dumpStaged = blueFlameWqeSlot(slot);
                doca_gpu_dev_verbs_wqe_prepare_dump(cq, dumpStaged, static_cast<uint16_t>(dumpIndex),
                                                    DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE, scratch.addr,
                                                    key(scratch.key), 1);
                asm volatile("" ::: "memory");
                auto* d = reinterpret_cast<uint64_t*>(globalWqe);
                auto* s = reinterpret_cast<uint64_t*>(dumpStaged);
                doca_gpu_dev_verbs_store_wqe_seg(d + 0, s + 0);
                doca_gpu_dev_verbs_store_wqe_seg(d + 2, s + 2);
                asm volatile("" ::: "memory");
                fenceReleaseSys();
                bulkFenceGlobal();
                bulkFence();
                dumpUseBf = true;
              } else {
                doca_gpu_dev_verbs_wqe_prepare_dump(cq, globalWqe, static_cast<uint16_t>(dumpIndex),
                                                    DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE, scratch.addr,
                                                    key(scratch.key), 1);
                asm volatile("" ::: "memory");
                fenceReleaseSys();
                dumpUseBf = false;
              }
#else
              doca_gpu_dev_verbs_wqe_prepare_dump(cq, globalWqe, static_cast<uint16_t>(dumpIndex),
                                                  DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE, scratch.addr, key(scratch.key),
                                                  1);
              asm volatile("" ::: "memory");
              fenceReleaseSys();
#endif
              nextCounter = counters[0] + 1;
              const uint64_t rqBatch = receivePublishBatch(q);
              shouldPublishRq = ((ticket + 1) & (rqBatch - 1)) == 0;
              const uint32_t dumpCqeNum = cq->cq_sq.cqe_num;
              dumpCqeEntry = reinterpret_cast<mlx5_cqe64*>(cq->cq_sq.cqe_daddr) + (dumpIndex & cq->cq_sq.cqe_mask);
              dumpExpectedOwner = static_cast<uint8_t>((dumpIndex & dumpCqeNum) != 0);
              needPublishDumpCq = shouldPublishSendCq(cState->cqeCi, dumpIndex + 1, dumpCqeNum, /*forcePublish=*/false);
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
          const uint32_t immediate =
              doca_gpu_dev_verbs_bswap32(doca_gpu_dev_verbs_load_relaxed_sys_global(&entry->imm_inval_pkey));
          if (__builtin_expect((immediate & (tagMask | noPayloadFlag)) == 0, 1)) {
#if MSCCLPP_BULK_AVAILABLE && defined(DOCA_GPUNETIO_VERBS_HAS_TMA_COPY)
            if (dumpUseBf) {
              cq->sq_wqe_pi = dumpIndex + 1;
              bulkStore(cq->sq_db, dumpStaged, 64);
              bulkStoreCommit();
              doca_priv_gpu_dev_verbs_update_dbr<DOCA_GPUNETIO_VERBS_QP_SQ>(cq, dumpIndex + 1);
              doca_gpu_dev_verbs_ring_db<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS,
                                         DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_ASYNC_STORE_RELEASE>(cq, dumpIndex + 1);
            } else {
              doca_priv_gpu_dev_verbs_update_dbr<DOCA_GPUNETIO_VERBS_QP_SQ>(cq, dumpIndex + 1);
              doca_gpu_dev_verbs_ring_db<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS,
                                         DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_ASYNC_STORE_RELEASE>(cq, dumpIndex + 1);
            }
#else
            doca_priv_gpu_dev_verbs_update_dbr<DOCA_GPUNETIO_VERBS_QP_SQ>(cq, dumpIndex + 1);
            doca_gpu_dev_verbs_ring_db<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS,
                                       DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_ASYNC_STORE_RELEASE>(cq, dumpIndex + 1);
#endif
            immediateRequire((immediate & signalSequenceMask) == (nextCounter & signalSequenceMask),
                             "Immediate receive sequence mismatch");
            cState->rsvdIndex = dumpIndex + 1;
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
            if (__builtin_expect(needPublishDumpCq, 0)) {
              publishSendCq(cq, dumpIndex + 1);
              cState->publishedCi = dumpIndex + 1;
            }
            return false;
          }
        }
      }
      q->cq_rq.cqe_ci = ticket + 1;
      bool needsFlush = false;
      if (__builtin_expect(
              consumeReceiveCqe<FlushVisibility>(q, ticket, entry, opOwn, /*directConsumeSignal=*/true,
                                                 FlushVisibility ? nullptr : &needsFlush, maxSpinCount, metaOut),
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

  MSCCLPP_DEVICE_INLINE bool waitWithoutFlushWithMeta(uint32_t* metaOut, int64_t maxSpinCount = 100000000) {
    return waitImpl<false>(maxSpinCount, metaOut);
  }

  MSCCLPP_DEVICE_INLINE void completeReceiveVisibility(int64_t maxSpinCount = 100000000) {
    if (!implicitVisibility) completeReceiveDma(maxSpinCount);
  }

  MSCCLPP_DEVICE_INLINE ReceiveDmaTicket postReceiveVisibility(int64_t maxSpinCount = 100000000) {
    if (implicitVisibility) return {0, false, 0};
    auto* q = static_cast<doca_gpu_dev_verbs_qp*>(qp);
    const uint64_t verifiedCi = q != nullptr ? q->cq_rq.cqe_ci : 0;
    return {postReceiveDma(maxSpinCount), false, verifiedCi};
  }

  MSCCLPP_DEVICE_INLINE void waitReceiveVisibility(const ReceiveDmaTicket& dma, int64_t maxSpinCount = 100000000) {
    if (implicitVisibility) return;
    waitReceiveDma(dma.ticket, maxSpinCount);
    if (localControl.addr != 0) {
      auto* state = reinterpret_cast<ImmediateMailbox*>(localControl.addr);
      if (dma.verifiedCi > state->dmaVerifiedCi) state->dmaVerifiedCi = dma.verifiedCi;
    }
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
      doca_gpu_dev_verbs_wqe_prepare_write(q, wqe, static_cast<uint16_t>(index), DOCA_GPUNETIO_MLX5_OPCODE_RDMA_WRITE,
                                           DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE, 0, destination, key(destinationKey),
                                           source, key(sourceKey), bytes);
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

  template <auto Mode, bool WaitBlueFlameSource = true>
  MSCCLPP_DEVICE_INLINE bool write(const GpuNetIoMemoryDeviceHandle& dst, uint64_t dstOffset,
                                   const GpuNetIoMemoryDeviceHandle& src, uint64_t srcOffset, uint64_t size,
                                   bool notify, uint32_t controlImmediate = 0, uint32_t signalMeta = 0,
                                   int64_t maxSpinCount = 100000000) {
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
    const uint64_t sqLimit = sendSqBackpressureLimit(q->sq_wqe_num, q->cq_sq.cqe_num);
    if (q->sq_rsvd_index - q->cq_sq.cqe_ci >= sqLimit) flushQp(q, maxSpinCount, /*forcePublish=*/true);
    uint32_t sequence = controlImmediate;
    if (controlImmediate == 0) {
      if (notify) {
        auto* state = mailbox();
        const bool hasPayload = (size > 0) || (state->payloadSinceNotify != 0);
        if (hasPayload) state->payloadSinceNotify = 0;
        sequence = encodeSignalImmediate(++counters[1], hasPayload, signalMeta);
      } else {
        mailbox()->payloadSinceNotify = 1;
      }
    }
    const auto index = doca_gpu_dev_verbs_reserve_wq_slots<sharing, DOCA_GPUNETIO_VERBS_QP_SQ, false>(q, 1);
    auto* globalWqe = doca_gpu_dev_verbs_get_wqe_ptr(q, index);
    const uint32_t bytes = static_cast<uint32_t>(size);
    const bool allowInline = src.inlineable != 0;
    const bool isInline = allowInline && bytes > 0 && bytes <= 16 && bytes % 4 == 0 && (src.addr + srcOffset) % 4 == 0;
    const int mirrorEnd = isInline ? 8 : (bytes == 0 ? 4 : 6);
#if MSCCLPP_BULK_AVAILABLE && defined(DOCA_GPUNETIO_VERBS_HAS_TMA_COPY)
    const uint32_t slot = blueFlameSlot();
    if (useBlueFlame(size, slot)) {
      auto* staged = blueFlameWqeSlot(slot);
      prepare(q, staged, index, dst.addr + dstOffset, dst.key, src.addr + srcOffset, src.key, bytes, allowInline,
              notify, sequence);
      auto* d = reinterpret_cast<uint64_t*>(globalWqe);
      auto* s = reinterpret_cast<uint64_t*>(staged);
      for (int segment = 0; segment < mirrorEnd; segment += 2)
        doca_gpu_dev_verbs_store_wqe_seg(d + segment, s + segment);
      asm volatile("" ::: "memory");
      doca_gpu_dev_verbs_mark_wqes_ready<sharing>(q, index, index);
      fenceReleaseSys();
      bulkFenceGlobal();
      bulkFence();
      q->sq_wqe_pi = index + 1;
      bulkStore(q->sq_db, staged, 64);
      bulkStoreCommit();
      doca_priv_gpu_dev_verbs_update_dbr<DOCA_GPUNETIO_VERBS_QP_SQ>(q, index + 1);
      doca_gpu_dev_verbs_ring_db<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS,
                                 DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_ASYNC_STORE_RELEASE>(q, index + 1);
      if constexpr (WaitBlueFlameSource) {
        bulkStoreWaitSource();
        return false;
      } else {
        return true;
      }
    }
#endif
    alignas(16) doca_gpu_dev_verbs_wqe localWqe;
    prepare(q, &localWqe, index, dst.addr + dstOffset, dst.key, src.addr + srcOffset, src.key, bytes, allowInline,
            notify, sequence);
    auto* d = reinterpret_cast<uint64_t*>(globalWqe);
    auto* s = reinterpret_cast<uint64_t*>(&localWqe);
    for (int segment = 0; segment < mirrorEnd; segment += 2) doca_gpu_dev_verbs_store_wqe_seg(d + segment, s + segment);
    asm volatile("" ::: "memory");
    doca_gpu_dev_verbs_mark_wqes_ready<sharing>(q, index, index);
    doca_gpu_dev_verbs_submit_db<sharing, DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS,
                                 DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_ASYNC_STORE_RELEASE, DOCA_GPUNETIO_VERBS_QP_SQ>(
        q, index + 1);
    return false;
  }

  template <uint32_t NumWords>
  MSCCLPP_DEVICE_INLINE static void prepareInlineWords(doca_gpu_dev_verbs_qp* q, doca_gpu_dev_verbs_wqe* wqe,
                                                       uint64_t index, uint64_t destination, uint32_t destinationKey,
                                                       const uint32_t (&words)[NumWords]) {
    static_assert(NumWords >= 1 && NumWords <= 4, "Inline packet write supports 4 to 16 bytes");
    constexpr uint32_t bytes = NumWords * sizeof(uint32_t);
    doca_gpu_dev_verbs_prepare_inl_rdma_write_wqe_header(q, wqe, static_cast<uint16_t>(index),
                                                         DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE, destination,
                                                         key(destinationKey), bytes);
    auto* data = reinterpret_cast<uint32_t*>(wqe) + 8;
    data[0] = doca_gpu_dev_verbs_bswap32(bytes | MLX5_INLINE_SEG);
    for (uint32_t i = 0; i < NumWords; ++i) data[1 + i] = words[i];
    for (uint32_t i = NumWords; i < 7; ++i) data[1 + i] = 0U;
    asm volatile("" ::: "memory");
  }

  template <auto Mode, uint32_t NumWords>
  MSCCLPP_DEVICE_INLINE void writeInlineWords(const GpuNetIoMemoryDeviceHandle& dst, uint64_t dstOffset,
                                              const uint32_t (&words)[NumWords], int64_t maxSpinCount = 100000000) {
    static_assert(Mode == decltype(Mode)::Exclusive, "DeviceNoAtomic requires one exclusive GPU owner per QP");
    static_assert(NumWords >= 1 && NumWords <= 4, "Inline packet write supports 4 to 16 bytes");
    constexpr int mirrorEnd = (NumWords <= 3) ? 6 : 8;
    auto* q = static_cast<doca_gpu_dev_verbs_qp*>(qp);
    const uint64_t sqLimit = sendSqBackpressureLimit(q->sq_wqe_num, q->cq_sq.cqe_num);
    if (q->sq_rsvd_index - q->cq_sq.cqe_ci >= sqLimit) flushQp(q, maxSpinCount, /*forcePublish=*/true);
    mailbox()->payloadSinceNotify = 1;
    const auto index = doca_gpu_dev_verbs_reserve_wq_slots<sharing, DOCA_GPUNETIO_VERBS_QP_SQ, false>(q, 1);
    auto* globalWqe = doca_gpu_dev_verbs_get_wqe_ptr(q, index);
#if MSCCLPP_BULK_AVAILABLE && defined(DOCA_GPUNETIO_VERBS_HAS_TMA_COPY)
    const uint32_t slot = blueFlameSlot();
    if (useBlueFlame(NumWords * sizeof(uint32_t), slot)) {
      auto* staged = blueFlameWqeSlot(slot);
      prepareInlineWords<NumWords>(q, staged, index, dst.addr + dstOffset, dst.key, words);
      auto* d = reinterpret_cast<uint64_t*>(globalWqe);
      auto* s = reinterpret_cast<uint64_t*>(staged);
#pragma unroll
      for (int segment = 0; segment < mirrorEnd; segment += 2) {
        doca_gpu_dev_verbs_store_wqe_seg(d + segment, s + segment);
      }
      asm volatile("" ::: "memory");
      doca_gpu_dev_verbs_mark_wqes_ready<sharing>(q, index, index);
      fenceReleaseSys();
      bulkFenceGlobal();
      bulkFence();
      q->sq_wqe_pi = index + 1;
      bulkStore(q->sq_db, staged, 64);
      bulkStoreCommit();
      doca_priv_gpu_dev_verbs_update_dbr<DOCA_GPUNETIO_VERBS_QP_SQ>(q, index + 1);
      doca_gpu_dev_verbs_ring_db<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS,
                                 DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_ASYNC_STORE_RELEASE>(q, index + 1);
      bulkStoreWait();
      return;
    }
#endif
    alignas(16) doca_gpu_dev_verbs_wqe localWqe{};
    prepareInlineWords<NumWords>(q, &localWqe, index, dst.addr + dstOffset, dst.key, words);
    auto* d = reinterpret_cast<uint64_t*>(globalWqe);
    auto* s = reinterpret_cast<uint64_t*>(&localWqe);
#pragma unroll
    for (int segment = 0; segment < mirrorEnd; segment += 2) {
      doca_gpu_dev_verbs_store_wqe_seg(d + segment, s + segment);
    }
    asm volatile("" ::: "memory");
    doca_gpu_dev_verbs_mark_wqes_ready<sharing>(q, index, index);
    doca_gpu_dev_verbs_submit_db<sharing, DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS, DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_DEFAULT,
                                 DOCA_GPUNETIO_VERBS_QP_SQ>(q, index + 1);
  }

  template <auto Mode>
  MSCCLPP_DEVICE_INLINE void writeAndFlush(const GpuNetIoMemoryDeviceHandle& dst, uint64_t dstOffset,
                                           const GpuNetIoMemoryDeviceHandle& src, uint64_t srcOffset, uint64_t size,
                                           bool notify, int64_t maxSpinCount = 100000000) {
    static_assert(Mode == decltype(Mode)::Exclusive, "DeviceNoAtomic requires one exclusive GPU owner per QP");
    acknowledgeReceived(maxSpinCount);
    [[maybe_unused]] const bool bfPending =
        write<Mode, /*WaitBlueFlameSource=*/false>(dst, dstOffset, src, srcOffset, size, notify, 0, 0, maxSpinCount);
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
    const uint64_t sqLimit = sendSqBackpressureLimit(q->sq_wqe_num, q->cq_sq.cqe_num);
    if (q->sq_rsvd_index - q->cq_sq.cqe_ci >= sqLimit) flushQp(q, maxSpinCount, /*forcePublish=*/true);
    const auto index = doca_gpu_dev_verbs_reserve_wq_slots<sharing, DOCA_GPUNETIO_VERBS_QP_SQ, false>(q, 1);
    auto* globalWqe = doca_gpu_dev_verbs_get_wqe_ptr(q, index);
#if MSCCLPP_BULK_AVAILABLE && defined(DOCA_GPUNETIO_VERBS_HAS_TMA_COPY)
    const uint32_t slot = blueFlameSlot();
    if (useBlueFlame(immediateCommandWireBytes, slot)) {
      auto* staged = blueFlameWqeSlot(slot);
      prepareInlineCommand(q, staged, index, remoteControl.addr + dstOffset, remoteControl.key, command, immediate);
      auto* d = reinterpret_cast<uint64_t*>(globalWqe);
      auto* s = reinterpret_cast<uint64_t*>(staged);
      for (int segment = 0; segment < 8; segment += 2) doca_gpu_dev_verbs_store_wqe_seg(d + segment, s + segment);
      asm volatile("" ::: "memory");
      doca_gpu_dev_verbs_mark_wqes_ready<sharing>(q, index, index);
      fenceReleaseSys();
      bulkFenceGlobal();
      bulkFence();
      q->sq_wqe_pi = index + 1;
      bulkStore(q->sq_db, staged, 64);
      bulkStoreCommit();
      doca_priv_gpu_dev_verbs_update_dbr<DOCA_GPUNETIO_VERBS_QP_SQ>(q, index + 1);
      doca_gpu_dev_verbs_ring_db<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS,
                                 DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_ASYNC_STORE_RELEASE>(q, index + 1);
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
    doca_gpu_dev_verbs_mark_wqes_ready<sharing>(q, index, index);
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
    const bool hasPayload = (size > 0) || (state->payloadSinceNotify != 0);
    if (hasPayload) state->payloadSinceNotify = 0;
    const auto sequence = ++state->transmitted;
    write<Mode>(dst, dstOffset, src, srcOffset, size, true,
                compactTag | (hasPayload ? 0U : noPayloadFlag) | static_cast<uint32_t>(sequence & signalSequenceMask),
                0, maxSpinCount);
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

  MSCCLPP_DEVICE_INLINE bool pollAccumulates() {
    while (progress()) {
    }
    const auto* state = mailbox();
    return state->acknowledged == state->transmitted;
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
                                   uint64_t, uint64_t, bool, uint32_t = 0, uint32_t = 0, int64_t = 100000000) {
    immediateRequire(false, "DeviceNoAtomic requires the SDK provider");
    return false;
  }
  template <auto Mode, uint32_t NumWords>
  MSCCLPP_DEVICE_INLINE void writeInlineWords(const GpuNetIoMemoryDeviceHandle&, uint64_t, const uint32_t (&)[NumWords],
                                              int64_t = 100000000) {
    immediateRequire(false, "DeviceNoAtomic requires the SDK provider");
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
  MSCCLPP_DEVICE_INLINE bool pollAccumulates() {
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
  MSCCLPP_DEVICE_INLINE bool waitWithoutFlushWithMeta(uint32_t* metaOut, int64_t = 100000000) {
    if (metaOut != nullptr) *metaOut = 0u;
    immediateRequire(false, "DeviceNoAtomic requires the SDK provider");
    return false;
  }
  MSCCLPP_DEVICE_INLINE void completeReceiveVisibility(int64_t = 100000000) {
    immediateRequire(false, "DeviceNoAtomic requires the SDK provider");
  }
  MSCCLPP_DEVICE_INLINE ReceiveDmaTicket postReceiveVisibility(int64_t = 100000000) {
    immediateRequire(false, "DeviceNoAtomic requires the SDK provider");
    return {0, false, 0};
  }
  MSCCLPP_DEVICE_INLINE void waitReceiveVisibility(const ReceiveDmaTicket&, int64_t = 100000000) {
    immediateRequire(false, "DeviceNoAtomic requires the SDK provider");
  }
#endif
#endif
};

}  // namespace mscclpp::detail
#endif  // MSCCLPP_GPUNETIO_IMMEDIATE_DEVICE_HPP_
