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
  uint64_t token;
  ImmediateCommand receive[commandWindow];
  uint64_t transmitted;
  uint64_t received;
  uint64_t acknowledged;
  uint64_t pendingSignals;
  uint64_t transmitTarget;
  uint64_t receiveTarget;
  uint64_t acknowledgmentSent;
  uint64_t dmaVerifiedCi;
  uint32_t transmitKey;
};
static_assert(sizeof(ImmediateMailbox) % sizeof(uint64_t) == 0);

struct ImmediateRegion {
  uint64_t address;
  uint64_t bytes;
  uint32_t key;
};

struct GpuNetIoImmediateDeviceHandle {
  void* qp = nullptr;
  void* consistencyQp = nullptr;
  uint64_t* counters = nullptr;
  GpuNetIoMemoryDeviceHandle scratch{};
  bool implicitVisibility = false;
  GpuNetIoMemoryDeviceHandle localControl{};
  GpuNetIoMemoryDeviceHandle remoteControl{};
  const ImmediateRegion* regions = nullptr;
  uint32_t regionCount = 0;
  bool compactAccumulate = true;
  bool deferCompactAcknowledgments = true;

  static constexpr uint32_t sequenceMask = 0x3fffffff;
  static constexpr uint32_t commandTag = 0x80000000;
  static constexpr uint32_t acknowledgmentTag = 0x40000000;
  static constexpr uint32_t compactTag = 0xc0000000;
  static constexpr uint64_t compactWindow = ImmediateMailbox::commandWindow;
  static constexpr uint64_t commandWindow = ImmediateMailbox::commandWindow;
  static constexpr uint64_t acknowledgmentCreditBatch = commandWindow / 2;

  MSCCLPP_HOST_DEVICE_INLINE static bool shouldAcknowledgeProgress(uint64_t received, uint64_t acknowledgmentSent,
                                                                   bool deferAcknowledgments) {
    if (received == acknowledgmentSent) return false;
    if (!deferAcknowledgments) return true;
    return received - acknowledgmentSent >= acknowledgmentCreditBatch;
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
    const uint64_t batch = sendCqPublishBatch(cqeNum);
    return sqWqeNum > batch ? static_cast<uint64_t>(sqWqeNum) - batch : 1;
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

  MSCCLPP_DEVICE_INLINE static uint8_t loadAcquireSysGlobal(const uint8_t* ptr) {
    uint32_t value;
    asm volatile("ld.acquire.sys.global.u8 %0, [%1];" : "=r"(value) : "l"(ptr) : "memory");
    return static_cast<uint8_t>(value);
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
      doca_gpu_dev_verbs_fence_acquire<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>();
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
      immediateRequire(maxSpinCount < 0 || ++spins != maxSpinCount, "Immediate send CQ timeout");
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

  MSCCLPP_DEVICE_INLINE void completeReceiveDma() {
    auto* q = static_cast<doca_gpu_dev_verbs_qp*>(consistencyQp);
    const auto index = doca_gpu_dev_verbs_reserve_wq_slots<sharing, DOCA_GPUNETIO_VERBS_QP_SQ, false>(q, 1);
    auto* globalWqe = doca_gpu_dev_verbs_get_wqe_ptr(q, index);
#if MSCCLPP_BULK_AVAILABLE && defined(DOCA_GPUNETIO_VERBS_HAS_TMA_COPY)
    const uint32_t slot = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    if (slot < 32) {
      static_assert(sizeof(GpuNetIoWqeSlot) == sizeof(doca_gpu_dev_verbs_wqe));
      __shared__ GpuNetIoWqeSlot slots[32];
      auto* staged = reinterpret_cast<doca_gpu_dev_verbs_wqe*>(slots[slot].storage);
      doca_gpu_dev_verbs_wqe_prepare_dump(q, staged, static_cast<uint16_t>(index),
                                          DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE, scratch.addr, key(scratch.key), 1);
      auto* d = reinterpret_cast<uint64_t*>(globalWqe);
      auto* s = reinterpret_cast<uint64_t*>(staged);
      for (int segment = 0; segment < 4; segment += 2) doca_gpu_dev_verbs_store_wqe_seg(d + segment, s + segment);
      asm volatile("" ::: "memory");
      doca_gpu_dev_verbs_mark_wqes_ready<sharing>(q, index, index);
      bulkFence();
      doca_gpu_dev_verbs_submit_bf<sharing, DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>(q, index + 1, staged);
      bulkStoreCommit();
      flushQp(q, 100000000);
      bulkStoreWaitSource();
      return;
    }
#endif
    doca_gpu_dev_verbs_wqe_prepare_dump(q, globalWqe, static_cast<uint16_t>(index),
                                        DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE, scratch.addr, key(scratch.key), 1);
    doca_gpu_dev_verbs_mark_wqes_ready<sharing>(q, index, index);
    asm volatile("" ::: "memory");
    doca_gpu_dev_verbs_submit_db<sharing, DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS, DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_DEFAULT,
                                 DOCA_GPUNETIO_VERBS_QP_SQ>(q, index + 1);
    flushQp(q, 100000000);
  }

  MSCCLPP_DEVICE_INLINE void ensureReceiveDmaVisible(doca_gpu_dev_verbs_qp* q, uint64_t ticket,
                                                     ImmediateMailbox* state) {
    if (__builtin_expect(ticket < state->dmaVerifiedCi, 0)) return;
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
    completeReceiveDma();
    state->dmaVerifiedCi = scan;
  }

  MSCCLPP_DEVICE_INLINE ImmediateMailbox* mailbox() const {
    immediateRequire(localControl.addr != 0 && remoteControl.addr != 0, "Immediate control mailbox is unbound");
    return reinterpret_cast<ImmediateMailbox*>(localControl.addr);
  }

  MSCCLPP_DEVICE_INLINE void sendAcknowledgment(ImmediateMailbox* state) {
    write<ControlOwner::Exclusive>(remoteControl, 0, scratch, 0, 0, true,
                                   acknowledgmentTag | static_cast<uint32_t>(state->received & sequenceMask));
    state->acknowledgmentSent = state->received;
  }

  MSCCLPP_DEVICE_INLINE void acknowledgeReceived(ImmediateMailbox* state) {
    if (__builtin_expect(state->acknowledgmentSent != state->received, 0)) sendAcknowledgment(state);
  }

  MSCCLPP_DEVICE_INLINE void acknowledgeReceived() { acknowledgeReceived(mailbox()); }

  MSCCLPP_DEVICE_INLINE void applyAccumulation(ImmediateMailbox* state, uint64_t target, uint64_t delta,
                                               uint64_t sequence) {
    cuda::atomic_ref<uint64_t, cuda::thread_scope_system> value(*reinterpret_cast<uint64_t*>(target));
    value.fetch_add(delta, cuda::memory_order_release);
    state->received = sequence;
    if (__builtin_expect(
            shouldAcknowledgeProgress(state->received, state->acknowledgmentSent, deferCompactAcknowledgments), 0)) {
      sendAcknowledgment(state);
    }
  }

  __device__ __noinline__ void receiveCommand(doca_gpu_dev_verbs_qp* q, uint64_t ticket, uint32_t immediate) {
    auto* state = mailbox();
    // Command metadata is DMA-written even with Implicit payload visibility; keep its visibility conservative.
    ensureReceiveDmaVisible(q, ticket, state);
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
    applyAccumulation(state, target, delta, sequence);
  }

  __device__ __noinline__ void consumeNonSignalCqe(doca_gpu_dev_verbs_qp* q, uint64_t ticket, uint32_t immediate,
                                                   uint32_t tag) {
    auto* state = mailbox();
    if (tag == commandTag) {
      receiveCommand(q, ticket, immediate);
    } else if (tag == compactTag) {
      immediateRequire(state->receiveTarget != 0 && state->received != UINT64_MAX &&
                           (immediate & sequenceMask) == ((state->received + 1) & sequenceMask),
                       "Immediate compact accumulation sequence/binding mismatch");
      if (!implicitVisibility) ensureReceiveDmaVisible(q, ticket, state);
      applyAccumulation(state, state->receiveTarget, 1, state->received + 1);
    } else {
      immediateRequire(tag == acknowledgmentTag, "Immediate receive sequence mismatch");
      uint64_t acknowledged = 0;
      immediateRequire(decodeAcknowledgment(immediate, state->acknowledged, state->transmitted, acknowledged),
                       "Immediate accumulation acknowledgment mismatch");
      state->acknowledged = acknowledged;
    }
  }

  MSCCLPP_DEVICE_INLINE bool consumeReceiveCqe(doca_gpu_dev_verbs_qp* q, uint64_t ticket, mlx5_cqe64* entry,
                                               uint8_t opOwn, bool directConsumeSignal) {
    const auto opcode = opOwn >> DOCA_GPUNETIO_VERBS_MLX5_CQE_OPCODE_SHIFT;
    immediateRequire(opcode == MLX5_CQE_RESP_WR_IMM, "Immediate receive opcode mismatch");
    const auto immediate =
        doca_gpu_dev_verbs_bswap32(doca_gpu_dev_verbs_load_relaxed_sys_global(&entry->imm_inval_pkey));
    const uint64_t batch = receivePublishBatch(q);
    if (__builtin_expect((q->cq_rq.cqe_ci & (batch - 1)) == 0, 0)) publishReceives(q);
    const auto tag = immediate & ~sequenceMask;
    if (__builtin_expect(tag == 0, 1)) {
      auto* state = mailbox();
      if (directConsumeSignal) {
        const uint64_t nextCounter = counters[0] + 1;
        immediateRequire(immediate == (nextCounter & sequenceMask), "Immediate receive sequence mismatch");
        if (!implicitVisibility) ensureReceiveDmaVisible(q, ticket, state);
        counters[0] = nextCounter;
        return true;
      }
      immediateRequire(immediate == ((counters[0] + state->pendingSignals + 1) & sequenceMask),
                       "Immediate receive sequence mismatch");
      if (!implicitVisibility) ensureReceiveDmaVisible(q, ticket, state);
      ++state->pendingSignals;
      return true;
    }
    consumeNonSignalCqe(q, ticket, immediate, tag);
    return false;
  }

  MSCCLPP_DEVICE_INLINE bool progress() {
    auto* q = static_cast<doca_gpu_dev_verbs_qp*>(qp);
    const uint64_t ticket = q->cq_rq.cqe_ci;
    const uint32_t cqeNum = q->cq_rq.cqe_num;
    auto* entry = reinterpret_cast<mlx5_cqe64*>(q->cq_rq.cqe_daddr) + (ticket & q->cq_rq.cqe_mask);
    const uint8_t opOwn = loadAcquireSysGlobal(&entry->op_own);
    if ((opOwn & MLX5_CQE_OWNER_MASK) != static_cast<uint8_t>((ticket & cqeNum) != 0)) {
      acknowledgeReceived();
      return false;
    }
    const uint8_t opcode = opOwn >> DOCA_GPUNETIO_VERBS_MLX5_CQE_OPCODE_SHIFT;
    immediateRequire(opcode != MLX5_CQE_RESP_ERR && opcode != MLX5_CQE_INVALID, "Immediate receive CQ error");
    q->cq_rq.cqe_ci = ticket + 1;
    consumeReceiveCqe(q, ticket, entry, opOwn, /*directConsumeSignal=*/false);
    return true;
  }

  MSCCLPP_DEVICE_INLINE bool poll() {
    auto* state = mailbox();
    if (state->pendingSignals != 0) {
      --state->pendingSignals;
      ++counters[0];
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
    return consumeReceiveCqe(q, ticket, entry, opOwn, /*directConsumeSignal=*/true);
  }

  MSCCLPP_DEVICE_INLINE void wait(int64_t maxSpinCount = 100000000) {
    auto* state = mailbox();
    if (__builtin_expect(state->pendingSignals != 0, 0)) {
      --state->pendingSignals;
      ++counters[0];
      return;
    }
    acknowledgeReceived(state);
    auto* q = static_cast<doca_gpu_dev_verbs_qp*>(qp);
    auto* entries = reinterpret_cast<mlx5_cqe64*>(q->cq_rq.cqe_daddr);
    const uint32_t cqeNum = q->cq_rq.cqe_num;
    const uint32_t cqeMask = q->cq_rq.cqe_mask;
    int64_t spins = 0;
    while (true) {
      const uint64_t ticket = q->cq_rq.cqe_ci;
      auto* entry = entries + (ticket & cqeMask);
      const uint8_t expectedOwner = static_cast<uint8_t>((ticket & cqeNum) != 0);
      uint8_t opOwn = 0;
      while (true) {
        opOwn = loadAcquireSysGlobal(&entry->op_own);
        if ((opOwn & MLX5_CQE_OWNER_MASK) == expectedOwner) break;
        immediateRequire(maxSpinCount < 0 || ++spins != maxSpinCount, "Immediate receive timeout");
      }
      const uint8_t opcode = opOwn >> DOCA_GPUNETIO_VERBS_MLX5_CQE_OPCODE_SHIFT;
      immediateRequire(opcode != MLX5_CQE_RESP_ERR && opcode != MLX5_CQE_INVALID, "Immediate receive CQ error");
      q->cq_rq.cqe_ci = ticket + 1;
      if (__builtin_expect(consumeReceiveCqe(q, ticket, entry, opOwn, /*directConsumeSignal=*/true), 1)) return;
      acknowledgeReceived(state);
    }
  }

  MSCCLPP_DEVICE_INLINE static void prepare(doca_gpu_dev_verbs_qp* q, doca_gpu_dev_verbs_wqe* wqe, uint64_t index,
                                            uint64_t destination, uint32_t destinationKey, uint64_t source,
                                            uint32_t sourceKey, uint32_t bytes, bool notify, uint32_t sequence) {
    if (bytes > 0 && bytes <= 16 && bytes % 4 == 0 && source % 4 == 0) {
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
    auto* control = reinterpret_cast<doca_gpu_dev_verbs_wqe_ctrl_seg*>(&wqe->dseg0);
    if (bytes == 0) {
      // A zero-length data segment encodes 2 GiB; an empty notification must omit the segment.
      control->qpn_ds = __ldg(&q->sq_num_shift8_be) | doca_gpu_dev_verbs_bswap32(2U);
    }
    if (notify) {
      asm volatile("" ::: "memory");
      control->opmod_idx_opcode = doca_gpu_dev_verbs_bswap32(
          (static_cast<uint32_t>(static_cast<uint16_t>(index)) << DOCA_GPUNETIO_VERBS_WQE_IDX_SHIFT) |
          DOCA_GPUNETIO_MLX5_OPCODE_RDMA_WRITE_IMM);
      control->imm = doca_gpu_dev_verbs_bswap32(sequence);
    }
  }

  template <auto Mode, bool WaitBlueFlameSource = true>
  MSCCLPP_DEVICE_INLINE bool write(const GpuNetIoMemoryDeviceHandle& dst, uint64_t dstOffset,
                                   const GpuNetIoMemoryDeviceHandle& src, uint64_t srcOffset, uint64_t size,
                                   bool notify, uint32_t controlImmediate = 0) {
    static_assert(Mode == decltype(Mode)::Exclusive, "DeviceNoAtomic requires one exclusive GPU owner per QP");
    immediateRequire(size <= UINT32_MAX, "Immediate WRITE exceeds one work request");
    if (!notify && size == 0) return false;
    auto* q = static_cast<doca_gpu_dev_verbs_qp*>(qp);
    const uint64_t sqLimit = sendSqBackpressureLimit(q->sq_wqe_num, q->cq_sq.cqe_num);
    if (q->sq_rsvd_index - q->cq_sq.cqe_ci >= sqLimit) flushQp(q, 100000000, /*forcePublish=*/true);
    const uint32_t sequence =
        controlImmediate ? controlImmediate : (notify ? static_cast<uint32_t>(++counters[1] & sequenceMask) : 0);
    const auto index = doca_gpu_dev_verbs_reserve_wq_slots<sharing, DOCA_GPUNETIO_VERBS_QP_SQ, false>(q, 1);
    auto* globalWqe = doca_gpu_dev_verbs_get_wqe_ptr(q, index);
    const uint32_t bytes = static_cast<uint32_t>(size);
    const bool isInline = bytes > 0 && bytes <= 16 && bytes % 4 == 0 && (src.addr + srcOffset) % 4 == 0;
    const int mirrorEnd = isInline ? 8 : (bytes == 0 ? 4 : 6);
#if MSCCLPP_BULK_AVAILABLE && defined(DOCA_GPUNETIO_VERBS_HAS_TMA_COPY)
    const uint32_t slot = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    if (slot < 32) {
      static_assert(sizeof(GpuNetIoWqeSlot) == sizeof(doca_gpu_dev_verbs_wqe));
      __shared__ GpuNetIoWqeSlot slots[32];
      auto* staged = reinterpret_cast<doca_gpu_dev_verbs_wqe*>(slots[slot].storage);
      prepare(q, staged, index, dst.addr + dstOffset, dst.key, src.addr + srcOffset, src.key, bytes, notify, sequence);
      auto* d = reinterpret_cast<uint64_t*>(globalWqe);
      auto* s = reinterpret_cast<uint64_t*>(staged);
      for (int segment = 0; segment < mirrorEnd; segment += 2)
        doca_gpu_dev_verbs_store_wqe_seg(d + segment, s + segment);
      asm volatile("" ::: "memory");
      doca_gpu_dev_verbs_mark_wqes_ready<sharing>(q, index, index);
      bulkFence();
      doca_gpu_dev_verbs_submit_bf<sharing, DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>(q, index + 1, staged);
      bulkStoreCommit();
      if constexpr (WaitBlueFlameSource) {
        bulkStoreWaitSource();
        return false;
      } else {
        return true;
      }
    }
#endif
    alignas(16) doca_gpu_dev_verbs_wqe localWqe;
    prepare(q, &localWqe, index, dst.addr + dstOffset, dst.key, src.addr + srcOffset, src.key, bytes, notify, sequence);
    auto* d = reinterpret_cast<uint64_t*>(globalWqe);
    auto* s = reinterpret_cast<uint64_t*>(&localWqe);
    for (int segment = 0; segment < mirrorEnd; segment += 2) doca_gpu_dev_verbs_store_wqe_seg(d + segment, s + segment);
    asm volatile("" ::: "memory");
    doca_gpu_dev_verbs_mark_wqes_ready<sharing>(q, index, index);
    doca_gpu_dev_verbs_submit_db<sharing, DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS, DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_DEFAULT,
                                 DOCA_GPUNETIO_VERBS_QP_SQ>(q, index + 1);
    return false;
  }

  template <auto Mode>
  MSCCLPP_DEVICE_INLINE void writeAndFlush(const GpuNetIoMemoryDeviceHandle& dst, uint64_t dstOffset,
                                           const GpuNetIoMemoryDeviceHandle& src, uint64_t srcOffset, uint64_t size,
                                           bool notify, int64_t maxSpinCount = 100000000) {
    static_assert(Mode == decltype(Mode)::Exclusive, "DeviceNoAtomic requires one exclusive GPU owner per QP");
    acknowledgeReceived();
    [[maybe_unused]] const bool bfPending =
        write<Mode, /*WaitBlueFlameSource=*/false>(dst, dstOffset, src, srcOffset, size, notify);
    flushQp(static_cast<doca_gpu_dev_verbs_qp*>(qp), maxSpinCount);
#if MSCCLPP_BULK_AVAILABLE && defined(DOCA_GPUNETIO_VERBS_HAS_TMA_COPY)
    if (bfPending) bulkStoreWaitSource();
#endif
  }

  MSCCLPP_DEVICE_INLINE bool useCompact(const GpuNetIoMemoryDeviceHandle& dst, uint64_t offset, int64_t delta) const {
    const auto* state = mailbox();
    return compactAccumulate && delta == 1 && state->transmitTarget == dst.addr + offset &&
           state->transmitKey == dst.key;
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
  MSCCLPP_DEVICE_INLINE void writeInlineCommand(uint64_t dstOffset, const ImmediateCommand& command,
                                                uint32_t immediate) {
    static_assert(Mode == decltype(Mode)::Exclusive, "DeviceNoAtomic requires one exclusive GPU owner per QP");
    auto* q = static_cast<doca_gpu_dev_verbs_qp*>(qp);
    const uint64_t sqLimit = sendSqBackpressureLimit(q->sq_wqe_num, q->cq_sq.cqe_num);
    if (q->sq_rsvd_index - q->cq_sq.cqe_ci >= sqLimit) flushQp(q, 100000000, /*forcePublish=*/true);
    const auto index = doca_gpu_dev_verbs_reserve_wq_slots<sharing, DOCA_GPUNETIO_VERBS_QP_SQ, false>(q, 1);
    auto* globalWqe = doca_gpu_dev_verbs_get_wqe_ptr(q, index);
#if MSCCLPP_BULK_AVAILABLE && defined(DOCA_GPUNETIO_VERBS_HAS_TMA_COPY)
    const uint32_t slot = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    if (slot < 32) {
      static_assert(sizeof(GpuNetIoWqeSlot) == sizeof(doca_gpu_dev_verbs_wqe));
      __shared__ GpuNetIoWqeSlot slots[32];
      auto* staged = reinterpret_cast<doca_gpu_dev_verbs_wqe*>(slots[slot].storage);
      prepareInlineCommand(q, staged, index, remoteControl.addr + dstOffset, remoteControl.key, command, immediate);
      auto* d = reinterpret_cast<uint64_t*>(globalWqe);
      auto* s = reinterpret_cast<uint64_t*>(staged);
      for (int segment = 0; segment < 8; segment += 2) doca_gpu_dev_verbs_store_wqe_seg(d + segment, s + segment);
      asm volatile("" ::: "memory");
      doca_gpu_dev_verbs_mark_wqes_ready<sharing>(q, index, index);
      bulkFence();
      doca_gpu_dev_verbs_submit_bf<sharing, DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>(q, index + 1, staged);
      bulkStoreCommit();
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
    doca_gpu_dev_verbs_submit_db<sharing, DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS, DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_DEFAULT,
                                 DOCA_GPUNETIO_VERBS_QP_SQ>(q, index + 1);
  }

  MSCCLPP_DEVICE_INLINE void reserveAccumulate(const GpuNetIoMemoryDeviceHandle&, uint64_t, int64_t,
                                               int64_t maxSpinCount = 100000000) {
    auto* state = mailbox();
    int64_t spins = 0;
    while (state->transmitted - state->acknowledged >= commandWindow) {
      progress();
      immediateRequire(maxSpinCount < 0 || ++spins != maxSpinCount, "Immediate accumulation acknowledgment timeout");
    }
    immediateRequire(state->transmitted != UINT64_MAX, "Immediate accumulation sequence exhausted");
  }

  template <auto Mode>
  MSCCLPP_DEVICE_INLINE void submitCompact(const GpuNetIoMemoryDeviceHandle& dst, uint64_t dstOffset,
                                           const GpuNetIoMemoryDeviceHandle& src, uint64_t srcOffset, uint64_t size) {
    const auto sequence = ++mailbox()->transmitted;
    write<Mode>(dst, dstOffset, src, srcOffset, size, true,
                compactTag | static_cast<uint32_t>(sequence & sequenceMask));
  }

  template <auto Mode>
  MSCCLPP_DEVICE_INLINE void submitCommand(const GpuNetIoMemoryDeviceHandle& dst, uint64_t offset, int64_t delta) {
    static_assert(Mode == decltype(Mode)::Exclusive, "DeviceNoAtomic requires one exclusive GPU owner per QP");
    auto* state = mailbox();
    if (useCompact(dst, offset, delta)) {
      submitCompact<Mode>(remoteControl, 0, scratch, 0, 0);
      return;
    }
    const uint64_t sequence = ++state->transmitted;
    const ImmediateCommand command{sequence, dst.addr + offset, static_cast<uint64_t>(delta), dst.key};
    const uint64_t dstOffset =
        offsetof(ImmediateMailbox, receive) + (sequence & (commandWindow - 1)) * sizeof(ImmediateCommand);
    writeInlineCommand<Mode>(dstOffset, command, commandTag | static_cast<uint32_t>(sequence & sequenceMask));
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
      progress();
      immediateRequire(maxSpinCount < 0 || ++spins != maxSpinCount, "Immediate accumulation acknowledgment timeout");
    }
    acknowledgeReceived();
    flushQp(static_cast<doca_gpu_dev_verbs_qp*>(qp), maxSpinCount);
  }

  template <auto Mode>
  MSCCLPP_DEVICE_INLINE void flush(int64_t maxSpinCount = 100000000) {
    static_assert(Mode == decltype(Mode)::Exclusive, "DeviceNoAtomic requires one exclusive GPU owner per QP");
    acknowledgeReceived();
    flushQp(static_cast<doca_gpu_dev_verbs_qp*>(qp), maxSpinCount);
  }
#else
  template <auto Mode, bool WaitBlueFlameSource = true>
  MSCCLPP_DEVICE_INLINE bool write(const GpuNetIoMemoryDeviceHandle&, uint64_t, const GpuNetIoMemoryDeviceHandle&,
                                   uint64_t, uint64_t, bool, uint32_t = 0) {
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
  MSCCLPP_DEVICE_INLINE bool progress() {
    immediateRequire(false, "DeviceNoAtomic requires the SDK provider");
    return false;
  }
  MSCCLPP_DEVICE_INLINE void reserveAccumulate(const GpuNetIoMemoryDeviceHandle&, uint64_t, int64_t,
                                               int64_t = 100000000) {
    immediateRequire(false, "DeviceNoAtomic requires the SDK provider");
  }
  MSCCLPP_DEVICE_INLINE bool useCompact(const GpuNetIoMemoryDeviceHandle&, uint64_t, int64_t) const { return false; }
  template <auto Mode>
  MSCCLPP_DEVICE_INLINE void submitCompact(const GpuNetIoMemoryDeviceHandle&, uint64_t,
                                           const GpuNetIoMemoryDeviceHandle&, uint64_t, uint64_t) {
    immediateRequire(false, "DeviceNoAtomic requires the SDK provider");
  }
  template <auto Mode>
  MSCCLPP_DEVICE_INLINE void submitCommand(const GpuNetIoMemoryDeviceHandle&, uint64_t, int64_t) {
    immediateRequire(false, "DeviceNoAtomic requires the SDK provider");
  }
  template <auto Mode>
  MSCCLPP_DEVICE_INLINE void flushAccumulates(int64_t = 100000000) {
    immediateRequire(false, "DeviceNoAtomic requires the SDK provider");
  }
  MSCCLPP_DEVICE_INLINE void wait(int64_t = 100000000) {
    immediateRequire(false, "DeviceNoAtomic requires the SDK provider");
  }
#endif
#endif
};

}  // namespace mscclpp::detail
#endif  // MSCCLPP_GPUNETIO_IMMEDIATE_DEVICE_HPP_
