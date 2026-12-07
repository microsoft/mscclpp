// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_GPUNETIO_IMMEDIATE_DEVICE_HPP_
#define MSCCLPP_GPUNETIO_IMMEDIATE_DEVICE_HPP_

#include <cstdio>

#include "gpunetio_device.hpp"

#if defined(MSCCLPP_DEVICE_CUDA) && defined(USE_IBVERBS) && defined(MSCCLPP_GPUNETIO_SDK)
#include <doca_gpunetio_dev_verbs_qp.cuh>

#include "bulk_device.hpp"
#endif

namespace mscclpp::detail {

#if defined(MSCCLPP_DEVICE_COMPILE)
MSCCLPP_DEVICE_INLINE void immediateRequire(bool condition, const char* message) {
  if (!condition) {
    printf("%s\n", message);
#if defined(MSCCLPP_DEVICE_CUDA)
    __trap();
#else
    __builtin_trap();
#endif
  }
}
#endif

struct GpuNetIoImmediateDeviceHandle {
  void* qp = nullptr;
  void* consistencyQp = nullptr;
  uint64_t* counters = nullptr;
  GpuNetIoMemoryDeviceHandle scratch{};
  bool nativeVisibility = false;

#if defined(MSCCLPP_DEVICE_COMPILE)
#if defined(MSCCLPP_DEVICE_CUDA) && defined(USE_IBVERBS) && defined(MSCCLPP_GPUNETIO_SDK)
  static constexpr auto sharing = DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE;

  MSCCLPP_DEVICE_INLINE static uint32_t key(uint32_t networkKey) {
#if DOCA_GPUNETIO_VERBS_MKEY_SWAPPED == 1
    return networkKey;
#else
    return doca_gpu_dev_verbs_bswap32(networkKey);
#endif
  }

  MSCCLPP_DEVICE_INLINE static void flushQp(doca_gpu_dev_verbs_qp* q, int64_t maxSpinCount) {
    const uint64_t ticket = q->sq_rsvd_index;
    if (ticket == 0) return;
    int64_t spins = 0;
    int status;
    while ((status = doca_gpu_dev_verbs_poll_one_cq_at<sharing, DOCA_GPUNETIO_VERBS_QP_SQ>(&q->cq_sq, ticket - 1)) ==
           EBUSY) {
      immediateRequire(maxSpinCount < 0 || ++spins != maxSpinCount, "Immediate send CQ timeout");
    }
    asm volatile("" ::: "memory");
    immediateRequire(status == 0, "Immediate send CQ error");
    cuda::atomic_ref<uint32_t, cuda::thread_scope_system> consumer(*q->cq_sq.dbrec);
    consumer.store(doca_gpu_dev_verbs_bswap32(static_cast<uint32_t>(q->cq_sq.cqe_ci) & DOCA_GPUNETIO_VERBS_CQE_CI_MASK),
                   cuda::memory_order_release);
  }

  MSCCLPP_DEVICE_INLINE static void publishReceives(doca_gpu_dev_verbs_qp* q) {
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
    doca_gpu_dev_verbs_wqe_prepare_dump(q, doca_gpu_dev_verbs_get_wqe_ptr(q, index), static_cast<uint16_t>(index),
                                        DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE, scratch.addr, key(scratch.key), 1);
    doca_gpu_dev_verbs_mark_wqes_ready<sharing>(q, index, index);
    asm volatile("" ::: "memory");
    doca_gpu_dev_verbs_submit_db<sharing, DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS, DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_DEFAULT,
                                 DOCA_GPUNETIO_VERBS_QP_SQ>(q, index + 1);
    flushQp(q, 100000000);
  }

  MSCCLPP_DEVICE_INLINE bool poll() {
    auto* q = static_cast<doca_gpu_dev_verbs_qp*>(qp);
    const uint64_t ticket = q->cq_rq.cqe_ci;
    const int status = doca_gpu_dev_verbs_poll_one_cq_at<sharing, DOCA_GPUNETIO_VERBS_QP_RQ>(&q->cq_rq, ticket);
    if (status == EBUSY) return false;
    asm volatile("" ::: "memory");
    immediateRequire(status == 0, "Immediate receive CQ error");
    auto* entry = reinterpret_cast<mlx5_cqe64*>(q->cq_rq.cqe_daddr) + (ticket & q->cq_rq.cqe_mask);
    const auto opcode =
        doca_gpu_dev_verbs_load_relaxed_sys_global(&entry->op_own) >> DOCA_GPUNETIO_VERBS_MLX5_CQE_OPCODE_SHIFT;
    const auto sequence =
        doca_gpu_dev_verbs_bswap32(doca_gpu_dev_verbs_load_relaxed_sys_global(&entry->imm_inval_pkey));
    immediateRequire(opcode == MLX5_CQE_RESP_WR_IMM && sequence == static_cast<uint32_t>(counters[0] + 1),
                     "Immediate receive opcode/sequence mismatch");
    const uint64_t batch = q->rq_wqe_num < 32 ? 1 : 16;
    if (q->cq_rq.cqe_ci % batch == 0) publishReceives(q);
    if (!nativeVisibility) completeReceiveDma();
    ++counters[0];
    return true;
  }

  MSCCLPP_DEVICE_INLINE void wait(int64_t maxSpinCount = 100000000) {
    int64_t spins = 0;
    while (!poll()) {
      immediateRequire(maxSpinCount < 0 || ++spins != maxSpinCount, "Immediate receive timeout");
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

  template <auto Mode>
  MSCCLPP_DEVICE_INLINE void write(const GpuNetIoMemoryDeviceHandle& dst, uint64_t dstOffset,
                                   const GpuNetIoMemoryDeviceHandle& src, uint64_t srcOffset, uint64_t size,
                                   bool notify) {
    static_assert(Mode == decltype(Mode)::Exclusive, "DeviceNoAtomic requires one exclusive GPU owner per QP");
    immediateRequire(size <= UINT32_MAX, "Immediate WRITE exceeds one work request");
    if (!notify && size == 0) return;
    auto* q = static_cast<doca_gpu_dev_verbs_qp*>(qp);
    if (q->sq_rsvd_index - q->cq_sq.cqe_ci >= q->sq_wqe_num) flushQp(q, 100000000);
    const uint32_t sequence = notify ? static_cast<uint32_t>(++counters[1]) : 0;
    const auto index = doca_gpu_dev_verbs_reserve_wq_slots<sharing, DOCA_GPUNETIO_VERBS_QP_SQ, false>(q, 1);
    auto* globalWqe = doca_gpu_dev_verbs_get_wqe_ptr(q, index);
#if MSCCLPP_BULK_AVAILABLE && defined(DOCA_GPUNETIO_VERBS_HAS_TMA_COPY)
    const uint32_t slot = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    if (size <= 512 * 1024 && slot < 32) {
      static_assert(sizeof(GpuNetIoWqeSlot) == sizeof(doca_gpu_dev_verbs_wqe));
      __shared__ GpuNetIoWqeSlot slots[32];
      auto* staged = reinterpret_cast<doca_gpu_dev_verbs_wqe*>(slots[slot].storage);
      prepare(q, staged, index, dst.addr + dstOffset, dst.key, src.addr + srcOffset, src.key,
              static_cast<uint32_t>(size), notify, sequence);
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
    prepare(q, globalWqe, index, dst.addr + dstOffset, dst.key, src.addr + srcOffset, src.key,
            static_cast<uint32_t>(size), notify, sequence);
    asm volatile("" ::: "memory");
    doca_gpu_dev_verbs_mark_wqes_ready<sharing>(q, index, index);
    doca_gpu_dev_verbs_submit_db<sharing, DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS, DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_DEFAULT,
                                 DOCA_GPUNETIO_VERBS_QP_SQ>(q, index + 1);
  }

  template <auto Mode>
  MSCCLPP_DEVICE_INLINE void flush(int64_t maxSpinCount = 100000000) {
    static_assert(Mode == decltype(Mode)::Exclusive, "DeviceNoAtomic requires one exclusive GPU owner per QP");
    flushQp(static_cast<doca_gpu_dev_verbs_qp*>(qp), maxSpinCount);
  }
#else
  template <auto Mode>
  MSCCLPP_DEVICE_INLINE void write(const GpuNetIoMemoryDeviceHandle&, uint64_t, const GpuNetIoMemoryDeviceHandle&,
                                   uint64_t, uint64_t, bool) {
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
  MSCCLPP_DEVICE_INLINE void wait(int64_t = 100000000) {
    immediateRequire(false, "DeviceNoAtomic requires the SDK provider");
  }
#endif
#endif
};

}  // namespace mscclpp::detail
#endif  // MSCCLPP_GPUNETIO_IMMEDIATE_DEVICE_HPP_
