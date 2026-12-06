// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_TEST_DOCA_PACKET_CHANNEL_CUH_
#define MSCCLPP_TEST_DOCA_PACKET_CHANNEL_CUH_

#include <doca_gpunetio_dev_verbs_qp.cuh>
#include <mscclpp/bulk_device.hpp>

#include "packet_factory.hpp"

namespace mscclpp::test {

struct PacketChannel {
  PacketHandle handle;
  doca_gpu_dev_verbs_wqe* sharedWqe;
  static constexpr auto sharing = DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE;

  __device__ __forceinline__ static uint32_t key(uint32_t value) {
#if DOCA_GPUNETIO_VERBS_MKEY_SWAPPED == 1
    return doca_gpu_dev_verbs_bswap32(value);
#else
    return value;
#endif
  }

  __device__ __forceinline__ void flush() {
    auto* q = handle.qp;
    const uint64_t ticket = q->sq_rsvd_index;
    if (ticket == 0) return;
    int spins = 0;
    int status;
    while ((status = doca_gpu_dev_verbs_poll_one_cq_at<sharing, DOCA_GPUNETIO_VERBS_QP_SQ>(&q->cq_sq, ticket - 1)) ==
           EBUSY) {
      if (++spins == 100000000) {
        printf("Packet send CQ timeout: ticket=%llu\n", static_cast<unsigned long long>(ticket));
        __trap();
      }
    }
    asm volatile("" ::: "memory");
    if (status != 0) {
      printf("Packet send CQ error: ticket=%llu status=%d\n", static_cast<unsigned long long>(ticket), status);
      __trap();
    }
    cuda::atomic_ref<uint32_t, cuda::thread_scope_system> doorbell(*q->cq_sq.dbrec);
    doorbell.store(doca_gpu_dev_verbs_bswap32(static_cast<uint32_t>(q->cq_sq.cqe_ci) & DOCA_GPUNETIO_VERBS_CQE_CI_MASK),
                   cuda::memory_order_release);
  }

  __device__ __forceinline__ void prepare(doca_gpu_dev_verbs_wqe* wqe, uint64_t index, size_t bytes,
                                          size_t sourceOffset, size_t destinationOffset, bool notify = false,
                                          uint32_t immediate = 0) {
    const auto destinationKey = key(handle.destinationKey);
    const auto source = handle.source + sourceOffset;
    const auto destination = handle.destination + destinationOffset;
    if (bytes <= 16) {
      doca_gpu_dev_verbs_prepare_inl_rdma_write_wqe_header(handle.qp, wqe, static_cast<uint16_t>(index),
                                                           DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE, destination,
                                                           destinationKey, bytes);
      auto* data = reinterpret_cast<uint32_t*>(wqe) + 8;
      data[0] = doca_gpu_dev_verbs_bswap32(static_cast<uint32_t>(bytes) | MLX5_INLINE_SEG);
      // Packet flags change on every send; bypass the read-only/L1 cache for inline source loads.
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
        for (size_t word = 0; word < bytes / sizeof(uint32_t); ++word) {
          uint32_t value;
          asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(value) : "l"(source + word * sizeof(uint32_t)) : "memory");
          data[1 + word] = value;
        }
      }
    } else {
      doca_gpu_dev_verbs_wqe_prepare_write(handle.qp, wqe, static_cast<uint16_t>(index),
                                           DOCA_GPUNETIO_MLX5_OPCODE_RDMA_WRITE, DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE,
                                           0, destination, destinationKey, source, key(handle.sourceKey), bytes);
    }
    if (notify) {
      asm volatile("" ::: "memory");
      auto* control = reinterpret_cast<doca_gpu_dev_verbs_wqe_ctrl_seg*>(&wqe->dseg0);
      control->opmod_idx_opcode = doca_gpu_dev_verbs_bswap32(
          (static_cast<uint32_t>(static_cast<uint16_t>(index)) << DOCA_GPUNETIO_VERBS_WQE_IDX_SHIFT) |
          DOCA_GPUNETIO_MLX5_OPCODE_RDMA_WRITE_IMM);
      control->imm = doca_gpu_dev_verbs_bswap32(immediate);
    }
  }

  __device__ __forceinline__ void put(size_t offset, size_t bytes) {
    if (offset != 0 || !bytes || bytes > handle.bytes || bytes % 16 != 0) {
      printf("Invalid packet WRITE: offset=%llu bytes=%llu\n", static_cast<unsigned long long>(offset),
             static_cast<unsigned long long>(bytes));
      __trap();
    }
    write(0, 0, bytes);
  }

  __device__ __forceinline__ void write(size_t sourceOffset, size_t destinationOffset, size_t bytes,
                                        bool notify = false, uint32_t immediate = 0) {
    if (!bytes || bytes % sizeof(uint32_t) || sourceOffset % sizeof(uint32_t) || destinationOffset % sizeof(uint32_t) ||
        sourceOffset > handle.bytes || destinationOffset > handle.bytes || bytes > handle.bytes - sourceOffset ||
        bytes > handle.bytes - destinationOffset) {
      printf("Invalid raw WRITE: source=%llu destination=%llu bytes=%llu\n",
             static_cast<unsigned long long>(sourceOffset), static_cast<unsigned long long>(destinationOffset),
             static_cast<unsigned long long>(bytes));
      __trap();
    }
    auto* q = handle.qp;
    if (q->sq_rsvd_index - q->cq_sq.cqe_ci >= q->sq_wqe_num) flush();
    const auto index = doca_gpu_dev_verbs_reserve_wq_slots<sharing, DOCA_GPUNETIO_VERBS_QP_SQ, false>(q, 1);
    auto* globalWqe = doca_gpu_dev_verbs_get_wqe_ptr(q, index);
    if (handle.blueFlame && bytes <= 512 * 1024) {
#if MSCCLPP_BULK_AVAILABLE && defined(DOCA_GPUNETIO_VERBS_HAS_TMA_COPY)
      prepare(sharedWqe, index, bytes, sourceOffset, destinationOffset, notify, immediate);
      auto* dst = reinterpret_cast<uint64_t*>(globalWqe);
      auto* src = reinterpret_cast<uint64_t*>(sharedWqe);
      for (int segment = 0; segment < 8; segment += 2) doca_gpu_dev_verbs_store_wqe_seg(dst + segment, src + segment);
      asm volatile("" ::: "memory");
      doca_gpu_dev_verbs_mark_wqes_ready<sharing>(q, index, index);
      bulkFence();
      doca_gpu_dev_verbs_submit_bf<sharing, DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>(q, index + 1, sharedWqe);
      bulkStoreCommit();
      bulkStoreWaitSource();
#else
      printf("Packet BlueFlame requires an SM90+ build with SDK TMA support\n");
      __trap();
#endif
    } else {
      prepare(globalWqe, index, bytes, sourceOffset, destinationOffset, notify, immediate);
      asm volatile("" ::: "memory");
      doca_gpu_dev_verbs_mark_wqes_ready<sharing>(q, index, index);
      doca_gpu_dev_verbs_submit_db<sharing, DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS,
                                   DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_DEFAULT, DOCA_GPUNETIO_VERBS_QP_SQ>(q, index + 1);
    }
  }
};

}  // namespace mscclpp::test

#endif  // MSCCLPP_TEST_DOCA_PACKET_CHANNEL_CUH_
