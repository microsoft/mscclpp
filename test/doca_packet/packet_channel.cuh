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

  __device__ __forceinline__ void prepare(doca_gpu_dev_verbs_wqe* wqe, uint64_t index, size_t bytes) {
    const auto destinationKey = key(handle.destinationKey);
    if (bytes == 16) {
      doca_gpu_dev_verbs_prepare_inl_rdma_write_wqe_header(handle.qp, wqe, static_cast<uint16_t>(index),
                                                           DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE, handle.destination,
                                                           destinationKey, bytes);
      auto* data = reinterpret_cast<uint32_t*>(wqe) + 8;
      data[0] = doca_gpu_dev_verbs_bswap32(static_cast<uint32_t>(bytes) | MLX5_INLINE_SEG);
      // Packet flags change on every send; bypass the read-only/L1 cache for inline source loads.
      uint4 packet;
      asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                   : "=r"(packet.x), "=r"(packet.y), "=r"(packet.z), "=r"(packet.w)
                   : "l"(handle.source)
                   : "memory");
      data[1] = packet.x;
      data[2] = packet.y;
      data[3] = packet.z;
      data[4] = packet.w;
    } else {
      doca_gpu_dev_verbs_wqe_prepare_write(handle.qp, wqe, static_cast<uint16_t>(index),
                                           DOCA_GPUNETIO_MLX5_OPCODE_RDMA_WRITE, DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE,
                                           0, handle.destination, destinationKey, handle.source, key(handle.sourceKey),
                                           bytes);
    }
  }

  __device__ __forceinline__ void put(size_t offset, size_t bytes) {
    if (offset != 0 || !bytes || bytes > handle.bytes || bytes % 16 != 0) {
      printf("Invalid packet WRITE: offset=%llu bytes=%llu\n", static_cast<unsigned long long>(offset),
             static_cast<unsigned long long>(bytes));
      __trap();
    }
    auto* q = handle.qp;
    if (q->sq_rsvd_index - q->cq_sq.cqe_ci >= q->sq_wqe_num) flush();
    const auto index = doca_gpu_dev_verbs_reserve_wq_slots<sharing, DOCA_GPUNETIO_VERBS_QP_SQ, false>(q, 1);
    auto* globalWqe = doca_gpu_dev_verbs_get_wqe_ptr(q, index);
    if (handle.blueFlame && bytes <= 512 * 1024) {
#if MSCCLPP_BULK_AVAILABLE && defined(DOCA_GPUNETIO_VERBS_HAS_TMA_COPY)
      prepare(sharedWqe, index, bytes);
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
      prepare(globalWqe, index, bytes);
      asm volatile("" ::: "memory");
      doca_gpu_dev_verbs_mark_wqes_ready<sharing>(q, index, index);
      doca_gpu_dev_verbs_submit_db<sharing, DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS,
                                   DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_DEFAULT, DOCA_GPUNETIO_VERBS_QP_SQ>(q, index + 1);
    }
  }
};

}  // namespace mscclpp::test

#endif  // MSCCLPP_TEST_DOCA_PACKET_CHANNEL_CUH_
