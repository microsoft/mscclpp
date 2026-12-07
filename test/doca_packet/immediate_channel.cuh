// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_TEST_DOCA_IMMEDIATE_CHANNEL_CUH_
#define MSCCLPP_TEST_DOCA_IMMEDIATE_CHANNEL_CUH_

#include "packet_channel.cuh"

namespace mscclpp::test {

struct ImmediateChannel {
  PacketChannel writes;
  PacketChannel consistency;
  uint64_t* counters;
  size_t scratchOffset;
  bool nativeVisibility;
#if defined(MSCCLPP_PATH_PROFILE)
  PathTrace* profile = nullptr;
#endif

  __device__ __forceinline__ void publishReceives() {
    auto* q = writes.handle.qp;
    const uint64_t received = q->cq_rq.cqe_ci;
    cuda::atomic_ref<uint32_t, cuda::thread_scope_system> consumer(*q->cq_rq.dbrec);
    consumer.store(doca_gpu_dev_verbs_bswap32(static_cast<uint32_t>(received) & DOCA_GPUNETIO_VERBS_CQE_CI_MASK),
                   cuda::memory_order_release);
    doca_gpu_dev_verbs_update_dbr<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS, DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_DEFAULT,
                                  DOCA_GPUNETIO_VERBS_QP_RQ>(q, static_cast<uint32_t>(received + q->rq_wqe_num));
  }

  __device__ __forceinline__ void initializeReceives() {
    auto* q = writes.handle.qp;
    const auto first =
        doca_gpu_dev_verbs_reserve_wq_slots<PacketChannel::sharing, DOCA_GPUNETIO_VERBS_QP_RQ, false>(q, q->rq_wqe_num);
    if (first != 0) {
      printf("Immediate receive queue already initialized\n");
      __trap();
    }
    for (uint32_t index = 0; index < q->rq_wqe_num; ++index) {
      doca_gpu_dev_verbs_wqe_prepare_recv(q, doca_gpu_dev_verbs_get_rwqe_ptr(q, index), 0,
                                          doca_gpu_dev_verbs_bswap32(0x100), 0);
    }
    doca_gpu_dev_verbs_mark_wqes_ready<PacketChannel::sharing, DOCA_GPUNETIO_VERBS_QP_RQ>(q, 0, q->rq_wqe_num - 1);
    asm volatile("" ::: "memory");
    publishReceives();
  }

  __device__ MSCCLPP_DOCA_DUMP_INLINE void completeReceiveDma() {
    auto* q = consistency.handle.qp;
    const auto index =
        doca_gpu_dev_verbs_reserve_wq_slots<PacketChannel::sharing, DOCA_GPUNETIO_VERBS_QP_SQ, false>(q, 1);
    doca_gpu_dev_verbs_wqe_prepare_dump(q, doca_gpu_dev_verbs_get_wqe_ptr(q, index), static_cast<uint16_t>(index),
                                        DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE,
                                        consistency.handle.source + scratchOffset,
                                        PacketChannel::key(consistency.handle.sourceKey), 1);
    doca_gpu_dev_verbs_mark_wqes_ready<PacketChannel::sharing>(q, index, index);
    asm volatile("" ::: "memory");
    doca_gpu_dev_verbs_submit_db<PacketChannel::sharing, DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS,
                                 DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_DEFAULT, DOCA_GPUNETIO_VERBS_QP_SQ>(q, index + 1);
    consistency.flush();
  }

  __device__ __forceinline__ bool poll(MSCCLPP_DOCA_RECEIVE_ARGUMENTS) {
    auto* q = writes.handle.qp;
    const uint64_t ticket = q->cq_rq.cqe_ci;
    const int status =
        doca_gpu_dev_verbs_poll_one_cq_at<PacketChannel::sharing, DOCA_GPUNETIO_VERBS_QP_RQ>(&q->cq_rq, ticket);
    if (status == EBUSY) return false;
    asm volatile("" ::: "memory");
    if (status != 0) {
#if defined(MSCCLPP_DOCA_STOCK_COLD_PATHS)
      detail::receiveError(status);
#else
      printf("Immediate receive CQ error: status=%d\n", status);
      __trap();
#endif
    }
    MSCCLPP_PATH_START(profileValidate);
    auto* entry = reinterpret_cast<mlx5_cqe64*>(q->cq_rq.cqe_daddr) + (ticket & q->cq_rq.cqe_mask);
    const auto opcode =
        doca_gpu_dev_verbs_load_relaxed_sys_global(&entry->op_own) >> DOCA_GPUNETIO_VERBS_MLX5_CQE_OPCODE_SHIFT;
    const uint32_t sequence =
        doca_gpu_dev_verbs_bswap32(doca_gpu_dev_verbs_load_relaxed_sys_global(&entry->imm_inval_pkey));
    if (opcode != MLX5_CQE_RESP_WR_IMM || sequence != static_cast<uint32_t>(counters[0] + 1)) {
#if defined(MSCCLPP_DOCA_STOCK_COLD_PATHS)
      detail::sequenceError(opcode, sequence, static_cast<uint32_t>(counters[0] + 1));
#else
      printf("Immediate sequence mismatch: opcode=%u observed=%u expected=%u\n", opcode, sequence,
             static_cast<uint32_t>(counters[0] + 1));
      __trap();
#endif
    }
    MSCCLPP_PATH_STOP(profileValidate, ReceiveValidate);
    MSCCLPP_PATH_START(profilePublish);
#if defined(MSCCLPP_DOCA_STOCK_NATIVE4) || defined(MSCCLPP_DOCA_STOCK_RECEIVE64)
    uint64_t batch = q->rq_wqe_num < 32 ? 1 : 16;
    if (receiveBatchLimit != 16) {
      const uint64_t rqLimit = q->rq_wqe_num / 2;
      const uint64_t cqLimit = (static_cast<uint64_t>(q->cq_rq.cqe_mask) + 1) / 2;
      batch = receiveBatchLimit < rqLimit ? receiveBatchLimit : rqLimit;
      batch = batch < cqLimit ? batch : cqLimit;
      if (batch == 0) batch = 1;
    }
#else
    const uint64_t batch = q->rq_wqe_num < 32 ? 1 : 16;
#endif
    if (q->cq_rq.cqe_ci % batch == 0) publishReceives();
    MSCCLPP_PATH_STOP(profilePublish, ReceivePublish);
    MSCCLPP_PATH_START(profileSignal);
    // Native mode is an explicit hardware/mapping qualification, not a general CQ-to-payload guarantee.
#if defined(MSCCLPP_DOCA_STOCK_NATIVE4) || defined(MSCCLPP_DOCA_STOCK_RECEIVE64)
    if (!forceNative && !nativeVisibility) completeReceiveDma();
#else
    if (!nativeVisibility) completeReceiveDma();
#endif
    ++counters[0];
    MSCCLPP_PATH_STOP(profileSignal, ReceiveSignal);
    return true;
  }

  __device__ __forceinline__ void wait(MSCCLPP_DOCA_RECEIVE_ARGUMENTS) {
    int spins = 0;
    while (!poll(MSCCLPP_DOCA_RECEIVE_CALL_ARGUMENTS)) {
      if (++spins == 100000000) {
#if defined(MSCCLPP_DOCA_STOCK_COLD_PATHS)
        detail::receiveTimeout(counters[0] + 1);
#else
        printf("Immediate receive timeout: expected=%llu\n", static_cast<unsigned long long>(counters[0] + 1));
        __trap();
#endif
      }
    }
  }

  __device__ __forceinline__ void putWithSignal(size_t offset, size_t bytes) {
    writes.write(offset, offset, bytes, true, static_cast<uint32_t>(++counters[1]));
  }

  __device__ __forceinline__ void flush() { writes.flush(); }
};

}  // namespace mscclpp::test

#endif  // MSCCLPP_TEST_DOCA_IMMEDIATE_CHANNEL_CUH_
