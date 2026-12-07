// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_TEST_DOCA_STOCK_FOLLOWUPS_CUH_
#define MSCCLPP_TEST_DOCA_STOCK_FOLLOWUPS_CUH_

#include "immediate_channel.cuh"

namespace mscclpp::test {

#if defined(MSCCLPP_DOCA_STOCK_CQFAST)
struct StockCachedCq {
  doca_gpu_dev_verbs_cq* cq;
  mlx5_cqe64* entries;
  uint32_t* doorbell;
  uint32_t count;
  uint64_t consumed;

  __device__ __forceinline__ void initialize(doca_gpu_dev_verbs_cq* queue) {
    cq = queue;
    entries = reinterpret_cast<mlx5_cqe64*>(queue->cqe_daddr);
    doorbell = queue->dbrec;
    count = queue->cqe_num;
    consumed = queue->cqe_ci;
    if (count == 0 || (count & (count - 1)) != 0 || queue->cqe_mask != count - 1) {
      printf("Invalid cached CQ metadata: count=%u mask=%u\n", count, queue->cqe_mask);
      __trap();
    }
  }

  template <bool Receive>
  __device__ __forceinline__ int poll(uint64_t ticket, uint8_t& opcode) {
    if (ticket < consumed) {
      doca_gpu_dev_verbs_fence_acquire<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>();
      return 0;
    }
    if (ticket - consumed >= count) return EBUSY;
    auto* entry = entries + (ticket & (count - 1));
    const uint8_t owner = doca_gpu_dev_verbs_load_relaxed_sys_global(&entry->op_own);
    if ((owner & MLX5_CQE_OWNER_MASK) != static_cast<uint8_t>((ticket & count) != 0)) return EBUSY;
    opcode = owner >> DOCA_GPUNETIO_VERBS_MLX5_CQE_OPCODE_SHIFT;
    if (opcode == (Receive ? MLX5_CQE_RESP_ERR : MLX5_CQE_REQ_ERR)) {
#if DOCA_GPUNETIO_VERBS_ENABLE_DEBUG == 1
      doca_gpu_dev_verbs_cq_print_cqe_err(entry);
#endif
      return -EIO;
    }
    doca_gpu_dev_verbs_fence_acquire<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>();
    consumed = ticket + 1;
    cq->cqe_ci = consumed;
    return 0;
  }

  __device__ __forceinline__ void publish() {
    cuda::atomic_ref<uint32_t, cuda::thread_scope_system> consumer(*doorbell);
    consumer.store(doca_gpu_dev_verbs_bswap32(static_cast<uint32_t>(consumed) & DOCA_GPUNETIO_VERBS_CQE_CI_MASK),
                   cuda::memory_order_release);
  }
};

struct StockCachedCqChannel {
  ImmediateChannel channel;
  StockCachedCq send{};
  StockCachedCq receive{};

  __device__ __forceinline__ void initialize() {
    send.initialize(&channel.writes.handle.qp->cq_sq);
    receive.initialize(&channel.writes.handle.qp->cq_rq);
  }

  __device__ __forceinline__ bool poll() {
    const auto ticket = receive.consumed;
    uint8_t opcode = 0;
    const int status = receive.poll<true>(ticket, opcode);
    if (status == EBUSY) return false;
    asm volatile("" ::: "memory");
    if (status != 0) detail::receiveError(status);
    auto* entry = receive.entries + (ticket & (receive.count - 1));
    const uint32_t sequence =
        doca_gpu_dev_verbs_bswap32(doca_gpu_dev_verbs_load_relaxed_sys_global(&entry->imm_inval_pkey));
    if (opcode != MLX5_CQE_RESP_WR_IMM || sequence != static_cast<uint32_t>(channel.counters[0] + 1)) {
      detail::sequenceError(opcode, sequence, static_cast<uint32_t>(channel.counters[0] + 1));
    }
    const uint64_t batch = channel.writes.handle.qp->rq_wqe_num < 32 ? 1 : 16;
    if (receive.consumed % batch == 0) channel.publishReceives();
    if (!channel.nativeVisibility) channel.completeReceiveDma();
    ++channel.counters[0];
    return true;
  }

  __device__ __forceinline__ void wait() {
    int spins = 0;
    while (!poll()) {
      if (++spins == 100000000) detail::receiveTimeout(channel.counters[0] + 1);
    }
  }

  __device__ __forceinline__ void putWithSignal(size_t offset, size_t bytes) { channel.putWithSignal(offset, bytes); }

  __device__ __forceinline__ void flush() {
    const auto ticket = channel.writes.handle.qp->sq_rsvd_index;
    if (ticket == 0) return;
    const auto globallyConsumed = send.cq->cqe_ci;
    if (globallyConsumed > send.consumed) send.consumed = globallyConsumed;
    int spins = 0;
    int status;
    uint8_t opcode = 0;
    while ((status = send.poll<false>(ticket - 1, opcode)) == EBUSY) {
      if (++spins == 100000000) detail::sendTimeout(ticket);
    }
    asm volatile("" ::: "memory");
    if (status != 0) detail::sendError(ticket, status);
    send.publish();
  }
};
#endif

#if defined(MSCCLPP_DOCA_STOCK_WQE_TEMPLATE)
struct StockTemplateChannel {
  ImmediateChannel channel;
  bool ready = false;

  __device__ __forceinline__ bool poll() { return channel.poll(); }
  __device__ __forceinline__ void wait() { channel.wait(); }
  __device__ __forceinline__ void flush() { channel.flush(); }

  __device__ __forceinline__ void putWithSignal(size_t offset, size_t bytes) {
    if (offset == 0 && bytes == sizeof(uint32_t) && channel.writes.handle.blueFlame) {
      channel.writes.write(0, 0, sizeof(uint32_t), true, static_cast<uint32_t>(++channel.counters[1]), ready);
      ready = true;
    } else {
      channel.putWithSignal(offset, bytes);
      ready = false;
    }
  }
};
#endif

}  // namespace mscclpp::test

#endif  // MSCCLPP_TEST_DOCA_STOCK_FOLLOWUPS_CUH_
