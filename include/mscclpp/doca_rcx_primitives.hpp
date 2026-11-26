// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_DOCA_RCX_PRIMITIVES_HPP_
#define MSCCLPP_DOCA_RCX_PRIMITIVES_HPP_

#include <cerrno>
#include <cuda/atomic>
#include <doca_gpunetio_dev_verbs_cq.cuh>
#include <doca_gpunetio_dev_verbs_qp.cuh>

#include "doca_rcx_types.hpp"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#error "The SDK RCX GPU path requires Hopper or newer"
#endif

namespace mscclpp::detail {
namespace doca_rcx {

constexpr uint32_t signalImmediate = 0x5349474e;
constexpr uint32_t accumulationImmediate = 0x41434355;

__device__ inline uint64_t timeNs() {
  uint64_t value;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
  return value;
}

template <doca_gpu_dev_verbs_qp_type Type>
__device__ inline int waitCompletion(doca_gpu_dev_verbs_cq* cq, uint64_t ticket, uint64_t start, uint64_t timeoutNs) {
  for (;;) {
    const int status =
        doca_gpu_dev_verbs_poll_one_cq_at<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE, Type>(cq, ticket);
    if (status != EBUSY) {
      if (!status) cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);
      return status;
    }
    if (timeNs() - start >= timeoutNs) return -ETIMEDOUT;
    __nanosleep(64);
  }
}

// The SDK poll advances cqe_ci, but does not publish the CQ consumer DBR.
// Keep the full-width software index; mask only the hardware doorbell value.
__device__ inline void releaseCompletion(doca_gpu_dev_verbs_cq* cq, uint64_t consumer) {
  cuda::atomic_ref<uint32_t, cuda::thread_scope_system> doorbell(*cq->dbrec);
  doorbell.store(doca_gpu_dev_verbs_bswap32(static_cast<uint32_t>(consumer) & DOCA_GPUNETIO_VERBS_CQE_CI_MASK),
                 cuda::memory_order_release);
}

__device__ inline bool contains(DocaRcxMemoryView view, size_t offset, size_t bytes) {
  return view.address != 0 && offset <= view.bytes && bytes <= view.bytes - offset &&
         offset <= UINT64_MAX - view.address && bytes <= UINT64_MAX - (view.address + offset);
}

__device__ inline bool containsWord(DocaRcxMemoryView view, size_t offset) {
  return contains(view, offset, sizeof(uint64_t)) && (view.address + offset) % alignof(uint64_t) == 0;
}

__device__ inline uint32_t memoryKey(uint32_t hostKey) {
#if DOCA_GPUNETIO_VERBS_MKEY_SWAPPED == 1
  return doca_gpu_dev_verbs_bswap32(hostKey);
#else
  return hostKey;
#endif
}

// After acquiring the receive CQ, bypass L1: SDK L1::no_allocate loads can still hit stale cached DMA words.
__device__ inline uint64_t loadDmaWord(const uint64_t* address) {
  uint64_t value;
  asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(value) : "l"(address) : "memory");
  return value;
}

__device__ inline uint32_t loadDmaWord(const uint32_t* address) {
  uint32_t value;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
  return value;
}

__device__ inline void releaseReceive(doca_gpu_dev_verbs_qp* qp, doca_gpu_dev_verbs_cq* cq, uint64_t received) {
  releaseCompletion(cq, received);
  // RCX receive descriptors are immutable; only the producer DBR changes.
  doca_gpu_dev_verbs_update_dbr<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS, DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_DEFAULT,
                                DOCA_GPUNETIO_VERBS_QP_RQ>(qp, static_cast<uint32_t>(received + qp->rq_wqe_num));
}

// A receive CQE is not a GPU DMA-visibility barrier. DUMP performs the SDK's local memory-consistency readback.
__device__ inline int completeReceiveDma(DocaRcxDeviceHandle handle, DocaRcxMemoryView scratch, size_t offset,
                                         uint64_t timeoutNs) {
  if (!handle.qp || !handle.progress || !handle.maxOutstanding || !timeoutNs || !contains(scratch, offset, 1))
    return -EINVAL;
  const uint64_t start = timeNs();
  const int pending = handle.flush(timeoutNs);
  if (pending) return pending;
  if (handle.progress->posted == UINT64_MAX) return handle.progress->error = -EOVERFLOW;
  if (timeNs() - start >= timeoutNs) return handle.progress->error = -ETIMEDOUT;
  auto* qp = handle.qp;
  const auto ticket = doca_gpu_dev_verbs_reserve_wq_slots<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE,
                                                          DOCA_GPUNETIO_VERBS_QP_SQ, false>(qp, 1);
  if (ticket != handle.progress->posted) return handle.progress->error = -EPROTO;
  auto* descriptor = doca_gpu_dev_verbs_get_wqe_ptr(qp, ticket);
  doca_gpu_dev_verbs_wqe_prepare_dump(qp, descriptor, static_cast<uint16_t>(ticket),
                                      DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE, scratch.address + offset,
                                      memoryKey(scratch.lkey), 1);
  doca_gpu_dev_verbs_mark_wqes_ready<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE>(qp, ticket, ticket);
  cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_system);
  doca_gpu_dev_verbs_submit<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE, DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS,
                            DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_DB>(qp, ticket + 1);
  handle.progress->posted = ticket + 1;
  const uint64_t elapsed = timeNs() - start;
  if (elapsed >= timeoutNs) return handle.progress->error = -ETIMEDOUT;
  return handle.flush(timeoutNs - elapsed);
}

}  // namespace doca_rcx

__device__ inline int DocaRcxDeviceHandle::initializeReceive() const {
  if (!qp || !progress) return -EINVAL;
  if (progress->error) return progress->error;
  if (progress->receiveInitialized) return -EALREADY;
  const uint32_t depth = qp->rq_wqe_num;
  if (!depth) return -EINVAL;
  const auto first = doca_gpu_dev_verbs_reserve_wq_slots<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE,
                                                         DOCA_GPUNETIO_VERBS_QP_RQ, false>(qp, depth);
  if (first != 0) return progress->error = -EPROTO;
  for (uint32_t index = 0; index < depth; ++index) {
    auto* descriptor = doca_gpu_dev_verbs_get_rwqe_ptr(qp, index);
    doca_gpu_dev_verbs_wqe_prepare_recv(qp, descriptor, 0, doca_gpu_dev_verbs_bswap32(0x100), 0);
  }
  doca_gpu_dev_verbs_mark_wqes_ready<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE, DOCA_GPUNETIO_VERBS_QP_RQ>(
      qp, 0, depth - 1);
  cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_system);
  doca_gpu_dev_verbs_update_dbr<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS, DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_DEFAULT,
                                DOCA_GPUNETIO_VERBS_QP_RQ>(qp, depth);
  progress->receiveInitialized = 1;
  return 0;
}

__device__ inline int DocaRcxDeviceHandle::put(DocaRcxMemoryView local, size_t sourceOffset, DocaRcxMemoryView remote,
                                               size_t destinationOffset, size_t bytes, uint32_t immediate) const {
  if (!qp || !progress || !bytes || !doca_rcx::contains(local, sourceOffset, bytes) ||
      !doca_rcx::contains(remote, destinationOffset, bytes)) {
    return -EINVAL;
  }
  if (progress->error) return progress->error;
  if (bytes > DOCA_GPUNETIO_VERBS_MAX_TRANSFER_SIZE) return -EMSGSIZE;
  auto* cq = doca_gpu_dev_verbs_qp_get_cq_sq(qp);
  if (!cq || !maxOutstanding || maxOutstanding > qp->sq_wqe_num || maxOutstanding > cq->cqe_num) return -EINVAL;
  if (progress->completed > progress->posted) return progress->error = -EPROTO;
  if (progress->posted - progress->completed >= maxOutstanding) return -EBUSY;
  if (progress->posted == UINT64_MAX) return progress->error = -EOVERFLOW;
  const auto ticket = doca_gpu_dev_verbs_reserve_wq_slots<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE,
                                                          DOCA_GPUNETIO_VERBS_QP_SQ, false>(qp, 1);
  if (ticket != progress->posted) return progress->error = -EPROTO;
  auto* descriptor = doca_gpu_dev_verbs_get_wqe_ptr(qp, ticket);
  doca_gpu_dev_verbs_wqe_prepare_write(qp, descriptor, static_cast<uint16_t>(ticket),
                                       DOCA_GPUNETIO_MLX5_OPCODE_RDMA_WRITE_IMM, DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE,
                                       doca_gpu_dev_verbs_bswap32(immediate), remote.address + destinationOffset,
                                       doca_rcx::memoryKey(remote.rkey), local.address + sourceOffset,
                                       doca_rcx::memoryKey(local.lkey), static_cast<uint32_t>(bytes));
  doca_gpu_dev_verbs_mark_wqes_ready<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE>(qp, ticket, ticket);
  // SDK inline PTX fences lack compiler memory clobbers; order caller payload stores as well as WQE stores.
  cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_system);
  doca_gpu_dev_verbs_submit<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE, DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS,
                            DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_DB>(qp, ticket + 1);
  progress->posted = ticket + 1;
  return 0;
}

__device__ inline int DocaRcxDeviceHandle::flush(uint64_t timeoutNs) const {
  if (!qp || !progress || !timeoutNs) return -EINVAL;
  if (progress->error) return progress->error;
  if (progress->completed > progress->posted || progress->posted - progress->completed > maxOutstanding) {
    return progress->error = -EPROTO;
  }
  if (progress->posted == progress->completed) return 0;
  auto* cq = doca_gpu_dev_verbs_qp_get_cq_sq(qp);
  if (!cq || !cq->dbrec) return progress->error = -EFAULT;
  const uint64_t start = doca_rcx::timeNs();
  while (progress->completed < progress->posted) {
    const int status = doca_rcx::waitCompletion<DOCA_GPUNETIO_VERBS_QP_SQ>(cq, progress->completed, start, timeoutNs);
    if (status) {
      doca_rcx::releaseCompletion(cq, progress->completed);
      return progress->error = status;
    }
    ++progress->completed;
  }
  doca_rcx::releaseCompletion(cq, progress->completed);
  return 0;
}

__device__ inline int DocaRcxDeviceHandle::pollSend() const {
  if (!qp || !progress) return -EINVAL;
  if (progress->error) return progress->error;
  if (progress->completed > progress->posted || progress->posted - progress->completed > maxOutstanding)
    return progress->error = -EPROTO;
  if (progress->completed == progress->posted) return -EBUSY;
  auto* cq = doca_gpu_dev_verbs_qp_get_cq_sq(qp);
  if (!cq || !cq->dbrec) return progress->error = -EFAULT;
  const int status =
      doca_gpu_dev_verbs_poll_one_cq_at<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE, DOCA_GPUNETIO_VERBS_QP_SQ>(
          cq, progress->completed);
  if (status == EBUSY) return -EBUSY;
  if (status) return progress->error = status;
  cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);
  doca_rcx::releaseCompletion(cq, ++progress->completed);
  return 0;
}

__device__ inline int DocaRcxDeviceHandle::pollReceive(uint32_t* immediate) const {
  if (!qp || !progress || !immediate || !progress->receiveInitialized) return -EINVAL;
  if (progress->error) return progress->error;
  auto* cq = doca_gpu_dev_verbs_qp_get_cq_rq(qp);
  if (!cq || !cq->dbrec) return progress->error = -EFAULT;
  if (progress->received >= UINT64_MAX - qp->rq_wqe_num) return progress->error = -EOVERFLOW;
  const auto ticket = progress->received;
  const int status =
      doca_gpu_dev_verbs_poll_one_cq_at<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE, DOCA_GPUNETIO_VERBS_QP_RQ>(
          cq, ticket);
  if (status == EBUSY) return -EBUSY;
  if (status) return progress->error = status;
  cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);
  auto* entry = reinterpret_cast<mlx5_cqe64*>(cq->cqe_daddr) + (ticket & cq->cqe_mask);
  if ((doca_gpu_dev_verbs_load_relaxed_sys_global(&entry->op_own) >> DOCA_GPUNETIO_VERBS_MLX5_CQE_OPCODE_SHIFT) !=
      MLX5_CQE_RESP_WR_IMM)
    return progress->error = -EPROTO;
  *immediate = doca_gpu_dev_verbs_bswap32(doca_gpu_dev_verbs_load_relaxed_sys_global(&entry->imm_inval_pkey));
  doca_rcx::releaseReceive(qp, cq, ++progress->received);
  return 0;
}

__device__ inline int DocaRcxDeviceHandle::receive(uint32_t immediate, uint64_t timeoutNs) const {
  return receiveBatch(immediate, 1, timeoutNs);
}

__device__ inline int DocaRcxDeviceHandle::receiveBatch(uint32_t firstImmediate, uint32_t count,
                                                        uint64_t timeoutNs) const {
  if (!qp || !progress || !timeoutNs || !progress->receiveInitialized) return -EINVAL;
  if (progress->error) return progress->error;
  auto* cq = doca_gpu_dev_verbs_qp_get_cq_rq(qp);
  if (!cq || !cq->dbrec) return progress->error = -EFAULT;
  if (!count || count > qp->rq_wqe_num || count > cq->cqe_num) return -EINVAL;
  if (progress->received > UINT64_MAX - count - qp->rq_wqe_num) return progress->error = -EOVERFLOW;
  const uint64_t start = doca_rcx::timeNs();
  for (uint32_t index = 0; index < count; ++index) {
    const auto ticket = progress->received;
    const int status = doca_rcx::waitCompletion<DOCA_GPUNETIO_VERBS_QP_RQ>(cq, ticket, start, timeoutNs);
    if (status) {
      doca_rcx::releaseReceive(qp, cq, progress->received);
      return progress->error = status;
    }
    auto* completion = reinterpret_cast<mlx5_cqe64*>(cq->cqe_daddr) + (ticket & cq->cqe_mask);
    const auto opcode =
        doca_gpu_dev_verbs_load_relaxed_sys_global(&completion->op_own) >> DOCA_GPUNETIO_VERBS_MLX5_CQE_OPCODE_SHIFT;
    const auto observed =
        doca_gpu_dev_verbs_bswap32(doca_gpu_dev_verbs_load_relaxed_sys_global(&completion->imm_inval_pkey));
    if (opcode != MLX5_CQE_RESP_WR_IMM || observed != firstImmediate + index) {
      doca_rcx::releaseReceive(qp, cq, progress->received);
      return progress->error = -EPROTO;
    }
    ++progress->received;
  }
  doca_rcx::releaseReceive(qp, cq, progress->received);
  return 0;
}

__device__ inline int DocaRcxDeviceHandle::signal(DocaRcxMemoryView local, size_t sourceOffset,
                                                  DocaRcxMemoryView remote, size_t destinationOffset) const {
  if (!doca_rcx::containsWord(local, sourceOffset) || !doca_rcx::containsWord(remote, destinationOffset))
    return -EINVAL;
  return put(local, sourceOffset, remote, destinationOffset, sizeof(uint64_t), doca_rcx::signalImmediate);
}

__device__ inline int DocaRcxDeviceHandle::receiveSignal(DocaRcxMemoryView mailbox, size_t offset, uint64_t expected,
                                                         DocaRcxSignalState* state, uint64_t timeoutNs) const {
  if (!state || reinterpret_cast<uintptr_t>(state) % alignof(DocaRcxSignalState) != 0 ||
      !doca_rcx::containsWord(mailbox, offset))
    return -EINVAL;
  const int status = receive(doca_rcx::signalImmediate, timeoutNs);
  if (status) return status;
  const auto observed = doca_rcx::loadDmaWord(reinterpret_cast<const uint64_t*>(mailbox.address + offset));
  cuda::atomic_ref<uint64_t, cuda::thread_scope_system> value(state->value);
  if (observed != expected || observed < value.load(cuda::memory_order_relaxed)) return progress->error = -EPROTO;
  value.store(observed, cuda::memory_order_release);
  return 0;
}

__device__ inline int DocaRcxDeviceHandle::accumulate(DocaRcxMemoryView local, size_t sourceOffset,
                                                      DocaRcxMemoryView remote, size_t destinationOffset) const {
  if (!doca_rcx::containsWord(local, sourceOffset) || !doca_rcx::containsWord(remote, destinationOffset))
    return -EINVAL;
  return put(local, sourceOffset, remote, destinationOffset, sizeof(uint64_t), doca_rcx::accumulationImmediate);
}

__device__ inline int DocaRcxDeviceHandle::receiveAccumulation(DocaRcxMemoryView mailbox, size_t offset,
                                                               DocaRcxSignalState* accumulator,
                                                               uint64_t timeoutNs) const {
  if (!accumulator || reinterpret_cast<uintptr_t>(accumulator) % alignof(DocaRcxSignalState) != 0 ||
      !doca_rcx::containsWord(mailbox, offset))
    return -EINVAL;
  const uint64_t start = doca_rcx::timeNs();
  const int status = receive(doca_rcx::accumulationImmediate, timeoutNs);
  if (status) return status;
  const auto delta = doca_rcx::loadDmaWord(reinterpret_cast<const uint64_t*>(mailbox.address + offset));
  cuda::atomic_ref<uint64_t, cuda::thread_scope_system> value(accumulator->value);
  uint64_t current = value.load(cuda::memory_order_relaxed);
  for (;;) {
    if (delta > UINT64_MAX - current) return progress->error = -EOVERFLOW;
    if (value.compare_exchange_weak(current, current + delta, cuda::memory_order_release, cuda::memory_order_relaxed)) {
      return 0;
    }
    if (doca_rcx::timeNs() - start >= timeoutNs) return progress->error = -ETIMEDOUT;
    __nanosleep(64);
  }
}

__device__ inline int waitDocaRcxSignal(DocaRcxSignalState* state, uint64_t expected, uint64_t timeoutNs) {
  if (!state || !timeoutNs || reinterpret_cast<uintptr_t>(state) % alignof(DocaRcxSignalState) != 0) return -EINVAL;
  cuda::atomic_ref<uint64_t, cuda::thread_scope_system> value(state->value);
  const uint64_t start = doca_rcx::timeNs();
  while (value.load(cuda::memory_order_acquire) < expected) {
    if (doca_rcx::timeNs() - start >= timeoutNs) return -ETIMEDOUT;
    __nanosleep(64);
  }
  return 0;
}

}  // namespace mscclpp::detail

#endif  // MSCCLPP_DOCA_RCX_PRIMITIVES_HPP_
