// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.
#ifndef MSCCLPP_EXT_EP_MOE_RUNTIME_HPP_
#define MSCCLPP_EXT_EP_MOE_RUNTIME_HPP_

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <mscclpp/core.hpp>
#include <mscclpp/ext/ep/types.hpp>

namespace mscclpp {
namespace ep {
struct LatencyRuntimeContext;
struct ThroughputRuntimeContext;

/// Unified host runtime for expert-parallel dispatch and combine.
///
/// Both modes own fixed-capacity peer-mapped symmetric communication storage
/// sized from the runtime configuration. LATENCY exposes expert-major or
/// rank-major rows. THROUGHPUT exposes compact token-major or fixed-stride
/// rank-major rows within that storage and keeps routing workspace private.
/// Operations enqueue asynchronously on the supplied CUDA stream. A dispatch,
/// its expert computation, and its combine must use the same stream. Later
/// operations may use another stream only if the caller orders them after all
/// earlier GPU work sharing the runtime, including CUDA graph replays.
/// Host calls sharing a runtime must be serialized.
class MoERuntime {
 public:
  /// Construct a runtime for the selected mode and topology.
  ///
  /// Only resources required by @p mode are allocated. Mode-specific
  /// communicator buffers are deferred until initialize().
  /// The configured capacity, dimensions, and layout must match across ranks.
  /// Both modes support 1-64 ranks within one CUDA IPC domain, and latency mode supports up to 128 ranks across two
  /// domains.
  /// @param communicator Initialized MSCCL++ communicator.
  /// @param mode Runtime algorithm family.
  /// @param maxTokensPerRank Fixed per-rank token capacity.
  /// @param hidden Hidden dimension.
  /// @param numExperts Global expert count.
  /// @param numTopk Number of routed experts per token, in [1, 8].
  /// @param outputLayout Dispatch output layout.
  /// @param combineMode Latency-mode combine algorithm.
  /// @throws EPException For an unsupported mode or invalid configuration.
  /// @warning @p communicator is retained by reference and must remain alive
  /// until initialize() returns (and through explicit close(), if called).
  MoERuntime(mscclpp::Communicator& communicator, MoEMode mode, int maxTokensPerRank, int hidden, int numExperts,
             int numTopk, DispatchLayout outputLayout = DispatchLayout::EXPERT_MAJOR,
             CombineMode combineMode = CombineMode::RANK_LOCAL_REDUCE);
  /// Construct an MoE runtime with explicit cross-domain hierarchical EP parameters.
  /// @param communicator Initialized MSCCL++ communicator.
  /// @param mode Runtime algorithm family.
  /// @param maxTokensPerRank Fixed per-rank token capacity.
  /// @param hidden Hidden dimension in elements.
  /// @param numExperts Total number of experts across all ranks.
  /// @param numTopk Number of routed experts per token, in [1, 8].
  /// @param outputLayout Dispatch output layout.
  /// @param combineMode Latency-mode combine algorithm.
  /// @param qpsPerPeer Queue pairs per peer for cross-domain hierarchical EP, in [1, 4].
  /// @param nTokensPerChunk Tokens per RDMA chunk for cross-domain hierarchical EP, in [1, 128].
  /// @param combineInterDomainDtype Data type (`FLOAT32` or `BFLOAT16`) used to transfer remote-domain partial sums
  /// over RDMA in cross-domain hierarchical combine.
  /// @throws EPException For an unsupported mode or invalid configuration.
  /// @warning @p communicator is retained by reference and must remain alive
  /// until initialize() returns (and through explicit close(), if called).
  MoERuntime(mscclpp::Communicator& communicator, MoEMode mode, int maxTokensPerRank, int hidden, int numExperts,
             int numTopk, DispatchLayout outputLayout, CombineMode combineMode, int qpsPerPeer, int nTokensPerChunk = 8,
             mscclpp::DataType combineInterDomainDtype = mscclpp::DataType::FLOAT32);
  /// Release owned resources non-collectively without explicitly synchronizing user streams.
  /// The caller must ensure all local and peer GPU work using these resources,
  /// including graph replays, has completed before destruction.
  ~MoERuntime() noexcept(false);

  MoERuntime(const MoERuntime&) = delete;
  MoERuntime& operator=(const MoERuntime&) = delete;

  /// Return the configured runtime mode.
  MoEMode mode() const { return mode_; }
  /// Return whether the selected mode supports the detected topology.
  bool isAvailable() const { return available_; }
  /// Collectively initialize deferred runtime resources.
  ///
  /// All ranks must call this method exactly once and in the same order. The
  /// Python API makes repeated initialize() calls idempotent.
  void initialize();

  /// Deterministically release owned GPU, IPC, RDMA, and MRC resources.
  ///
  /// Idempotent; safe to call explicitly before MPI_Finalize or Python exit so
  /// CUDA/IPC/MRC allocations are released while CUDA contexts are still active.
  /// When @p collective is true (default) and MRC mode was initialized, this
  /// performs a collective drain and bootstrap barrier across all ranks, so every
  /// rank must call close(true) while @p communicator is still alive. Passing
  /// @p collective as false releases resources non-collectively without
  /// synchronizing user streams or touching @p communicator (matching
  /// ~MoERuntime()).
  /// @param collective Whether to perform collective MRC drain and barrier.
  void close(bool collective = true);

  /// Return the local rank.
  int rank() const { return rank_; }
  /// Return the global rank count.
  int numRanks() const { return numRanks_; }
  /// Return the rank count in one CUDA IPC domain.
  int numRanksPerIpcDomain() const { return numRanksPerIpcDomain_; }

  /// Return the runtime-owned dispatched top-k ID buffer.
  /// Latency rank-major IDs are global expert IDs; throughput IDs are local
  /// expert indices on the receiving rank.
  void* outputTopkIdsBuffer() const;
  /// Return the runtime-owned dispatched top-k weight buffer.
  void* outputTopkWeightsBuffer() const;
  /// Return the runtime-owned dispatch scale buffer.
  ///
  /// In latency mode this is supported for RANK_MAJOR MXFP8_E4M3 only.
  /// MXFP8_E4M3 scales are contiguous uint8_t [numRanks, maxTokensPerRank,
  /// hidden / 32], with E8M0 byte s representing 2^(s - 127).
  /// Throughput FP8_E4M3 instead uses float [row, hidden / 128] scales.
  void* outputScalesBuffer() const;
  /// Return the runtime-owned dispatch output buffer.
  ///
  /// RANK_MAJOR is contiguous [numRanks, maxTokensPerRank, hidden], using
  /// BF16 or E4M3 elements according to the dispatch request. The active
  /// maxTokensPerRank, not the runtime capacity, determines the rank stride.
  void* dispatchOutputBuffer() const;
  /// Return the runtime-owned combine input buffer.
  ///
  /// Latency RANK_MAJOR uses the combine format from LatencyDispatchRequest::quant,
  /// which defaults to BF16 and may be FP8_E4M3_STATIC with matching static FP8
  /// dispatch. Other layouts and throughput use BF16.
  void* combineInputBuffer() const;
  /// Collectively prepare throughput routing without moving token payloads.
  ///
  /// Computes each token's distinct destination ranks and stable local offsets,
  /// then exchanges peer counts to determine receive ranges entirely on the GPU,
  /// without a host copy or wait.
  /// Enqueue dispatch on the same stream to consume the returned handle.
  /// Preparation is supported only in THROUGHPUT mode and can be captured
  /// together with dispatch in a CUDA graph.
  ///
  /// All ranks must prepare and dispatch in the same order. Starting a valid
  /// preparation invalidates earlier preparation and dispatch handles on this
  /// runtime. Host validation failures do not invalidate handles. Previously
  /// enqueued work must precede preparation on the same stream.
  /// A captured preparation must execute before consumers outside that graph.
  ///
  /// Attach the result to an otherwise unchanged throughput dispatch request:
  /// @code
  /// auto routing = runtime.prepare({topkIdx, numTokens, maxTokensPerRank, numBlocks, stream});
  /// dispatchRequest.prepareHandle = routing;
  /// auto dispatched = runtime.dispatch(DispatchRequest{dispatchRequest});
  /// @endcode
  /// @param request Routing IDs, token counts, optional output counts, dispatch
  /// grid size, and CUDA stream.
  /// @return An opaque, reusable handle identifying runtime-owned routing metadata.
  /// @throws EPException For invalid inputs or an unsupported mode.
  PrepareHandle prepare(const PrepareRequest& request);

  /// Dispatch tokens using the configured runtime mode.
  ///
  /// @p request must contain the request type matching mode(): a
  /// LatencyDispatchRequest for LATENCY or a ThroughputDispatchRequest for
  /// THROUGHPUT. Throughput payload output is always written to
  /// dispatchOutputBuffer(); dispatch metadata is written to the corresponding
  /// runtime-owned metadata buffers.
  /// Hidden size, expert count, top-k count, and output layout come from the
  /// runtime. Token count and active capacity may vary between dispatches, with
  /// 0 <= numTokens <= maxTokensPerRank <= the runtime's capacity.
  /// Dispatch and combine must alternate in the same order on all ranks. The
  /// caller must enqueue or capture the matching combine before starting the
  /// next dispatch; the runtime does not enforce this ordering.
  /// Throughput requests may reuse routing through prepareHandle. An empty
  /// handle requests automatic GPU preparation; a non-empty handle skips count
  /// recomputation. Both paths support CUDA graph capture. Keep routing
  /// unchanged when replaying a graph that does not recompute preparation.
  /// @warning Hierarchical aggregate combine requires a fresh dispatch before each
  /// combine, including graph replays.
  /// @param request Dispatch inputs, outputs, and CUDA stream.
  /// @return A non-owning handle identifying this dispatch. The matching
  /// successful combine consumes the handle. In THROUGHPUT mode, starting a
  /// valid preparation also invalidates an earlier dispatch handle; a request
  /// rejected by host validation does not.
  /// @throws EPException If @p request is invalid or does not match mode().
  DispatchHandle dispatch(const DispatchRequest& request);

  /// Combine expert outputs using the configured runtime mode.
  ///
  /// In throughput mode, local expert output must be written to
  /// combineInputBuffer() before this call.
  ///
  /// The request's handle supplies routing metadata, token count, active
  /// capacity, and a host epoch used for handle freshness. Fixed dimensions,
  /// layout, and algorithm come from the runtime. Handle ownership and freshness
  /// are checked when enqueuing or capturing combine, not when replaying a graph.
  /// Latency device flags advance on each dispatch execution, including graph
  /// replay. Device metadata is not validated on the host.
  /// @param request Expert inputs, outputs, dispatch handle, block count, and CUDA stream.
  /// @throws EPException If @p request is invalid or its handle is empty,
  /// expired, stale, or belongs to another runtime.
  void combine(const CombineRequest& request);

 private:
  void requireMode(MoEMode expected) const;
  DispatchHandle launchLatencyDispatch(const LatencyDispatchRequest& request);
  DispatchHandle launchThroughputDispatch(const ThroughputDispatchRequest& request);
  void launchLatencyCombine(const LatencyCombineRequest& request);
  void launchThroughputCombine(const ThroughputCombineRequest& request);

  mscclpp::Communicator& communicator_;
  MoEMode mode_;
  int rank_;
  int numRanks_;
  int numRanksPerIpcDomain_;
  bool available_ = false;
  std::shared_ptr<LatencyRuntimeContext> latencyContext_;
  std::shared_ptr<ThroughputRuntimeContext> throughputContext_;
};

/// Create the unified MoE runtime selected by @p mode.
std::shared_ptr<MoERuntime> createMoERuntime(mscclpp::Communicator& communicator, MoEMode mode, int maxTokensPerRank,
                                             int hidden, int numExperts, int numTopk,
                                             DispatchLayout outputLayout = DispatchLayout::EXPERT_MAJOR,
                                             CombineMode combineMode = CombineMode::RANK_LOCAL_REDUCE);

/// Construct an MoE runtime with explicit cross-domain hierarchical EP parameters.
std::shared_ptr<MoERuntime> createMoERuntime(mscclpp::Communicator& communicator, MoEMode mode, int maxTokensPerRank,
                                             int hidden, int numExperts, int numTopk, DispatchLayout outputLayout,
                                             CombineMode combineMode, int qpsPerPeer, int nTokensPerChunk = 8,
                                             mscclpp::DataType combineInterDomainDtype = mscclpp::DataType::FLOAT32);

}  // namespace ep
}  // namespace mscclpp

#endif  // MSCCLPP_EXT_EP_MOE_RUNTIME_HPP_
