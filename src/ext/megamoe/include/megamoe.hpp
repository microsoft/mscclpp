// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_HPP_
#define MSCCLPP_EXT_MEGAMOE_HPP_

#include <array>
#include <mscclpp/core.hpp>
#include <string>

#include "megamoe_kernel.hpp"

namespace mscclpp::megamoe {

/// Byte lengths of the four packed expert tensors, in Weights order.
std::array<size_t, 4> packedWeightBytes(WeightDtype dtype, int hidden, int intermediate, size_t localExperts);

/// One rank-local HBM slot shared by replicas with the same packed weight layout.
/// Order all users of the slot on one stream, including CUDA Graph replays.
class ExpertSlot {
 public:
  /// Allocate the shared staging buffer on the current CUDA device, outside capture.
  explicit ExpertSlot(const Config& config);
  ~ExpertSlot();
  ExpertSlot(const ExpertSlot&) = delete;
  ExpertSlot& operator=(const ExpertSlot&) = delete;

  /// Byte lengths of one packed expert in the same order as MegaMoeContext::weightBytes().
  std::array<size_t, 4> weightBytes() const;
  /// Number of replica requests submitted to the copy stream, for diagnostics.
  uint64_t submitted() const;

 private:
  friend class Replica;
  friend class MegaMoeContext;
  void validate(const Config& config, int device) const;
  Weights weights() const;
  ExpertSlotState* state() const;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// A stable rank-local source for one shared ExpertSlot. Initially unassigned.
class Replica {
 public:
  /// Register a new source without allocating weights or another GPU slot.
  explicit Replica(std::shared_ptr<ExpertSlot> slot);
  ~Replica();
  Replica(const Replica&) = delete;
  Replica& operator=(const Replica&) = delete;

  /// Snapshot one packed expert in weightBytes() order at a quiescent rebalance boundary.
  /// Pass nullptr to release the pinned weights without changing the registration.
  void setWeights(const Weights* packed);

 private:
  friend class MegaMoeContext;
  void launchTransfer(const bool* enabled, cudaStream_t stream) const;
  std::shared_ptr<ExpertSlot> slot_;
  uint32_t sourceId_;
};

/// Owns a native MegaMoE plan, packed weights, registered workspace, and peer mappings.
///
/// Construction is collective and must take place outside CUDA Graph capture on
/// the rank's current CUDA device. All ranks must keep their contexts alive until
/// all collective launches have completed. A context is not concurrently reusable:
/// launches (including graph replays) must be ordered on a single CUDA stream.
class MegaMoeContext {
 public:
  /// Collectively create a context and pack canonical MXFP4 weights.
  /// @param communicator Communicator spanning one NVLink fabric.
  /// @param config Identical configuration on all ranks, except for rank.
  /// @param weights Canonical local weights and E8M0 K32 scales. MXFP4 values
  /// are packed two per byte with the even K element in the lower nibble.
  /// @param stream CUDA stream used to pack weights; synchronized before returning.
  /// @param kernelPath Absolute path to an optional native JIT module; empty selects the builtin kernel.
  /// @param replica Optional rank-local replica. All ranks then route with E+1 IDs per rank.
  MegaMoeContext(std::shared_ptr<Communicator> communicator, const Config& config, const Weights& weights,
                 cudaStream_t stream = nullptr, const std::string& kernelPath = "",
                 std::shared_ptr<Replica> replica = nullptr);
  ~MegaMoeContext();
  MegaMoeContext(const MegaMoeContext&) = delete;
  MegaMoeContext& operator=(const MegaMoeContext&) = delete;

  /// Return the immutable configuration.
  const Config& config() const;
  /// Return the owning CUDA device ordinal.
  int device() const;
  /// Return the BF16 [maxTokens, hidden] registered input buffer.
  void* input() const;
  /// Return the int32 [maxTokens, topK] registered routing buffer.
  void* topkIds() const;
  /// Return the float32 [maxTokens, topK] registered router-weight buffer.
  void* topkWeights() const;
  /// Return device pointers to the internal packed weight buffers `[fc1, fc1Scale, fc2, fc2Scale]`.
  ///
  /// Each buffer is laid out as `[localExperts, bytesPerExpert]` in uint8 with contiguous,
  /// self-contained expert slices for in-place peer-to-peer expert migration without repacking
  /// or recapturing CUDA Graphs. Buffers remain owned by this context.
  Weights weights() const;
  /// Return the byte sizes of the four internal packed weight buffers `[fc1, fc1Scale, fc2, fc2Scale]`.
  std::array<size_t, 4> weightBytes() const;
  /// Return the number of CTAs launched by the persistent kernel.
  int ctaCount() const;
  /// Return the dynamic shared memory bytes per CTA.
  size_t sharedBytes() const;
  /// Return the registered symmetric workspace size in bytes.
  size_t symmetricBytes() const;
  /// Return the private workspace size in bytes, excluding weights.
  size_t privateBytes() const;
  /// Return the specialization digest, or "builtin" for the builtin module.
  const std::string& kernelId() const;
  /// Return the routed output-feature tile width.
  int kernelTileM() const;
  /// Return the number of cooperating CTAs per cluster.
  int kernelClusterSize() const;
  /// Return the routed token tile width.
  int kernelTileN() const;
  /// Return the routed reduction tile width.
  int kernelTileK() const;
  /// Return the routed raw-weight/scale/activation load pipeline depth.
  int kernelLoadStages() const;
  /// Return the routed transformed-weight pipeline depth (zero for W4A8).
  int kernelTransformStages() const;
  /// Return the routed kernel warp count.
  int kernelNumWarps() const;
  /// Return the W4A8 transfer-role register budget.
  int kernelTransferRegisters() const;
  /// Return the W4A8 loader-warp count.
  int kernelLoadWarps() const;
  /// Return the W4A8 epilogue token chunk.
  int kernelEpilogueTokens() const;
  /// Return the W4A8 epilogue warp count.
  int kernelEpilogueWarps() const;
  /// Return the W4A8 epilogue register budget.
  int kernelEpilogueRegisters() const;
  /// Return the W4A8 dispatch chunk in bytes.
  int kernelDispatchChunk() const;
  /// Return the W4A8 dispatch warp count.
  int kernelDispatchWarps() const;
  /// Return the W4A8 dispatch pipeline depth.
  int kernelDispatchStages() const;
  /// Return whether captured W4A8 decode assumes equal input row counts on all ranks.
  bool kernelFixedTokenCount() const;
  /// Return whether W4A8 tasks reuse an output tile across each expert's token blocks.
  bool kernelExpertMajorTasks() const;
  /// Return whether all W4A8 weights and their scales use normal L2 priority.
  bool kernelCacheWeights() const;
  /// Return whether W4A8 weights and their scales use normal L2 priority only for experts spanning multiple token
  /// tiles.
  bool kernelAdaptiveCacheWeights() const;
  /// Return whether multi-tile experts use balanced token tiles.
  bool kernelBalancedTokenTiles() const;
  /// Return the row alignment used when balancing token tiles.
  int kernelBalancedTokenAlignment() const;
  /// Return whether W4A8 FC2 remote bulk stores are explicitly offloaded to dedicated warps.
  bool kernelOffloadOutputStore() const;
  /// Return whether W4A8 launches request spread cluster scheduling across GPCs.
  bool kernelSpreadClusterScheduling() const;
  /// Return whether clusters dynamically claim routed GEMM tasks.
  bool kernelDynamicScheduling() const;
  /// Return whether W4A8 combines FC2 outputs in-place via BF16 bulk-reduce stores.
  bool kernelBulkReduceCombine() const;

  /// Stage inputs and enqueue routed SwiGLU expert computation and combination.
  ///
  /// Pointer arguments reference contiguous CUDA arrays on the owning device.
  /// Output is BF16 [numTokens, hidden], disjoint from the registered workspace.
  /// Copies are skipped for exact aliases of the corresponding registered input.
  /// No allocation, registration, host synchronization, or host epoch update occurs
  /// here. This method is CUDA Graph capturable. Caller-owned arrays and this
  /// context must outlive all queued execution and every graph replay.
  /// W4A8 modules with fixed token counts require equal captured input row counts
  /// across ranks. Expert ID -1 masks unused slots; valid route counts may differ.
  /// @param signalStart Reset and publish an execution-start signal for waitUntilStarted().
  /// This opt-in adds a reset/event before the kernel; ordinary forwards do not.
  /// @param replicaEnabled Optional device bool shared with the E+1 dispatch-map selector.
  void forward(const void* input, const int32_t* topkIds, const float* topkWeights, void* output, int numTokens,
               cudaStream_t stream, bool signalStart = false, const uint8_t* inputScales = nullptr,
               const bool* replicaEnabled = nullptr);

  /// Order a consumer stream after the latest signalStart forward has entered its kernel.
  /// This does not wait for completion or make the forward's output ready. The
  /// reset event prevents reading a prior replay's signal. The stream memory wait
  /// uses no resident CTA and is CUDA Graph capturable. Join the consumer stream
  /// before reusing the context, including before the next graph replay.
  /// @param stream Consumer stream on the context's device.
  void waitUntilStarted(cudaStream_t stream);

  /// Enqueue one unweighted local expert without routing metadata or communication.
  /// Requires weightDtype=Mxfp8, worldSize=1, numExperts=1, topK=1. Inputs/outputs
  /// are BF16 [numTokens, hidden]. Shares the context's nonconcurrent workspace lifetime.
  void forwardShared(const void* input, void* output, int numTokens, cudaStream_t stream);

  /// Repack canonical local weights in-place into this context's packed weight buffers.
  ///
  /// Preserves buffer addresses, peer mappings, and captured CUDA Graphs without
  /// reallocation or collective setup. Must be ordered on a single stream with
  /// respect to forwards and graph replays; source buffers must not alias this
  /// context's internal packed weight buffers and must remain valid until the
  /// stream finishes.
  void updateWeights(const Weights& weights, cudaStream_t stream);

 private:
  size_t validateForward(const void* input, void* output, int numTokens) const;
  void packIntoWeightBuffers(const Weights& weights, cudaStream_t stream);
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mscclpp::megamoe

#endif  // MSCCLPP_EXT_MEGAMOE_HPP_
