// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_NET_CUH_
#define MSCCLPP_EXT_MEGAMOE_NET_CUH_

#include <cuda_bf16.h>

#include <mscclpp/atomic_device.hpp>
#include <mscclpp/packet_device.hpp>
#include <mscclpp/poll_device.hpp>
#include <mscclpp/port_channel_device.hpp>

#include "megamoe_net.hpp"

// Device side of the rail-aggregated inter-rack exchange described in megamoe_net.hpp. Nothing here depends on the
// routed GEMM specialization, so every helper takes explicit dimensions and buffers.
namespace mscclpp::megamoe {

constexpr int64_t NetSpinLimit = 1000000000;

/// First queue pair carrying rows.
MSCCLPP_HOST_DEVICE_INLINE int netFirstRowQp(int qps) { return qps > 1 ? 1 : 0; }

/// Tokens per chunk of a transfer of `nTokens` rows over `carriers` queue pairs: at most net.chunkTokens, and small
/// enough that every carrying queue pair gets a chunk when there are enough tokens.
MSCCLPP_DEVICE_INLINE int netChunkTokens(const NetDevice& net, int nTokens, int carriers) {
  return max(1, min(net.chunkTokens, (nTokens + carriers - 1) / carriers));
}

/// Arrival counter of queue pair `qp` of remote rack network index `index` in a [nNet][MaxNetQps] counter array.
MSCCLPP_DEVICE_INLINE uint64_t* netCounter(const NetDevice& net, size_t counters, int index, int qp) {
  return reinterpret_cast<uint64_t*>(net.base + counters) + size_t(index) * MaxNetQps + qp;
}

/// Whether chunk `chunk` of a transfer over the `carriers` queue pairs from `firstQp` on has arrived (ep::Gateway::poll).
MSCCLPP_DEVICE_INLINE bool netChunkArrived(const NetDevice& net, size_t counters, int index, int chunk, int firstQp,
                                           int carriers) {
  return atomicLoad<uint64_t, scopeSystem>(netCounter(net, counters, index, firstQp + chunk % carriers),
                                           memoryOrderAcquire) >= uint64_t(chunk / carriers + 1);
}

MSCCLPP_DEVICE_INLINE void netWaitChunk(const NetDevice& net, size_t counters, int index, int chunk, int firstQp,
                                        int carriers) {
  POLL_MAYBE_JAILBREAK(!netChunkArrived(net, counters, index, chunk, firstQp, carriers), NetSpinLimit);
}

/// Wait until the rail peer of remote rack `index` has sent the routes of launch `epoch`. Routes are the only signal of
/// queue pair 0's semaphore, once per launch. Waiting does not consume it, so any number of threads may wait.
MSCCLPP_DEVICE_INLINE void netWaitRoutes(const NetDevice& net, int index, uint64_t epoch) {
  POLL_MAYBE_JAILBREAK((atomicLoad<uint64_t, scopeSystem>(net.channel(0, index).semaphore_.inboundToken,
                                                          memoryOrderAcquire) < epoch),
                       NetSpinLimit);
}

MSCCLPP_DEVICE_INLINE size_t netEntriesOffset(int nChunks, int rackSize) {
  return sizeof(NetHeader) + (size_t(nChunks) * rackSize * sizeof(int32_t) + 15) / 16 * 16;
}

// Exclusive prefix over a block of Threads threads; `sums` is shared scratch of Threads / 32 ints.
template <int Threads>
MSCCLPP_DEVICE_INLINE int netBlockExclusiveScan(int value, int& total, int* sums) {
  static_assert(Threads % 32 == 0 && Threads <= 1024);
  constexpr int Warps = Threads / 32;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  int inclusive = value;
#pragma unroll
  for (int distance = 1; distance < 32; distance *= 2) {
    int other = __shfl_up_sync(0xffffffff, inclusive, distance);
    if (lane >= distance) inclusive += other;
  }
  if (lane == 31) sums[warp] = inclusive;
  __syncthreads();
  if (warp == 0) {
    int sum = lane < Warps ? sums[lane] : 0;
#pragma unroll
    for (int distance = 1; distance < 32; distance *= 2) {
      int other = __shfl_up_sync(0xffffffff, sum, distance);
      if (lane >= distance) sum += other;
    }
    if (lane < Warps) sums[lane] = sum;
  }
  __syncthreads();
  int prefix = warp ? sums[warp - 1] : 0;
  total = sums[Warps - 1];
  // The caller may reuse the scratch immediately.
  __syncthreads();
  return prefix + inclusive - value;
}

// Put `bytes` and signal the peer; an empty transfer only signals. `slot` is the BlueFlame WQE slot of the posting
// thread among MaxNetQps per block.
MSCCLPP_DEVICE_INLINE void netPutWithSignal(NetChannel& channel, uint64_t dst, uint64_t src, uint64_t bytes, int slot) {
  constexpr auto Mode = NetChannel::Concurrency::Exclusive;
  if (!bytes) {
    channel.signal<Mode, MaxNetQps>(slot);
    return;
  }
  channel.putWithSignal<Mode, MaxNetQps>(dst, src, bytes, slot);
}

/// Called by the one thread posting queue pair `qp` (ep::Gateway::send): put chunks qp - firstQp, qp - firstQp +
/// carriers, ... of `nTokens` rows of `rowBytes` to the rail peer of remote rack `index`, in order, each followed by an
/// RDMA atomic increment of the peer's arrival counter of the queue pair in its `counters` array at network index
/// `at`. With `signalEmpty`, an empty transfer still counts one chunk on queue pair `firstQp`. Callers post the queue
/// pairs from separate threads, so their doorbells overlap; the thread uses BlueFlame WQE slot `qp`.
MSCCLPP_DEVICE_INLINE void netPutChunks(const NetDevice& net, int index, int qp, int firstQp, uint64_t dst,
                                        uint64_t src, int nTokens, uint64_t rowBytes, size_t counters, int at,
                                        bool signalEmpty = false) {
  const int carriers = net.qps - firstQp;
  const int chunkTokens = netChunkTokens(net, nTokens, carriers);
  NetChannel channel = net.channel(qp, index);
  const uint64_t counter = counters + (size_t(at) * MaxNetQps + qp) * sizeof(uint64_t);
  constexpr auto Mode = NetChannel::Concurrency::Exclusive;
  constexpr uint32_t Slots = MaxNetQps;
  if (!nTokens) {
    if (signalEmpty && qp == firstQp) channel.accumulate<Mode, Slots>(counter, 1, qp);
    return;
  }
  for (int begin = (qp - firstQp) * chunkTokens; begin < nTokens; begin += carriers * chunkTokens) {
    const uint64_t offset = uint64_t(begin) * rowBytes;
    channel.putWithAccumulate<Mode, Slots>(dst + offset, src + offset,
                                               uint64_t(min(chunkTokens, nTokens - begin)) * rowBytes, counter, 1, qp);
  }
}

/// Reserve consecutive positions from a shared counter per key, one atomic per group of lanes sharing a key. All lanes
/// of the warp must call this; lanes with a negative key receive -1.
MSCCLPP_DEVICE_INLINE int netReserveGroup(int* counters, int key, int lane) {
  unsigned int group = __match_any_sync(0xffffffff, key);
  if (key < 0) return -1;
  int leader = __ffs(group) - 1;
  int base = 0;
  if (lane == leader) base = atomicAdd(counters + key, __popc(group));
  base = __shfl_sync(group, base, leader);
  return base + __popc(group & ((1u << lane) - 1));
}

struct NetSource {
  int nTokens;
  int topK;
  int localExperts;
  const int32_t* ids;
  const float* weights;
};

/// Called by every thread of a CTA of Threads == RouteChunk threads at the start of routing: build this rank's message
/// for the remote rack of network index `index`, put it to the rail peer there and signal (Routes); with a single queue
/// pair, then put every token row and signal (Rows). `scratch` is shared memory of at least rackSize + Threads / 32
/// ints. Messages are sent every launch, including empty ones, since peers count signals per launch.
template <int Threads>
MSCCLPP_DEVICE_INLINE void netSendRoutes(const NetDevice& net, int index, const NetSource& a, int* scratch) {
  const int rackSize = net.rackSize;
  const int remoteRack = net.rackOfIndex(index);
  const int lane = threadIdx.x % 32;
  int* ownerCounts = scratch;
  int* sums = scratch + rackSize;
  uint8_t* message = net.base + net.layout.sendMeta + size_t(index) * net.layout.metaBytes;
  auto* header = reinterpret_cast<NetHeader*>(message);
  auto* counts = reinterpret_cast<int32_t*>(header + 1);
  const int nRoutes = a.nTokens * a.topK;
  const int nChunks = nRoutes ? (nRoutes + Threads - 1) / Threads : 0;
  auto* entries = reinterpret_cast<NetEntry*>(message + netEntriesOffset(nChunks, rackSize));
  const int at = net.indexAt(index);
  const int firstRowQp = netFirstRowQp(net.qps);
  for (int i = threadIdx.x; i < rackSize; i += Threads) ownerCounts[i] = 0;
  __syncthreads();
  int nEntries = 0;
  for (int chunk = 0; chunk < nChunks; ++chunk) {
    const int route = chunk * Threads + threadIdx.x;
    const int id = route < nRoutes ? a.ids[route] : -1;
    const int owner = id >= 0 ? id / a.localExperts : -1;
    const int ownerLane = owner >= 0 && owner / rackSize == remoteRack ? owner % rackSize : -1;
    const int position = netReserveGroup(ownerCounts, ownerLane, lane);
    int total;
    const int entry = nEntries + netBlockExclusiveScan<Threads>(ownerLane >= 0, total, sums);
    if (ownerLane >= 0)
      entries[entry] =
          NetEntry{route, uint16_t(id - owner * a.localExperts), uint16_t(position), a.weights[route], ownerLane};
    for (int i = threadIdx.x; i < rackSize; i += Threads) {
      counts[chunk * rackSize + i] = ownerCounts[i];
      ownerCounts[i] = 0;
    }
    nEntries += total;
    __syncthreads();
  }
  if (threadIdx.x == 0) *header = NetHeader{a.nTokens, nEntries, nChunks, 0};
  __syncthreads();
  if (threadIdx.x == 0) {
    // The previous launch's results from this rack were combined before this launch; the forwarder returns this
    // launch's results only after it received these routes.
    for (int qp = 0; qp < net.qps; ++qp) *netCounter(net, net.layout.resultsArrived, index, qp) = 0;
    // The NIC reads the message written by every thread of this CTA.
    __threadfence_system();
    NetChannel channel = net.channel(0, index);
    netPutWithSignal(channel, net.layout.recvMeta + size_t(at) * net.layout.metaBytes,
                     net.layout.sendMeta + size_t(index) * net.layout.metaBytes,
                     netEntriesOffset(nChunks, rackSize) + size_t(nEntries) * sizeof(NetEntry), 0);
    // With a single queue pair, the rows follow the routes on it.
    if (!firstRowQp)
      netPutChunks(net, index, 0, 0, net.layout.recvRows + size_t(at) * net.maxTokens * net.layout.rowBytes,
                   net.layout.sendRows, a.nTokens, net.layout.rowBytes, net.layout.rowsArrived, at);
  }
  __syncthreads();
}

/// Called by every thread of a CTA at the start of routing when rows have their own queue pairs: warp q posts queue
/// pair q's chunks of the token rows to the rail peer of remote rack `index` (Rows). The input quantization wrote the
/// rows before this kernel, so every chunk is ready and leaves while another CTA builds the routes. Separate warps post
/// the queue pairs so their doorbells overlap.
MSCCLPP_DEVICE_INLINE void netSendRows(const NetDevice& net, int index, int nTokens) {
  const int qp = threadIdx.x / 32;
  const int at = net.indexAt(index);
  if (threadIdx.x % 32 == 0 && qp >= netFirstRowQp(net.qps) && qp < net.qps)
    netPutChunks(net, index, qp, netFirstRowQp(net.qps),
                 net.layout.recvRows + size_t(at) * net.maxTokens * net.layout.rowBytes, net.layout.sendRows, nTokens,
                 net.layout.rowBytes, net.layout.rowsArrived, at);
  __syncthreads();
}

struct NetRouting {
  const uint64_t* peers;  // symmetric workspace bases by rank
  size_t tokenCount;      // LL8 [worldSize], or 0 with fixed token counts
  size_t headers;         // LL8 [worldSize][chunksPerRank]
  size_t packets;         // LL8 [worldSize][routesPerRank]
  int chunksPerRank;
  int routesPerRank;
};

MSCCLPP_DEVICE_INLINE mscclpp::LL8Packet* netPeerPackets(const NetRouting& r, int rank, size_t offset) {
  return reinterpret_cast<mscclpp::LL8Packet*>(r.peers[rank] + offset);
}

/// Called by every thread of a CTA: wait for the routes of the rail peer in the remote rack of network index `index`
/// and republish them over NVLink to every owner of this rack as the current-epoch LL8 token count, chunk headers, and
/// route packets the source would have written itself, plus the weight of each route. The rows travel beside the
/// routes; dispatch waits for them per chunk.
template <int RouteChunk>
MSCCLPP_DEVICE_INLINE void netRelaySource(const NetDevice& net, const NetRouting& r, int index, uint64_t epoch) {
  const int source = net.railPeer(index);
  const int rackSize = net.rackSize;
  if (threadIdx.x == 0) netWaitRoutes(net, index, epoch);
  __syncthreads();
  const uint8_t* message = net.base + net.layout.recvMeta + size_t(index) * net.layout.metaBytes;
  const auto* header = reinterpret_cast<const NetHeader*>(message);
  const int nTokens = __ldcg(&header->nTokens);
  const int nEntries = __ldcg(&header->nEntries);
  const int nChunks = __ldcg(&header->nChunks);
  const auto* counts = reinterpret_cast<const int32_t*>(header + 1);
  const auto* entries = reinterpret_cast<const int4*>(message + netEntriesOffset(nChunks, rackSize));
  if (r.tokenCount) {
    for (int lane = threadIdx.x; lane < rackSize; lane += blockDim.x)
      netPeerPackets(r, net.rackBegin + lane, r.tokenCount)[source].write(uint32_t(nTokens), uint32_t(epoch));
  }
  const size_t weightBase = size_t(net.sourceIndex(source)) * r.routesPerRank;
  for (int entry = threadIdx.x; entry < nEntries; entry += blockDim.x) {
    const int4 raw = __ldcg(entries + entry);
    const int route = raw.x;
    const uint32_t expert = uint32_t(raw.y) & 0xffffu;
    const int position = int(uint32_t(raw.y) >> 16);
    const int ownerLane = raw.w;
    auto* weights = reinterpret_cast<mscclpp::LL8Packet*>(net.rackBase(ownerLane) + net.layout.weights);
    weights[weightBase + route].write(uint32_t(raw.z), uint32_t(epoch));
    netPeerPackets(r, net.rackBegin + ownerLane,
                   r.packets)[size_t(source) * r.routesPerRank + route / RouteChunk * RouteChunk + position]
        .write(expert << 16 | uint32_t(route % RouteChunk), uint32_t(epoch));
  }
  for (int item = threadIdx.x; item < nChunks * rackSize; item += blockDim.x) {
    const int chunk = item / rackSize;
    const int ownerLane = item % rackSize;
    netPeerPackets(r, net.rackBegin + ownerLane, r.headers)[size_t(source) * r.chunksPerRank + chunk].write(
        uint32_t(__ldcg(counts + item)), uint32_t(epoch));
  }
}

/// Called by every thread of every CTA at the start of the launch: zero the accum rows of this launch's parity that
/// launch epoch - 2 used. Routing's grid barriers order the zeroing before the agents publish the rows.
MSCCLPP_DEVICE_INLINE void netZeroAccum(const NetDevice& net, uint64_t epoch) {
  const int parity = int(epoch & 1);
  const auto* used = reinterpret_cast<const int32_t*>(net.base + net.layout.accumTokens) + parity * net.nNet;
  const size_t vectorsPerRow = net.layout.outBytes / sizeof(int4);
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  for (int index = 0; index < net.nNet; ++index) {
    auto* rows = reinterpret_cast<int4*>(net.base + net.layout.accum +
                                         (size_t(parity) * net.nNet + index) * net.maxTokens * net.layout.outBytes);
    const size_t vectors = size_t(used[index]) * vectorsPerRow;
    for (size_t vector = size_t(blockIdx.x) * blockDim.x + threadIdx.x; vector < vectors; vector += stride)
      rows[vector] = make_int4(0, 0, 0, 0);
  }
}

/// Dispatch of a network source's route: wait until its forwarder has published that the chunk holding row `token` of
/// this launch arrived.
MSCCLPP_DEVICE_INLINE void netWaitRows(const NetDevice& net, int source, int token, uint64_t epoch) {
  auto* ready = reinterpret_cast<uint64_t*>(net.base + net.layout.rowsReady) + net.sourceIndex(source);
  const uint64_t needed = epoch << 32 | uint64_t(token + 1);
  POLL_MAYBE_JAILBREAK((atomicLoad<uint64_t, scopeSystem>(ready, memoryOrderAcquire) < needed), NetSpinLimit);
  // Bulk copies read the rows through the async proxy.
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

/// The token row (FP8 activations, then scales) of a network source, in its forwarder's recvRows.
MSCCLPP_DEVICE_INLINE const uint8_t* netRow(const NetDevice& net, int source, int token) {
  return net.forwarderBase(source) + net.layout.recvRows +
         (size_t(net.rackIndex(source / net.rackSize)) * net.maxTokens + token) * net.layout.rowBytes;
}

/// The router weight of a network source's route, relayed by its forwarder.
MSCCLPP_DEVICE_INLINE float netRouteWeight(const NetDevice& net, int source, int route, int routesPerRank,
                                           uint64_t epoch) {
  const auto* weights = reinterpret_cast<const mscclpp::LL8Packet*>(net.base + net.layout.weights);
  return __uint_as_float(
      weights[size_t(net.sourceIndex(source)) * routesPerRank + route].read(uint32_t(epoch), NetSpinLimit));
}

/// The forwarder's accum row of a network source's token, the target of this rank's FC2 bulk reductions.
MSCCLPP_DEVICE_INLINE __nv_bfloat16* netAccumRow(const NetDevice& net, int source, int token, uint64_t epoch) {
  return reinterpret_cast<__nv_bfloat16*>(
      net.forwarderBase(source) + net.layout.accum +
      ((size_t(epoch & 1) * net.nNet + net.rackIndex(source / net.rackSize)) * net.maxTokens + token) *
          net.layout.outBytes);
}

/// Called by one warp per CTA once every FC2 bulk reduction of the CTA into a forwarder's accum rows has completed,
/// which is when its epilogue moves past the network segments' FC2 tasks (taskAt runs them first): the last CTA of
/// this rank tells every forwarder of the rack, one lane each, that this rank's contributions of the launch are in
/// place.
MSCCLPP_DEVICE_INLINE void netEpilogueDone(const NetDevice& net) {
  const int lane = threadIdx.x % 32;
  bool last = false;
  if (lane == 0) {
    asm volatile("fence.proxy.async.global;" ::: "memory");
    __threadfence_system();
    auto* done = reinterpret_cast<uint32_t*>(net.base + net.layout.epilogueDone);
    last = atomicFetchAdd<uint32_t, scopeDevice>(done, 1u, memoryOrderAcqRel) == gridDim.x - 1;
    if (last) {
      atomicStore<uint32_t, scopeDevice>(done, 0u, memoryOrderRelaxed);
      __threadfence_system();
    }
  }
  if (!__shfl_sync(0xffffffff, last, 0)) return;
  // Lane 0's fence orders every CTA's reductions, which it acquired through the counter, before these increments.
  for (int peerLane = lane; peerLane < net.rackSize; peerLane += 32)
    atomicFetchAdd<uint64_t, scopeSystem>(reinterpret_cast<uint64_t*>(net.rackBase(peerLane) + net.layout.combineDone),
                                          uint64_t(1), memoryOrderRelaxed);
}

/// Called by one thread per queue pair `qp` of the CTA serving the rail peer of remote rack `index`, at a register count
/// that fits GPUNetIO posting: once every owner of the rack has drained its FC2 reductions of the source's routes
/// (netEpilogueDone), return the source's rack partials in chunks on `qp`. Each queue pair has its own thread and
/// BlueFlame slot, so their doorbells overlap. An empty source still gets one chunk: it orders the source's next launch
/// after this one.
MSCCLPP_DEVICE_INLINE void netReturnResults(const NetDevice& net, int index, uint64_t epoch, int qp) {
  auto* done = reinterpret_cast<uint64_t*>(net.base + net.layout.combineDone);
  POLL_MAYBE_JAILBREAK((atomicLoad<uint64_t, scopeSystem>(done, memoryOrderAcquire) < epoch * net.rackSize),
                       NetSpinLimit);
  const auto* header =
      reinterpret_cast<const NetHeader*>(net.base + net.layout.recvMeta + size_t(index) * net.layout.metaBytes);
  // Read before returning the results: the source overwrites the message once it has them. Routing relayed it.
  const int nTokens = __ldcg(&header->nTokens);
  const int parity = int(epoch & 1);
  if (qp == 0) reinterpret_cast<int32_t*>(net.base + net.layout.accumTokens)[parity * net.nNet + index] = nTokens;
  const int at = net.indexAt(index);
  netPutChunks(net, index, qp, 0, net.layout.combineIn + size_t(at) * net.maxTokens * net.layout.outBytes,
               net.layout.accum + (size_t(parity) * net.nNet + index) * net.maxTokens * net.layout.outBytes, nTokens,
               net.layout.outBytes, net.layout.resultsArrived, at, true);
}

/// The network agent of the rail peer in the remote rack of network index `index`, run by one warp that is otherwise
/// idle while the GEMM runs (ep::Gateway::forward): as the source's row chunks arrive, in token order, it publishes to
/// every owner of the rack how many rows are readable, so their dispatch copies the rows of a chunk while later chunks
/// are still on the wire. It rearms the arrival counters for the next launch, whose rows the source sends only after
/// this launch's results came back. With `returnResults` (its warpgroup kept the entry register count), lane q then
/// returns the source's results on queue pair q as soon as the rack's owners finished them, while FC2 still runs.
MSCCLPP_DEVICE_INLINE void netAgent(const NetDevice& net, int index, uint64_t epoch, bool returnResults) {
  const int lane = threadIdx.x % 32;
  const int source = net.railPeer(index);
  // Routing relayed the routes, so they have arrived.
  const auto* header =
      reinterpret_cast<const NetHeader*>(net.base + net.layout.recvMeta + size_t(index) * net.layout.metaBytes);
  const int nTokens = __ldcg(&header->nTokens);
  const int firstQp = netFirstRowQp(net.qps);
  const int carriers = net.qps - firstQp;
  const int chunkTokens = netChunkTokens(net, nTokens, carriers);
  const int nChunks = (nTokens + chunkTokens - 1) / chunkTokens;
  const size_t sourceIndex = net.sourceIndex(source);
  int arrived = 0;
  do {
    if (lane == 0 && arrived < nChunks) {
      netWaitChunk(net, net.layout.rowsArrived, index, arrived, firstQp, carriers);
      // Publish every chunk that has arrived meanwhile at once.
      do ++arrived;
      while (arrived < nChunks && netChunkArrived(net, net.layout.rowsArrived, index, arrived, firstQp, carriers));
    }
    arrived = __shfl_sync(0xffffffff, arrived, 0);
    // Rearm before the last publication: results leave only after the owners copied every row.
    if (arrived == nChunks && lane < carriers) *netCounter(net, net.layout.rowsArrived, index, firstQp + lane) = 0;
    // Lane 0's acquire of the counters orders the rows before every lane's publication.
    __syncwarp();
    __threadfence_system();
    const uint64_t ready = epoch << 32 | uint64_t(min(nTokens, arrived * chunkTokens));
    for (int ownerLane = lane; ownerLane < net.rackSize; ownerLane += 32)
      atomicStore<uint64_t, scopeSystem>(
          reinterpret_cast<uint64_t*>(net.rackBase(ownerLane) + net.layout.rowsReady) + sourceIndex, ready,
          memoryOrderRelease);
  } while (arrived < nChunks);
  if (returnResults && lane < net.qps) netReturnResults(net, index, epoch, lane);
  __syncwarp();
}

/// Called by one lane before the final combine reads token `token` of this rank's `nTokens`: wait until every remote
/// rack's chunk holding the token's partial sum has arrived. Without tokens, token 0 waits for the empty chunk.
MSCCLPP_DEVICE_INLINE void netWaitResults(const NetDevice& net, int token, int nTokens) {
  const int chunk = token / netChunkTokens(net, nTokens, net.qps);
  for (int index = 0; index < net.nNet; ++index) netWaitChunk(net, net.layout.resultsArrived, index, chunk, 0, net.qps);
}

/// Remote rack `index`'s partial sum of this rank's token `token`.
MSCCLPP_DEVICE_INLINE const uint4* netCombineIn(const NetDevice& net, int index, int token) {
  return reinterpret_cast<const uint4*>(net.base + net.layout.combineIn +
                                        (size_t(index) * net.maxTokens + token) * net.layout.outBytes);
}

}  // namespace mscclpp::megamoe

#endif  // MSCCLPP_EXT_MEGAMOE_NET_CUH_
