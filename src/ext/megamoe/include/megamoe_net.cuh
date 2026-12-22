// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_NET_CUH_
#define MSCCLPP_EXT_MEGAMOE_NET_CUH_

#include <cuda_bf16.h>

#include <mscclpp/atomic_device.hpp>
#include <mscclpp/packet_device.hpp>
#include <mscclpp/poll_device.hpp>
#include <mscclpp/port_channel_device.hpp>

#include "hal/primitives.cuh"
#include "megamoe_net.hpp"

// Device side of the rail-aggregated inter-rack exchange described in megamoe_net.hpp. Nothing here depends on the
// routed GEMM specialization, so every helper takes explicit dimensions and buffers.
namespace mscclpp::megamoe {

constexpr int64_t NetSpinLimit = 1000000000;

// Optional per-rank timeline of the network path for profiling: build with -DMSCCLPP_MEGAMOE_NET_TRACE=N to print,
// every Nth launch, globaltimer stamps of these events relative to the earliest routing start. "First" events keep the
// minimum over the recording threads and the others the maximum.
#ifndef MSCCLPP_MEGAMOE_NET_TRACE
#define MSCCLPP_MEGAMOE_NET_TRACE 0
#endif
enum class NetTrace : int {
  Start,            // first: a CTA starts routing
  RoutesSent,       // source posted its routes
  RowsPosted,       // source posted its row chunks
  RoutesArrived,    // forwarder received the routes
  RoutingEnd,       // routing finished (grid barrier passed)
  RowsFirst,        // forwarder: first row chunk arrived (first)
  RowsLast,         // forwarder: last row chunk arrived
  NetRowWaitLast,   // owner: last dispatch wait for a network row returned
  Fc2ReportFirst,   // owner: first CTA passed the network FC2 tasks (first)
  Fc2ReportLast,    // owner: last CTA passed the network FC2 tasks
  CombineDoneSeen,  // forwarder: every owner of the rack reported
  ResultsPosted,    // forwarder: posted the result chunks
  EpilogueEnd,      // owner: last epilogue warp finished its tasks
  KernelEnd,        // last CTA finished the routed kernel
  CombineStart,     // first combine CTA started (first)
  ResultsFirst,     // source: first wait for a result chunk returned (first)
  ResultsLast,      // source: last wait for a result chunk returned
  CombineEnd,       // last combine CTA finished
  Count,
  Tokens = 30,  // token count of the launch in this parity slot
  Epoch = 31,   // current launch epoch, for the combine kernel
};
static_assert(int(NetTrace::Count) <= int(NetTrace::Tokens) && int(NetTrace::Epoch) < NetTraceSlots);

MSCCLPP_DEVICE_INLINE bool netTraceIsFirst(NetTrace event) {
  return event == NetTrace::Start || event == NetTrace::RowsFirst || event == NetTrace::Fc2ReportFirst ||
         event == NetTrace::CombineStart || event == NetTrace::ResultsFirst;
}

MSCCLPP_DEVICE_INLINE unsigned long long* netTraceSlots(const NetDevice& net, uint64_t epoch) {
  return reinterpret_cast<unsigned long long*>(net.base + net.layout.trace) + (epoch & 1) * NetTraceSlots;
}

MSCCLPP_DEVICE_INLINE uint64_t netTraceEpoch([[maybe_unused]] const NetDevice& net) {
#if MSCCLPP_MEGAMOE_NET_TRACE
  if (!net.nNet) return 0;
  return *reinterpret_cast<volatile uint64_t*>(net.base + net.layout.trace + int(NetTrace::Epoch) * sizeof(uint64_t));
#else
  return 0;
#endif
}

MSCCLPP_DEVICE_INLINE void netTrace([[maybe_unused]] const NetDevice& net, [[maybe_unused]] NetTrace event,
                                    [[maybe_unused]] uint64_t epoch) {
#if MSCCLPP_MEGAMOE_NET_TRACE
  if (!net.nNet) return;
  const uint64_t now = hal::readGlobalTimerNs();
  auto* slot = netTraceSlots(net, epoch) + int(event);
  if (netTraceIsFirst(event))
    atomicMin(slot, (unsigned long long)now);
  else
    atomicMax(slot, (unsigned long long)now);
#endif
}

// Called by one thread at the start of launch `epoch`: print the timeline of launch epoch - 1 every
// MSCCLPP_MEGAMOE_NET_TRACE launches, then rearm its slots for launch epoch + 1.
MSCCLPP_DEVICE_INLINE void netTraceBegin([[maybe_unused]] const NetDevice& net, [[maybe_unused]] uint64_t epoch,
                                         [[maybe_unused]] int rank, [[maybe_unused]] int nTokens) {
#if MSCCLPP_MEGAMOE_NET_TRACE
  if (!net.nNet) return;
  *reinterpret_cast<volatile uint64_t*>(net.base + net.layout.trace + int(NetTrace::Epoch) * sizeof(uint64_t)) = epoch;
  netTraceSlots(net, epoch)[int(NetTrace::Tokens)] = nTokens;
  auto* previous = netTraceSlots(net, epoch - 1);
  if (epoch > 4 && (epoch - 1) % MSCCLPP_MEGAMOE_NET_TRACE == 0) {
    const int previousTokens = int(previous[int(NetTrace::Tokens)]);
    const uint64_t t0 = previous[int(NetTrace::Start)];
    auto at = [&](NetTrace event) {
      const uint64_t t = previous[int(event)];
      return (t == 0 || t == ~0ull) ? -1.0 : double(int64_t(t - t0)) * 1e-3;
    };
    printf(
        "NETTRACE rank=%d epoch=%llu tokens=%d routesSent=%.1f rowsPosted=%.1f routesArrived=%.1f routingEnd=%.1f "
        "rowsFirst=%.1f rowsLast=%.1f netRowWaitLast=%.1f fc2ReportFirst=%.1f fc2ReportLast=%.1f combineDone=%.1f "
        "resultsPosted=%.1f epilogueEnd=%.1f kernelEnd=%.1f combineStart=%.1f resultsFirst=%.1f resultsLast=%.1f "
        "combineEnd=%.1f\n",
        rank, (unsigned long long)(epoch - 1), previousTokens, at(NetTrace::RoutesSent), at(NetTrace::RowsPosted),
        at(NetTrace::RoutesArrived), at(NetTrace::RoutingEnd), at(NetTrace::RowsFirst), at(NetTrace::RowsLast),
        at(NetTrace::NetRowWaitLast), at(NetTrace::Fc2ReportFirst), at(NetTrace::Fc2ReportLast),
        at(NetTrace::CombineDoneSeen), at(NetTrace::ResultsPosted), at(NetTrace::EpilogueEnd), at(NetTrace::KernelEnd),
        at(NetTrace::CombineStart), at(NetTrace::ResultsFirst), at(NetTrace::ResultsLast), at(NetTrace::CombineEnd));
  }
  for (int event = 0; event < int(NetTrace::Count); ++event)
    previous[event] = netTraceIsFirst(NetTrace(event)) ? ~0ull : 0ull;
#endif
}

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

/// Whether chunk `chunk` of a transfer over the `carriers` queue pairs from `firstQp` on has arrived
/// (ep::Gateway::poll).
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
  POLL_MAYBE_JAILBREAK(
      (atomicLoad<uint64_t, scopeSystem>(net.channel(0, index).semaphore_.inboundToken, memoryOrderAcquire) < epoch),
      NetSpinLimit);
}

// A message holds the header, every chunk's owner counts, every chunk's total, then a slot of RouteChunk entries per
// chunk, so CTAs build and relay chunks independently.
MSCCLPP_DEVICE_INLINE size_t netEntriesOffset(int nChunks, int rackSize) {
  return sizeof(NetHeader) + (size_t(nChunks) * (rackSize + 1) * sizeof(int32_t) + 15) / 16 * 16;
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

/// Post this rank's built message for the remote rack of network index `index` to the rail peer there and signal
/// (Routes); with a single queue pair, then put every token row (Rows). Called by one thread once every chunk is built.
MSCCLPP_DEVICE_INLINE void netPostRoutes(const NetDevice& net, int index, int nTokens, int nChunks, int chunkSlots) {
  uint8_t* message = net.base + net.layout.sendMeta + size_t(index) * net.layout.metaBytes;
  *reinterpret_cast<NetHeader*>(message) = NetHeader{nTokens, 0, nChunks, 0};
  const int at = net.indexAt(index);
  // The previous launch's results from this rack were combined before this launch; the forwarder returns this
  // launch's results only after it received these routes.
  for (int qp = 0; qp < net.qps; ++qp) *netCounter(net, net.layout.resultsArrived, index, qp) = 0;
  // The NIC reads the message written by every building CTA, which each fenced before counting its chunk.
  __threadfence_system();
  NetChannel channel = net.channel(0, index);
  netPutWithSignal(channel, net.layout.recvMeta + size_t(at) * net.layout.metaBytes,
                   net.layout.sendMeta + size_t(index) * net.layout.metaBytes,
                   netEntriesOffset(nChunks, net.rackSize) + size_t(nChunks) * chunkSlots * sizeof(NetEntry), 0);
  // With a single queue pair, the rows follow the routes on it.
  if (!netFirstRowQp(net.qps))
    netPutChunks(net, index, 0, 0, net.layout.recvRows + size_t(at) * net.maxTokens * net.layout.rowBytes,
                 net.layout.sendRows, nTokens, net.layout.rowBytes, net.layout.rowsArrived, at);
}

/// Called by every thread of a CTA of Threads == RouteChunk threads at the start of routing: build chunk `chunk` of
/// this rank's message for the remote rack of network index `index`: the chunk's routes owned in that rack, each with
/// its position among the chunk's routes of the same owner, and the per-owner counts. The CTA building the last chunk
/// posts the message (netPostRoutes); without routes, the caller posts it directly. `scratch` is shared memory of at
/// least rackSize + Threads / 32 + 1 ints.
template <int Threads>
MSCCLPP_DEVICE_INLINE void netBuildRoutesChunk(const NetDevice& net, int index, const NetSource& a, int chunk,
                                               int* scratch) {
  const int rackSize = net.rackSize;
  const int remoteRack = net.rackOfIndex(index);
  const int lane = threadIdx.x % 32;
  int* ownerCounts = scratch;
  int* sums = scratch + rackSize;
  int* last = sums + Threads / 32;
  uint8_t* message = net.base + net.layout.sendMeta + size_t(index) * net.layout.metaBytes;
  const int nRoutes = a.nTokens * a.topK;
  const int nChunks = (nRoutes + Threads - 1) / Threads;
  auto* counts = reinterpret_cast<int32_t*>(message + sizeof(NetHeader));
  auto* entries = reinterpret_cast<NetEntry*>(message + netEntriesOffset(nChunks, rackSize)) + size_t(chunk) * Threads;
  for (int i = threadIdx.x; i < rackSize; i += Threads) ownerCounts[i] = 0;
  __syncthreads();
  const int route = chunk * Threads + threadIdx.x;
  const int id = route < nRoutes ? a.ids[route] : -1;
  const int owner = id >= 0 ? id / a.localExperts : -1;
  const int ownerLane = owner >= 0 && owner / rackSize == remoteRack ? owner % rackSize : -1;
  const int position = netReserveGroup(ownerCounts, ownerLane, lane);
  int total;
  const int entry = netBlockExclusiveScan<Threads>(ownerLane >= 0, total, sums);
  if (ownerLane >= 0)
    entries[entry] =
        NetEntry{route, uint16_t(id - owner * a.localExperts), uint16_t(position), a.weights[route], ownerLane};
  for (int i = threadIdx.x; i < rackSize; i += Threads) counts[chunk * rackSize + i] = ownerCounts[i];
  if (threadIdx.x == 0) counts[nChunks * rackSize + chunk] = total;
  __syncthreads();
  if (threadIdx.x == 0) {
    // Publish this chunk to the NIC and to the CTA that posts the message.
    __threadfence_system();
    auto* built = reinterpret_cast<uint32_t*>(net.base + net.layout.routesBuilt) + index;
    *last = atomicFetchAdd<uint32_t, scopeDevice>(built, 1u, memoryOrderAcqRel) == uint32_t(nChunks - 1);
    if (*last) {
      // Every builder of this launch has counted; the next launch's builders start after this kernel.
      atomicStore<uint32_t, scopeDevice>(built, 0u, memoryOrderRelaxed);
      netPostRoutes(net, index, a.nTokens, nChunks, Threads);
    }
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

/// Called by every thread of `nSlots` CTAs, of slots 0 to nSlots - 1, per remote rack: wait for the routes of the rail
/// peer in the remote rack of network index `index` and republish chunks slot, slot + nSlots, ... over NVLink to every
/// owner of this rack as the current-epoch chunk headers and route packets the source would have written itself, plus
/// the weight of each route; slot 0 also republishes the LL8 token count. The rows travel beside the routes; dispatch
/// waits for them per chunk.
template <int RouteChunk>
MSCCLPP_DEVICE_INLINE void netRelaySource(const NetDevice& net, const NetRouting& r, int index, int slot, int nSlots,
                                          uint64_t epoch) {
  const int source = net.railPeer(index);
  const int rackSize = net.rackSize;
  if (threadIdx.x == 0) {
    netWaitRoutes(net, index, epoch);
    netTrace(net, NetTrace::RoutesArrived, epoch);
  }
  __syncthreads();
  const uint8_t* message = net.base + net.layout.recvMeta + size_t(index) * net.layout.metaBytes;
  const auto* header = reinterpret_cast<const NetHeader*>(message);
  const int nTokens = __ldcg(&header->nTokens);
  const int nChunks = __ldcg(&header->nChunks);
  const auto* counts = reinterpret_cast<const int32_t*>(header + 1);
  const auto* entries = reinterpret_cast<const int4*>(message + netEntriesOffset(nChunks, rackSize));
  if (r.tokenCount && slot == 0) {
    for (int lane = threadIdx.x; lane < rackSize; lane += blockDim.x)
      netPeerPackets(r, net.rackBegin + lane, r.tokenCount)[source].write(uint32_t(nTokens), uint32_t(epoch));
  }
  const size_t weightBase = size_t(net.sourceIndex(source)) * r.routesPerRank;
  for (int chunk = slot; chunk < nChunks; chunk += nSlots) {
    const int nEntries = __ldcg(counts + nChunks * rackSize + chunk);
    for (int entry = threadIdx.x; entry < nEntries; entry += blockDim.x) {
      const int4 raw = __ldcg(entries + size_t(chunk) * RouteChunk + entry);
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
    for (int ownerLane = threadIdx.x; ownerLane < rackSize; ownerLane += blockDim.x)
      netPeerPackets(r, net.rackBegin + ownerLane, r.headers)[size_t(source) * r.chunksPerRank + chunk].write(
          uint32_t(__ldcg(counts + chunk * rackSize + ownerLane)), uint32_t(epoch));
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
  // Make generic stores visible to async-proxy reductions before the routing grid barrier.
  hal::fenceAsyncProxyGlobal();
}

/// Dispatch of a network source's route: wait until its forwarder has published that the chunk holding row `token` of
/// this launch arrived.
MSCCLPP_DEVICE_INLINE void netWaitRows(const NetDevice& net, int source, int token, uint64_t epoch) {
  auto* ready = reinterpret_cast<uint64_t*>(net.base + net.layout.rowsReady) + net.sourceIndex(source);
  auto arrived = [&] {
    const uint64_t value = atomicLoad<uint64_t, scopeSystem>(ready, memoryOrderAcquire);
    return uint32_t(value >> 32) == uint32_t(epoch) && uint32_t(value) > uint32_t(token);
  };
  POLL_MAYBE_JAILBREAK(!arrived(), NetSpinLimit);
  netTrace(net, NetTrace::NetRowWaitLast, epoch);
  // Bulk copies read the rows through the async proxy.
  hal::fenceAsyncProxyGlobal();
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
    hal::fenceAsyncProxyGlobal();
    __threadfence_system();
    auto* done = reinterpret_cast<uint32_t*>(net.base + net.layout.epilogueDone);
    last = atomicFetchAdd<uint32_t, scopeDevice>(done, 1u, memoryOrderAcqRel) == gridDim.x - 1;
    if (last) {
      atomicStore<uint32_t, scopeDevice>(done, 0u, memoryOrderRelaxed);
      __threadfence_system();
    }
  }
  if (!__shfl_sync(0xffffffff, last, 0)) return;
  __syncwarp();
  // Lane 0's fence orders every CTA's reductions, which it acquired through the counter, before these increments.
  for (int peerLane = lane; peerLane < net.rackSize; peerLane += 32)
    atomicFetchAdd<uint64_t, scopeSystem>(reinterpret_cast<uint64_t*>(net.rackBase(peerLane) + net.layout.combineDone),
                                          uint64_t(1), memoryOrderRelease);
}

/// Called by a full warp of the CTA serving the rail peer of remote rack `index`, at a register
/// count that fits GPUNetIO posting: once every owner of the rack has drained its FC2 reductions of the source's routes
/// (netEpilogueDone), return the source's rack partials in chunks on `qp`. Each queue pair has its own thread and
/// BlueFlame slot, so their doorbells overlap. An empty source still gets one chunk: it orders the source's next launch
/// after this one.
MSCCLPP_DEVICE_INLINE void netReturnResults(const NetDevice& net, int index, uint64_t epoch) {
  const int qp = threadIdx.x % 32;
  auto* done = reinterpret_cast<uint64_t*>(net.base + net.layout.combineDone);
  POLL_MAYBE_JAILBREAK((atomicLoad<uint64_t, scopeSystem>(done, memoryOrderAcquire) < epoch * net.rackSize),
                       NetSpinLimit);
  netTrace(net, NetTrace::CombineDoneSeen, epoch);
  const auto* header =
      reinterpret_cast<const NetHeader*>(net.base + net.layout.recvMeta + size_t(index) * net.layout.metaBytes);
  // Latch once before any QP sends: even lanes with no chunks must not read a subsequent launch's header.
  const int nTokens = __shfl_sync(0xffffffff, qp == 0 ? __ldcg(&header->nTokens) : 0, 0);
  if (qp >= net.qps) return;
  const int parity = int(epoch & 1);
  if (qp == 0) reinterpret_cast<int32_t*>(net.base + net.layout.accumTokens)[parity * net.nNet + index] = nTokens;
  const int at = net.indexAt(index);
  netPutChunks(net, index, qp, 0, net.layout.combineIn + size_t(at) * net.maxTokens * net.layout.outBytes,
               net.layout.accum + (size_t(parity) * net.nNet + index) * net.maxTokens * net.layout.outBytes, nTokens,
               net.layout.outBytes, net.layout.resultsArrived, at, true);
  netTrace(net, NetTrace::ResultsPosted, epoch);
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
      netTrace(net, NetTrace::RowsFirst, epoch);
      if (arrived == nChunks) netTrace(net, NetTrace::RowsLast, epoch);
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
  __syncwarp();
  if (returnResults) netReturnResults(net, index, epoch);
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
