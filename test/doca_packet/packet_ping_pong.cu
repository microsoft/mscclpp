// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <mpi.h>

#include <charconv>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

#if defined(MSCCLPP_SEQUENCE_PING_PONG)
#include "../full_ping_pong.cuh"
#if defined(MSCCLPP_IMMEDIATE_PING_PONG)
#include "immediate_channel.cuh"
#else
#include "sequence_channel.cuh"
#endif
#else
#include "../packet_ping_pong.cuh"
#include "packet_channel.cuh"
#endif

namespace {

using namespace mscclpp::test;

struct Options {
  std::string nic = "mlx5_2";
  int port = 1;
  int gid = 3;
  int gpu = 0;
  int threads = 1024;
#if defined(MSCCLPP_SEQUENCE_PING_PONG)
  int iterations = 1000;
  int warmup = 1000;
#else
  int iterations = 1000000;
  int warmup = 1000000;
#endif
  bool blueFlame = true;
#if defined(MSCCLPP_IMMEDIATE_PING_PONG)
  bool nativeVisibility = false;
#endif
  bool correctness = false;
  bool help = false;
};

Options parse(int argc, char** argv) {
  Options result;
  for (int i = 1; i < argc; ++i) {
    const std::string argument = argv[i];
    if (argument == "--help") {
      result.help = true;
    } else if (argument == "--correctness") {
      result.correctness = true;
    } else {
      if (++i == argc) throw std::invalid_argument("Missing value for " + argument);
      const std::string value = argv[i];
      if (argument == "--nic") {
        result.nic = value;
#if defined(MSCCLPP_IMMEDIATE_PING_PONG)
      } else if (argument == "--visibility") {
        if (value != "dump" && value != "native") throw std::invalid_argument("--visibility must be dump or native");
        result.nativeVisibility = value == "native";
#endif
      } else if (argument == "--bf") {
        if (value != "on" && value != "off") throw std::invalid_argument("--bf must be on or off");
        result.blueFlame = value == "on";
      } else {
        int number = 0;
        const auto parsed = std::from_chars(value.data(), value.data() + value.size(), number);
        if (parsed.ec != std::errc() || parsed.ptr != value.data() + value.size()) {
          throw std::invalid_argument("Invalid integer for " + argument);
        }
        if (argument == "--port")
          result.port = number;
        else if (argument == "--gid")
          result.gid = number;
        else if (argument == "--gpu")
          result.gpu = number;
        else if (argument == "--threads")
          result.threads = number;
        else if (argument == "--iterations")
          result.iterations = number;
        else if (argument == "--warmup")
          result.warmup = number;
        else
          throw std::invalid_argument("Unknown argument " + argument);
      }
    }
  }
  if (result.nic.empty() || result.port < 1 || result.port > 255 || result.gid < 0 || result.gid > 255 ||
      result.gpu < 0 || result.threads < 32 || result.threads > 1024 || result.threads % 32 || result.iterations < 2 ||
      result.iterations % 2 || result.warmup < 0 || result.warmup % 2) {
    throw std::invalid_argument(
        "Invalid options: use even iteration counts and a warp-aligned block of 32-1024 threads");
  }
#if defined(MSCCLPP_SEQUENCE_PING_PONG)
  if (result.iterations > 1000000000 || result.warmup > 1000000000) {
    throw std::invalid_argument("Full ping-pong counts must not exceed 1000000000");
  }
#endif
  return result;
}

void checkMpi(int status, const char* operation) {
  if (status != MPI_SUCCESS) {
    char message[MPI_MAX_ERROR_STRING]{};
    int length = 0;
    MPI_Error_string(status, message, &length);
    throw std::runtime_error(std::string(operation) + ": " + std::string(message, length));
  }
}

void checkKernel(cudaError_t status, const char* operation, int rank) {
  if (status != cudaSuccess) {
    std::cerr << "DOCA packet rank " << rank << ": " << operation << ": " << cudaGetErrorString(status) << std::endl;
    MPI_Abort(MPI_COMM_WORLD, 1);
    std::terminate();
  }
}

#if !defined(MSCCLPP_SEQUENCE_PING_PONG)
__device__ mscclpp::DeviceSyncer syncer;
#endif

#if defined(MSCCLPP_SEQUENCE_PING_PONG)
#if defined(MSCCLPP_IMMEDIATE_PING_PONG)
__global__ void immediateSetup(PacketHandle handle, bool initialize) {
  ImmediateChannel channel{{handle, nullptr}, {}, nullptr, 0, false};
  if (initialize)
    channel.initializeReceives();
  else
    channel.publishReceives();
}

__global__ void fullPingPongKernel(PacketHandle handle, PacketHandle consistency, int* buffer, size_t tokenOffset,
                                   uint64_t* counters, bool nativeVisibility, int rank, int elements, int iterations,
                                   int* result) {
  __shared__ __align__(16) doca_gpu_dev_verbs_wqe sharedWqe;
  ImmediateChannel channel{{handle, &sharedWqe}, {consistency, nullptr}, counters, tokenOffset, nativeVisibility};
  fullPingPong(channel, buffer, rank, elements, iterations, result);
}
#else
__global__ void fullPingPongKernel(PacketHandle handle, int* buffer, size_t tokenOffset, uint64_t* counters, int rank,
                                   int elements, int iterations, int* result) {
  __shared__ __align__(16) doca_gpu_dev_verbs_wqe sharedWqe;
  SequenceChannel channel{
      {handle, &sharedWqe}, tokenOffset, counters, reinterpret_cast<uint64_t*>(handle.source + tokenOffset + 16)};
  fullPingPong(channel, buffer, rank, elements, iterations, result);
}
#endif
#else
template <bool Correctness>
__global__ void pingPong(PacketHandle handle, int* buffer, mscclpp::LLPacket* send, mscclpp::LLPacket* receive,
                         int rank, int elements, int iterations, int* result) {
  __shared__ __align__(16) doca_gpu_dev_verbs_wqe sharedWqe;
  PacketChannel channel{handle, &sharedWqe};
  packetPingPong<Correctness, true>(channel, syncer, buffer, send, receive, rank, elements, iterations, result);
}
#endif

__global__ void drain(PacketHandle handle) {
  PacketChannel channel{handle, nullptr};
  channel.flush();
}

void verifyProgress(const doca_gpu_dev_verbs_qp& before, const doca_gpu_dev_verbs_qp& after, uint64_t expected,
                    uint64_t receives = 0) {
  if (after.sq_rsvd_index - before.sq_rsvd_index != expected ||
      after.sq_ready_index - before.sq_ready_index != expected || after.sq_wqe_pi - before.sq_wqe_pi != expected ||
      after.cq_sq.cqe_ci != after.sq_rsvd_index || after.rq_rsvd_index != before.rq_rsvd_index ||
      after.rq_ready_index != before.rq_ready_index || (!receives && after.rq_wqe_pi != before.rq_wqe_pi) ||
      after.cq_rq.cqe_ci - before.cq_rq.cqe_ci != receives || after.last_get_wqe_idx != before.last_get_wqe_idx ||
      after.last_dump_wqe_idx != before.last_dump_wqe_idx) {
    throw std::runtime_error("QP progress mismatch: unexpected SQ/RQ/GET/DUMP progress");
  }
}

void runCase(const Options& options, int rank, int elements) {
  const size_t payloadBytes = elements * sizeof(int);
#if defined(MSCCLPP_SEQUENCE_PING_PONG)
  const size_t tokenOffset = (payloadBytes + 15) / 16 * 16;
  const size_t regionBytes = tokenOffset + 32;
  const size_t wireBytes = payloadBytes
#if !defined(MSCCLPP_IMMEDIATE_PING_PONG)
                           + sizeof(uint64_t)
#endif
      ;
  auto buffer = allocatePacketBuffer(regionBytes);
  auto result = allocatePacketBuffer(sizeof(int));
  auto counters = allocatePacketBuffer(2 * sizeof(uint64_t));
  PacketFactory factory(options.nic, options.port, options.gid, buffer, buffer, regionBytes, options.blueFlame, false);
#else
  const size_t wireBytes = payloadBytes * 2;
  auto buffer = allocatePacketBuffer(payloadBytes);
  auto send = allocatePacketBuffer(wireBytes);
  auto receive = allocatePacketBuffer(wireBytes);
  auto result = allocatePacketBuffer(sizeof(int));
  PacketFactory factory(options.nic, options.port, options.gid, send, receive, wireBytes, options.blueFlame);
#endif
  auto local = factory.peer();
  PacketPeer remote{};
  checkMpi(MPI_Sendrecv(&local, sizeof(local), MPI_BYTE, 1 - rank, 0, &remote, sizeof(remote), MPI_BYTE, 1 - rank, 0,
                        MPI_COMM_WORLD, MPI_STATUS_IGNORE),
           "MPI_Sendrecv(peer)");
  const auto handle = factory.connect(remote);
#if defined(MSCCLPP_IMMEDIATE_PING_PONG)
  PacketFactory consistencyFactory(options.nic, options.port, options.gid, buffer, buffer, regionBytes, false, false);
  const auto consistency = consistencyFactory.connect(consistencyFactory.peer());
  doca_gpu_dev_verbs_qp consistencyBefore{};
  checkCuda(cudaMemcpy(&consistencyBefore, consistency.qp, sizeof(consistencyBefore), cudaMemcpyDeviceToHost),
            "snapshot initial consistency QP");
  immediateSetup<<<1, 1>>>(handle, true);
  checkKernel(cudaGetLastError(), "initialize immediate receive queue", rank);
  checkKernel(cudaDeviceSynchronize(), "complete immediate receive setup", rank);
  checkMpi(MPI_Barrier(MPI_COMM_WORLD), "immediate receive queues ready");
#endif
  doca_gpu_dev_verbs_qp before{};
  checkCuda(cudaMemcpy(&before, handle.qp, sizeof(before), cudaMemcpyDeviceToHost), "snapshot initial QP");
  const int iterations =
#if defined(MSCCLPP_SEQUENCE_PING_PONG)
      options.iterations;
#else
      options.correctness ? 1000 : options.iterations;
#endif
  const int warmup = options.correctness ? 0 : options.warmup;
  auto launch = [&](int count) {
    if (!count) return;
#if defined(MSCCLPP_SEQUENCE_PING_PONG)
#if defined(MSCCLPP_IMMEDIATE_PING_PONG)
    fullPingPongKernel<<<1, options.threads>>>(handle, consistency, static_cast<int*>(buffer.get()), tokenOffset,
                                               static_cast<uint64_t*>(counters.get()), options.nativeVisibility, rank,
                                               elements, count, static_cast<int*>(result.get()));
#else
    fullPingPongKernel<<<1, options.threads>>>(handle, static_cast<int*>(buffer.get()), tokenOffset,
                                               static_cast<uint64_t*>(counters.get()), rank, elements, count,
                                               static_cast<int*>(result.get()));
#endif
#else
    if (options.correctness) {
      pingPong<true><<<1, options.threads>>>(
          handle, static_cast<int*>(buffer.get()), static_cast<mscclpp::LLPacket*>(send.get()),
          static_cast<mscclpp::LLPacket*>(receive.get()), rank, elements, count, static_cast<int*>(result.get()));
    } else {
      pingPong<false><<<1, options.threads>>>(
          handle, static_cast<int*>(buffer.get()), static_cast<mscclpp::LLPacket*>(send.get()),
          static_cast<mscclpp::LLPacket*>(receive.get()), rank, elements, count, static_cast<int*>(result.get()));
    }
#endif
    checkKernel(cudaGetLastError(), "launch packet ping-pong", rank);
    checkKernel(cudaDeviceSynchronize(), "complete packet ping-pong", rank);
#if defined(MSCCLPP_SEQUENCE_PING_PONG)
    int failed = 0;
    checkCuda(cudaMemcpy(&failed, result.get(), sizeof(failed), cudaMemcpyDeviceToHost), "payload visibility result");
    if (failed) {
      std::cerr << "DOCA sequence rank " << rank << ": payload was stale after observing its signal" << std::endl;
      MPI_Abort(MPI_COMM_WORLD, 1);
      std::terminate();
    }
#endif
  };
  auto finish = [&]() {
    // The final sender must drain before rendezvous: its peer may still be waiting for the last packet.
    drain<<<1, 1>>>(handle);
    checkKernel(cudaGetLastError(), "launch packet drain", rank);
    checkKernel(cudaDeviceSynchronize(), "complete packet drain", rank);
#if defined(MSCCLPP_IMMEDIATE_PING_PONG)
    immediateSetup<<<1, 1>>>(handle, false);
    checkKernel(cudaGetLastError(), "publish final immediate receive credits", rank);
    checkKernel(cudaDeviceSynchronize(), "complete immediate receive publication", rank);
#endif
    checkMpi(MPI_Barrier(MPI_COMM_WORLD), "packet drain complete");
  };
  launch(warmup);
  if (warmup) {
    finish();
#if !defined(MSCCLPP_SEQUENCE_PING_PONG)
    checkCuda(cudaMemset(receive.get(), 0, wireBytes), "reset packet flags");
#endif
  }
  checkMpi(MPI_Barrier(MPI_COMM_WORLD), "packet measurement rendezvous");
  const double start = MPI_Wtime();
  launch(iterations);
  const double elapsed = MPI_Wtime() - start;
  finish();
  double maximum = 0;
  checkMpi(MPI_Allreduce(&elapsed, &maximum, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD), "maximum-rank elapsed time");
  int failed = 0;
  checkCuda(cudaMemcpy(&failed, result.get(), sizeof(failed), cudaMemcpyDeviceToHost), "packet correctness result");
  if (failed) throw std::runtime_error("Packet payload correctness failed");
  doca_gpu_dev_verbs_qp after{};
  checkCuda(cudaMemcpy(&after, handle.qp, sizeof(after), cudaMemcpyDeviceToHost), "snapshot completed QP");
#if defined(MSCCLPP_SEQUENCE_PING_PONG)
  const uint64_t sends = static_cast<uint64_t>(warmup) + iterations - (rank == 1 ? 1 + (warmup != 0) : 0);
  uint64_t tokens[2]{};
  checkCuda(cudaMemcpy(tokens, counters.get(), sizeof(tokens), cudaMemcpyDeviceToHost), "signal counters");
  const uint64_t expectedInbound = static_cast<uint64_t>(warmup) + iterations - (rank == 0 ? 1 + (warmup != 0) : 0);
  if (tokens[0] != expectedInbound || tokens[1] != sends) throw std::runtime_error("Signal count mismatch");
#if defined(MSCCLPP_IMMEDIATE_PING_PONG)
  verifyProgress(before, after, sends, expectedInbound);
  doca_gpu_dev_verbs_qp consistencyAfter{};
  checkCuda(cudaMemcpy(&consistencyAfter, consistency.qp, sizeof(consistencyAfter), cudaMemcpyDeviceToHost),
            "snapshot consistency QP");
  const uint64_t expectedDumps = options.nativeVisibility ? 0 : expectedInbound;
  if (consistencyAfter.sq_rsvd_index != expectedDumps || consistencyAfter.sq_ready_index != expectedDumps ||
      consistencyAfter.sq_wqe_pi != expectedDumps || consistencyAfter.cq_sq.cqe_ci != expectedDumps ||
      consistencyAfter.cq_rq.cqe_ci != consistencyBefore.cq_rq.cqe_ci ||
      consistencyAfter.last_get_wqe_idx != consistencyBefore.last_get_wqe_idx) {
    throw std::runtime_error("Immediate consistency QP count mismatch: expected=" + std::to_string(expectedDumps) +
                             " reserved=" + std::to_string(consistencyAfter.sq_rsvd_index) +
                             " ready=" + std::to_string(consistencyAfter.sq_ready_index) +
                             " producer=" + std::to_string(consistencyAfter.sq_wqe_pi) +
                             " completed=" + std::to_string(consistencyAfter.cq_sq.cqe_ci));
  }
  uint32_t cqDbr = 0;
  uint32_t rqDbr = 0;
  checkCuda(cudaMemcpy(&cqDbr, after.cq_rq.dbrec, sizeof(cqDbr), cudaMemcpyDeviceToHost), "receive CQ doorbell");
  checkCuda(cudaMemcpy(&rqDbr, after.rq_dbrec, sizeof(rqDbr), cudaMemcpyDeviceToHost), "receive QP doorbell");
  if (__builtin_bswap32(cqDbr) != (expectedInbound & DOCA_GPUNETIO_VERBS_CQE_CI_MASK) ||
      __builtin_bswap32(rqDbr) != static_cast<uint16_t>(expectedInbound + after.rq_wqe_num)) {
    throw std::runtime_error("Immediate receive credits were not fully published");
  }
#else
  verifyProgress(before, after, 2 * sends);
#endif
#else
  const uint64_t sends = (static_cast<uint64_t>(warmup) + iterations) / 2;
  verifyProgress(before, after, sends);
#endif
  checkMpi(MPI_Barrier(MPI_COMM_WORLD), "packet verification complete");
  if (rank == 0) {
    std::cout << "PASS payload_bytes=" << payloadBytes
#if defined(MSCCLPP_SEQUENCE_PING_PONG)
              << " rdma_data_bytes_per_send=" << wireBytes
#else
              << " wire_bytes=" << wireBytes
#endif
              << " threads=" << options.threads << " bf=" << (options.blueFlame ? "on" : "off")
              << " iterations=" << iterations << " warmup=" << warmup;
#if defined(MSCCLPP_SEQUENCE_PING_PONG)
    std::cout << " rank0_sends_including_warmup=" << sends << " rank1_sends_including_warmup=" << tokens[0]
#if defined(MSCCLPP_IMMEDIATE_PING_PONG)
              << " protocol=payload_write_with_immediate visibility=" << (options.nativeVisibility ? "native" : "dump")
              << " relaxed_ordering=no writes_per_send=1 receiver_dumps_per_receive="
              << (options.nativeVisibility ? 0 : 1)
              << " receive_publication_batch=16 flush=local_completion payload_validation=yes";
#else
              << " protocol=write_then_sequence_write relaxed_ordering=no writes_per_send=2"
                 " payload_completion_before_signal=yes flush_every_iteration=yes payload_validation=yes send_only=yes";
#endif
#else
    std::cout << " sends_per_rank=" << sends << " send_only=yes";
#endif
    if (!options.correctness) {
      const double latency = maximum * 1e6 / iterations;
#if defined(MSCCLPP_SEQUENCE_PING_PONG)
      std::cout << std::fixed << std::setprecision(6) << " us_per_ping_pong_iteration=" << latency
                << " us_per_actual_one_way_transfer=" << maximum * 1e6 / (2.0 * iterations - 1);
#else
      std::cout << std::fixed << std::setprecision(6) << " us_per_alternating_transfer=" << latency
                << " approximate_rtt_us=" << 2 * latency;
#endif
    }
    std::cout << std::endl;
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
    std::cerr << "MPI_Init failed\n";
    return 1;
  }
  int rank = 0;
  try {
    checkMpi(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN), "MPI_Comm_set_errhandler");
    checkMpi(MPI_Comm_rank(MPI_COMM_WORLD, &rank), "MPI_Comm_rank");
    const auto options = parse(argc, argv);
    if (options.help) {
      if (rank == 0) {
#if defined(MSCCLPP_SEQUENCE_PING_PONG)
#if defined(MSCCLPP_IMMEDIATE_PING_PONG)
        std::cout
            << "doca_immediate_ping_pong [--correctness] [--nic mlx5_2] [--port 1] [--gid 3] [--gpu 0]\n"
               "  [--threads 1024] [--bf on|off] [--visibility dump|native] [--iterations 1000] [--warmup 1000]\n"
               "Same full ping-pong loop: one payload WRITE-with-Immediate per send; no RDMA atomics.\n"
               "Default dump establishes receive DMA visibility; native is explicit hardware/mapping qualification.\n"
               "Correctness: 4 B, 4 KiB, 4 MiB, 16 MiB; validates payload immediately after signal.\n"
               "Flush is local send completion, not peer software acknowledgment; final credits drain outside timing.\n"
               "Maximum-rank host time/iteration; approximately full RTT, with 2*N-1 one-way transfers.\n";
#else
        std::cout << "doca_ping_pong [--correctness] [--nic mlx5_2] [--port 1] [--gid 3] [--gpu 0]\n"
                     "  [--threads 1024] [--bf on|off] [--iterations 1000] [--warmup 1000]\n"
                     "Two MPI ranks; direct RCX, strict Data Direct, raw WRITE then 8-byte sequence WRITE.\n"
                     "Correctness: 4 B, 4 KiB, 4 MiB, 16 MiB; validates payload immediately after signal.\n"
                     "Latency: 4 B payload; payload WRITE/completion then sequence WRITE/completion per send.\n"
                     "Flush every iteration; no RDMA atomics.\n"
                     "Maximum-rank host time/iteration; 2*N-1 one-way transfers per N ping-pong iterations.\n";
#endif
#else
        std::cout
            << "doca_packet_ping_pong [--correctness] [--nic mlx5_2] [--port 1] [--gid 3] [--gpu 0]\n"
               "  [--threads 1024] [--bf on|off] [--iterations 1000000] [--warmup 1000000]\n"
               "Requires two MPI ranks, one per node, CUDA >=12.8, SM90+, SDK 3.2 and RCX/Data Direct.\n"
               "Correctness: 1000 transfers at 8 B, 4 KiB, 4 MiB and 16 MiB payload sizes.\n"
               "Latency: 8 B payload, 16 B LL16 wire packet; maximum-rank host timing per alternating transfer.\n";
#endif
      }
    } else {
      int world = 0;
      checkMpi(MPI_Comm_size(MPI_COMM_WORLD, &world), "MPI_Comm_size");
      if (world != 2) throw std::invalid_argument("Exactly two MPI ranks are required");
      checkCuda(cudaSetDevice(options.gpu), "cudaSetDevice");
      cudaDeviceProp properties{};
      checkCuda(cudaGetDeviceProperties(&properties, options.gpu), "cudaGetDeviceProperties");
      if (properties.major < 9 || properties.maxThreadsPerBlock < options.threads) {
        throw std::runtime_error("The packet test requires SM90+ and a supported block size");
      }
      if (options.correctness) {
        for (const int elements : {
#if defined(MSCCLPP_SEQUENCE_PING_PONG)
                 1,
#else
                 2,
#endif
                 1024, 1024 * 1024, 4 * 1024 * 1024})
          runCase(options, rank, elements);
      } else {
#if defined(MSCCLPP_SEQUENCE_PING_PONG)
        runCase(options, rank, 1);
#else
        runCase(options, rank, 2);
#endif
      }
    }
    checkMpi(MPI_Finalize(), "MPI_Finalize");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "DOCA packet rank " << rank << ": " << error.what() << std::endl;
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
}
