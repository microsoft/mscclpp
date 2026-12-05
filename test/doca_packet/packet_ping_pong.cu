// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <mpi.h>

#include <charconv>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

#include "../packet_ping_pong.cuh"
#include "packet_channel.cuh"

namespace {

using namespace mscclpp::test;

struct Options {
  std::string nic = "mlx5_2";
  int port = 1;
  int gid = 3;
  int gpu = 0;
  int threads = 1024;
  int iterations = 1000000;
  int warmup = 1000000;
  bool blueFlame = true;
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

__device__ mscclpp::DeviceSyncer syncer;

template <bool Correctness>
__global__ void pingPong(PacketHandle handle, int* buffer, mscclpp::LLPacket* send, mscclpp::LLPacket* receive,
                         int rank, int elements, int iterations, int* result) {
  __shared__ __align__(16) doca_gpu_dev_verbs_wqe sharedWqe;
  PacketChannel channel{handle, &sharedWqe};
  packetPingPong<Correctness, true>(channel, syncer, buffer, send, receive, rank, elements, iterations, result);
}

__global__ void drain(PacketHandle handle) {
  PacketChannel channel{handle, nullptr};
  channel.flush();
}

void verifyProgress(const doca_gpu_dev_verbs_qp& before, const doca_gpu_dev_verbs_qp& after, uint64_t expected) {
  if (after.sq_rsvd_index - before.sq_rsvd_index != expected ||
      after.sq_ready_index - before.sq_ready_index != expected || after.sq_wqe_pi - before.sq_wqe_pi != expected ||
      after.cq_sq.cqe_ci != after.sq_rsvd_index || after.rq_rsvd_index != before.rq_rsvd_index ||
      after.rq_ready_index != before.rq_ready_index || after.rq_wqe_pi != before.rq_wqe_pi ||
      after.cq_rq.cqe_ci != before.cq_rq.cqe_ci || after.last_get_wqe_idx != before.last_get_wqe_idx ||
      after.last_dump_wqe_idx != before.last_dump_wqe_idx) {
    throw std::runtime_error("Packet progress mismatch: expected send-only completion and no RQ/GET/DUMP progress");
  }
}

void runCase(const Options& options, int rank, int elements) {
  const size_t payloadBytes = elements * sizeof(int);
  const size_t wireBytes = payloadBytes * 2;
  auto buffer = allocatePacketBuffer(payloadBytes);
  auto send = allocatePacketBuffer(wireBytes);
  auto receive = allocatePacketBuffer(wireBytes);
  auto result = allocatePacketBuffer(sizeof(int));
  PacketFactory factory(options.nic, options.port, options.gid, send, receive, wireBytes, options.blueFlame);
  auto local = factory.peer();
  PacketPeer remote{};
  checkMpi(MPI_Sendrecv(&local, sizeof(local), MPI_BYTE, 1 - rank, 0, &remote, sizeof(remote), MPI_BYTE, 1 - rank, 0,
                        MPI_COMM_WORLD, MPI_STATUS_IGNORE),
           "MPI_Sendrecv(peer)");
  const auto handle = factory.connect(remote);
  doca_gpu_dev_verbs_qp before{};
  checkCuda(cudaMemcpy(&before, handle.qp, sizeof(before), cudaMemcpyDeviceToHost), "snapshot initial QP");
  const int iterations = options.correctness ? 1000 : options.iterations;
  const int warmup = options.correctness ? 0 : options.warmup;
  auto launch = [&](int count) {
    if (!count) return;
    if (options.correctness) {
      pingPong<true><<<1, options.threads>>>(
          handle, static_cast<int*>(buffer.get()), static_cast<mscclpp::LLPacket*>(send.get()),
          static_cast<mscclpp::LLPacket*>(receive.get()), rank, elements, count, static_cast<int*>(result.get()));
    } else {
      pingPong<false><<<1, options.threads>>>(
          handle, static_cast<int*>(buffer.get()), static_cast<mscclpp::LLPacket*>(send.get()),
          static_cast<mscclpp::LLPacket*>(receive.get()), rank, elements, count, static_cast<int*>(result.get()));
    }
    checkKernel(cudaGetLastError(), "launch packet ping-pong", rank);
    checkKernel(cudaDeviceSynchronize(), "complete packet ping-pong", rank);
  };
  auto finish = [&]() {
    // The final sender must drain before rendezvous: its peer may still be waiting for the last packet.
    drain<<<1, 1>>>(handle);
    checkKernel(cudaGetLastError(), "launch packet drain", rank);
    checkKernel(cudaDeviceSynchronize(), "complete packet drain", rank);
    checkMpi(MPI_Barrier(MPI_COMM_WORLD), "packet drain complete");
  };
  launch(warmup);
  if (warmup) {
    finish();
    checkCuda(cudaMemset(receive.get(), 0, wireBytes), "reset packet flags");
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
  const uint64_t sends = (static_cast<uint64_t>(warmup) + iterations) / 2;
  verifyProgress(before, after, sends);
  checkMpi(MPI_Barrier(MPI_COMM_WORLD), "packet verification complete");
  if (rank == 0) {
    std::cout << "PASS payload_bytes=" << payloadBytes << " wire_bytes=" << wireBytes << " threads=" << options.threads
              << " bf=" << (options.blueFlame ? "on" : "off") << " iterations=" << iterations << " warmup=" << warmup
              << " sends_per_rank=" << sends << " send_only=yes";
    if (!options.correctness) {
      const double latency = maximum * 1e6 / iterations;
      std::cout << std::fixed << std::setprecision(6) << " us_per_alternating_transfer=" << latency
                << " approximate_rtt_us=" << 2 * latency;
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
        std::cout
            << "doca_packet_ping_pong [--correctness] [--nic mlx5_2] [--port 1] [--gid 3] [--gpu 0]\n"
               "  [--threads 1024] [--bf on|off] [--iterations 1000000] [--warmup 1000000]\n"
               "Requires two MPI ranks, one per node, CUDA >=12.8, SM90+, SDK 3.2 and RCX/Data Direct.\n"
               "Correctness: 1000 transfers at 8 B, 4 KiB, 4 MiB and 16 MiB payload sizes.\n"
               "Latency: 8 B payload, 16 B LL16 wire packet; maximum-rank host timing per alternating transfer.\n";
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
        for (const int elements : {2, 1024, 1024 * 1024, 4 * 1024 * 1024}) runCase(options, rank, elements);
      } else {
        runCase(options, rank, 2);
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
