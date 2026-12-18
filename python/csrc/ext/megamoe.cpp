// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <nanobind/nanobind.h>

#ifdef MSCCLPP_BUILD_EXT_MEGAMOE
#include <dlpack/dlpack.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>

#include <array>
#include <memory>
#include <stdexcept>

#include "megamoe.hpp"
#endif

namespace nb = nanobind;

#ifdef MSCCLPP_BUILD_EXT_MEGAMOE
namespace {
using namespace mscclpp::megamoe;

struct WorkspaceTensor {
  DLManagedTensor tensor{};
  std::shared_ptr<MegaMoeContext> owner;
  std::array<int64_t, 2> shape;
};

nb::capsule makeDlpack2d(std::shared_ptr<MegaMoeContext> context, void* data, int64_t rows, int64_t cols,
                         DLDataType dtype) {
  auto view = std::make_unique<WorkspaceTensor>();
  view->shape = {rows, cols};
  view->owner = std::move(context);
  view->tensor.dl_tensor.data = data;
  view->tensor.dl_tensor.device = {kDLCUDA, view->owner->device()};
  view->tensor.dl_tensor.ndim = 2;
  view->tensor.dl_tensor.dtype = dtype;
  view->tensor.dl_tensor.shape = view->shape.data();
  view->tensor.manager_ctx = view.get();
  view->tensor.deleter = [](DLManagedTensor* tensor) { delete static_cast<WorkspaceTensor*>(tensor->manager_ctx); };
  PyObject* capsule = PyCapsule_New(&view->tensor, "dltensor", [](PyObject* object) noexcept {
    if (!PyCapsule_IsValid(object, "dltensor")) return;
    auto tensor = static_cast<DLManagedTensor*>(PyCapsule_GetPointer(object, "dltensor"));
    if (tensor && tensor->deleter) tensor->deleter(tensor);
  });
  if (!capsule) throw nb::python_error();
  view.release();
  return nb::steal<nb::capsule>(capsule);
}

nb::capsule inputDlpack(std::shared_ptr<MegaMoeContext> context, int tokens) {
  if (tokens < 0 || tokens > context->config().maxTokens)
    throw std::invalid_argument("input_view token count exceeds MegaMoE capacity");
  void* data = context->input();
  const int64_t cols = context->config().hidden;
  return makeDlpack2d(std::move(context), data, tokens, cols, DLDataType{kDLBfloat, 16, 1});
}

nb::tuple weightDlpacks(std::shared_ptr<MegaMoeContext> context) {
  const auto& cfg = context->config();
  const int64_t localExperts = cfg.numExperts / cfg.worldSize;
  const Weights ptrs = context->weights();
  const std::array<size_t, 4> bytes = context->weightBytes();
  const std::array<void*, 4> data{ptrs.fc1, ptrs.fc1Scale, ptrs.fc2, ptrs.fc2Scale};
  constexpr DLDataType u8{kDLUInt, 8, 1};
  return nb::make_tuple(makeDlpack2d(context, data[0], localExperts, int64_t(bytes[0] / localExperts), u8),
                        makeDlpack2d(context, data[1], localExperts, int64_t(bytes[1] / localExperts), u8),
                        makeDlpack2d(context, data[2], localExperts, int64_t(bytes[2] / localExperts), u8),
                        makeDlpack2d(std::move(context), data[3], localExperts, int64_t(bytes[3] / localExperts), u8));
}
}  // namespace
#endif

void register_megamoe(nb::module_& m) {
#ifdef MSCCLPP_BUILD_EXT_MEGAMOE
  using namespace mscclpp::megamoe;
  m.def("megamoe_available", []() { return true; });
  nb::enum_<WeightDtype>(m, "CppMegaMoeWeightDtype")
      .value("Mxfp4", WeightDtype::Mxfp4)
      .value("Mxfp8", WeightDtype::Mxfp8);
  nb::enum_<ActivationDtype>(m, "CppMegaMoeActivationDtype")
      .value("Mxfp8", ActivationDtype::Mxfp8)
      .value("Fp8Static", ActivationDtype::Fp8Static)
      .value("Bf16", ActivationDtype::Bf16);
  nb::class_<Config>(m, "CppMegaMoeConfig")
      .def(nb::init<>())
      .def_rw("rank", &Config::rank)
      .def_rw("world_size", &Config::worldSize)
      .def_rw("max_tokens", &Config::maxTokens)
      .def_rw("hidden", &Config::hidden)
      .def_rw("intermediate", &Config::intermediate)
      .def_rw("num_experts", &Config::numExperts)
      .def_rw("top_k", &Config::topK)
      .def_rw("sm_margin", &Config::smMargin)
      .def_rw("gate_up_clamp", &Config::gateUpClamp)
      .def_rw("weight_dtype", &Config::weightDtype)
      .def_rw("activation_dtype", &Config::activationDtype)
      .def_rw("activation_scale", &Config::activationScale)
      .def_rw("combine_route_weights", &Config::combineRouteWeights)
      .def_rw("compute_only", &Config::computeOnly)
      .def_rw("swiglu_bf16_round", &Config::swigluBf16Round)
      .def_rw("mxfp8_quant_fast_math", &Config::mxfp8QuantFastMath);
  nb::class_<ExpertSlot>(m, "CppExpertSlot")
      .def(nb::init<const Config&>(), nb::arg("config"))
      .def_prop_ro("weight_bytes", &ExpertSlot::weightBytes)
      .def_prop_ro("submitted", &ExpertSlot::submitted);
  nb::class_<Replica>(m, "CppReplica")
      .def(nb::init<std::shared_ptr<ExpertSlot>>(), nb::arg("slot"))
      .def(
          "set_weights",
          [](Replica& self, uintptr_t fc1, uintptr_t fc1Scale, uintptr_t fc2, uintptr_t fc2Scale) {
            const Weights packed{reinterpret_cast<uint8_t*>(fc1), reinterpret_cast<uint8_t*>(fc1Scale),
                                 reinterpret_cast<uint8_t*>(fc2), reinterpret_cast<uint8_t*>(fc2Scale)};
            self.setWeights(&packed);
          },
          nb::call_guard<nb::gil_scoped_release>())
      .def("clear_weights", [](Replica& self) { self.setWeights(nullptr); }, nb::call_guard<nb::gil_scoped_release>());
  nb::class_<MegaMoeContext>(m, "CppMegaMoeContext")
      .def_static(
          "create",
          [](std::shared_ptr<mscclpp::Communicator> comm, const Config& config, uintptr_t fc1, uintptr_t fc1Scale,
             uintptr_t fc2, uintptr_t fc2Scale, uintptr_t stream, const std::string& kernelPath,
             std::shared_ptr<Replica> replica) {
            Weights weights{reinterpret_cast<uint8_t*>(fc1), reinterpret_cast<uint8_t*>(fc1Scale),
                            reinterpret_cast<uint8_t*>(fc2), reinterpret_cast<uint8_t*>(fc2Scale)};
            return std::make_shared<MegaMoeContext>(std::move(comm), config, weights,
                                                    reinterpret_cast<cudaStream_t>(stream), kernelPath,
                                                    std::move(replica));
          },
          nb::arg("communicator"), nb::arg("config"), nb::arg("fc1"), nb::arg("fc1_scale"), nb::arg("fc2"),
          nb::arg("fc2_scale"), nb::arg("stream") = 0, nb::arg("kernel_path") = "",
          nb::arg("replica").none() = nb::none(), nb::call_guard<nb::gil_scoped_release>())
      .def("input_ptr", [](const MegaMoeContext& self) { return reinterpret_cast<uintptr_t>(self.input()); })
      .def("input_dlpack", &inputDlpack, nb::arg("num_tokens"))
      .def("weight_dlpacks", &weightDlpacks)
      .def_prop_ro("device", &MegaMoeContext::device)
      .def_prop_ro("cta_count", &MegaMoeContext::ctaCount)
      .def_prop_ro("shared_bytes", &MegaMoeContext::sharedBytes)
      .def_prop_ro("symmetric_bytes", &MegaMoeContext::symmetricBytes)
      .def_prop_ro("private_bytes", &MegaMoeContext::privateBytes)
      .def_prop_ro("kernel_id", &MegaMoeContext::kernelId)
      .def_prop_ro("kernel_tile_m", &MegaMoeContext::kernelTileM)
      .def_prop_ro("kernel_cluster_size", &MegaMoeContext::kernelClusterSize)
      .def_prop_ro("kernel_tile_n", &MegaMoeContext::kernelTileN)
      .def_prop_ro("kernel_tile_k", &MegaMoeContext::kernelTileK)
      .def_prop_ro("kernel_load_stages", &MegaMoeContext::kernelLoadStages)
      .def_prop_ro("kernel_transform_stages", &MegaMoeContext::kernelTransformStages)
      .def_prop_ro("kernel_num_warps", &MegaMoeContext::kernelNumWarps)
      .def_prop_ro("kernel_transfer_registers", &MegaMoeContext::kernelTransferRegisters)
      .def_prop_ro("kernel_load_warps", &MegaMoeContext::kernelLoadWarps)
      .def_prop_ro("kernel_epilogue_tokens", &MegaMoeContext::kernelEpilogueTokens)
      .def_prop_ro("kernel_epilogue_warps", &MegaMoeContext::kernelEpilogueWarps)
      .def_prop_ro("kernel_epilogue_registers", &MegaMoeContext::kernelEpilogueRegisters)
      .def_prop_ro("kernel_dispatch_chunk", &MegaMoeContext::kernelDispatchChunk)
      .def_prop_ro("kernel_dispatch_warps", &MegaMoeContext::kernelDispatchWarps)
      .def_prop_ro("kernel_dispatch_stages", &MegaMoeContext::kernelDispatchStages)
      .def_prop_ro("kernel_fixed_token_count", &MegaMoeContext::kernelFixedTokenCount)
      .def_prop_ro("kernel_expert_major_tasks", &MegaMoeContext::kernelExpertMajorTasks)
      .def_prop_ro("kernel_cache_weights", &MegaMoeContext::kernelCacheWeights)
      .def_prop_ro("kernel_adaptive_cache_weights", &MegaMoeContext::kernelAdaptiveCacheWeights)
      .def_prop_ro("kernel_balanced_token_tiles", &MegaMoeContext::kernelBalancedTokenTiles)
      .def_prop_ro("kernel_balanced_token_alignment", &MegaMoeContext::kernelBalancedTokenAlignment)
      .def_prop_ro("kernel_offload_output_store", &MegaMoeContext::kernelOffloadOutputStore)
      .def_prop_ro("kernel_spread_cluster_scheduling", &MegaMoeContext::kernelSpreadClusterScheduling)
      .def_prop_ro("kernel_dynamic_scheduling", &MegaMoeContext::kernelDynamicScheduling)
      .def_prop_ro("kernel_bulk_reduce_combine", &MegaMoeContext::kernelBulkReduceCombine)
      .def(
          "update_weights",
          [](MegaMoeContext& self, uintptr_t fc1, uintptr_t fc1Scale, uintptr_t fc2, uintptr_t fc2Scale,
             uintptr_t stream) {
            Weights weights{reinterpret_cast<uint8_t*>(fc1), reinterpret_cast<uint8_t*>(fc1Scale),
                            reinterpret_cast<uint8_t*>(fc2), reinterpret_cast<uint8_t*>(fc2Scale)};
            self.updateWeights(weights, reinterpret_cast<cudaStream_t>(stream));
          },
          nb::arg("fc1"), nb::arg("fc1_scale"), nb::arg("fc2"), nb::arg("fc2_scale"), nb::arg("stream"),
          nb::call_guard<nb::gil_scoped_release>())
      .def(
          "forward_shared",
          [](MegaMoeContext& self, uintptr_t input, uintptr_t output, int tokens, uintptr_t stream) {
            self.forwardShared(reinterpret_cast<const void*>(input), reinterpret_cast<void*>(output), tokens,
                               reinterpret_cast<cudaStream_t>(stream));
          },
          nb::arg("input"), nb::arg("output"), nb::arg("num_tokens"), nb::arg("stream"))
      .def(
          "wait_until_started",
          [](MegaMoeContext& self, uintptr_t stream) { self.waitUntilStarted(reinterpret_cast<cudaStream_t>(stream)); },
          nb::arg("stream"))
      .def(
          "forward",
          [](MegaMoeContext& self, uintptr_t input, uintptr_t ids, uintptr_t scores, uintptr_t output, int tokens,
             uintptr_t stream, bool signalStart, uintptr_t inputScales, uintptr_t replicaEnabled) {
            self.forward(reinterpret_cast<const void*>(input), reinterpret_cast<const int32_t*>(ids),
                         reinterpret_cast<const float*>(scores), reinterpret_cast<void*>(output), tokens,
                         reinterpret_cast<cudaStream_t>(stream), signalStart,
                         reinterpret_cast<const uint8_t*>(inputScales), reinterpret_cast<const bool*>(replicaEnabled));
          },
          nb::arg("input"), nb::arg("topk_ids"), nb::arg("topk_weights"), nb::arg("output"), nb::arg("num_tokens"),
          nb::arg("stream"), nb::arg("signal_start") = false, nb::arg("input_scales") = 0,
          nb::arg("replica_enabled") = 0);
#else
  m.def("megamoe_available", []() { return false; });
#endif
}
