# Unified MoE Benchmark (`mscclpp_benchmark.moe_bench`)

End-to-end distributed Mixture-of-Experts (MoE) layer and expert-parallel (EP) communication benchmark supporting:
- **Unfused MoE layers** (`--backend unfused`): combines a communication adapter (`mscclpp-ep` latency/throughput with configurable `--combine-mode`, wire dtypes, and block grid; `nccl-ep`; or `deepep` EPBuffer) with a local expert MLP adapter (`flashinfer` MXFP8/MXFP4 SwiGLU grouped GEMM, `identity` for exact verification, or `none` for comm-only dispatch+combine benchmarking).
- **Fused MoE layers** (`--backend megamoe`): runs `mscclpp.megamoe` directly.
- **Custom backends**: register additional MoE implementations by subclassing `MoELayerBackend` and calling `register_backend(name, factory)`.

## Installation & Prerequisites

```bash
pip install -e ".[moe-benchmark]"    # core runner, routing, traffic, JSON reporting
pip install -e ".[moe-flashinfer]"   # adds FlashInfer + CUTLASS DSL MXFP8/MXFP4 compute
```

Runtime requirements by adapter:
- **MSCCL++ EP (`--comm mscclpp-ep`)**: build MSCCL++ with `-DMSCCLPP_BUILD_EXT_EP=ON`; requires SM90+ GPUs in one CUDA IPC / MNNVL domain (or 2–32 equal IPC domains, at most 128 ranks, connected by GPUNetIO for hierarchical latency `rank_major`).
- **[MegaMoE](../../mscclpp/megamoe/README.md) (`--backend megamoe`)**: build with
  `-DMSCCLPP_BUILD_EXT_MEGAMOE=ON` for SM100-family GPUs in one NVLink fabric.
  The built-in kernel is the default. See [MegaMoE options](#megamoe-options) for profiles.
- **FlashInfer compute (`--compute flashinfer`)**: Blackwell SM100+ GPUs, CUDA >= 13.0, and `hidden` / `intermediate` divisible by 128 (MXFP8 activations, MXFP4 weights).
- **NCCL-EP (`--comm nccl-ep`)**: install `nccl4py` (`nccl.core` / `nccl.ep`) separately; throughput mode requires even `capacity_tokens` and `--graph mlp` or `--graph none`.
- **DeepEP (`--comm deepep`)**: install `deep_ep` (DeepEP V2.5 `EPBuffer`) separately; ignores `--comm-mode`, defaults to `rank_major` layout (supports `rank_major` and `expert_major`), maps scalar `--comm-blocks N` to `num_sms`, and requires `EP_DISABLE_GIN=1` (default) for `--graph layer`.

## Quickstart & Launching

Launch directly with `torchrun`, `mpirun`, or `srun`:

```bash
# Unfused MSCCL++ EP (latency, expert_major) + FlashInfer MXFP8/MXFP4
torchrun --standalone --nproc-per-node=8 -m mscclpp_benchmark.moe_bench \
  --backend unfused --comm mscclpp-ep --comm-mode latency --layout expert_major \
  --combine-mode rank_local_reduce --compute flashinfer \
  --tokens 128 --hidden 4096 --intermediate 4608 --experts-per-rank 16 --top-k 8 \
  --routing zipf_skewed --graph layer --graph-batch 10 --check --json-output out/unfused.json

# Fused MegaMoE (W4A8 MXFP4/MXFP8, ragged per-rank token volume)
torchrun --standalone --nproc-per-node=8 -m mscclpp_benchmark.moe_bench \
  --backend megamoe --weight-dtype mxfp4 --activation-dtype mxfp8 \
  --tokens 32 --hidden 4096 --intermediate 6656 --experts-per-rank 4 --top-k 8 \
  --routing zipf_skewed --volume ragged --graph layer --graph-batch 4 --check \
  --json-output out/megamoe.json

# Comm-only EP microbenchmark (static FP8 dispatch+combine, custom grid, post-timing Kineto profile)
torchrun --standalone --nproc-per-node=8 -m mscclpp_benchmark.moe_bench \
  --backend unfused --comm mscclpp-ep --comm-mode latency --layout rank_major \
  --compute none --dispatch-dtype fp8_e4m3_static --combine-dtype fp8_e4m3_static \
  --fp8-scale 1.0 --comm-blocks 64,62 --graph layer --graph-batch 1 \
  --profile-kernels --flush-l2 --check --json-output out/ep_comm_only.json

# Skewed lognormal expert popularity with load-balanced rank placement
torchrun --standalone --nproc-per-node=8 -m mscclpp_benchmark.moe_bench \
  --backend unfused --comm mscclpp-ep --routing lognormal --lognormal-sigma 1.2 \
  --expert-placement balanced --placement-noise 0.15 --tokens 128 --json-output out/eplb.json

# MegaMoE on one fabric: tune for skewed routing and save the selected W4A8 profile
torchrun --standalone --nproc-per-node=8 -m mscclpp_benchmark.moe_bench \
  --backend megamoe --weight-dtype mxfp4 --activation-dtype mxfp8 \
  --tokens 512 --hidden 5120 --intermediate 2688 --experts-per-rank 32 --top-k 14 \
  --routing lognormal --lognormal-sigma 0.85 --expert-placement balanced --placement-noise 0.15 \
  --sm-margin 0 --autotune --moe-profile-out out/megamoe_profiles.json \
  --json-output out/megamoe_tuned.json

# EPLB with replicas (the last expert slot of every rank is reserved for one) and BF16/fast-math W4A8 numerics
torchrun --standalone --nproc-per-node=8 -m mscclpp_benchmark.moe_bench \
  --backend megamoe --tokens 256 --hidden 4096 --intermediate 4352 --experts-per-rank 17 --top-k 7 \
  --routing lognormal --lognormal-sigma 1.4 --expert-placement replicated --placement-noise 0.3 \
  --combine-route-weights --swiglu-bf16-round --mxfp8-quant-fast-math --sm-margin 0

# Multi-node launch via srun or mpirun (export MASTER_ADDR reachable by all nodes)
MASTER_ADDR=<head-node-ip> MASTER_PORT=29500 \
  srun --nodes=4 --ntasks-per-node=8 python -m mscclpp_benchmark.moe_bench \
  --backend unfused --comm mscclpp-ep --routing intra_node_heavy --json-output out/ep32.json

mpirun -np 32 --npernode 8 -x MASTER_ADDR=<head-node-ip> -x MASTER_PORT=29500 \
  python -m mscclpp_benchmark.moe_bench \
  --backend unfused --comm mscclpp-ep --routing intra_node_heavy --json-output out/ep32.json
```

### Illustrative Terminal Output

```text
=== Unified MoE Benchmark [unfused] ===
World: 4 (4/node) | Tokens/rank: 32 (ragged) | H=4096 I=4608 | Experts: 16 (4/rank), top_k=8
Routing: zipf_skewed | Graph: layer (batch=4) | Warmup: 10, Iters: 40
Slowest-rank latency: median=65.52 us | p95=66.04 us | mean=65.65 us | min=65.20 us | max=69.49 us
Global throughput (@median): 1,953,602.0 tokens/s
Stability [PASS]: split median=0.01%, p95=0.23%, prefix-75=0.00%
Correctness [passed]: max_abs_error=0.003906, max_tol_frac=0.0964

Traffic per GPU (4 GPUs/node; tokens = copies per destination GPU)
Rank   Sent tok   remote   x-node   Recv tok   remote   x-node   Recv rte
   0        149      110        0        121       82        0        260
...
Same-GPU: 26.0% | Same-node: 100.0% | Idle receivers: 0 | Busiest: rank 1 (1.07x mean)
```

## CLI Options & Validation Constraints

| Option | Default | Notes / Constraints |
| --- | --- | --- |
| `--backend` | `unfused` | `unfused`, `megamoe`, or any registered `MoELayerBackend` name |
| `--tokens`, `--hidden`, `--intermediate` | `128`, `4096`, `4608` | `flashinfer` requires `hidden` and `intermediate` divisible by 128 |
| `--experts-per-rank`, `--num-experts`, `--top-k` | `16`, `None`, `8` | `num_experts = experts_per_rank * world_size`; `--num-experts` must divide evenly by `world_size` |
| `--routing`, `--volume`, `--frame` | `balanced`, `uniform`, `0` | `--volume ragged` shifts top/bottom quarters by `±max(1, tokens // 4)` while conserving total tokens |
| `--expert-placement`, `--placement-noise`, `--replica-fraction` | `default`, `0.15`, `0.5` | `balanced` assigns skewed popularity-profile experts (`zipf`, `zipf_skewed`, `hot_experts`, `lognormal`) across ranks to reduce per-rank load imbalance while preserving per-expert skew; `--placement-noise` (`>= 0`) controls estimation noise (`0` = exact load packing). `replicated` also models EPLB replicas: `--experts-per-rank` includes one replica slot per rank, and up to `--replica-fraction` of the ranks serve part of a hot expert homed on a busier rank |
| `--comm`, `--comm-mode`, `--layout`, `--combine-mode` | `mscclpp-ep`, `latency`, auto, `rank_local_reduce` | `--comm` in `{mscclpp-ep, nccl-ep, deepep}`; `direct_send` requires `mscclpp-ep` + `latency` + `expert_major` or `deepep`; `nccl-ep` throughput requires even `capacity_tokens` and `--graph mlp\|none`; `deepep` supports `rank_major` (default) and `expert_major` |
| `--dispatch-dtype`, `--combine-dtype`, `--combine-inter-domain-dtype`, `--fp8-scale`, `--fp8-input-mode`, `--comm-blocks`, `--qps-per-peer`, `--n-tokens-per-chunk` | `bf16`, `bf16`, `fp32`, `1.0`, `quantize`, `None`, `None`, `None` | EP wire-format, grid, and hierarchical RDMA knobs (non-`bf16` dispatch/combine requires `--compute none\|identity`). `fp8_e4m3_static`/`mxfp8_e4m3` require `mscclpp-ep` latency `rank_major` or `deepep` `rank_major`; `--combine-dtype fp8_e4m3_static` requires `mscclpp-ep` latency `rank_major` with static FP8 dispatch; `--combine-inter-domain-dtype bf16` requires `mscclpp-ep` latency `rank_major`; `--fp8-input-mode prequantized` requires `mscclpp-ep` latency `rank_major` static FP8 or `deepep` non-`bf16`; `nccl-ep` `fp8_e4m3` requires latency mode; `--comm-blocks` accepts `N` or `D,C` for `mscclpp-ep` and scalar `N` (`num_sms`) for `deepep`; `--qps-per-peer` sets `1`–`4` QPs/peer for `mscclpp-ep` or `num_qp_per_rank` for `nccl-ep`; `--n-tokens-per-chunk` sets `1`–`128` tokens/RDMA chunk for `mscclpp-ep` |
| `--compute`, `--weight-dtype`, `--activation-dtype` | `flashinfer`, `mxfp4`, `mxfp8` | `--compute` in `{flashinfer, identity, none}`; `megamoe` supports `(mxfp4, mxfp8\|fp8_static)` and `(mxfp8, bf16)` (`--activation-scale` finite `> 0`, `fp8_static` only) |
| `--input-mode` | `staged` | MegaMoE: `staged` or `direct`. |
| `--combine-route-weights` / `--no-combine-route-weights` | `false` | Weight at combine time. This disables MegaMoE expert splitting. |
| `--swiglu-bf16-round` | `false` | MegaMoE: round SwiGLU inputs and outputs through BF16. |
| `--mxfp8-quant-fast-math` | `false` | MegaMoE: use fast math for MXFP8 quantization (requires `--activation-dtype mxfp8`). |
| `--sm-margin`, `--gate-up-clamp` | `32`, `-1.0` | Reserved SMs and clamp (negative disables it). |
| `--moe-profile` (`--w4-profile`) | `None` | [Select a MegaMoE policy](#megamoe-options). |
| `--moe-profile-out` (`--w4-profile-out`) | `None` | Save the selected MegaMoE profile. |
| `--trace-out`, `--cache-dir` | `None`, `None` | MegaMoE trace file and JIT cache directory. |
| `--bootstrap-port`, `--bootstrap-retries` | `None`, `3` | MegaMoE port and attempts (≥1). |
| `--autotune` / `--no-autotune` | `false` | Tune FlashInfer or search MegaMoE policies on a miss. |
| `--graph`, `--graph-batch`, `--graph-timing` | `layer`, `10`, `isolated` | `graph` in `{none, mlp, layer}` (`mlp` is rejected for `megamoe`, `deepep`, and `mscclpp-ep` latency `expert_major` FP8); `steady-state` requires `--graph layer` |
| `--warmup`, `--iterations`, `--seed` | `10`, `50`, `42` | `warmup >= 0`, `iterations >= 1` |
| `--profile-kernels` / `--no-profile-kernels` | `false` | Runs a separate bounded post-timing Kineto CUDA kernel pass (`min(iterations, 20)` iterations), printing dispatch/combine aggregates and top-10 kernels and writing `kernel_profile` to JSON |
| `--flush-l2` / `--no-flush-l2` | `false` | Flushes 256 MB L2 buffer before each timed iteration (outside the CUDA event bracket) and before each profiled iteration (with cross-rank barrier under `--profile-kernels`). With `--graph layer`, requires `--graph-batch 1` |
| `--check` / `--no-check`, `--rtol`, `--atol` | `false`, `0.05`, `0.01` | Output checks. |
| `--json-output` | `None` | Writes the structured JSON summary from rank 0 |

`--check` compares outputs for the initial input, a changed input and the original input after
timing. MegaMoE uses the specified tolerances. Unfused checks with a reference magnitude allow
extra BF16 rounding slack (2⁻⁶ times that magnitude).

For unfused layers, `--autotune` tunes FlashInfer during warmup and is invalid with
`--compute identity` or `--compute none`.

### MegaMoE options

For routed `--backend megamoe` workloads, choose one of these paths:

- Omit `--moe-profile` and `--autotune` for the built-in kernel.
- Pass `--moe-profile` alone for packaged profiles or `--moe-profile profiles.json` for your own
  [exact-match profile](../../mscclpp/megamoe/README.md#load-an-existing-json-profile).
  A missing file or unmatched workload stops the run unless you enable autotuning.
- `--autotune` checks the specified or packaged profile first and searches on a miss.
  Add `--moe-profile-out profiles.json` to save or replace the selected entry. This requires
  `--autotune` and a negative `--gate-up-clamp`. Use a separate path for `--json-output`.

The three-stage search first filters W4A8 N128/N192/N208/N256 tiles by shared memory,
including `activation_stages` below `load_stages` for tiles above N128. For W8A16 it filters
N128/N160/N192 tiles by shared and tensor memory. It then compares schedules, followed by
L2 cache policies and task order.

`--expert-placement replicated` changes the benchmark routes. It does not enable splitting.
To [split busy experts](../../mscclpp/megamoe/README.md#split-busy-experts-on-one-fabric),
supply a compatible W4A8 profile with `"hybrid": true`. The built-in kernel and the autotuning
search do not enable splitting. Match `max_tokens` to capacity, not average volume. For example,
on 32 GB200 ranks in one fabric, copy the
[packaged profiles](../../mscclpp/megamoe/megamoe_profiles.json) to `profiles.json`. In the
GB200 entry for `max_tokens=320`, set `"hybrid": true` in `config`. Pass these options on all ranks:

```text
--backend megamoe --moe-profile profiles.json --tokens 256 --volume ragged
--hidden 4096 --intermediate 6656 --experts-per-rank 4 --top-k 8 --routing lognormal
```

With unequal row counts, `--graph layer` requires `fixed_token_count=false`.

In the JSON report, `metadata.kernel_selection` identifies the built-in kernel (`builtin_aot`),
a packaged or explicit profile (`packaged_profile` or `moe_profile`), or an online search
(`autotuned`). Check `metadata.kernel_id` for the selected kernel.

Traffic and expert loads describe the original routing, not rows processed by helpers.
For a [diagnostic trace](../../mscclpp/megamoe/README.md#benchmark), use `--trace-out` with a
Perfetto file path (`.json` or `.json.gz`). Compile with `MSCCLPP_MEGAMOE_TRACE=1` to see
`HelperRows`; level 2 omits counts.

## Routing Presets

| Preset (`--routing`) | Behavior & Requirements |
| --- | --- |
| `balanced` | Uniform-random distinct top-k experts per token |
| `zipf` / `zipf_skewed` | Intra-rank Zipfian (`--zipf-alpha`, default `1.2`, ~15% zero experts); `zipf_skewed` adds `1/(r+1)^0.7` cross-rank skew |
| `hot_experts` | Bimodal: ~1–2 hot experts per rank absorb bulk; ~25% empty |
| `lognormal` | Global `LogNormal(0, sigma)` popularity (`--lognormal-sigma`, default `0.85`) |
| `hot_last_rank` | Last rank absorbs `--hot-mass` (default `0.8`) of routes (`world_size >= 2`) |
| `idle_half` | Odd ranks receive 0 routes (`world_size >= 2`, receiving experts `>= top_k`) |
| `local_heavy` / `remote_heavy` | Rank-scope locality using `--local-fraction` (default `0.8`) vs `1 - local_fraction` (`world_size >= 2`) |
| `intra_node_heavy` / `cross_node_heavy` | Node-scope locality using `gpus_per_node` (`world_size > gpus_per_node`) |

## Timing Methodology & JSON Output

- Iterations are pipelined back-to-back on one non-default CUDA stream with pre-materialized CUDA events and no per-iteration barriers or stream synchronizations.
- `--graph none` and `--graph mlp` report per-phase (`dispatch`, `compute`, `combine`) timings for unfused backends (`dispatch` and `combine` for `--compute none`); `--graph layer` captures `--graph-batch` calls per replay and reports normalized per-call total latency.
- `--json-output` writes `schema_version: 1` with top-level keys `config`, `metadata`, `latency` (`slowest_rank` median/p95/mean/min/max, `throughput_tokens_per_s`, `slowest_rank_samples_us`, `phases`), `stability`, `traffic` (`route_matrix`, `token_matrix`, `per_rank`), `expert_load`, `correctness`, `kernel_profile` (`null` unless `--profile-kernels` is enabled, in which case it contains `profile_iterations`, `flush_l2`, `dispatch`, `combine`, and `kernels`), and `ranks`. `metadata.autotune` records whether `--autotune` was enabled. All numeric fields are finite JSON numbers (non-finite metrics serialize as `null`).
- Stability checks (`stability.split_prefix_pass`, evaluated when `iterations >= 4`) pass when split-half median drift `<= 5%`, 75%-prefix median drift `<= 5%`, and split-half p95 drift `<= 10%`.

## Adding a Custom Backend

```python
from mscclpp_benchmark.moe_bench import MoELayerBackend, register_backend


class CustomMoELayer(MoELayerBackend):
    def setup(self, inputs, topk_ids, topk_weights, *, active_tokens=None, local_counts=None):
        self.output = inputs.clone()

    def run_layer(self, inputs, topk_ids, topk_weights, *, events=None):
        return self.output

    def metadata(self):
        return {"layer_backend": "custom"}

    def close(self):
        pass


register_backend("custom", CustomMoELayer)
```

Run custom backends without CUDA graph hooks using `--backend custom --graph none` (or override `capture_graph` and `replay_graph` to support `--graph layer`).
