# Unified MoE Benchmark (`mscclpp_benchmark.moe_bench`)

End-to-end distributed Mixture-of-Experts (MoE) layer benchmark supporting:
- **Unfused MoE layers** (`--backend unfused`): combines a communication adapter (`mscclpp-ep` latency/throughput with configurable `--combine-mode`, or `nccl-ep`) with a local expert MLP adapter (`flashinfer` MXFP8/MXFP4 SwiGLU grouped GEMM, or `identity` for exact communication verification).
- **Fused single-kernel MoE layers** (`--backend megamoe`): runs `mscclpp.megamoe` directly when MSCCL++ is built with `MSCCLPP_BUILD_EXT_MEGAMOE=ON`.
- **Custom backends**: register additional MoE implementations by subclassing `MoELayerBackend` and calling `register_backend(name, factory)`.

## Installation & Prerequisites

```bash
pip install -e ".[moe-benchmark]"    # core runner, routing, traffic, JSON reporting
pip install -e ".[moe-flashinfer]"   # adds FlashInfer + CUTLASS DSL MXFP8/MXFP4 compute
```

Runtime requirements by backend:
- **MSCCL++ EP (`--comm mscclpp-ep`)**: build MSCCL++ with `-DMSCCLPP_BUILD_EXT_EP=ON`; requires all ranks to share one CUDA IPC / MNNVL domain.
- **MSCCL++ MegaMoE (`--backend megamoe`)**: build MSCCL++ with `-DMSCCLPP_BUILD_EXT_MEGAMOE=ON` (SM100+ GPUs). Uses builtin AOT kernels by default; pass `--w4-profile` to JIT-compile a W4A8 kernel from a profile.
- **FlashInfer compute (`--compute flashinfer`)**: Blackwell SM100+ GPUs, CUDA >= 13.0, `hidden` and `intermediate` divisible by 128, and `--activation-dtype mxfp8 --weight-dtype mxfp4`.
- **NCCL-EP (`--comm nccl-ep`)**: install `nccl-extensions` separately; throughput mode requires even `capacity_tokens` and `--graph mlp` or `--graph none`.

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

# Skewed lognormal expert popularity with load-balanced rank placement
torchrun --standalone --nproc-per-node=8 -m mscclpp_benchmark.moe_bench \
  --backend unfused --comm mscclpp-ep --routing lognormal --lognormal-sigma 1.2 \
  --expert-placement balanced --placement-noise 0.15 --tokens 128 --json-output out/eplb.json

# Multi-node launch via srun or mpirun (export MASTER_ADDR reachable by all nodes)
MASTER_ADDR=<head-node-ip> MASTER_PORT=29500 \
  srun --nodes=4 --ntasks-per-node=8 python -m mscclpp_benchmark.moe_bench \
  --backend unfused --comm mscclpp-ep --routing intra_node_heavy --json-output out/ep32.json

mpirun -np 32 --npernode 8 -x MASTER_ADDR=<head-node-ip> -x MASTER_PORT=29500 \
  python -m mscclpp_benchmark.moe_bench \
  --backend unfused --comm mscclpp-ep --routing intra_node_heavy --json-output out/ep32.json
```

### Example Terminal Output

```text
=== Unified MoE Benchmark [megamoe] ===
World: 4 (4/node) | Tokens/rank: 32 (ragged) | H=4096 I=6656 | Experts: 16 (4/rank), top_k=8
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
| `--backend` | `unfused` | `unfused`, `megamoe`, or any registered backend name |
| `--tokens`, `--hidden`, `--intermediate` | `128`, `4096`, `4608` | `flashinfer` requires `hidden` and `intermediate` divisible by 128 |
| `--experts-per-rank`, `--num-experts`, `--top-k` | `16`, `None`, `8` | `num_experts = experts_per_rank * world_size`; `--num-experts` must divide evenly by `world_size` |
| `--routing`, `--volume`, `--frame` | `balanced`, `uniform`, `0` | `--volume ragged` shifts top/bottom quarters by `±max(1, tokens // 4)` while conserving total tokens |
| `--expert-placement`, `--placement-noise` | `default`, `0.15` | `balanced` assigns skewed popularity-profile experts (`zipf`, `zipf_skewed`, `hot_experts`, `lognormal`) across ranks to reduce per-rank load imbalance while preserving per-expert skew; `--placement-noise` (`>= 0`) controls estimation noise (`0` = exact load packing) |
| `--comm`, `--comm-mode`, `--layout`, `--combine-mode` | `mscclpp-ep`, `latency`, auto, `rank_local_reduce` | `direct_send` requires `mscclpp-ep` + `latency` + `expert_major`; `nccl-ep` throughput requires even `capacity_tokens` and `--graph mlp\|none` |
| `--compute`, `--weight-dtype`, `--activation-dtype` | `flashinfer`, `mxfp4`, `mxfp8` | `megamoe` supports `(mxfp4, mxfp8\|fp8_static)` and `(mxfp8, bf16)`; `--activation-scale` must be finite `> 0` and only for `fp8_static` |
| `--input-mode`, `--combine-route-weights` / `--no-combine-route-weights`, `--sm-margin`, `--gate-up-clamp`, `--w4-profile`, `--cache-dir`, `--bootstrap-port`, `--bootstrap-retries` | `staged`, `false`, `32`, `-1.0`, `None`, `None`, `None`, `3` | MegaMoE options; omit `--w4-profile` for builtin AOT kernels; `--bootstrap-retries` sets bounded `TcpBootstrap.initialize` attempts (`>= 1`) |
| `--autotune` / `--no-autotune` | `false` | Enables backend tuning during setup: runs FlashInfer warmup autotuning for `--compute flashinfer`, or selects a packaged W4A8 profile for `--backend megamoe` and falls back to builtin AOT kernels when no packaged profile matches (MegaMoE does not run a live GPU autotune sweep; an explicit `--w4-profile <path>` fails closed on mismatch; rejected for `--compute identity` and MegaMoE W8A16) |
| `--graph`, `--graph-batch`, `--graph-timing` | `layer`, `10`, `isolated` | `graph` in `{none, mlp, layer}` (`megamoe` disallows `mlp`); `steady-state` requires `--graph layer` |
| `--flush-l2` / `--no-flush-l2` | `false` | Zero-fills a 256 MB GPU buffer before each timed iteration (outside the timed event window) for cold-L2 measurement; with `--graph layer`, requires `--graph-batch 1` |
| `--warmup`, `--iterations`, `--seed` | `10`, `50`, `42` | `warmup >= 0`, `iterations >= 1` |
| `--check` / `--no-check`, `--rtol`, `--atol` | `false`, `0.05`, `0.01` | Verifies initial input, mutated input, and post-timing replay with BF16 partial rounding slack (`2^-6`) |
| `--json-output` | `None` | Writes the structured JSON summary from rank 0 |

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

- Iterations are pipelined back-to-back on one non-default CUDA stream with pre-materialized CUDA events and no per-iteration barriers or stream synchronizations. When `--flush-l2` is enabled, a 256 MB GPU buffer is zero-filled on the same stream immediately before each iteration's start event so L2 eviction runs outside the timed window.
- `--graph none` and `--graph mlp` report per-phase (`dispatch`, `compute`, `combine`) timings for unfused backends; `--graph layer` captures `--graph-batch` calls per replay and reports normalized per-call total latency.
- `--json-output` writes `schema_version: 1` with top-level keys `config`, `metadata`, `latency` (`slowest_rank` median/p95/mean/min/max, `throughput_tokens_per_s`, `slowest_rank_samples_us`, `phases`), `stability`, `traffic` (`route_matrix`, `token_matrix`, `per_rank`), `expert_load`, `correctness`, and `ranks`. `metadata.autotune` records whether `--autotune` was enabled, and MegaMoE runs record `metadata.kernel_selection` (`builtin_aot`, `w4_profile`, `packaged_profile`, or `builtin_aot_fallback`). All numeric fields are finite JSON numbers (non-finite metrics serialize as `null`).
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
