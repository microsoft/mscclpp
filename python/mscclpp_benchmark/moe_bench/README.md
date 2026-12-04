# Unified MoE Benchmark (`mscclpp_benchmark.moe_bench`)

End-to-end distributed Mixture-of-Experts (MoE) layer benchmark supporting **both**:
- **Unfused MoE layers** (`--backend unfused`): composes any `CommBackend` (`mscclpp-ep` latency/throughput with configurable `--combine-mode`, optional `nccl-ep`) with any `ComputeBackend` (`flashinfer` MXFP8/MXFP4 SwiGLU grouped GEMM, or `identity` for exact communication verification).
- **Fused single-kernel MoE layers** (`--backend megamoe`): delegates directly to `mscclpp.megamoe` (gracefully optional-imported; activates automatically when built with `MSCCLPP_BUILD_EXT_MEGAMOE=ON`).
- **Custom backends**: plug in any future MoE implementation (DeepEP, Triton/CUTLASS, custom fused kernels) by subclassing `MoELayerBackend` and calling `register_backend(name, factory)`.

## Installation

Core benchmark extras (relaxed `>=` bounds, no hard NCCL-EP dependency):

```bash
pip install -e ".[moe-benchmark]"        # core runner, routing, traffic, JSON reporting
pip install -e ".[moe-flashinfer]"       # adds FlashInfer + CUTLASS DSL MXFP8/MXFP4 compute
```

Optional communication/compute runtimes:
- **MSCCL++ EP**: build with `-DMSCCLPP_BUILD_EXT_EP=ON`.
- **MSCCL++ MegaMoE**: build with `-DMSCCLPP_BUILD_EXT_MEGAMOE=ON`.
- **NVIDIA NCCL-EP**: install `nccl-extensions` separately (`--comm nccl-ep`).
- **Plotting**: `matplotlib` (included in `mscclpp[benchmark]`).

## Launching

Launch directly with `torchrun`, `mpirun`, or `srun` (single standard entry point, matching `mscclpp_benchmark.ep.bench`):

```bash
# Unfused MSCCL++ EP (latency, expert_major, rank_local_reduce) + FlashInfer MXFP8/MXFP4
torchrun --standalone --nproc-per-node=8 -m mscclpp_benchmark.moe_bench \
  --backend unfused --comm mscclpp-ep --comm-mode latency --layout expert_major \
  --combine-mode rank_local_reduce --compute flashinfer \
  --tokens 128 --hidden 4096 --intermediate 4608 --experts-per-rank 16 --top-k 8 \
  --routing zipf_skewed --graph layer --graph-batch 10 --check --json-output out/unfused.json

# Unfused MSCCL++ EP (latency, direct_send) or rank_major fused routed finalize (zero expert-major scratch)
torchrun --standalone --nproc-per-node=8 -m mscclpp_benchmark.moe_bench \
  --backend unfused --comm mscclpp-ep --comm-mode latency --layout rank_major \
  --compute flashinfer --tokens 256 --routing hot_last_rank --graph layer --graph-batch 10

# Fused MegaMoE (W4A8 MXFP4/MXFP8, ragged per-rank token volume, strong-uneven hotspots)
torchrun --standalone --nproc-per-node=8 -m mscclpp_benchmark.moe_bench \
  --backend megamoe --weight-dtype mxfp4 --activation-dtype mxfp8 \
  --tokens 64 --hidden 4096 --intermediate 6656 --experts-per-rank 4 --top-k 8 \
  --routing strong_uneven --volume ragged --graph layer --graph-batch 10 --check \
  --json-output out/megamoe.json

# Multi-node launch via srun or mpirun (export MASTER_ADDR reachable by all nodes)
MASTER_ADDR=<head-node-ip> MASTER_PORT=29500 \
  srun --nodes=4 --ntasks-per-node=8 python -m mscclpp_benchmark.moe_bench \
  --backend unfused --comm mscclpp-ep --routing intra_node_heavy --json-output out/ep32.json

mpirun -np 32 --npernode 8 -x MASTER_ADDR=<head-node-ip> -x MASTER_PORT=29500 \
  python -m mscclpp_benchmark.moe_bench \
  --backend unfused --comm mscclpp-ep --routing intra_node_heavy --json-output out/ep32.json
```

## Routing Presets & Volume

`--experts-per-rank` defaults to `16` (`num_experts = experts_per_rank * world_size`), and `--top-k` defaults to `8`.

| Preset (`--routing`) | Behavior |
| --- | --- |
| `balanced`, `even` | Uniform-random distinct top-k experts per token |
| `zipf` | Intra-rank Zipfian popularity (`--zipf-alpha`, ~15% zero experts) |
| `zipf_skewed` | Cross-rank `1/(r+1)^0.7` + intra-rank Zipfian skew |
| `hot_experts` | Bimodal: ~1–2 hot experts/rank absorb bulk; ~25% empty |
| `lognormal` | Global `LogNormal(0, sigma)` popularity (`--lognormal-sigma`) |
| `hot_last_rank` | Last rank absorbs `--hot-mass` (default 0.8) of all routes |
| `idle_half` | Odd ranks receive 0 routes (tests idle-receiver fast path) |
| `local_heavy` / `remote_heavy` | Rank-scope locality (`--local-fraction` vs `1 - local_fraction`) |
| `intra_node_heavy` / `cross_node_heavy` | Node-scope locality using `gpus_per_node` |
| `weak_uneven` / `strong_uneven` | Persistent + rotating destination/expert hotspots (`--frame` rotates) |

Add `--volume ragged` to test deterministic ragged per-rank active token counts (preserving the global token budget `world_size * tokens_per_rank` with capacity `tokens + max(1, tokens // 4)`).

## Timing Methodology & Verification

- **No per-iteration barriers or stream syncs**: iterations are pipelined back-to-back on a single non-default CUDA stream with pre-materialized CUDA events, synchronizing once after the loop.
- **CUDA Graph modes (`--graph`)**:
  - `none`: eager pipelined execution with per-phase (`dispatch`, `compute`, `combine`) event breakdown for unfused backends.
  - `mlp`: captures only the local compute step (unfused backends), preserving per-phase timing.
  - `layer`: captures `--graph-batch` (default `10`) back-to-back full-layer calls per replay to amortize launch skew; elapsed time is normalized per call. Supports `--graph-timing isolated|steady-state`.
- **Reporting**: slowest-rank `median_us`, `p95_us`, `mean_us`, `min_us`, `max_us`, throughput (`tokens/s`), split-half/75%-prefix stability flags, expert load imbalance, and realized `[src][dst]` per-GPU route & token traffic matrices.
- **Verification (`--check`)**: element-wise reference comparison with BF16 partial rounding slack on (1) initial input, (2) mutated input (catches stale dispatch/graph buffers), and (3) post-timing replay output. Strictly JSON-safe (`allow_nan=False`).

## Plotting JSON Summaries

```bash
python -m mscclpp_benchmark.moe_bench.plot \
  --inputs out/unfused_t*.json out/megamoe_t*.json --out-dir out/figures
```

## Adding a Custom Backend

```python
from mscclpp_benchmark.moe_bench import MoELayerBackend, register_backend

class CustomMoELayer(MoELayerBackend):
    def setup(self, inputs, topk_ids, topk_weights, *, active_tokens=None, local_counts=None): ...
    def run_layer(self, inputs, topk_ids, topk_weights, *, events=None): ...
    def metadata(self): return {"layer_backend": "custom"}
    def close(self): ...

register_backend("custom", CustomMoELayer)
```
