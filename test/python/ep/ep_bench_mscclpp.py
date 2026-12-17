# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from __future__ import annotations

import gc
import os
import torch

from ep_bench_common import (
    simulated_gemm_output,
    validate_combine_output_mpi,
    sum_matching_kernel_us,
)
from ep_bench_timing import parse_mrc_stage_timings, staged_kernel_us


def parse_kineto_kernels(key_averages):
    """Map a kineto key_averages() table to (dispatch_us, combine_us) for mscclpp
    LL, which runs a single dispatch kernel and a single combine kernel with the
    phase word in each function name. Template-arg stripping in the shared helper
    matters here because the combine kernel is templated on DispatchLayout
    (combineKernel<.., RANK_MAJOR>)."""
    entries = list(key_averages)
    results = []
    for phase in ("dispatch", "combine"):
        staged = staged_kernel_us(entries, phase)
        results.append(staged if staged is not None else sum_matching_kernel_us(entries, (phase,)))
    return tuple(results)


def _make_comm_group(comm):
    from mscclpp import CommGroup

    return CommGroup(torch_group=comm.torch_group) if hasattr(comm, "torch_group") else CommGroup(mpi_comm=comm)


def _stage_rank_major_validation(dispatch_out, *, direct_send):
    tokens = simulated_gemm_output(dispatch_out).float()
    valid_rows = (
        torch.arange(tokens.shape[1], device=tokens.device)[None, :] < dispatch_out.layout.num_tokens_per_rank[:, None]
    )
    if direct_send:
        valid_slots = valid_rows[..., None] & (dispatch_out.weights != 0)
        staged = torch.where(valid_slots[..., None], tokens.unsqueeze(-2), 0.0)
    else:
        local_weights = torch.where(valid_rows[..., None], dispatch_out.weights, 0.0).sum(dim=-1, keepdim=True)
        staged = torch.where(valid_rows[..., None], tokens * local_weights, 0.0)
    dispatch_out.combine_input_buffer.copy_(staged.to(torch.bfloat16))
    return dispatch_out.combine_input_buffer


# ============================================================================
# Backend: mscclpp EP (MoECommunicator).
# ============================================================================
def _setup_mscclpp_latency(args, comm, rank, num_ranks, inputs):
    import mscclpp.ep as ep

    input_samples = inputs if isinstance(inputs, list) else [inputs]
    x, topk_idx, topk_weights, _ = input_samples[0]
    num_tokens, hidden = args.num_tokens, args.hidden
    num_experts, num_topk = args.num_experts, args.num_topk
    num_local_experts = num_experts // num_ranks
    num_blocks = args.num_sms or 130

    num_rdma_bytes = 0  # not exposed by current mscclpp API; 0 over the CUDA-IPC path
    if rank == 0:
        print(
            f"[cfg] backend=mscclpp algorithm=LATENCY num_ranks={num_ranks} tokens/rank={num_tokens} "
            f"hidden={hidden} num_experts={num_experts} top_k={num_topk} "
            f"num_blocks={num_blocks} warmup={args.num_warmup} iters={args.num_iters} "
            f"num_rdma_bytes={num_rdma_bytes}",
            flush=True,
        )

    ep_group = _make_comm_group(comm)
    cross_domain = ep_group.nranks_per_ipc_domain < num_ranks
    staged_mrc = cross_domain and os.environ.get("MSCCLPP_EP_MRC") == "1"
    if staged_mrc and rank == 0:
        print(
            "[cfg] mscclpp MRC ownership=Exclusive receive_visibility="
            f"{os.environ.get('MSCCLPP_EP_MRC_RECEIVE_VISIBILITY', 'explicit')} "
            f"window_depth={os.environ.get('MSCCLPP_EP_MRC_WINDOW_DEPTH', '1')} "
            f"qps_per_peer={args.qps_per_peer} staged_control_blocks=1 "
            f"staged_worker_block_limit={os.environ.get('MSCCLPP_EP_MRC_WORKER_BLOCKS', 'auto')} "
            "staged_worker_blocks=runtime_capped_by_budget_residency_sms_and_token_groups",
            flush=True,
        )
    combine_mode = {
        "rank_local_reduce": ep.CombineMode.RANK_LOCAL_REDUCE,
        "direct_send": ep.CombineMode.DIRECT_SEND,
    }[args.combine_mode]
    if args.ep_layout == "token_major":
        raise ValueError("MSCCL++ latency mode supports expert_major or rank_major layout")
    rank_major = args.ep_layout == "rank_major" or (args.ep_layout is None and cross_domain)
    output_layout = ep.DispatchLayout.RANK_MAJOR if rank_major else ep.DispatchLayout.EXPERT_MAJOR
    dispatch_quant = ep.QuantConfig(format=ep.DispatchDataType.FP8_E4M3) if args.dispatch_dtype == "fp8_e4m3" else None
    if rank_major and dispatch_quant is not None:
        raise ValueError("rank-major output supports BF16 dispatch only")
    dispatch_dtype = torch.float8_e4m3fn if dispatch_quant is not None else torch.bfloat16
    combine_inter_domain_dtype = torch.bfloat16 if args.combine_inter_domain_dtype == "bf16" else torch.float32
    moe_comm = ep.MoECommunicator(
        ep.MoECommunicatorConfig(
            comm=ep_group,
            num_experts=num_experts,
            hidden_size=hidden,
            topk=num_topk,
            max_tokens_per_rank=num_tokens,
            mode=ep.MoEMode.LATENCY,
            num_blocks=args.num_sms or None,
            combine_mode=combine_mode,
            output_layout=output_layout,
            invalid_token_expert_id=num_experts,
            quant=dispatch_quant,
            qps_per_peer=args.qps_per_peer,
            n_tokens_per_chunk=args.n_tokens_per_chunk,
            combine_inter_domain_dtype=combine_inter_domain_dtype,
        )
    )
    assert moe_comm.is_available()
    if rank == 0:
        print(
            f"[cfg] mscclpp MoECommunicator is_internode={cross_domain} "
            f"ipc_domain={ep_group.nranks_per_ipc_domain} dispatch_dtype={args.dispatch_dtype} "
            f"combine_mode={args.combine_mode} combine_inter_domain_dtype={args.combine_inter_domain_dtype} "
            f"qps_per_peer={args.qps_per_peer} n_tokens_per_chunk={args.n_tokens_per_chunk} "
            f"cuda_graph={args.cuda_graph}",
            flush=True,
        )
        print(f"[cfg] mscclpp output_layout={'rank_major' if rank_major else 'expert_major'}", flush=True)

    # Hoist output tensors out of the timed loop (the communicator owns its
    # src_info/layout_range/count buffers internally).
    output_buffer = (
        None
        if rank_major
        else torch.empty((num_local_experts, num_ranks * num_tokens, hidden), dtype=dispatch_dtype, device="cuda")
    )
    expert_output_initialized = False
    out = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device="cuda")

    def _dispatch():
        # Full (send+recv) LL dispatch inline on the stream; returns (dispatch_out, handle).
        return moe_comm.dispatch(x, topk_idx, topk_weights, output_buffer=output_buffer)

    def _combine(dispatch_out, handle):
        nonlocal expert_output_initialized
        # Rank-major MoE writes directly into the runtime-owned registered output
        # buffer. Pre-fill it once to benchmark communication without timing a copy.
        combine_input = dispatch_out.combine_input_buffer
        if combine_input is None:
            combine_input = simulated_gemm_output(dispatch_out)
        elif not expert_output_initialized:
            combine_input.normal_()
            expert_output_initialized = True
        moe_comm.combine(combine_input, handle, out=out)

    # Optional one-time correctness check (mirrors test_latency_multirank / test_ep_hierarchical).
    if args.validate:
        v_dispatch_out, v_handle = _dispatch()
        v_out = torch.empty_like(out)
        validation_input = simulated_gemm_output(v_dispatch_out)
        if v_dispatch_out.combine_input_buffer is not None:
            # Rank-major combine reads the runtime-owned registered buffer, so the
            # simulated expert output has to be staged into it first (pre-weighted
            # for rank_local_reduce; per-slot unweighted for direct_send).
            validation_input = _stage_rank_major_validation(
                v_dispatch_out, direct_send=combine_mode == ep.CombineMode.DIRECT_SEND
            )
        moe_comm.combine(validation_input, v_handle, out=v_out)
        torch.cuda.synchronize()
        if dispatch_quant is None:
            x_f = x.float()
            domain = ep_group.nranks_per_ipc_domain if cross_domain else num_ranks
            num_domains = num_ranks // domain
            my_domain = rank // domain
            domain_sums = [torch.zeros_like(x_f) for _ in range(num_domains)]
            if combine_mode == ep.CombineMode.RANK_LOCAL_REDUCE:
                # Rank-local reduce rounds each destination rank's partial sum to
                # BF16 before intra-domain FP32 accumulation and cross-domain transfer.
                peers = torch.div(topk_idx, num_local_experts, rounding_mode="floor")
                valid = topk_idx >= 0
                for destination_rank in range(num_ranks):
                    if rank_major:
                        selected = valid & (peers == destination_rank)
                        if not selected.any():
                            continue
                        rank_weight = torch.where(selected, topk_weights, 0.0).sum(dim=-1, keepdim=True)
                        rank_partial = torch.where(
                            selected.any(dim=-1, keepdim=True),
                            (x_f * rank_weight).to(torch.bfloat16).float(),
                            0.0,
                        )
                    else:
                        rank_partial = torch.zeros_like(x_f)
                        for j in range(num_topk):
                            selected = (topk_idx[:, j] >= 0) & (topk_idx[:, j] // num_local_experts == destination_rank)
                            weight_j = topk_weights[:, j].masked_fill(~selected, 0.0).view(-1, 1)
                            rank_partial = torch.addcmul(rank_partial, x_f, weight_j)
                        rank_partial = rank_partial.to(torch.bfloat16).float()
                    domain_sums[destination_rank // domain] += rank_partial
            else:
                for j in range(num_topk):
                    valid_j = topk_idx[:, j] >= 0
                    weight_j = topk_weights[:, j].masked_fill(~valid_j, 0.0).view(-1, 1)
                    contrib = x_f * weight_j
                    if cross_domain:
                        peer_dom = torch.div(topk_idx[:, j], num_local_experts, rounding_mode="floor") // domain
                        for d in range(num_domains):
                            domain_sums[d] += torch.where((valid_j & (peer_dom == d))[:, None], contrib, 0.0)
                    else:
                        domain_sums[0] = torch.addcmul(domain_sums[0], x_f, weight_j)
            expected_f = domain_sums[my_domain]
            for d in range(num_domains):
                if d == my_domain:
                    continue
                remote = domain_sums[d]
                if combine_inter_domain_dtype == torch.bfloat16:
                    remote = remote.to(torch.bfloat16).float()
                expected_f = expected_f + remote
            gdiff = validate_combine_output_mpi(
                v_out,
                expected_f.to(torch.bfloat16),
                comm,
                exact=args.combine_mode == "direct_send" and not cross_domain,
            )
            if rank == 0:
                print(f"[validate] mscclpp combine OK max|got-expected|={gdiff:.4e}", flush=True)
        else:
            assert torch.isfinite(v_out).all().item(), "FP8 LL combine produced NaN/Inf"
            if rank == 0:
                print("[validate] mscclpp combine finite OK", flush=True)

    state = {
        "moe": moe_comm,
        "inputs": input_samples,
        "obuf": output_buffer,
        "out": out,
        "grp": ep_group,
    }

    # Eager ops (also the fallback if the harness graph capture fails). dispatch
    # returns (dispatch_out, handle); combine consumes them.
    def dispatch_fn():
        return _dispatch()

    def combine_fn(dout):
        dispatch_out, handle = dout
        _combine(dispatch_out, handle)

    # Capture-safe ops for the harness's single-graph capture: dispatch+combine run
    # as ONE graph (one replay does both, so combine_fn becomes a no-op), matching
    # the NCCL-EP / DeepEP path and how a real serving stack replays a fused MoE
    # step. Per-kernel kineto times are unaffected by the single vs two-graph
    # choice; only the host-level per-phase split changes (combine host timer folds
    # into dispatch). combine consumes the dispatch output produced in the same
    # capture, shared via the _cap holder.
    graph_spec = None
    if args.cuda_graph:
        _cap = {}

        def _graph_pre_capture():
            nonlocal expert_output_initialized
            dout = _cap.get("out")
            if dout is not None and dout.combine_input_buffer is not None and not expert_output_initialized:
                dout.combine_input_buffer.normal_()
                expert_output_initialized = True

        def _graph_dispatch():
            _cap["out"], _cap["handle"] = moe_comm.dispatch(x, topk_idx, topk_weights, output_buffer=output_buffer)

        def _graph_combine():
            combine_input = _cap["out"].combine_input_buffer
            if combine_input is None:
                combine_input = simulated_gemm_output(_cap["out"])
            moe_comm.combine(combine_input, _cap["handle"], out=out)

        graph_spec = {
            "pre_capture": _graph_pre_capture,
            "dispatch": _graph_dispatch,
            "combine": _graph_combine,
            "on_fail": None,
        }

    def teardown():
        if graph_spec is not None:
            _cap.clear()
        torch.cuda.synchronize()
        moe_comm.close()
        state.clear()
        gc.collect()

    return {
        "dispatch": dispatch_fn,
        "combine": combine_fn,
        "kineto_combine_prepare": dispatch_fn,
        "kineto_dispatch_complete": combine_fn if cross_domain else None,
        "kineto_stage_parser": parse_mrc_stage_timings if staged_mrc else None,
        "teardown": teardown,
        "barrier": None,
        "graph": graph_spec,
    }


# ============================================================================
# Backend: mscclpp EP throughput mode.
# ============================================================================
def _setup_mscclpp_throughput(args, comm, rank, num_ranks, inputs):
    import mscclpp.ep as ep

    x, topk_idx, topk_weights, _ = inputs
    num_tokens, hidden = args.num_tokens, args.hidden
    num_experts, num_topk = args.num_experts, args.num_topk
    num_blocks = args.num_sms or 20
    if args.ep_layout == "expert_major":
        raise ValueError("MSCCL++ throughput mode supports token_major or rank_major layout")
    output_layout = ep.DispatchLayout.RANK_MAJOR if args.ep_layout == "rank_major" else ep.DispatchLayout.TOKEN_MAJOR

    if rank == 0:
        print(
            f"[cfg] backend=mscclpp algorithm=THROUGHPUT layout={output_layout} "
            f"num_ranks={num_ranks} tokens/rank={num_tokens} hidden={hidden} "
            f"num_experts={num_experts} top_k={num_topk} num_blocks={num_blocks} "
            f"warmup={args.num_warmup} iters={args.num_iters}",
            flush=True,
        )

    ep_group = _make_comm_group(comm)
    moe_comm = ep.MoECommunicator(
        ep.MoECommunicatorConfig(
            comm=ep_group,
            num_experts=num_experts,
            hidden_size=hidden,
            topk=num_topk,
            max_tokens_per_rank=num_tokens,
            mode=ep.MoEMode.THROUGHPUT,
            num_blocks=args.num_sms or None,
            output_layout=output_layout,
        )
    )
    assert moe_comm.is_available()

    if args.validate:
        dispatch_out, handle = moe_comm.dispatch(x, topk_idx, topk_weights)
        got = moe_comm.combine(simulated_gemm_output(dispatch_out), handle)
        torch.cuda.synchronize()
        assert torch.isfinite(got).all().item(), "mscclpp throughput combine produced NaN/Inf"
        if output_layout == ep.DispatchLayout.RANK_MAJOR:
            ref_comm = ep.MoECommunicator(
                ep.MoECommunicatorConfig(
                    comm=ep_group,
                    num_experts=num_experts,
                    hidden_size=hidden,
                    topk=num_topk,
                    max_tokens_per_rank=num_tokens,
                    mode=ep.MoEMode.THROUGHPUT,
                    num_blocks=args.num_sms or None,
                    output_layout=ep.DispatchLayout.TOKEN_MAJOR,
                )
            )
            try:
                ref_dispatch_out, ref_handle = ref_comm.dispatch(x, topk_idx, topk_weights)
                ref = ref_comm.combine(simulated_gemm_output(ref_dispatch_out), ref_handle)
                torch.cuda.synchronize()
            finally:
                ref_comm.close()
            diff = validate_combine_output_mpi(got, ref, comm, exact=True)
            if rank == 0:
                print(f"[validate] mscclpp throughput rank-major bit-exact max|diff|={diff:.4e}", flush=True)
        elif rank == 0:
            print("[validate] mscclpp throughput token-major combine finite OK", flush=True)

    prepare_handle = moe_comm.prepare(topk_idx)

    def dispatch_fn():
        return moe_comm.dispatch(x, topk_idx, topk_weights, prepare_handle=prepare_handle)

    def combine_fn(dout):
        dispatch_out, handle = dout
        moe_comm.combine(dispatch_out.tokens, handle)

    graph_spec = None
    if args.cuda_graph:
        captured = {}

        def graph_dispatch():
            captured["out"], captured["handle"] = moe_comm.dispatch(
                x, topk_idx, topk_weights, prepare_handle=prepare_handle
            )

        def graph_combine():
            moe_comm.combine(captured["out"].tokens, captured["handle"])

        graph_spec = {
            "dispatch": graph_dispatch,
            "combine": graph_combine,
            "on_fail": None,
        }

    state = {"moe": moe_comm, "grp": ep_group}

    def teardown():
        torch.cuda.synchronize()
        moe_comm.close()
        state.clear()
        gc.collect()

    return {
        "dispatch": dispatch_fn,
        "combine": combine_fn,
        "teardown": teardown,
        "barrier": None,
        "graph": graph_spec,
    }


def setup_mscclpp(args, comm, rank, num_ranks, inputs):
    """Set up the MSCCL++ backend selected by ``--mode``."""
    if args.mode == "latency":
        return _setup_mscclpp_latency(args, comm, rank, num_ranks, inputs)
    return _setup_mscclpp_throughput(args, comm, rank, num_ranks, inputs)
