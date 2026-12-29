# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Ascend-friendly Qwen PLE short convolution."""

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

PLE_BLOCK_C = 512
PLE_NUM_WARPS = 8


@triton.jit
def _store_ple_conv_output(
    acc,
    residual_ptr,
    outer_residual_ptr,
    output_t,
    c_offs,
    c_mask,
    out_ok,
    C: tl.constexpr,
    FUSE_RESIDUAL: tl.constexpr,
):
    # F.conv1d materializes its output dtype before SiLU and residual additions.
    conv = acc.to(residual_ptr.dtype.element_ty).to(tl.float32)
    y = conv * tl.sigmoid(conv)
    conv_output = tl.where(out_ok, y, 0.0).to(residual_ptr.dtype.element_ty)
    ple_output = conv_output
    if FUSE_RESIDUAL:
        residual = tl.load(
            residual_ptr + output_t * C + c_offs,
            mask=c_mask,
            other=0.0,
        )
        ple_output = (residual + conv_output).to(residual_ptr.dtype.element_ty)
        outer_residual = tl.load(
            outer_residual_ptr + output_t * C + c_offs,
            mask=c_mask,
            other=0.0,
        )
        ple_output = outer_residual.to(tl.float32) + ple_output.to(tl.float32)
    tl.store(
        residual_ptr + output_t * C + c_offs,
        ple_output,
        mask=c_mask,
    )


# Dilated short convolution
@triton.jit(do_not_specialize=["num_reqs", "bs_iters", "has_token_map"])
def _ple_conv_kernel(
    x_ptr,
    state_ptr,
    w_ptr,
    residual_ptr,
    outer_residual_ptr,
    state_idx_ptr,
    qsl_ptr,
    has_init_ptr,
    token_idx_ptr,
    has_token_map,
    num_reqs,
    bs_iters,
    state_idx_stride,
    state_bs,
    state_ws,
    state_cs,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    STATE_LEN: tl.constexpr,
    DILATION: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    NULL_STATE_ID: tl.constexpr,
    FUSE_RESIDUAL: tl.constexpr,
):
    t = tl.program_id(0)
    pid_c = tl.program_id(1)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    # Mixed batches map logical rows back to the original token order.
    output_t = tl.load(token_idx_ptr + t, mask=has_token_map, other=t).to(tl.int64)

    # Locate the request containing this token.
    lo = tl.full([], 1, tl.int32)
    hi = tl.full([], num_reqs + 1, tl.int32)
    for _ in range(bs_iters):
        mid = (lo + hi) // 2
        qmid = tl.load(qsl_ptr + mid, mask=mid <= num_reqs, other=0)
        pred = qmid <= t
        lo = tl.where(pred, mid + 1, lo)
        hi = tl.where(pred, hi, mid)
    r = tl.minimum(lo - 1, num_reqs - 1)
    q_start = tl.load(qsl_ptr + r)
    j = (t - q_start).to(tl.int32)
    total_real = tl.load(qsl_ptr + num_reqs)
    in_range = t < total_real

    sid = tl.load(state_idx_ptr + r * state_idx_stride).to(tl.int64)
    state_ok = sid != NULL_STATE_ID
    sid_safe = tl.where(state_ok, sid, 0)
    has_init = tl.load(has_init_ptr + r, mask=state_ok, other=0) != 0
    read_state = state_ok & has_init
    out_ok = in_range & state_ok

    # state[sid, w, c] may be a strided view into a shared pool.
    base_state = state_ptr + sid_safe * state_bs
    acc = tl.zeros([BLOCK_C], tl.float32)
    for k in tl.static_range(0, KERNEL_SIZE):
        h = j + DILATION * k
        from_state = h <= STATE_LEN - 1
        state_tap = tl.full([BLOCK_C], 0, state_ptr.dtype.element_ty)
        if from_state:
            state_tap = tl.load(
                base_state + h * state_ws + c_offs * state_cs,
                mask=c_mask & read_state,
                other=0.0,
            )
        input_t = q_start + h - STATE_LEN
        input_t = tl.load(
            token_idx_ptr + input_t,
            mask=has_token_map & out_ok & (~from_state),
            other=input_t,
        ).to(tl.int64)
        input_tap = tl.load(
            x_ptr + input_t * C + c_offs,
            mask=c_mask & out_ok & (~from_state),
            other=0.0,
        )
        tap = tl.where(from_state, state_tap, input_tap).to(tl.float32)
        weight = tl.load(
            w_ptr + k * C + c_offs,
            mask=c_mask,
            other=0.0,
        ).to(tl.float32)
        acc += weight * tap

    _store_ple_conv_output(acc, residual_ptr, outer_residual_ptr, output_t, c_offs, c_mask, out_ok, C, FUSE_RESIDUAL)


@triton.jit(do_not_specialize=["has_token_map"])
def _ple_conv_decode_kernel(
    x_ptr,
    state_ptr,
    w_ptr,
    residual_ptr,
    outer_residual_ptr,
    state_idx_ptr,
    has_init_ptr,
    token_idx_ptr,
    has_token_map,
    state_idx_stride,
    state_bs,
    state_ws,
    state_cs,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    STATE_LEN: tl.constexpr,
    DILATION: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    HAS_INIT: tl.constexpr,
    NULL_STATE_ID: tl.constexpr,
    FUSE_RESIDUAL: tl.constexpr,
):
    t = tl.program_id(0)
    c_offs = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    output_t = tl.load(token_idx_ptr + t, mask=has_token_map, other=t).to(tl.int64)
    sid = tl.load(state_idx_ptr + t * state_idx_stride).to(tl.int64)
    state_ok = sid != NULL_STATE_ID
    sid_safe = tl.where(state_ok, sid, 0)
    if HAS_INIT:
        has_init = tl.load(has_init_ptr + t, mask=state_ok, other=0) != 0
    else:
        has_init = state_ok
    read_state = state_ok & has_init
    base_state = state_ptr + sid_safe * state_bs

    acc = tl.zeros([BLOCK_C], tl.float32)
    for k in tl.static_range(0, KERNEL_SIZE):
        h = DILATION * k
        if h < STATE_LEN:
            tap = tl.load(
                base_state + h * state_ws + c_offs * state_cs,
                mask=c_mask & read_state,
                other=0.0,
            ).to(tl.float32)
        else:
            tap = tl.load(
                x_ptr + output_t * C + c_offs,
                mask=c_mask & state_ok,
                other=0.0,
            ).to(tl.float32)
        weight = tl.load(
            w_ptr + k * C + c_offs,
            mask=c_mask,
            other=0.0,
        ).to(tl.float32)
        acc += weight * tap

    _store_ple_conv_output(acc, residual_ptr, outer_residual_ptr, output_t, c_offs, c_mask, state_ok, C, FUSE_RESIDUAL)

    # Decode has one program per request and channel block, so state writeback
    # can share the convolution launch.
    decode_input = tl.load(
        x_ptr + output_t * C + c_offs,
        mask=c_mask & state_ok,
        other=0.0,
    )
    for i in tl.static_range(0, STATE_LEN):
        if i < STATE_LEN - 1:
            next_state = tl.load(
                base_state + (i + 1) * state_ws + c_offs * state_cs,
                mask=c_mask & state_ok & has_init,
                other=0.0,
            )
        else:
            next_state = decode_input
        tl.store(
            base_state + i * state_ws + c_offs * state_cs,
            next_state,
            mask=c_mask & state_ok,
        )


# Write back separately so every token reads the old state.
@triton.jit(do_not_specialize=["has_token_map"])
def _ple_conv_writeback_kernel(
    x_ptr,
    state_ptr,
    state_idx_ptr,
    qsl_ptr,
    has_init_ptr,
    token_idx_ptr,
    has_token_map,
    state_idx_stride,
    state_bs,
    state_ws,
    state_cs,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    STATE_LEN: tl.constexpr,
    NULL_STATE_ID: tl.constexpr,
):
    r = tl.program_id(0)
    pid_c = tl.program_id(1)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    sid = tl.load(state_idx_ptr + r * state_idx_stride).to(tl.int64)
    state_ok = sid != NULL_STATE_ID
    if not state_ok:
        return

    q_start = tl.load(qsl_ptr + r)
    q_end = tl.load(qsl_ptr + r + 1)
    qlen = (q_end - q_start).to(tl.int32)
    if qlen <= 0:
        return

    has_init = tl.load(has_init_ptr + r) != 0
    src_ok = state_ok & has_init

    base_state = state_ptr + sid * state_bs
    for i in tl.static_range(0, STATE_LEN):
        m = qlen + i
        from_state = m <= STATE_LEN - 1
        state_value = tl.load(
            base_state + m * state_ws + c_offs * state_cs,
            mask=c_mask & from_state & src_ok,
            other=0.0,
        )
        input_t = q_start + m - STATE_LEN
        input_t = tl.load(
            token_idx_ptr + input_t,
            mask=has_token_map & (~from_state),
            other=input_t,
        ).to(tl.int64)
        input_value = tl.load(
            x_ptr + input_t * C + c_offs,
            mask=c_mask & (~from_state),
            other=0.0,
        )
        value = tl.where(from_state, state_value, input_value)
        tl.store(
            base_state + i * state_ws + c_offs * state_cs,
            value,
            mask=c_mask,
        )


# Speculative (MTP) short convolution. Unlike decode, each request may span
# multiple speculative tokens, so we (1) binary-search query_start_loc to map a
# token back to its request, (2) roll the state window back to the last accepted
# token via slot_off, and (3) write state back in a separate kernel so every
# token reads the old state (avoids races between programs of the same request).
@triton.jit(do_not_specialize=["num_reqs", "bs_iters", "has_token_map"])
def _ple_conv_spec_kernel(
    x_ptr,
    state_ptr,
    w_ptr,
    residual_ptr,
    outer_residual_ptr,
    state_idx_ptr,
    qsl_ptr,
    num_acc_ptr,
    token_idx_ptr,
    has_token_map,
    num_reqs,
    bs_iters,
    state_idx_stride,
    state_bs,
    state_ws,
    state_cs,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    STATE_LEN: tl.constexpr,
    DILATION: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    NULL_STATE_ID: tl.constexpr,
    FUSE_RESIDUAL: tl.constexpr,
):
    t = tl.program_id(0)
    pid_c = tl.program_id(1)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    output_t = tl.load(token_idx_ptr + t, mask=has_token_map, other=t).to(tl.int64)

    # Locate the request containing this token via binary search over qsl.
    lo = tl.full([], 1, tl.int32)
    hi = tl.full([], num_reqs + 1, tl.int32)
    for _ in range(bs_iters):
        mid = (lo + hi) // 2
        qmid = tl.load(qsl_ptr + mid, mask=mid <= num_reqs, other=0)
        pred = qmid <= t
        lo = tl.where(pred, mid + 1, lo)
        hi = tl.where(pred, hi, mid)
    r = tl.minimum(lo - 1, num_reqs - 1)
    q_start = tl.load(qsl_ptr + r)
    j = (t - q_start).to(tl.int32)
    total_real = tl.load(qsl_ptr + num_reqs)
    in_range = t < total_real

    # Roll back draft state to the last accepted token.
    num_acc = tl.load(num_acc_ptr + r)
    slot_off = tl.minimum(tl.maximum(num_acc - 1, 0), SPEC_QUERY_LEN - 1).to(tl.int32)

    sid = tl.load(state_idx_ptr + r * state_idx_stride).to(tl.int64)
    state_ok = sid != NULL_STATE_ID
    sid_safe = tl.where(state_ok, sid, 0)
    read_state = state_ok
    out_ok = in_range

    base_state = state_ptr + sid_safe * state_bs
    acc = tl.zeros([BLOCK_C], tl.float32)
    for k in tl.static_range(0, KERNEL_SIZE):
        h = j + DILATION * k
        from_state = h <= STATE_LEN - 1
        state_tap = tl.load(
            base_state + (h + slot_off) * state_ws + c_offs * state_cs,
            mask=c_mask & read_state & from_state,
            other=0.0,
        )
        input_t = q_start + h - STATE_LEN
        input_t = tl.load(
            token_idx_ptr + input_t,
            mask=has_token_map & out_ok & (~from_state),
            other=input_t,
        ).to(tl.int64)
        input_tap = tl.load(
            x_ptr + input_t * C + c_offs,
            mask=c_mask & out_ok & (~from_state),
            other=0.0,
        )
        tap = tl.where(from_state, state_tap, input_tap).to(tl.float32)
        weight = tl.load(
            w_ptr + k * C + c_offs,
            mask=c_mask,
            other=0.0,
        ).to(tl.float32)
        acc += weight * tap

    _store_ple_conv_output(acc, residual_ptr, outer_residual_ptr, output_t, c_offs, c_mask, out_ok, C, FUSE_RESIDUAL)


@triton.jit(do_not_specialize=["has_token_map"])
def _ple_conv_spec_writeback_kernel(
    x_ptr,
    state_ptr,
    state_idx_ptr,
    qsl_ptr,
    num_acc_ptr,
    token_idx_ptr,
    has_token_map,
    state_idx_stride,
    state_bs,
    state_ws,
    state_cs,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    STATE_LEN: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    STATE_WIDTH: tl.constexpr,
    NULL_STATE_ID: tl.constexpr,
):
    r = tl.program_id(0)
    pid_c = tl.program_id(1)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    sid = tl.load(state_idx_ptr + r * state_idx_stride).to(tl.int64)
    state_ok = sid != NULL_STATE_ID
    if not state_ok:
        return

    q_start = tl.load(qsl_ptr + r)
    q_end = tl.load(qsl_ptr + r + 1)
    qlen = (q_end - q_start).to(tl.int32)
    num_acc = tl.load(num_acc_ptr + r)
    # Use the same rollback window as the output kernel.
    slot_off = tl.minimum(tl.maximum(num_acc - 1, 0), SPEC_QUERY_LEN - 1).to(tl.int32)
    shift = 1

    src_ok = state_ok
    base_state = state_ptr + sid * state_bs
    for i in tl.static_range(0, STATE_WIDTH):
        m = shift + i
        from_state = m <= STATE_LEN - 1
        # Short or graph-padded spec chunks preserve the unused state tail.
        do_write = i < STATE_LEN + qlen - 1
        state_value = tl.load(
            base_state + (slot_off + m) * state_ws + c_offs * state_cs,
            mask=c_mask & from_state & src_ok,
            other=0.0,
        )
        input_t = q_start + m - STATE_LEN
        input_t = tl.load(
            token_idx_ptr + input_t,
            mask=has_token_map & (~from_state) & do_write,
            other=input_t,
        ).to(tl.int64)
        input_value = tl.load(
            x_ptr + input_t * C + c_offs,
            mask=c_mask & (~from_state) & do_write,
            other=0.0,
        )
        value = tl.where(from_state, state_value, input_value)
        tl.store(
            base_state + i * state_ws + c_offs * state_cs,
            value,
            mask=c_mask & do_write,
        )


def ple_conv_spec(
    inputs: torch.Tensor,
    residual: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weights: torch.Tensor,
    state_indices: torch.Tensor,
    outer_residual: torch.Tensor | None,
    *,
    dilation: int,
    query_start_loc: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    has_initial_states: torch.Tensor | None = None,
    spec_query_len: int = 1,
    token_indices: torch.Tensor | None = None,
) -> None:
    """Run speculative short conv with channel-contiguous weights and a
    separate (race-free) state writeback."""
    if query_start_loc is None or num_accepted_tokens is None:
        raise ValueError("query_start_loc and num_accepted_tokens are required for spec decode")
    BLOCK_C = PLE_BLOCK_C
    T, C = inputs.shape
    K = conv_weights.shape[1]
    state_len = (K - 1) * dilation
    state_width = state_len + spec_query_len - 1
    if token_indices is not None:
        T = token_indices.numel()
    if conv_state.shape[2] != C or conv_state.shape[1] < state_width:
        raise ValueError(
            f"conv_state must have shape [slots, window, channels], with channels={C} and window >= {state_width}"
        )
    state_bs, state_ws, state_cs = conv_state.stride()
    num_reqs = state_indices.numel()
    binary_search_iters = max(num_reqs, 1).bit_length()

    state_idx_stride = state_indices.stride(0)
    weights_by_tap = conv_weights.transpose(0, 1).contiguous()

    _ple_conv_spec_kernel[(T, triton.cdiv(C, BLOCK_C))](
        inputs,
        conv_state,
        weights_by_tap,
        residual,
        outer_residual,
        state_indices,
        query_start_loc,
        num_accepted_tokens,
        token_indices if token_indices is not None else state_indices,
        token_indices is not None,
        num_reqs,
        binary_search_iters,
        state_idx_stride,
        state_bs,
        state_ws,
        state_cs,
        C=C,
        BLOCK_C=BLOCK_C,
        STATE_LEN=state_len,
        DILATION=dilation,
        KERNEL_SIZE=K,
        SPEC_QUERY_LEN=spec_query_len,
        NULL_STATE_ID=NULL_BLOCK_ID,
        FUSE_RESIDUAL=outer_residual is not None,
        num_warps=PLE_NUM_WARPS,
    )
    _ple_conv_spec_writeback_kernel[(num_reqs, triton.cdiv(C, BLOCK_C))](
        inputs,
        conv_state,
        state_indices,
        query_start_loc,
        num_accepted_tokens,
        token_indices if token_indices is not None else state_indices,
        token_indices is not None,
        state_idx_stride,
        state_bs,
        state_ws,
        state_cs,
        C=C,
        BLOCK_C=BLOCK_C,
        STATE_LEN=state_len,
        SPEC_QUERY_LEN=spec_query_len,
        STATE_WIDTH=state_width,
        NULL_STATE_ID=NULL_BLOCK_ID,
        num_warps=PLE_NUM_WARPS,
    )


@triton.jit
def _ple_conv_tiled_prefill_kernel(
    x_ptr,
    state_ptr,
    w_ptr,
    residual_ptr,
    outer_res_ptr,
    state_idx_ptr,
    qsl_ptr,
    has_init_ptr,
    num_reqs,
    state_idx_stride,
    state_bs,
    state_ws,
    state_cs,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_T: tl.constexpr,
    STATE_LEN: tl.constexpr,
    DILATION: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    NULL_STATE_ID: tl.constexpr,
    FUSE_RESIDUAL: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    """Persistent phase-strided sliding-window PLE prefill conv (K=4, arbitrary DILATION)."""
    pid = tl.program_id(0)
    num_c_blocks = C // BLOCK_C
    c_offs = tl.arange(0, BLOCK_C)

    for r in range(num_reqs):
        q_start = tl.load(qsl_ptr + r)
        q_end = tl.load(qsl_ptr + r + 1)
        req_len = q_end - q_start
        sid = tl.load(state_idx_ptr + r * state_idx_stride).to(tl.int64)
        state_ok = sid != NULL_STATE_ID
        sid_safe = tl.where(state_ok, sid, 0)
        has_init = tl.load(has_init_ptr + r, mask=state_ok, other=0) != 0
        read_state = state_ok & has_init
        base_state = state_ptr + sid_safe * state_bs

        n_t_tiles = (req_len + BLOCK_T - 1) // BLOCK_T
        total_tiles = n_t_tiles * num_c_blocks

        tile_id = pid
        while tile_id < total_tiles:
            t_tile = tile_id // num_c_blocks
            c_blk = tile_id % num_c_blocks
            c_idx = c_blk * BLOCK_C + c_offs
            c_mask = c_idx < C

            w0 = tl.load(w_ptr + 0 * C + c_idx, mask=c_mask, other=0.0).to(tl.float32)
            w1 = tl.load(w_ptr + 1 * C + c_idx, mask=c_mask, other=0.0).to(tl.float32)
            w2 = tl.load(w_ptr + 2 * C + c_idx, mask=c_mask, other=0.0).to(tl.float32)
            w3 = tl.load(w_ptr + 3 * C + c_idx, mask=c_mask, other=0.0).to(tl.float32)

            j_tile0 = t_tile * BLOCK_T
            t_end = tl.minimum(j_tile0 + BLOCK_T, req_len)

            for phase in tl.static_range(DILATION):
                j = j_tile0 + phase
                if j < t_end:
                    h0 = j
                    if h0 < STATE_LEN:
                        p0 = tl.load(
                            base_state + h0 * state_ws + c_idx * state_cs,
                            mask=c_mask & read_state,
                            other=0.0,
                        ).to(tl.float32)
                    else:
                        p0 = tl.load(
                            x_ptr + (q_start + h0 - STATE_LEN).to(tl.int64) * C + c_idx,
                            mask=c_mask & state_ok,
                            other=0.0,
                        ).to(tl.float32)

                    h1 = j + DILATION
                    if h1 < STATE_LEN:
                        p1 = tl.load(
                            base_state + h1 * state_ws + c_idx * state_cs,
                            mask=c_mask & read_state,
                            other=0.0,
                        ).to(tl.float32)
                    else:
                        p1 = tl.load(
                            x_ptr + (q_start + h1 - STATE_LEN).to(tl.int64) * C + c_idx,
                            mask=c_mask & state_ok,
                            other=0.0,
                        ).to(tl.float32)

                    h2 = j + 2 * DILATION
                    if h2 < STATE_LEN:
                        p2 = tl.load(
                            base_state + h2 * state_ws + c_idx * state_cs,
                            mask=c_mask & read_state,
                            other=0.0,
                        ).to(tl.float32)
                    else:
                        p2 = tl.load(
                            x_ptr + (q_start + h2 - STATE_LEN).to(tl.int64) * C + c_idx,
                            mask=c_mask & state_ok,
                            other=0.0,
                        ).to(tl.float32)

                    while j < t_end:
                        t_abs = (q_start + j).to(tl.int64)
                        p3 = tl.load(x_ptr + t_abs * C + c_idx, mask=c_mask & state_ok, other=0.0).to(tl.float32)
                        acc = w0 * p0 + w1 * p1 + w2 * p2 + w3 * p3
                        conv = acc.to(tl.bfloat16).to(tl.float32)
                        y = conv * tl.sigmoid(conv)
                        conv_out = tl.where(state_ok, y, 0.0).to(tl.bfloat16)
                        if FUSE_RESIDUAL:
                            res = tl.load(residual_ptr + t_abs * C + c_idx, mask=c_mask, other=0.0)
                            ple_out = (res + conv_out).to(tl.bfloat16)
                            outer = tl.load(outer_res_ptr + t_abs * C + c_idx, mask=c_mask, other=0.0)
                            ple_out = (outer.to(tl.float32) + ple_out.to(tl.float32)).to(tl.bfloat16)
                        else:
                            ple_out = conv_out
                        tl.store(residual_ptr + t_abs * C + c_idx, ple_out, mask=c_mask)
                        p0 = p1
                        p1 = p2
                        p2 = p3
                        j += DILATION

            tile_id += NUM_PROGS


@triton.jit
def _ple_gate_persistent_kernel(
    key_ptr,
    value_ptr,
    hidden_ptr,
    nk_ptr,
    nq_ptr,
    ncw_ptr,
    gated_ptr,
    normed_ptr,
    T,
    key_rs,
    value_rs,
    eps,
    H: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    """Persistent AIV PLE gate: caches per-branch norm weights once per core."""
    pid = tl.program_id(0)
    s = pid % HC
    worker_id = pid // HC
    workers_per_branch = (NUM_PROGS - s + HC - 1) // HC

    lanes = tl.arange(0, BLOCK_H)
    mask = lanes < H
    offs = s * H + lanes
    dtype: tl.constexpr = key_ptr.dtype.element_ty

    nk1 = 1.0 + tl.load(nk_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    nq1 = 1.0 + tl.load(nq_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    ncw1 = 1.0 + tl.load(ncw_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    t = worker_id
    while t < T:
        t64 = t.to(tl.int64)
        k = tl.load(key_ptr + t64 * key_rs + offs, mask=mask, other=0.0).to(tl.float32)
        q = tl.load(hidden_ptr + t64 * HC * H + offs, mask=mask, other=0.0).to(tl.float32)

        k_n = (k * tl.rsqrt(tl.sum(k * k) / H + eps) * nk1).to(dtype)
        q_n = (q * tl.rsqrt(tl.sum(q * q) / H + eps) * nq1).to(dtype)
        products = (k_n.to(tl.float32) * q_n.to(tl.float32)).to(dtype)
        dot = tl.sum(products.to(tl.float32)).to(dtype).to(tl.float32)
        d = (dot / tl.sqrt(float(H))).to(dtype).to(tl.float32)
        sign = tl.where(d < 0, -1.0, 0.0)
        sign = tl.where(d > 0, 1.0, sign)
        magnitude = tl.sqrt(tl.maximum(tl.abs(d), 1e-6)).to(dtype)
        g = tl.sigmoid(sign * magnitude).to(dtype).to(tl.float32)

        v = tl.load(value_ptr + t64 * value_rs + lanes, mask=mask, other=0.0).to(tl.float32)
        gated = (g * v).to(dtype)
        gf = gated.to(tl.float32)
        normed = (gf * tl.rsqrt(tl.sum(gf * gf) / H + eps) * ncw1).to(dtype)

        tl.store(gated_ptr + t64 * HC * H + offs, gated, mask=mask)
        tl.store(normed_ptr + t64 * HC * H + offs, normed, mask=mask)
        t += workers_per_branch


def ple_gate_persistent(
    key: torch.Tensor,
    value: torch.Tensor,
    hidden: torch.Tensor,
    norm_key_w: torch.Tensor,
    norm_query_w: torch.Tensor,
    norm_conv_w: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

    num_tokens = hidden.shape[0]
    h = value.shape[-1]
    hc = hidden.shape[-1] // h
    gated = torch.empty_like(hidden)
    normed = torch.empty_like(hidden)
    num_progs = min(get_vectorcore_num(), num_tokens * hc)
    if num_progs >= hc:
        num_progs = (num_progs // hc) * hc
    _ple_gate_persistent_kernel[(num_progs,)](
        key,
        value,
        hidden,
        norm_key_w,
        norm_query_w,
        norm_conv_w,
        gated,
        normed,
        num_tokens,
        key.stride(0),
        value.stride(0),
        eps,
        H=h,
        HC=hc,
        BLOCK_H=triton.next_power_of_2(h),
        NUM_PROGS=num_progs,
    )
    return gated, normed


def ple_conv_prefill(
    inputs: torch.Tensor,
    residual: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weights: torch.Tensor,
    state_indices: torch.Tensor,
    outer_residual: torch.Tensor | None,
    *,
    dilation: int,
    query_start_loc: torch.Tensor | None = None,
    has_initial_states: torch.Tensor | None = None,
    token_indices: torch.Tensor | None = None,
    write_back: bool = True,
) -> None:
    """Write activated convolution into residual and optionally update state.
    A non-None outer_residual enables both fused residual additions.
    """
    BLOCK_C = PLE_BLOCK_C
    T, C = inputs.shape
    K = conv_weights.shape[1]
    state_len = (K - 1) * dilation
    if token_indices is not None:
        T = token_indices.numel()
    if conv_state.shape[2] != C or conv_state.shape[1] < state_len:
        raise ValueError(
            f"conv_state must have shape [slots, window, channels], with channels={C} and window >= {state_len}"
        )
    state_bs, state_ws, state_cs = conv_state.stride()

    if query_start_loc is None or has_initial_states is None:
        raise ValueError("query_start_loc and has_initial_states are required for prefill")
    num_reqs = state_indices.numel()
    binary_search_iters = max(num_reqs, 1).bit_length()

    # Pure-prefill indices can be a strided block-table column view.
    state_idx_stride = state_indices.stride(0)

    weights_by_tap = conv_weights.transpose(0, 1).contiguous()
    if (
        dilation in (1, 2, 3, 4)
        and token_indices is None
        and K == 4
        and T >= 64
        and inputs.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and inputs.is_contiguous()
        and residual.is_contiguous()
        and (outer_residual is None or (outer_residual.dtype == torch.bfloat16 and outer_residual.is_contiguous()))
        and C % 1024 == 0
    ):
        from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

        num_progs = get_vectorcore_num()
        block_c = 2048 if C % 2048 == 0 else 1024
        block_t = 64 if dilation >= 3 else 32
        _ple_conv_tiled_prefill_kernel[(num_progs,)](
            inputs,
            conv_state,
            weights_by_tap,
            residual,
            outer_residual if outer_residual is not None else residual,
            state_indices,
            query_start_loc,
            has_initial_states,
            num_reqs,
            state_idx_stride,
            state_bs,
            state_ws,
            state_cs,
            C=C,
            BLOCK_C=block_c,
            BLOCK_T=block_t,
            STATE_LEN=state_len,
            DILATION=dilation,
            KERNEL_SIZE=K,
            NULL_STATE_ID=NULL_BLOCK_ID,
            FUSE_RESIDUAL=outer_residual is not None,
            NUM_PROGS=num_progs,
        )
    else:
        # Constexpr flags eliminate accesses to optional None arguments. Without a
        # token map, state_indices is an unused but device-resident placeholder.
        _ple_conv_kernel[(T, triton.cdiv(C, BLOCK_C))](
            inputs,
            conv_state,
            weights_by_tap,
            residual,
            outer_residual,
            state_indices,
            query_start_loc,
            has_initial_states,
            token_indices if token_indices is not None else state_indices,
            token_indices is not None,
            num_reqs,
            binary_search_iters,
            state_idx_stride,
            state_bs,
            state_ws,
            state_cs,
            C=C,
            BLOCK_C=BLOCK_C,
            STATE_LEN=state_len,
            DILATION=dilation,
            KERNEL_SIZE=K,
            FUSE_RESIDUAL=outer_residual is not None,
            NULL_STATE_ID=NULL_BLOCK_ID,
            num_warps=PLE_NUM_WARPS,
        )
    if not write_back:
        return

    _ple_conv_writeback_kernel[(num_reqs, triton.cdiv(C, BLOCK_C))](
        inputs,
        conv_state,
        state_indices,
        query_start_loc,
        has_initial_states,
        token_indices if token_indices is not None else state_indices,
        token_indices is not None,
        state_idx_stride,
        state_bs,
        state_ws,
        state_cs,
        C=C,
        BLOCK_C=BLOCK_C,
        STATE_LEN=state_len,
        NULL_STATE_ID=NULL_BLOCK_ID,
        num_warps=PLE_NUM_WARPS,
    )


def ple_conv_decode(
    inputs: torch.Tensor,
    residual: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weights: torch.Tensor,
    state_indices: torch.Tensor,
    outer_residual: torch.Tensor | None,
    *,
    dilation: int,
    query_start_loc: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    has_initial_states: torch.Tensor | None = None,
    spec_query_len: int = 1,
    token_indices: torch.Tensor | None = None,
) -> None:
    """Run decode with channel-contiguous weights and fused state writeback."""
    T, C = inputs.shape
    if token_indices is not None:
        T = token_indices.numel()
    kernel_size = conv_weights.shape[1]
    state_len = (kernel_size - 1) * dilation
    if conv_state.shape[2] != C or conv_state.shape[1] < state_len:
        raise ValueError(
            f"conv_state must have shape [slots, window, channels], with channels={C} and window >= {state_len}"
        )
    state_bs, state_ws, state_cs = conv_state.stride()
    weights_by_tap = conv_weights.transpose(0, 1).contiguous()
    _ple_conv_decode_kernel[(T, triton.cdiv(C, PLE_BLOCK_C))](
        inputs,
        conv_state,
        weights_by_tap,
        residual,
        outer_residual,
        state_indices,
        has_initial_states if has_initial_states is not None else state_indices,
        token_indices if token_indices is not None else state_indices,
        token_indices is not None,
        state_indices.stride(0),
        state_bs,
        state_ws,
        state_cs,
        C=C,
        BLOCK_C=PLE_BLOCK_C,
        STATE_LEN=state_len,
        DILATION=dilation,
        KERNEL_SIZE=kernel_size,
        HAS_INIT=has_initial_states is not None,
        NULL_STATE_ID=NULL_BLOCK_ID,
        FUSE_RESIDUAL=outer_residual is not None,
        num_warps=PLE_NUM_WARPS,
    )
