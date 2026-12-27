# SPDX-License-Identifier: Apache-2.0
"""Replace vLLM's 5-kernel NPU fallback in greedy_argmax with AscendC AIV kernel."""

import os
import sys

import torch
import vllm.v1.worker.gpu.sample.greedy_argmax as _greedy_argmax_mod

from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

_ORIG_GREEDY_ARGMAX = _greedy_argmax_mod.greedy_argmax
_MAX_ROWS = 256
_NUM_CORES = 48
_WORKSPACES: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_workspace(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    idx = device.index if device.index is not None else torch.npu.current_device()
    ws = _WORKSPACES.get(idx)
    if ws is not None:
        return ws
    if hasattr(torch.npu, "is_current_stream_capturing") and torch.npu.is_current_stream_capturing():
        return None
    ws = (
        torch.empty((_MAX_ROWS, _NUM_CORES), dtype=torch.float32, device=device),
        torch.empty((_MAX_ROWS, _NUM_CORES), dtype=torch.int32, device=device),
        torch.zeros((1024,), dtype=torch.int32, device=device),
    )
    _WORKSPACES[idx] = ws
    return ws


def _ascend_greedy_argmax(logits: torch.Tensor) -> torch.Tensor:
    if (
        os.environ.get("VLLM_ASCEND_DISABLE_ASCENDC_ARGMAX", "0") != "1"
        and logits.device.type == "npu"
        and get_ascend_device_type() == AscendDeviceType.A3
        and hasattr(torch.ops, "_C_ascend")
        and hasattr(torch.ops._C_ascend, "fused_greedy_argmax")
        and logits.dtype in (torch.float32, torch.bfloat16)
        and logits.ndim == 2
        and logits.is_contiguous()
        and 0 < logits.shape[0] <= _MAX_ROWS
        and logits.shape[1] >= 4096
        and not torch.compiler.is_compiling()
    ):
        ws = _get_workspace(logits.device)
        if ws is not None:
            return torch.ops._C_ascend.fused_greedy_argmax(logits, ws[0], ws[1], ws[2])
    return _ORIG_GREEDY_ARGMAX(logits)


_greedy_argmax_mod.greedy_argmax = _ascend_greedy_argmax
for _mod_name in (
    "vllm.v1.worker.gpu.spec_decode.speculator",
    "vllm.v1.worker.gpu.spec_decode.dspark.speculator",
):
    _mod = sys.modules.get(_mod_name)
    if _mod is not None and getattr(_mod, "greedy_argmax", None) is _ORIG_GREEDY_ARGMAX:
        _mod.greedy_argmax = _ascend_greedy_argmax
