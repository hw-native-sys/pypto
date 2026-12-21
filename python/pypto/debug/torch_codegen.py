# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Emit executable PyTorch code from PyPTO IR for debugging and numerical verification."""

import keyword
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import torch

import pypto.language as pl
from pypto import DataType
from pypto import ir as _ir
from pypto._function_attrs import DUAL_AIV_DISPATCH_ATTR
from pypto.pypto_core import backend as _backend
from pypto.pypto_core import ir as _ir_core

# ---------------------------------------------------------------------------
# DataType -> torch dtype string
# ---------------------------------------------------------------------------
_DTYPE_MAP: dict[str, str] = {
    "fp16": "torch.float16",
    "fp32": "torch.float32",
    "fp64": "torch.float64",
    "bfloat16": "torch.bfloat16",
    "int8": "torch.int8",
    "int16": "torch.int16",
    "int32": "torch.int32",
    "int64": "torch.int64",
    "uint8": "torch.uint8",
    "uint16": "torch.int32",  # torch has no uint16; upcast
    "uint32": "torch.int64",  # torch has no uint32; upcast
    "uint64": "torch.int64",  # torch has no uint64; best-effort
    "bool": "torch.bool",
    "index": "torch.int64",
}


def _torch_dtype(dt: DataType) -> str:
    if dt in (DataType.FP4E2M1X2, DataType.FP4E1M2X2):
        raise ValueError(
            "torch_codegen does not implement packed FP4 encoding or decoding; "
            "use an independent byte-level reference for FP4 verification"
        )
    return _DTYPE_MAP.get(str(dt), "torch.float32")


def _validate_reference_type(typ: _ir.Type) -> None:
    if (
        isinstance(typ, _ir.TensorType)
        and typ.tensor_view is not None
        and typ.tensor_view.layout
        in (
            _ir.TensorLayout.NCHW,
            _ir.TensorLayout.NHWC,
            _ir.TensorLayout.NCDHW,
            _ir.TensorLayout.NC1HWC0,
        )
    ):
        raise ValueError("torch_codegen does not implement convolution-layout writeback")
    if isinstance(typ, (_ir.TensorType, _ir.TileType, _ir.BufferType, _ir.ScalarType)):
        _torch_dtype(typ.dtype)
    elif isinstance(typ, _ir.TupleType):
        for element in typ.types:
            _validate_reference_type(element)
    elif isinstance(typ, _ir.MultiBufferType):
        _validate_reference_type(typ.element_type)


def _reference_call_kwargs(op: _ir.Call, arg_strs: list[str], a5_fixpipe: bool) -> dict[str, Any]:
    op_name = op.op.name
    args = op.args
    kw = dict(op.kwargs) if op.kwargs else {}
    if op_name == _ir.get_op("tile.load").name:
        view = getattr(args[0].type, "tensor_view", None)
        if view is not None and view.layout == _ir.TensorLayout.NZ:
            kw["_nz"] = True
            kw["_nz_c0"] = view.c0
    elif op_name == _ir.get_op("tile.mrgsort_format2").name and len(args) == 7:
        # Only literal trailing zeros disable channels. An enabled runtime length
        # of zero is invalid and must not change the source mask.
        lengths = cast(_ir.MakeTuple, args[4]).elements
        kw["_ways"] = sum(not isinstance(n, _ir.ConstInt) or n.value != 0 for n in lengths)
    elif op_name == _ir.get_op("tile.store").name:
        src, dst = args[0].type, args[2].type
        if (
            a5_fixpipe
            and isinstance(src, _ir.TileType)
            and isinstance(dst, _ir.TensorType)
            and src.dtype in (DataType.FP32, DataType.INT32)
            and dst.dtype in (DataType.FP32, DataType.FP16, DataType.BF16, DataType.INT8, DataType.UINT8)
        ):
            kw["_a5_acc_dtype"] = _torch_dtype(src.dtype)
        if isinstance(src, _ir.TileType) and src.memory_space in (_ir.MemorySpace.Vec, _ir.MemorySpace.Mat):
            kw["_dma_copy"] = True
        if len(args) > 3 and isinstance(args[3], _ir.MakeTuple):
            kw["_partition"] = arg_strs[3]
        dest_view = getattr(dst, "tensor_view", None)
        if dest_view is not None and dest_view.layout == _ir.TensorLayout.NZ:
            kw["_nz"] = True
            kw["_nz_c0"] = dest_view.c0
        if len(args) >= 4:
            control = args[-1].type
            if isinstance(control, _ir.ScalarType):
                kw["_runtime_scale" if control.dtype == DataType.FP32 else "_packed_scale"] = arg_strs[-1]
            elif isinstance(control, _ir.TileType):
                kw["_packed_scale"] = arg_strs[-1]
        if (
            "_packed_scale" in kw
            and isinstance(dst, _ir.TensorType)
            and dst.dtype in (DataType.HF8, DataType.FP8E4M3FN)
        ):
            raise ValueError("torch_codegen does not implement packed FIXPIPE control words for FP8 stores")
    return kw


def _validate_reference_call(op: _ir.Call, backend: _backend.Backend | None) -> None:
    op_name = op.op.name
    args = op.args
    _validate_reference_type(op.type)
    if op_name == _ir.get_op("tile.sort32").name and (
        len(args) != 3 or not isinstance(args[2].type, _ir.ScalarType)
    ):
        raise ValueError("torch_codegen only supports tile.sort32 with explicit repeat_times")
    is_extract = op_name == _ir.get_op("tile.extract").name
    if len(args) == 5 and is_extract and isinstance(args[4].type, _ir.ScalarType):
        if args[4].type.dtype != DataType.FP32:
            raise ValueError("torch_codegen does not implement packed FIXPIPE control words for tile.extract")
    if op_name == _ir.get_op("tile.assemble").name:
        kwargs = dict(op.kwargs or ())
        if len(args) == 4 or "pre_quant" in kwargs or kwargs.get("pre_relu", False):
            raise ValueError("torch_codegen does not implement FIXPIPE epilogues for tile.assemble")
    if op_name == _ir.get_op("tile.move").name and (
        (op.kwargs and "pre_quant" in dict(op.kwargs))
        or (len(args) == 2 and isinstance(args[1].type, _ir.ScalarType))
    ):
        raise ValueError("torch_codegen does not implement scalar FIXPIPE conversion for tile.move")
    if len(args) == 2 and op_name == _ir.get_op("tile.move").name:
        raise ValueError(f"torch_codegen does not implement per-channel FIXPIPE conversion for {op_name}")
    if len(args) == 5 and is_extract and isinstance(args[4].type, _ir.TileType):
        raise ValueError(f"torch_codegen does not implement per-channel FIXPIPE conversion for {op_name}")
    if backend is not None and is_extract:
        result = backend.check_op_support(op)
        if result.status == _backend.OpSupportStatus.Unsupported:
            raise ValueError(result.reason)


# ---------------------------------------------------------------------------
# Comparison type int -> Python operator
# ---------------------------------------------------------------------------
_CMP_OPS: dict[int, str] = {
    0: "==",  # EQ
    1: "!=",  # NE
    2: "<",  # LT
    3: "<=",  # LE
    4: ">",  # GT
    5: ">=",  # GE
}

_SSA_SUFFIX_RE = re.compile(r"__ssa_v\d+$")

# ---------------------------------------------------------------------------
# Preamble inserted at top of every generated script
# ---------------------------------------------------------------------------
_PREAMBLE = """\
import torch
import threading
import time
import traceback
from collections import defaultdict, deque

_PIPE_WAIT_TIMEOUT_SEC = 10.0
_MIXED_KERNEL_TIMEOUT_SEC = 30.0

_GROUP_META = {}
_thread_local = threading.local()
_runtime_cancel_event = None


def _set_subblock_idx(idx):
    _thread_local.subblock_idx = int(idx)


def _get_subblock_idx():
    return int(getattr(_thread_local, "subblock_idx", 0))


def _set_runtime_cancel_event(event):
    global _runtime_cancel_event
    _runtime_cancel_event = event


def _get_runtime_cancel_event():
    return _runtime_cancel_event


def _copy_region_attrs(src, dst):
    valid_shape = getattr(src, "_pypto_valid_shape", None)
    full_shape = getattr(src, "_pypto_full_shape", None)
    if valid_shape is not None:
        dst._pypto_valid_shape = tuple(int(s) for s in valid_shape)
    if full_shape is not None:
        dst._pypto_full_shape = tuple(int(s) for s in full_shape)
    return dst


# pto-isa TileSplitAxis codes carried by the cross-core ``split`` attr:
# 0 = no split, 1 = up/down, 2 = left/right, 3 / 4 = the same two axes over an
# ODD extent (lane 0 takes the ceil half, lane 1 the floor one).
_SPLIT_CODES = (1, 2, 3, 4)


def _is_odd_split(split):
    return split in (3, 4)


class _PipeQueues:
    def __init__(self):
        self.c2v_dtype = None
        self.pre_relu = False
        self.to_aiv = deque()
        # Split queue keys are physical AIVs. Logical band selection must not
        # change which producer/consumer FIFO frame advances.
        self.to_aiv_split = {c: {0: deque(), 1: deque()} for c in _SPLIT_CODES}
        self.to_aiv_dual_nosplit = {0: deque(), 1: deque()}
        self.to_aic = deque()
        self.to_aic_split = {c: {0: deque(), 1: deque()} for c in _SPLIT_CODES}
        self.to_aic_dual_nosplit = {0: deque(), 1: deque()}


class _CrossCoreRuntime:
    def __init__(self):
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self.reset()

    def reset(self, no_split_dual_aiv_dispatch=False):
        with self._cv:
            self._no_split_dual_aiv_dispatch = bool(no_split_dual_aiv_dispatch)
            # Independent frontend IDs own independent queues in both
            # directions, including split and dual-AIV dispatch modes.
            self._pipes = defaultdict(_PipeQueues)
            self._cv.notify_all()

    def snapshot(self, pipe_id=0):
        with self._lock:
            return self._snapshot_locked(pipe_id)

    def notify_all(self):
        with self._cv:
            self._cv.notify_all()

    def initialize_c2v_pipe(self, dtype, pre_relu=False, pipe_id=0):
        with self._cv:
            queues = self._pipes[int(pipe_id)]
            queues.c2v_dtype = dtype
            queues.pre_relu = bool(pre_relu)

    def _snapshot_locked(self, pipe_id=0):
        queues = self._pipes[int(pipe_id)]
        return {
            "pipe_id": int(pipe_id),
            "no_split_dual_aiv_dispatch": self._no_split_dual_aiv_dispatch,
            "to_aiv": len(queues.to_aiv),
            "to_aiv_dual_nosplit": {
                0: len(queues.to_aiv_dual_nosplit[0]),
                1: len(queues.to_aiv_dual_nosplit[1]),
            },
            "to_aiv_split": {
                c: {0: len(queues.to_aiv_split[c][0]), 1: len(queues.to_aiv_split[c][1])}
                for c in _SPLIT_CODES
            },
            "to_aic": len(queues.to_aic),
            "to_aic_dual_nosplit": {
                0: len(queues.to_aic_dual_nosplit[0]),
                1: len(queues.to_aic_dual_nosplit[1]),
            },
            "to_aic_split": {
                c: {0: len(queues.to_aic_split[c][0]), 1: len(queues.to_aic_split[c][1])}
                for c in _SPLIT_CODES
            },
        }

    def _wait_for_locked(self, predicate, op_name, split, lane, pipe_id=0):
        deadline = time.monotonic() + _PIPE_WAIT_TIMEOUT_SEC
        while not predicate():
            cancel_event = _get_runtime_cancel_event()
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError(
                    f"{op_name} cancelled (split={split}, lane={lane}); "
                    f"pipe_state={self._snapshot_locked(pipe_id)}"
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(
                    f"{op_name} timeout (split={split}, lane={lane}); "
                    f"pipe_state={self._snapshot_locked(pipe_id)}"
                )
            self._cv.wait(timeout=min(0.05, remaining))

    @staticmethod
    def _split_tile(tile, split, lane_stride=None, *, valid_shape=None):
        # Partition a pushed tile between the two AIV lanes exactly the way the
        # compiler did: lane L owns [L * S, L * S + S) of the split axis, where S
        # is the partition stride (`lane_stride` when a ragged boundary was
        # rebalanced, else the ceil half of the physical box). The split CODE
        # states how the two lanes' VALID extents relate — equal for 1/2, one
        # apart for the _ODD codes 3/4 — so it is validated against those
        # extents, not against the physical box, which stays even in the common
        # "even box, odd valid extent" case.
        dim = 0 if split in (1, 3) else 1
        size = int(tile.shape[dim])
        # Two distinct quantities: every lane's PHYSICAL box is the ceil half of
        # the pushed tile (that is the buffer the compiler typed), while the
        # partition STRIDE only says where lane 1's data begins — they differ
        # exactly when a ragged boundary was rebalanced (box 16, stride 7).
        box_half = (size + 1) // 2
        stride = int(lane_stride) if lane_stride else box_half
        if stride <= 0 or stride > box_half:
            raise ValueError(
                f"Split mode {split} got an out-of-range lane stride {stride} for a {size}-wide "
                f"axis (per-lane box {box_half})"
            )
        if valid_shape is None:
            valid_shape = getattr(tile, "_pypto_valid_shape", None)
        valid = int(valid_shape[dim]) if valid_shape is not None else size
        lane0 = min(valid, stride)
        lane1 = min(max(valid - stride, 0), stride)
        # Only the _ODD codes carry a contract worth checking here: they exist to
        # say "lane 1 is exactly one cell shorter". The even codes stay permissive
        # — this runtime is a semantic simulator, and it is the compiler
        # (split_axis::ShardSplitCode) that refuses lane extents pto-isa cannot
        # place.
        if _is_odd_split(split) and lane0 != lane1 + 1:
            raise ValueError(
                f"Split mode {split} requires lanes one cell apart, but a valid extent of {valid} "
                f"over stride {stride} gives {lane0} and {lane1}"
            )
        # Lane L takes a box_half-wide slice starting at L * stride, so both
        # payloads keep the physical shape the compiler gave the popped tile.
        if dim == 0:
            part0 = tile[:box_half, ...].clone()
            part1 = tile[stride : stride + box_half, ...].clone()
        else:
            part0 = tile[:, :box_half, ...].clone()
            part1 = tile[:, stride : stride + box_half, ...].clone()

        full_shape = getattr(tile, "_pypto_full_shape", None)
        if full_shape is not None:
            full0 = list(int(s) for s in full_shape)
            full1 = list(int(s) for s in full_shape)
            full0[dim] = min(full0[dim], box_half)
            full1[dim] = min(max(full1[dim] - stride, 0), box_half)
            part0._pypto_full_shape = tuple(full0)
            part1._pypto_full_shape = tuple(full1)

        if valid_shape is not None:
            valid0 = list(int(s) for s in valid_shape)
            valid1 = list(int(s) for s in valid_shape)
            valid0[dim] = lane0
            valid1[dim] = lane1
            part0._pypto_valid_shape = tuple(valid0)
            part1._pypto_valid_shape = tuple(valid1)

        return part0, part1

    @staticmethod
    def _merge_tile(part0, part1, split):
        dim = 0 if split in (1, 3) else 1
        merged = torch.cat([part0, part1], dim=dim)

        full0 = getattr(part0, "_pypto_full_shape", tuple(part0.shape))
        full1 = getattr(part1, "_pypto_full_shape", tuple(part1.shape))
        if len(full0) == len(full1):
            merged_full = list(int(s) for s in full0)
            merged_full[dim] = int(full0[dim]) + int(full1[dim])
            merged._pypto_full_shape = tuple(merged_full)

        valid0 = getattr(part0, "_pypto_valid_shape", tuple(part0.shape))
        valid1 = getattr(part1, "_pypto_valid_shape", tuple(part1.shape))
        if len(valid0) == len(valid1):
            merged_valid = list(int(s) for s in valid0)
            merged_valid[dim] = int(valid0[dim]) + int(valid1[dim])
            full_shape = getattr(merged, "_pypto_full_shape", None)
            if full_shape is not None:
                merged_valid = [min(v, int(f)) for v, f in zip(merged_valid, full_shape)]
            merged._pypto_valid_shape = tuple(merged_valid)

        return merged

    def push_to_aiv(self, tile, split, lane_stride=0, pipe_id=0, *, valid_shape=None):
        split = int(split)
        lane_stride = int(lane_stride)
        with self._cv:
            queues = self._pipes[int(pipe_id)]
            if queues.c2v_dtype is not None:
                valid_shape = None
            if valid_shape is not None:
                if split != 1 or lane_stride or tile.dtype != torch.float32:
                    raise ValueError("A5 valid-row partition requires an UP_DOWN split of an FP32 tile")
                rows, cols = _coerce_shape(valid_shape)
                if not 0 < rows <= tile.shape[0] or rows % 2 or cols != tile.shape[1]:
                    raise ValueError(
                        "A5 valid-row partition requires positive even rows within the tile and full columns"
                    )
                valid_shape = (rows, cols)
                lane_stride = rows // 2
            # Configuration follows the executed pipe initialization, so a
            # push delegated to an inline helper sees the same contract.
            if queues.c2v_dtype is not None:
                source = tile
                if queues.pre_relu:
                    tile = torch.maximum(tile, torch.zeros_like(tile))
                tile = _copy_region_attrs(source, tile.to(queues.c2v_dtype))
            if split == 0:
                if self._no_split_dual_aiv_dispatch:
                    queues.to_aiv_dual_nosplit[0].append(_copy_region_attrs(tile, tile.clone()))
                    queues.to_aiv_dual_nosplit[1].append(_copy_region_attrs(tile, tile.clone()))
                else:
                    queues.to_aiv.append(_copy_region_attrs(tile, tile.clone()))
            elif split in _SPLIT_CODES:
                frame = self._split_tile(tile, split, lane_stride, valid_shape=valid_shape)
                queues.to_aiv_split[split][0].append(frame)
                queues.to_aiv_split[split][1].append(frame)
            else:
                raise ValueError(f"Unsupported split mode for push_to_aiv: {split}")
            self._cv.notify_all()

    def pop_from_aic(self, split, pipe_id=0, aiv_subblockid=None):
        split = int(split)
        physical_lane = _get_subblock_idx()
        lane = physical_lane if aiv_subblockid is None else int(aiv_subblockid)
        with self._cv:
            queues = self._pipes[int(pipe_id)]
            if split == 0:
                if self._no_split_dual_aiv_dispatch:
                    if lane not in (0, 1):
                        raise ValueError(
                            f"No-split dual-dispatch tpop_from_aic requires lane in {{0,1}}, got {lane}"
                        )
                    queue = queues.to_aiv_dual_nosplit[lane]
                    self._wait_for_locked(lambda: len(queue) > 0, "tpop_from_aic", split, lane, pipe_id)
                    return queue.popleft()
                self._wait_for_locked(lambda: len(queues.to_aiv) > 0, "tpop_from_aic", split, lane, pipe_id)
                return queues.to_aiv.popleft()
            if split in _SPLIT_CODES:
                if lane not in (0, 1):
                    raise ValueError(f"Split tpop_from_aic requires lane in {{0,1}}, got {lane}")
                queue = queues.to_aiv_split[split][physical_lane]
                self._wait_for_locked(lambda: len(queue) > 0, "tpop_from_aic", split, physical_lane, pipe_id)
                part = queue.popleft()[lane]
                # Each physical AIV has independent local storage, even when
                # both readers choose the same logical band of a GM frame.
                return _copy_region_attrs(part, part.clone())
            raise ValueError(f"Unsupported split mode for pop_from_aic: {split}")

    def push_to_aic(self, tile, split, pipe_id=0, aiv_subblockid=None):
        split = int(split)
        if _is_odd_split(split):
            # pto-isa places lane 1's Vector -> Cube band at lane 1's own extent,
            # so the two only abut when the lanes are equal: there is no odd V2C
            # transport, and PTO codegen rejects these codes too.
            raise ValueError(f"Unsupported odd split mode for push_to_aic: {split}")
        physical_lane = _get_subblock_idx()
        lane = physical_lane if aiv_subblockid is None else int(aiv_subblockid)
        with self._cv:
            queues = self._pipes[int(pipe_id)]
            if split == 0:
                if self._no_split_dual_aiv_dispatch:
                    if lane not in (0, 1):
                        raise ValueError(
                            f"No-split dual-dispatch tpush_to_aic requires lane in {{0,1}}, got {lane}"
                        )
                    queues.to_aic_dual_nosplit[lane].append(_copy_region_attrs(tile, tile.clone()))
                else:
                    queues.to_aic.append(_copy_region_attrs(tile, tile.clone()))
            elif split in _SPLIT_CODES:
                if lane not in (0, 1):
                    raise ValueError(f"Split tpush_to_aic requires lane in {{0,1}}, got {lane}")
                payload = _copy_region_attrs(tile, tile.clone())
                queues.to_aic_split[split][physical_lane].append((lane, payload))
            else:
                raise ValueError(f"Unsupported split mode for push_to_aic: {split}")
            self._cv.notify_all()

    def pop_from_aiv(self, split, pipe_id=0):
        split = int(split)
        if _is_odd_split(split):
            raise ValueError(f"Unsupported odd split mode for pop_from_aiv: {split}")
        lane = _get_subblock_idx()
        with self._cv:
            queues = self._pipes[int(pipe_id)]
            if split == 0:
                if self._no_split_dual_aiv_dispatch:
                    lane0_q = queues.to_aic_dual_nosplit[0]
                    lane1_q = queues.to_aic_dual_nosplit[1]
                    self._wait_for_locked(
                        lambda: len(lane0_q) > 0 and len(lane1_q) > 0,
                        "tpop_from_aiv",
                        split,
                        lane,
                        pipe_id,
                    )
                    lane0_tile = lane0_q.popleft()
                    lane1_q.popleft()
                    return lane0_tile
                self._wait_for_locked(lambda: len(queues.to_aic) > 0, "tpop_from_aiv", split, lane, pipe_id)
                return queues.to_aic.popleft()
            if split in _SPLIT_CODES:
                lane0_q = queues.to_aic_split[split][0]
                lane1_q = queues.to_aic_split[split][1]
                self._wait_for_locked(
                    lambda: len(lane0_q) > 0 and len(lane1_q) > 0,
                    "tpop_from_aiv",
                    split,
                    lane,
                    pipe_id,
                )
                selection0, part0 = lane0_q.popleft()
                selection1, part1 = lane1_q.popleft()
                if selection0 == selection1:
                    raise ValueError(
                        f"Split tpop_from_aiv requires complementary logical lanes for each frame, "
                        f"got {selection0} and {selection1}"
                    )
                if selection0 == 1:
                    part0, part1 = part1, part0
                return self._merge_tile(part0, part1, split)
            raise ValueError(f"Unsupported split mode for pop_from_aiv: {split}")


_cross_core_rt = _CrossCoreRuntime()


def _run_mixed_kernels(group_name, meta, *args):
    aic_name = meta["aic"]
    aiv_name = meta["aiv"]
    split = int(meta.get("split", 0))
    dual_aiv_dispatch = bool(meta.get("dual_aiv_dispatch", False))
    num_aiv_lanes = 2 if split in _SPLIT_CODES or dual_aiv_dispatch else 1

    _cross_core_rt.reset(no_split_dual_aiv_dispatch=(split == 0 and dual_aiv_dispatch))
    aic_fn = globals().get(aic_name)
    aiv_fn = globals().get(aiv_name)
    if aic_fn is None or aiv_fn is None:
        raise RuntimeError(
            f"Mixed-kernel function lookup failed for {group_name}: "
            f"aic={aic_name!r}, aiv={aiv_name!r}"
        )

    run_cancel = threading.Event()
    _set_runtime_cancel_event(run_cancel)
    failures = []
    failure_lock = threading.Lock()
    results = {}
    results_lock = threading.Lock()

    def _runner(func, func_name, role, lane):
        try:
            _set_subblock_idx(0 if lane is None else lane)
            value = func(*args)
            with results_lock:
                results[(role, lane)] = value
        except Exception:
            if run_cancel.is_set():
                return
            with failure_lock:
                failures.append((func_name, lane, traceback.format_exc()))
        finally:
            _set_subblock_idx(0)

    try:
        threads = [
            threading.Thread(
                target=_runner,
                args=(aic_fn, aic_name, "aic", None),
                name=f"{group_name}-aic",
            )
        ]
        for lane in range(num_aiv_lanes):
            threads.append(
                threading.Thread(
                    target=_runner,
                    args=(aiv_fn, aiv_name, "aiv", lane),
                    name=f"{group_name}-aiv-lane{lane}",
                )
            )

        for t in threads:
            t.start()

        deadline = time.monotonic() + _MIXED_KERNEL_TIMEOUT_SEC
        for t in threads:
            remaining = max(0.0, deadline - time.monotonic())
            t.join(timeout=remaining)

        alive = [t.name for t in threads if t.is_alive()]
        timed_out = len(alive) > 0

        if timed_out or failures:
            run_cancel.set()
            _cross_core_rt.notify_all()
            for t in threads:
                if t.is_alive():
                    t.join(timeout=0.2)

        if timed_out:
            alive_after_cancel = [t.name for t in threads if t.is_alive()]
            if alive_after_cancel:
                alive = alive_after_cancel
            raise RuntimeError(
                f"Mixed-kernel execution timeout for {group_name}; "
                f"alive_threads={alive}; pipe_state={_cross_core_rt.snapshot()}"
            )
        if failures:
            fn, lane, tb = failures[0]
            raise RuntimeError(
                f"Mixed-kernel execution failed in {fn} (lane={lane}) for {group_name}\\n{tb}"
            )

        if ("aiv", 0) in results:
            return results[("aiv", 0)]
        non_none_keys = [f"{role}:{lane}" for (role, lane), value in results.items() if value is not None]
        if non_none_keys:
            raise RuntimeError(
                f"Mixed-kernel return contract violation for {group_name}; "
                f"expected aiv lane 0, got non-None returns from {non_none_keys}"
            )
        return None
    finally:
        _set_runtime_cancel_event(None)
        _set_subblock_idx(0)


def _run_group_call(group_name, *args):
    meta = _GROUP_META.get(group_name)
    if meta is None:
        return globals()[group_name](*args)
    return _run_mixed_kernels(group_name, meta, *args)

def _coerce_shape(shape):
    return tuple(int(s) for s in shape)

def _pad_scalar(tensor, pad_mode):
    if pad_mode == "zero":
        return 0
    if tensor.dtype.is_floating_point:
        finfo = torch.finfo(tensor.dtype)
        return finfo.min if pad_mode == "min" else finfo.max
    if tensor.dtype == torch.bool:
        return False if pad_mode == "min" else True
    iinfo = torch.iinfo(tensor.dtype)
    return iinfo.min if pad_mode == "min" else iinfo.max

def _mask_valid_region(tensor, shapes, valid_shape):
    shapes_t = _coerce_shape(shapes)
    valid_t = _coerce_shape(valid_shape) if valid_shape is not None else None
    if valid_t is not None:
        if valid_t != shapes_t:
            masked = tensor.new_zeros(shapes_t)
            valid_slices = tuple(slice(0, s) for s in valid_t)
            masked[valid_slices] = tensor[valid_slices]
            tensor = masked
        tensor._pypto_valid_shape = valid_t
        tensor._pypto_full_shape = shapes_t
    return tensor

def _tile_load(tensor, offsets, shapes, valid_shape=None, nz=False, nz_c0=None):
    offsets_t = _coerce_shape(offsets)
    shapes_t = _coerce_shape(shapes)
    slices = tuple(slice(o, o + s) for o, s in zip(offsets_t, shapes_t))
    if nz:
        c0 = nz_c0 or 32 // tensor.element_size()
        if len(shapes_t) == 5:
            panel = tensor[slices].transpose(-4, -3).transpose(-3, -2)
            tile = panel.reshape(shapes_t[0] * shapes_t[2] * 16, shapes_t[1] * c0)
            valid = _coerce_shape(valid_shape) if valid_shape is not None else shapes_t
            return _mask_valid_region(tile, tile.shape, (valid[0] * valid[2] * 16, valid[1] * c0))
        rows, cols = tensor.shape[-2:]
        boxes = tensor.reshape(*tensor.shape[:-2], cols // c0, rows // 16, 16, c0)
        tensor = boxes.transpose(-4, -3).transpose(-3, -2).reshape(tensor.shape)
    tile = tensor[slices].clone()
    actual_shape = tuple(tile.shape)
    # Pad to requested shape if source is smaller (boundary case)
    if actual_shape != shapes_t:
        padded = tile.new_zeros(shapes_t)
        pad_slices = tuple(slice(0, s) for s in actual_shape)
        padded[pad_slices] = tile
        tile = padded
    # Use provided valid_shape or fall back to the physical boundary; cap by actual data bounds.
    v_shape = _coerce_shape(valid_shape) if valid_shape is not None else actual_shape
    v_shape = tuple(min(v, a) for v, a in zip(v_shape, actual_shape))
    return _mask_valid_region(tile, shapes_t, v_shape)

def _fixpipe_word_multiplier(words, width, dtype):
    if isinstance(words, torch.Tensor):
        bits = words.to(torch.int64)
        if bits.ndim:
            bits = bits.reshape(-1)[:width]
    else:
        word = int(words)
        bits = torch.tensor(word if word < 1 << 63 else word - (1 << 64), dtype=torch.int64)
    # The ordinary FP32 multiplier occupies bits 0..31. Wider output has
    # no sign flag; signed INT8 sets bit 46. Other modes require an ISA model.
    expected_high = 1 << 14 if dtype == torch.int8 else 0
    if torch.any((bits >> 32) != expected_high):
        raise ValueError("torch_codegen does not implement these packed FIXPIPE mode bits")
    return bits.to(torch.int32).view(torch.float32)

def _tile_store(tile, offsets, output_tensor, atomic=0, scale=None, relu=False, partition=None, nz=False,
                a5_acc_dtype=None, packed_scale=None, dma_copy=False, nz_c0=None):
    offsets_t = _coerce_shape(offsets)
    valid_shape = getattr(tile, "_pypto_valid_shape", tuple(tile.shape))
    value = _buffer_read(tile, valid_shape)
    if relu:
        value = torch.relu(value)
    if dma_copy and value.dtype != output_tensor.dtype:
        if value.element_size() != output_tensor.element_size():
            raise ValueError("torch_codegen needs equal element widths for DMA bit reinterpretation")
        value = value.view(output_tensor.dtype)
    if packed_scale is not None:
        scale = _fixpipe_word_multiplier(packed_scale, value.shape[-1], output_tensor.dtype)
    if scale is not None:
        if a5_acc_dtype is not None:
            # A5 FIXPIPE reads the sign, exponent and top ten fraction bits of the FP32 scale.
            bits = torch.as_tensor(scale, dtype=torch.float32).view(torch.int32)
            scale = (bits & -8192).view(torch.float32)
        value = value.float() * scale
        dtype = output_tensor.dtype
        if dtype in (torch.int8, torch.uint8):
            limits = torch.iinfo(dtype)
            value = value.round().clamp(limits.min, limits.max)
        elif a5_acc_dtype != torch.float32:
            limit = torch.finfo(dtype).max
            value = value.clamp(-limit, limit)
        value = value.to(dtype)
    target = output_tensor
    if nz:
        c0 = nz_c0 or 32 // target.element_size()
        rows, cols = value.shape
        value = value.reshape(rows // 16, 16, cols // c0, c0).permute(2, 0, 1, 3)
        if target.ndim != 5 or tuple(target.shape[-2:]) != (16, c0):
            leading = target.shape[:-2]
            parent_rows, parent_cols = target.shape[-2:]
            target = target.view(*leading, parent_cols // c0, parent_rows // 16, 16, c0)
            offsets_t = (*offsets_t[:-2], offsets_t[-1] // c0, offsets_t[-2] // 16, 0, 0)
    if partition is not None and len(offsets_t) > 2 and not nz:
        value = value.reshape(_coerce_shape(partition))
    shape = (1,) * (len(offsets_t) - value.ndim) + tuple(value.shape)
    slices = tuple(slice(o, o + s) for o, s in zip(offsets_t, shape))
    if atomic:
        target[slices] += value.to(target.dtype)
    else:
        target[slices] = value
    return output_tensor

def _buffer_set_valid(buffer, valid_shape):
    buffer._pypto_valid_shape = tuple(int(s) for s in valid_shape)
    return buffer

def _buffer_alloc(pools, space, address, shape, dtype, valid_shape, dynamic_valid):
    dynamic = iter(dynamic_valid)
    valid = tuple(next(dynamic) if s < 0 else s for s in valid_shape)
    if address is None:
        buffer = torch.empty(shape, dtype=dtype)
    else:
        size = torch.empty((), dtype=dtype).element_size()
        for extent in shape:
            size *= extent
        buffer = pools[space][address:address + size].view(dtype).view(shape)
    return _buffer_set_valid(buffer, valid)

class _MatrixBuffer:
    # Each descriptor indexes shared physical bytes, including fractal relabels.
    def __init__(self, storage, shape, dtype, valid, row_major, inner_row_major, fractal):
        self.storage = storage.view(dtype)
        self.shape = shape
        self.dtype = dtype
        self._pypto_valid_shape = valid
        rows, cols = shape
        if fractal == 1024:
            br, bc = 16, 16
        elif inner_row_major:
            br, bc = 16, 32 // self.storage.element_size()
        else:
            br, bc = 32 // self.storage.element_size(), 16
        row = torch.arange(rows)[:, None]
        col = torch.arange(cols)[None, :]
        outer = ((row // br) * (cols // bc) + col // bc if row_major
                 else (col // bc) * (rows // br) + row // br)
        inner = (row % br) * bc + col % bc if inner_row_major else (col % bc) * br + row % br
        self.indices = outer * (br * bc) + inner

    def read(self, shape):
        return self.storage[self.indices[:shape[0], :shape[1]]]

    def write(self, data):
        self.storage[self.indices[:data.shape[0], :data.shape[1]]] = data.to(self.dtype)

def _matrix_alloc(pools, space, address, shape, dtype, valid, row_major, inner_row_major, fractal):
    size = shape[0] * shape[1] * torch.empty((), dtype=dtype).element_size()
    storage = (torch.empty(size, dtype=torch.uint8) if address is None
               else pools[space][address:address + size])
    return _MatrixBuffer(storage, shape, dtype, valid, row_major, inner_row_major, fractal)

class _PeerReserve:
    def __init__(self, size):
        self.storage = bytearray(size)
        self.next_slot = 0
        self.live = deque()

    def initialize(self, stride, depth):
        self.stride = stride
        self.depth = depth

    def pop(self, payload, shape, valid):
        if len(self.live) >= self.depth:
            raise ValueError("FIFO pop would overwrite a live borrow")
        count = shape[0] * shape[1]
        if count * payload.element_size() > self.stride:
            raise ValueError("FIFO payload does not fit in one slot")
        offset = self.next_slot * self.stride
        # Slot starts are byte addresses and need not be multiples of the payload element size.
        view = torch.frombuffer(self.storage, dtype=payload.dtype, count=count, offset=offset).view(shape)
        rows, cols = _coerce_shape(valid)
        view[:rows, :cols].copy_(payload[:rows, :cols])
        view._peer_reserve = self
        self.live.append(view)
        self.next_slot = (self.next_slot + 1) % self.depth
        return _buffer_set_valid(view, valid)

    def free(self, view):
        if not self.live or self.live[0] is not view:
            raise ValueError("FIFO free requires the oldest live borrow")
        self.live.popleft()

def _buffer_alloc_slots(allocate, count, stride, pools, space, address, *descriptor):
    return tuple(allocate(pools, space, None if address is None else address + slot * stride, *descriptor)
                 for slot in range(count))

def _matrix_reshape(source, shape, dtype, valid, row_major, inner_row_major, fractal):
    return _MatrixBuffer(source.storage.view(torch.uint8), shape, dtype, valid,
                         row_major, inner_row_major, fractal)

def _buffer_read(buffer, shape):
    if isinstance(buffer, _MatrixBuffer):
        return buffer.read(shape)
    return buffer[tuple(slice(0, int(s)) for s in shape)]

def _buffer_write(buffer, data):
    if isinstance(buffer, _MatrixBuffer):
        buffer.write(data)
    else:
        buffer[tuple(slice(0, s) for s in data.shape)].copy_(data)

def _buffer_active(buffer):
    return _buffer_read(buffer, buffer._pypto_valid_shape)

def _buffer_copy(source, destination):
    _buffer_write(destination, _buffer_active(source))

def _buffer_gather(source, indices, destination):
    index = _buffer_active(indices).to(torch.int64)
    if torch.any(index < 0) or torch.any(index >= source.numel()):
        raise ValueError("buffer.gather index is outside the source allocation")
    _buffer_write(destination, source.reshape(-1)[index])

def _buffer_gather_compare(source, threshold, indices, counts, mode, offset):
    values = _buffer_active(source)
    matches = values == threshold if mode == 0 else values > threshold
    for row in range(values.shape[0]):
        columns = torch.nonzero(matches[row], as_tuple=False).flatten()
        counts[0, row] = columns.numel()
        # Native gather defines only the matching prefix. Neither the unused
        # index tail nor count padding is implicitly initialized.
        indices[row, :columns.numel()] = columns + row * source.shape[1] + offset

def _buffer_scatter(source, indices, destination):
    index = _buffer_active(indices).to(torch.int64).reshape(-1)
    if torch.any(index < 0) or torch.any(index >= destination.numel()):
        raise ValueError("buffer.scatter index is outside the destination allocation")
    destination.zero_()
    values = _buffer_active(source).reshape(-1)
    # Preserve the native ascending scan order for repeated destination indices.
    flat = destination.view(-1)
    for i in range(index.numel()):
        flat[index[i]] = values[i]

def _buffer_pack_predicate(values, destination):
    # Preserve the physical byte layout rather than storing a logical bool tile.
    # Zero-fill unused bits of the final valid byte; later selection trims them.
    rows, cols = values.shape
    padded = torch.zeros((rows, ((cols + 7) // 8) * 8), dtype=torch.int64)
    padded[:, :cols] = values.to(torch.int64)
    bits = torch.arange(8, dtype=torch.int64)
    packed = (padded.reshape(rows, -1, 8) << bits).sum(dim=-1).to(torch.uint8)
    _buffer_write(destination, packed)

def _buffer_select(mask, lhs, rhs, destination):
    rows, cols = destination._pypto_valid_shape
    bit = torch.arange(cols, dtype=torch.int64)
    packed = _buffer_active(mask).to(torch.int64)
    condition = ((packed[:rows, bit // 8] >> (bit % 8)) & 1).bool()
    _buffer_write(destination, torch.where(condition, _buffer_active(lhs), rhs))

def _buffer_extract(source, row, column, destination):
    rows, cols = destination._pypto_valid_shape
    data = _buffer_active(source)[int(row):int(row) + rows, int(column):int(column) + cols]
    _buffer_write(destination, data)

def _hf32_round(value, mode):
    # HF32 keeps FP32's exponent and ten fraction bits. Drop thirteen fraction
    # bits, with a half-ULP bias adjusted by the retained LSB for ties-to-even.
    # Integer rounding handles both signs without changing inputs or global
    # Torch precision settings. Preserve infinities and NaNs before bit carries.
    bits = value.contiguous().view(torch.int32)
    if mode == "round_even":
        bias = 4095 + ((bits >> 13) & 1)
    elif mode == "round_away":
        bias = 4096
    else:
        raise ValueError(f"Unsupported HF32 rounding mode: {mode!r}")
    rounded = ((bits + bias) & -8192).view(torch.float32)
    return torch.where(torch.isfinite(value), rounded, value)

def _hf32_matmul(lhs, rhs, mode):
    return torch.matmul(_hf32_round(lhs, mode), _hf32_round(rhs, mode))

def _cube_matmul(lhs, rhs, *, accumulator=False):
    # Widen before multiplying: torch.matmul on INT8 returns an INT8 product,
    # so casting its result would already have lost high accumulator bits.
    if lhs.dtype == torch.int8 and rhs.dtype == torch.int8:
        return torch.matmul(lhs.int(), rhs.int())
    # The A5 Cube multiplies 1-byte float operands (FP8 E4M3FN / E5M2, HF8) and
    # the mixed FP8 orders, always accumulating in FP32. Torch has no matmul
    # kernel for those dtypes and refuses a mixed float pair outright, so widen
    # both operands to FP32 first -- that is what the hardware computes anyway.
    # Equal wide float dtypes (FP16 / BF16 / FP32) keep their native kernel so
    # the reference preserves their rounding behaviour.
    # Width comes from Tensor.element_size(), not torch.dtype.itemsize: the
    # latter only exists from torch 2.1, while the package declares torch>=2.0.0
    # (pyproject.toml) and guards every optional dtype with getattr elsewhere.
    both_float = lhs.dtype.is_floating_point and rhs.dtype.is_floating_point
    if both_float and (lhs.dtype != rhs.dtype or lhs.element_size() == 1):
        return torch.matmul(lhs.float(), rhs.float())
    product = torch.matmul(lhs, rhs)
    return product.float() if accumulator else product

def _buffer_matmul(lhs, rhs, destination, accumulate, tf32_mode=None):
    left = _buffer_active(lhs)
    right = _buffer_active(rhs)[:left.shape[1]]
    dtype = torch.int32 if lhs.dtype == torch.int8 else torch.float32
    product = (left.to(dtype) @ right.to(dtype) if tf32_mode is None
               else _hf32_matmul(left, right, tf32_mode))
    if accumulate:
        product = product + _buffer_active(destination)
    _buffer_write(destination, product)

def _buffer_load(tensor, offsets, valid, destination):
    data = _tile_load(tensor, offsets, valid)
    _buffer_write(destination, data)

def _buffer_store(source, offsets, valid, tensor):
    data = _buffer_read(source, valid)
    _tile_store(data, offsets, tensor)

def _buffer_subview(source, offsets, shape, valid):
    slices = tuple(slice(int(o), int(o) + s) for o, s in zip(offsets, shape))
    return _buffer_set_valid(source[slices], valid)

def _tensor_slice(tensor, offsets, shapes, valid_shape=None):
    offsets_t = _coerce_shape(offsets)
    shapes_t = _coerce_shape(shapes)
    slices = tuple(slice(o, o + s) for o, s in zip(offsets_t, shapes_t))
    sliced = tensor[slices]
    # Out-of-bounds tensor.slice in kernels should still materialize the
    # requested shape for downstream matmul/fillpad paths.
    if tuple(sliced.shape) != shapes_t:
        padded = sliced.new_zeros(shapes_t)
        pad_slices = tuple(slice(0, s) for s in sliced.shape)
        padded[pad_slices] = sliced
        sliced = padded
    if valid_shape is not None:
        sliced._pypto_valid_shape = _coerce_shape(valid_shape)
        sliced._pypto_full_shape = shapes_t
    return sliced

def _tensor_window(tensor, shape, offsets, steps, valid_shape=None):
    shape = _coerce_shape(shape)
    offsets = _coerce_shape(offsets)
    steps = _coerce_shape(steps)
    slices = tuple(slice(o, o + n * s, s) for o, n, s in zip(offsets, shape, steps))
    result = tensor[slices]
    if valid_shape is not None:
        result._pypto_valid_shape = _coerce_shape(valid_shape)
        result._pypto_full_shape = shape
    return result

def _tensor_view(tensor, shape, is_dn, valid_shape=None):
    shape = _coerce_shape(shape)
    strides = [1] * len(shape)
    if is_dn:
        strides[-2] = 1
        strides[-1] = shape[-2]
        running = shape[-2] * shape[-1]
        for i in range(len(shape) - 3, -1, -1):
            strides[i] = running
            running *= shape[i]
    else:
        for i in range(len(shape) - 2, -1, -1):
            strides[i] = strides[i + 1] * shape[i + 1]
    result = torch.as_strided(tensor, shape, strides)
    if valid_shape:
        result._pypto_valid_shape = _coerce_shape(valid_shape)
        result._pypto_full_shape = shape
    return result

def _check_mrgsort_row(tensor, name):
    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 2 or tensor.shape[0] != 1:
        shape = getattr(tensor, "shape", type(tensor).__name__)
        raise ValueError(f"mrgsort_format2 {name} must be a 2D single-row tensor, got {shape}")

def _mrgsort_format2(srcs, out_shape, exhausted=False):
    if not 2 <= len(srcs) <= 4:
        raise ValueError(f"mrgsort_format2 expects 2-4 sources, got {len(srcs)}")
    for k, src in enumerate(srcs):
        _check_mrgsort_row(src, f"src{k}")
        if src.dtype != srcs[0].dtype:
            raise ValueError(f"mrgsort_format2 src{k} must match src0 dtype {srcs[0].dtype}, got {src.dtype}")
    dtype = srcs[0].dtype
    if dtype not in (torch.float16, torch.float32):
        raise ValueError(f"mrgsort_format2 expects float16 or float32 sources, got {dtype}")

    # Each 8-byte proposal is [FP32 key, uint32 index] or [FP16 key, FP16 pad, uint32 index].
    STRUCT_BYTES = 8
    elems_per_struct = STRUCT_BYTES // srcs[0].element_size()
    src_counts = []
    for src in srcs:
        valid_shape = getattr(src, "_pypto_valid_shape", None)
        cols = int(src.shape[-1])
        valid_cols = int(valid_shape[-1]) if valid_shape is not None else cols
        src_counts.append(max(0, min(valid_cols, cols)) // elems_per_struct)

    # Tensor output spans all physical columns. Tile output is sized by tmp, so it
    # may truncate the merge. Unwritten columns and partial proposals stay zero.
    if out_shape is None:
        out_shape = (1, sum(int(src.shape[-1]) for src in srcs))
    out = torch.zeros(out_shape, dtype=dtype, device=srcs[0].device)
    out_structs = int(out_shape[-1]) // elems_per_struct
    if out_structs == 0 or (exhausted and 0 in src_counts):
        return out

    # Only keys enter floating-point comparisons. Move whole proposals as int64
    # so padding and indices (even signaling NaN bit patterns) survive unchanged.
    keys = []
    raw_lists = []
    for src, count in zip(srcs, src_counts):
        row = src[0, :count * elems_per_struct]
        keys.append(row[::elems_per_struct].tolist())
        # A contiguous slice can still start at an unaligned storage offset.
        if row.storage_offset() % elems_per_struct:
            row = row.clone()
        raw_lists.append(row.contiguous().view(torch.int64).tolist() if count else [])

    pos = [0] * len(srcs)
    chosen = []
    while len(chosen) < out_structs:
        pick, pick_key = -1, None
        for k, count in enumerate(src_counts):
            if pos[k] == count:
                continue
            key = keys[k][pos[k]]
            # Strict comparison in source order gives lower indices priority on ties.
            if pick < 0 or key > pick_key:
                pick, pick_key = k, key
        if pick < 0:
            break
        chosen.append(raw_lists[pick][pos[pick]])
        pos[pick] += 1
        # Suspend immediately after emitting the last proposal of the first depleted source.
        if exhausted and pos[pick] == src_counts[pick]:
            break
    if chosen:
        dst = out[0, :len(chosen) * elems_per_struct].view(torch.int64)
        dst[:] = torch.tensor(chosen, dtype=torch.int64, device=out.device)
    return out

def _tile_mrgsort_format2(srcs, tmp, exhausted=False):
    _check_mrgsort_row(tmp, "tmp")
    return _mrgsort_format2(srcs, tuple(tmp.shape), exhausted)

def _tensor_mrgsort_format2(srcs, exhausted=False):
    return _mrgsort_format2(srcs, None, exhausted)

def _tile_sort32(values, indices, repeat_times):
    repeats = int(repeat_times)
    if not 1 <= repeats <= 255:
        raise ValueError(f"sort32 repeat_times must be in [1, 255], got {repeats}")
    count = 32 * repeats
    for name, src in (("src", values), ("idx", indices)):
        rows, cols = getattr(src, "_pypto_valid_shape", src.shape)
        if rows < 1 or count > min(cols, src.shape[1]):
            raise ValueError(f"sort32 cannot read {count} elements from {name}, valid shape {(rows, cols)}")
    keys, order = values[:, :count].reshape(-1, 32).sort(descending=True, stable=True)
    # Torch represents PyPTO UINT32 as int64. Narrow before writing the raw
    # index word so even NaN bit patterns survive, including for padded FP16.
    tags = indices[:, :count].to(torch.int32).reshape(-1, 32).gather(1, order)
    width = 8 // values.element_size()
    out = values.new_zeros((1, values.numel() * width))
    out[0, :count * width:width] = keys.flatten()
    out.view(torch.int32)[0, 1:count * 2:2] = tags.flatten()
    return _buffer_set_valid(out, (1, count * width))

def _tile_mrgsort_windows(srcs, lengths, offsets, repeat_times, out_cols, exhausted):
    lengths = _coerce_shape(lengths)[:len(srcs)]
    offsets = _coerce_shape(offsets)
    repeats = int(repeat_times)
    width = 8 // srcs[0].element_size()
    # Lengths count pairs. Offsets and the distance between successive
    # groups count storage elements in the original tiles.
    stride = sum(lengths) * width
    if min(lengths) <= 0 or max(lengths) > 4095 or not 1 <= repeats <= 255 or repeats * stride > out_cols:
        raise ValueError(f"mrgsort cannot merge {lengths} for {repeats} groups into {out_cols} columns")
    if repeats > 1 and (len(srcs) != 4 or exhausted or len(set(lengths)) != 1 or any(
        off != offsets[0] + i * lengths[0] * width for i, off in enumerate(offsets)
    )):
        raise ValueError("Repeated mrgsort requires four equal, adjacent runs and exhausted=False")
    out = srcs[0].new_zeros((1, out_cols))
    for start in range(0, repeats * stride, stride):
        runs = []
        for src, offset, length in zip(srcs, offsets, lengths):
            begin = start + offset
            end = begin + length * width
            valid_rows, valid_cols = getattr(src, "_pypto_valid_shape", src.shape)
            if begin < 0 or begin % width or valid_rows < 1 or end > min(valid_cols, src.shape[1]):
                raise ValueError(f"Invalid mrgsort window [{begin}, {end}) for {valid_cols} valid columns")
            runs.append(src[:, begin:end])
        out[:, start:start + stride] = _mrgsort_format2(runs, None, exhausted)
    # On early suspension the number emitted depends on the keys. A consumer
    # can rely only on the prefix guaranteed by the shortest enabled run.
    valid = min(lengths) * width if exhausted else repeats * stride
    return _buffer_set_valid(out, (1, valid))

def _fillpad(tensor, pad_mode="zero"):
    valid_shape = getattr(tensor, "_pypto_valid_shape", None)
    full_shape = getattr(tensor, "_pypto_full_shape", tuple(tensor.shape))
    full_shape = _coerce_shape(full_shape)
    if tuple(tensor.shape) != full_shape:
        padded = tensor.new_zeros(full_shape)
        pad_slices = tuple(slice(0, s) for s in tensor.shape)
        padded[pad_slices] = tensor
        tensor = padded
    if valid_shape is None:
        return tensor
    valid_shape = _coerce_shape(valid_shape)
    if valid_shape == full_shape:
        return tensor
    fill_value = _pad_scalar(tensor, pad_mode)
    padded = tensor.new_full(full_shape, fill_value)
    valid_slices = tuple(slice(0, s) for s in valid_shape)
    padded[valid_slices] = tensor[valid_slices]
    return padded

def _write_and_return(container, index, value):
    container[index] = value
    return container

def _assemble(target, source, offsets, atomic=0):
    offsets_t = _coerce_shape(offsets)
    valid_shape = getattr(source, "_pypto_valid_shape", tuple(source.shape))
    slices = tuple(slice(o, o + s) for o, s in zip(offsets_t, valid_shape))
    valid_slices = tuple(slice(0, s) for s in valid_shape)
    # Read the complete logical operand before writing a possibly overlapping
    # destination. Torch's strided assignment need not snapshot that operand.
    values = source[valid_slices].clone()
    if atomic:
        target[slices] += values
    else:
        target[slices] = values
    return target

def _acc_init(acc, prod, init_cond):
    # `init_cond` is the MAD's cmatrixInit bit: where the predicate holds the op
    # *overwrites* the accumulator with the fresh product instead of adding into
    # it.  The predicate is a BOOL *scalar*, so this is a whole-op branch rather
    # than an elementwise torch.where.
    return prod if init_cond else acc + prod
"""

# ---------------------------------------------------------------------------
# Op dispatch table: op_name -> Callable[[list[str], dict], str]
#
# Each handler receives (args: list[str], kwargs: dict[str, Any]) and returns
# a Python expression string.
# ---------------------------------------------------------------------------

OpHandler = Callable[[list[str], dict[str, Any]], str]


def _binop(op: str) -> OpHandler:
    """Create handler for a binary infix operator."""
    return lambda a, _kw: f"({a[0]} {op} {a[1]})"


def _torch_fn(name: str, nargs: int = 1) -> OpHandler:
    """Create handler for torch.<name>(arg0, ..., argN-1)."""

    def _handler(a: list[str], _kw: dict[str, Any]) -> str:
        return f"torch.{name}({', '.join(a[:nargs])})"

    return _handler


def _expand_as_target() -> OpHandler:
    # row_expand/col_expand in IR deduce promoted dtype from both operands.
    # Materialize expanded view to avoid aliasing issues with zero-stride expands.
    return lambda a, _kw: (
        f"{a[1]}.expand_as({a[0]}).clone().to(torch.promote_types({a[0]}.dtype, {a[1]}.dtype))"
    )


def _noop(comment: str = "") -> OpHandler:
    return lambda _a, _kw: f"None  # {comment}" if comment else "None"


def _matmul_expr(lhs: str, rhs: str, kw: dict[str, Any], *, accumulator: bool = False) -> str:
    """Round only the multiplicands when an operation requests HF32."""
    mode = kw.get("tf32_mode")
    if mode is not None:
        return f"_hf32_matmul({lhs}, {rhs}, {mode!r})"
    option = ", accumulator=True" if accumulator else ""
    return f"_cube_matmul({lhs}, {rhs}{option})"


def _handle_tensor_matmul(a: list[str], kw: dict[str, Any]) -> str:
    lhs, rhs = a[0], a[1]
    if kw.get("a_trans"):
        lhs = f"{lhs}.mT"
    if kw.get("b_trans"):
        rhs = f"{rhs}.mT"
    expr = _matmul_expr(lhs, rhs, kw)
    out_dtype = kw.get("out_dtype")
    if isinstance(out_dtype, DataType):
        expr = f"{expr}.to({_torch_dtype(out_dtype)})"
    return expr


def _acc_expr(acc: str, prod: str, init_cond: str | None) -> str:
    """Combine an accumulator with a fresh matmul product.

    The accumulating matmuls take an optional trailing `init_cond` operand -- a
    BOOL scalar carrying the MAD's ``cmatrixInit`` bit.  Where it holds, the op
    *overwrites* `acc` with `prod` instead of accumulating into it, so dropping
    it would model an overwrite as an accumulate.

    Args:
        acc: Emitted expression for the accumulator operand
        prod: Emitted expression for the `lhs @ rhs` product
        init_cond: Emitted expression for the predicate, or None when the call
            carries no `init_cond` operand (always accumulate)

    Returns:
        A Python expression string for the op's result
    """
    if init_cond is None:
        return f"({acc} + {prod})"
    # Fold a literal predicate the way the pto backend does, so the generated
    # script keeps the shape of the branch the machine actually takes.
    if init_cond in ("True", "1"):
        return prod
    if init_cond in ("False", "0"):
        return f"({acc} + {prod})"
    return f"_acc_init({acc}, {prod}, {init_cond})"


def _init_cond_arg(a: list[str], index: int) -> str | None:
    """Return the emitted `init_cond` operand at `index`, or None if absent."""
    return a[index] if len(a) > index else None


def _handle_tensor_matmul_acc(a: list[str], kw: dict[str, Any]) -> str:
    acc, lhs, rhs = a[0], a[1], a[2]
    if kw.get("a_trans"):
        lhs = f"{lhs}.mT"
    if kw.get("b_trans"):
        rhs = f"{rhs}.mT"
    expr = _acc_expr(acc, _matmul_expr(lhs, rhs, kw), _init_cond_arg(a, 3))
    out_dtype = kw.get("out_dtype")
    if isinstance(out_dtype, DataType):
        expr = f"{expr}.to({_torch_dtype(out_dtype)})"
    return expr


def _tile_matmul_acc(a: list[str], kw: dict[str, Any]) -> str:
    """Combine the native accumulator product with the incoming tile."""
    return _acc_expr(a[0], _matmul_expr(a[1], a[2], kw, accumulator=True), _init_cond_arg(a, 3))


def _torch_buffer_dtype(dtype: DataType) -> str:
    # UINT32 is opaque scratch storage here. INT32 preserves its four-byte
    # width on older supported Torch versions that do not expose torch.uint32.
    return "torch.int32" if dtype == DataType.UINT32 else _torch_dtype(dtype)


def _handle_cast(a: list[str], kw: dict[str, Any]) -> str:
    dt = kw.get("target_type")
    dtype_str = _torch_dtype(dt) if isinstance(dt, DataType) else "torch.float32"
    return f"{a[0]}.to({dtype_str})"


def _kw_dtype(kw: dict[str, Any]) -> str:
    """Extract dtype from kwargs and convert to torch dtype string."""
    dt = kw.get("dtype")
    return _torch_dtype(dt) if isinstance(dt, DataType) else "torch.float32"


def _handle_tile_load(a: list[str], kw: dict[str, Any]) -> str:
    # args: [tensor, offsets_tuple, shapes_tuple, valid_shape_tuple]
    options = ", nz=True" if kw.get("_nz") else ""
    if kw.get("_nz_c0") is not None:
        options += f", nz_c0={kw['_nz_c0']}"
    return f"_tile_load({a[0]}, {a[1]}, {a[2]}, {a[3]}{options})"


def _handle_tile_store(a: list[str], kw: dict[str, Any]) -> str:
    # args: [tile, offsets_tuple, output_tensor] or [tile, offsets_tuple, output_tensor, shapes]
    atomic = int(kw.get("atomic", 0))
    scale = kw.get("_runtime_scale")
    if scale is None and "pre_quant" in kw:
        scale = f"float({str(kw['pre_quant'])!r})"
    options = "" if scale is None else f", scale={scale}"
    if "_packed_scale" in kw:
        options += f", packed_scale={kw['_packed_scale']}"
    if kw.get("_dma_copy"):
        options += ", dma_copy=True"
    if kw.get("pre_relu"):
        options += ", relu=True"
    if "_partition" in kw:
        options += f", partition={kw['_partition']}"
    if kw.get("_nz"):
        options += ", nz=True"
    if kw.get("_nz_c0") is not None:
        options += f", nz_c0={kw['_nz_c0']}"
    if "_a5_acc_dtype" in kw and (scale is not None or "_packed_scale" in kw):
        options += f", a5_acc_dtype={kw['_a5_acc_dtype']}"
    return f"_tile_store({a[0]}, {a[1]}, {a[2]}, atomic={atomic}{options})"


def _handle_create(a: list[str], kw: dict[str, Any]) -> str:
    return f"torch.zeros({a[0]}, dtype={_kw_dtype(kw)})"


def _handle_full(a: list[str], kw: dict[str, Any]) -> str:
    return f"torch.full({a[0]}, {a[1]}, dtype={_kw_dtype(kw)})"


def _handle_cmp(a: list[str], kw: dict[str, Any]) -> str:
    op_str = _CMP_OPS.get(kw.get("cmp_type", 0), "==")
    return f"({a[0]} {op_str} {a[1]})"


def _handle_slice(a: list[str], _kw: dict[str, Any]) -> str:
    # args: [tensor, shapes, offsets] or [tensor, shapes, offsets, valid_shape]
    if len(a) >= 4:
        return f"_tensor_slice({a[0]}, {a[2]}, {a[1]}, {a[3]})"
    return f"_tensor_slice({a[0]}, {a[2]}, {a[1]})"


def _handle_tile_mrgsort_format2(a: list[str], kw: dict[str, Any]) -> str:
    exhausted = bool(kw.get("exhausted", False))
    if len(a) == 7:
        srcs = ", ".join(a[: kw["_ways"]])
        controls = ", ".join(a[4:])
        return f"_tile_mrgsort_windows([{srcs}], {controls}, {kw['out_cols']}, {exhausted})"
    if not 3 <= len(a) <= 5:
        raise ValueError(f"tile.mrgsort_format2 expects 2-4 sources and tmp, got {len(a)} arguments")
    srcs = ", ".join(a[:-1])
    tmp = a[-1]
    return f"_tile_mrgsort_format2([{srcs}], {tmp}, exhausted={exhausted})"


def _handle_tensor_mrgsort_format2(a: list[str], kw: dict[str, Any]) -> str:
    if not 2 <= len(a) <= 4:
        raise ValueError(f"tensor.mrgsort_format2 expects 2-4 sources, got {len(a)} arguments")
    srcs = ", ".join(a)
    exhausted = bool(kw.get("exhausted", False))
    return f"_tensor_mrgsort_format2([{srcs}], exhausted={exhausted})"


def _handle_tile_move(a: list[str], kw: dict[str, Any]) -> str:
    value = f"torch.relu({a[0]})" if kw.get("pre_relu") else a[0]
    dtype = kw.get("dtype")
    return value if dtype is None else f"{value}.to({_torch_dtype(dtype)})"


def _handle_tile_extract(a: list[str], kw: dict[str, Any]) -> str:
    window = f"_tensor_slice({a[0]}, [{a[1]}, {a[2]}], {a[3]})"
    if kw.get("pre_relu"):
        window = f"torch.relu({window})"
    if "pre_quant" in kw:
        window = f"({window}.float() * float({str(kw['pre_quant'])!r}))"
    elif len(a) == 5:
        window = f"({window}.float() * float({a[4]}))"
    dtype = kw.get("dtype")
    if dtype is None:
        return window
    torch_dtype = "torch.float8_e4m3fn" if dtype == DataType.FP8E4M3FN else _torch_dtype(dtype)
    if "pre_quant" in kw or len(a) == 5:
        if dtype in (DataType.INT8, DataType.UINT8):
            bounds = f"torch.iinfo({torch_dtype})"
            window = f"{window}.round().clamp({bounds}.min, {bounds}.max)"
        else:
            window = f"{window}.clamp(-torch.finfo({torch_dtype}).max, torch.finfo({torch_dtype}).max)"
    return f"{window}.to({torch_dtype})"


def _pad_mode_literal(kw: dict[str, Any]) -> str:
    pad_value = kw.get("pad_value")
    if pad_value is None:
        return '"zero"'
    s = getattr(pad_value, "name", str(pad_value)).lower()
    if "min" in s:
        return '"min"'
    if "max" in s:
        return '"max"'
    return '"zero"'


def _handle_fillpad(a: list[str], kw: dict[str, Any]) -> str:
    return f"_fillpad({a[0]}, {_pad_mode_literal(kw)})"


def _split_mode_to_int(split_mode: Any) -> int:
    if split_mode is None:
        return 0
    if isinstance(split_mode, int):
        return int(split_mode)
    value = getattr(split_mode, "value", None)
    if value is not None:
        return int(value)
    try:
        return int(split_mode)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid split mode: {split_mode!r}") from exc


def _split_kwarg(kw: dict[str, Any]) -> int:
    return _split_mode_to_int(kw.get("split", 0))


def _lane_stride_kwarg(kw: dict[str, Any]) -> int:
    """The partition stride a rebalanced ragged boundary carries (0 = box partition)."""
    return int(kw.get("lane_stride", 0) or 0)


def _pipe_id_kwarg(kw: dict[str, Any]) -> str:
    """Keep default-ID output stable while carrying independent pipe IDs."""
    pipe_id = int(kw.get("id", 0))
    return f", pipe_id={pipe_id}" if pipe_id else ""


def _handle_tpush_to_aiv(a: list[str], kw: dict[str, Any], *, valid_shape: str | None = None) -> str:
    # Generated boundaries can explicitly carry the stride used by their TPOP.
    stride = _lane_stride_kwarg(kw)
    stride_arg = f", {stride}" if stride else ""
    valid_shape_arg = f", valid_shape={valid_shape}" if valid_shape is not None else ""
    return (
        f"_cross_core_rt.push_to_aiv({a[0]}, {_split_kwarg(kw)}{stride_arg}"
        f"{_pipe_id_kwarg(kw)}{valid_shape_arg})"
    )


def _handle_aic_initialize_pipe(_a: list[str], kw: dict[str, Any]) -> str:
    dtype = kw.get("c2v_dtype")
    if dtype is None:
        if not int(kw.get("dir_mask", 1)) & 1:
            return "# aic_initialize_pipe"
        return f"_cross_core_rt.initialize_c2v_pipe(None, False{_pipe_id_kwarg(kw)})"
    if dtype not in (DataType.FP32, DataType.FP16, DataType.BF16):
        raise ValueError(f"c2v_dtype must be FP32, FP16, or BF16, got {dtype}")
    relu = bool(kw.get("pre_relu", False))
    return f"_cross_core_rt.initialize_c2v_pipe({_torch_dtype(dtype)}, {relu}{_pipe_id_kwarg(kw)})"


def _handle_tpush_to_aic(a: list[str], kw: dict[str, Any]) -> str:
    # Keep pipe_id's established positional slot when selecting a logical lane.
    lane_arg = f", aiv_subblockid={a[1]}" if len(a) == 2 else ""
    return f"_cross_core_rt.push_to_aic({a[0]}, {_split_kwarg(kw)}{_pipe_id_kwarg(kw)}{lane_arg})"


def _handle_tpop_from_aic(a: list[str], kw: dict[str, Any]) -> str:
    lane_arg = f", aiv_subblockid={a[0]}" if a else ""
    return f"_cross_core_rt.pop_from_aic({_split_kwarg(kw)}{_pipe_id_kwarg(kw)}{lane_arg})"


def _handle_tpop_from_aiv(_a: list[str], kw: dict[str, Any]) -> str:
    return f"_cross_core_rt.pop_from_aiv({_split_kwarg(kw)}{_pipe_id_kwarg(kw)})"


# Built through the registry getter, which raises on an unregistered name, so a renamed operator
# fails at import. A bare literal here would instead drop silently out of the membership test in
# _collect_cross_core_split_from_expr and route the call down the wrong codegen path.
_CROSS_CORE_SPLIT_OPS = {
    _ir.get_op("buffer.peer_push").name,
    _ir.get_op("buffer.peer_pop").name,
    _ir.get_op("tile.tpush_to_aiv").name,
    _ir.get_op("tile.tpush_to_aic").name,
    _ir.get_op("tile.tpop_from_aic").name,
    _ir.get_op("tile.tpop_from_aiv").name,
}


def _collect_cross_core_split_from_expr(expr: _ir.Expr, out: set[int]) -> None:
    if isinstance(expr, _ir.Call):
        op_name = expr.op.name
        if op_name in _CROSS_CORE_SPLIT_OPS:
            kw = dict(expr.kwargs) if expr.kwargs else {}
            out.add(_split_kwarg(kw))
        for arg in expr.args:
            _collect_cross_core_split_from_expr(arg, out)
        return

    if isinstance(expr, _ir.MakeTuple):
        for e in expr.elements:
            _collect_cross_core_split_from_expr(e, out)
        return

    if isinstance(expr, _ir.TupleGetItemExpr):
        _collect_cross_core_split_from_expr(expr.tuple, out)
        return

    if isinstance(expr, _ir.BinaryExpr):
        _collect_cross_core_split_from_expr(expr.left, out)
        _collect_cross_core_split_from_expr(expr.right, out)
        return

    if isinstance(expr, _ir.UnaryExpr):
        _collect_cross_core_split_from_expr(expr.operand, out)
        return


def _collect_cross_core_split_from_stmt(stmt: _ir.Stmt | _ir.ControlFlowBody, out: set[int]) -> None:
    if isinstance(stmt, _ir.ControlFlowBody):
        _collect_cross_core_split_from_stmt(stmt.stmts, out)
        for value in stmt.yield_values:
            _collect_cross_core_split_from_expr(value, out)
        return

    if isinstance(stmt, _ir.SeqStmts):
        for s in stmt.stmts:
            _collect_cross_core_split_from_stmt(s, out)
        return

    if isinstance(stmt, (_ir.AssignStmt, _ir.EvalStmt)):
        expr = stmt.value if isinstance(stmt, _ir.AssignStmt) else stmt.expr
        _collect_cross_core_split_from_expr(expr, out)
        return

    if isinstance(stmt, _ir.ReturnStmt):
        for v in stmt.value:
            _collect_cross_core_split_from_expr(v, out)
        return

    if isinstance(stmt, (_ir.ForStmt, _ir.WhileStmt)):
        if isinstance(stmt, _ir.ForStmt):
            _collect_cross_core_split_from_expr(stmt.start, out)
            _collect_cross_core_split_from_expr(stmt.stop, out)
            _collect_cross_core_split_from_expr(stmt.step, out)
        else:
            _collect_cross_core_split_from_expr(stmt.condition, out)

        iter_args = getattr(stmt, "iter_args", [])
        for ia in iter_args:
            if ia.initValue is not None:
                _collect_cross_core_split_from_expr(ia.initValue, out)

        _collect_cross_core_split_from_stmt(stmt.body, out)
        return

    if isinstance(stmt, _ir.IfStmt):
        _collect_cross_core_split_from_expr(stmt.condition, out)
        _collect_cross_core_split_from_stmt(stmt.then_body, out)
        if stmt.has_else():
            _collect_cross_core_split_from_stmt(stmt.else_body, out)
        return

    if isinstance(stmt, _ir.ScopeStmt):
        _collect_cross_core_split_from_stmt(stmt.body, out)
        return


def _collect_cross_core_splits(func: _ir.Function) -> set[int]:
    splits: set[int] = set()
    # Function.body is non-optional per the IR contract (SeqStmts for the empty case).
    _collect_cross_core_split_from_stmt(func.body, splits)
    return splits


def _resolve_group_split_from_cross_core_ops(
    group_name: str,
    aic_func: _ir.Function,
    aiv_func: _ir.Function,
) -> int | None:
    split_values = _collect_cross_core_splits(aic_func) | _collect_cross_core_splits(aiv_func)
    if not split_values:
        return None
    if len(split_values) > 1:
        raise ValueError(f"Conflicting cross-core split kwargs in group {group_name}: {sorted(split_values)}")
    return next(iter(split_values))


def _build_group_meta(program: _ir.Program) -> dict[str, dict[str, Any]]:
    funcs_by_name = {func.name: func for func in program.functions.values()}
    group_meta: dict[str, dict[str, Any]] = {}

    for func in program.functions.values():
        if func.func_type != _ir.FunctionType.Group:
            continue

        aic_name = f"{func.name}_aic"
        aiv_name = f"{func.name}_aiv"
        if aic_name not in funcs_by_name or aiv_name not in funcs_by_name:
            continue

        aic_func = funcs_by_name[aic_name]
        aiv_func = funcs_by_name[aiv_name]

        split_from_ops = _resolve_group_split_from_cross_core_ops(func.name, aic_func, aiv_func)
        if split_from_ops is not None:
            split = split_from_ops
        else:
            split = _split_mode_to_int(func.split)
            if split == 0:
                split = _split_mode_to_int(aiv_func.split)
        dual_aiv_dispatch = bool(getattr(aiv_func, "attrs", {}).get(DUAL_AIV_DISPATCH_ATTR, False))
        group_meta[func.name] = {
            "aic": aic_name,
            "aiv": aiv_name,
            "split": split,
            "dual_aiv_dispatch": dual_aiv_dispatch,
        }

    return group_meta


# Build the dispatch table
_OP_MAP: dict[str, OpHandler] = {}


def _register_reductions(m: dict[str, OpHandler], prefix: str) -> None:
    """Register row/col reduction handlers (tile forms may carry an ignored tmp_tile)."""
    m[f"{prefix}.row_sum"] = lambda a, _kw: f"{a[0]}.sum(dim=-1, keepdim=True)"
    m[f"{prefix}.row_max"] = lambda a, _kw: f"{a[0]}.amax(dim=-1, keepdim=True)"
    m[f"{prefix}.row_min"] = lambda a, _kw: f"{a[0]}.amin(dim=-1, keepdim=True)"
    m[f"{prefix}.row_prod"] = lambda a, _kw: f"{a[0]}.prod(dim=-1, keepdim=True)"
    m[f"{prefix}.col_sum"] = lambda a, _kw: f"{a[0]}.sum(dim=-2, keepdim=True)"
    m[f"{prefix}.col_max"] = lambda a, _kw: f"{a[0]}.amax(dim=-2, keepdim=True)"
    m[f"{prefix}.col_min"] = lambda a, _kw: f"{a[0]}.amin(dim=-2, keepdim=True)"
    m[f"{prefix}.col_prod"] = lambda a, _kw: f"{a[0]}.prod(dim=-2, keepdim=True)"


def _register_expands(m: dict[str, OpHandler], prefix: str) -> None:
    """Register row/col expand max/min/expdif handlers (torch broadcasting)."""
    m[f"{prefix}.row_expand_max"] = lambda a, _kw: f"torch.maximum({a[0]}, {a[1]})"
    m[f"{prefix}.row_expand_min"] = lambda a, _kw: f"torch.minimum({a[0]}, {a[1]})"
    m[f"{prefix}.row_expand_expdif"] = lambda a, _kw: f"torch.exp({a[0]} - {a[1]})"
    m[f"{prefix}.col_expand_max"] = lambda a, _kw: f"torch.maximum({a[0]}, {a[1]})"
    m[f"{prefix}.col_expand_min"] = lambda a, _kw: f"torch.minimum({a[0]}, {a[1]})"
    m[f"{prefix}.col_expand_expdif"] = lambda a, _kw: f"torch.exp({a[0]} - {a[1]})"


def _reject_named_intra_block(_args: list[str], _kwargs: dict[str, Any]) -> str:
    # Ignoring these events is unsound when a mixed reference shares payloads
    # between AIC/AIV threads. Event banks and native pipe ordering are not
    # modeled here, so reject before starting any reference worker threads.
    raise ValueError(
        "torch_codegen cannot model named intra-block synchronization; "
        "use the native PTO backend for programs with set_intra_block/wait_intra_block"
    )


def _register_ops() -> None:  # noqa: PLR0915
    m = _OP_MAP

    # --- Tensor element-wise binary ---
    for prefix in ("tensor", "tile"):
        m[f"{prefix}.add"] = _torch_fn("add", 2)
        m[f"{prefix}.sub"] = _torch_fn("sub", 2)
        m[f"{prefix}.mul"] = _torch_fn("mul", 2)
        m[f"{prefix}.div"] = _torch_fn("div", 2)
        m[f"{prefix}.maximum"] = _torch_fn("maximum", 2)
        m[f"{prefix}.minimum"] = _torch_fn("minimum", 2)
        m[f"{prefix}.fmod"] = _torch_fn("fmod", 2)

        # partial-combine ops reduce to the plain op when both inputs are
        # fully valid (the reference path has no partial valid regions)
        m[f"{prefix}.part_add"] = _torch_fn("add", 2)
        m[f"{prefix}.part_mul"] = _torch_fn("mul", 2)
        m[f"{prefix}.part_max"] = _torch_fn("maximum", 2)
        m[f"{prefix}.part_min"] = _torch_fn("minimum", 2)

        # bitwise / shift ops (integer-only). xor/xors carry a trailing scratch
        # operand at the tile level only; _torch_fn slices to its first nargs, so
        # the same entry serves the 2-arg tensor form and the 3-arg tile form.
        m[f"{prefix}.and"] = _torch_fn("bitwise_and", 2)
        m[f"{prefix}.or"] = _torch_fn("bitwise_or", 2)
        m[f"{prefix}.not"] = _torch_fn("bitwise_not")
        m[f"{prefix}.xor"] = _torch_fn("bitwise_xor", 2)
        m[f"{prefix}.shl"] = _binop("<<")
        m[f"{prefix}.shr"] = _binop(">>")
        m[f"{prefix}.ands"] = _torch_fn("bitwise_and", 2)
        m[f"{prefix}.ors"] = _torch_fn("bitwise_or", 2)
        m[f"{prefix}.xors"] = _torch_fn("bitwise_xor", 2)
        m[f"{prefix}.shls"] = _binop("<<")
        m[f"{prefix}.shrs"] = _binop(">>")

        # scalar variants: same math, torch broadcasting handles it
        m[f"{prefix}.adds"] = _binop("+")
        m[f"{prefix}.subs"] = _binop("-")
        m[f"{prefix}.muls"] = _binop("*")
        m[f"{prefix}.divs"] = _binop("/")
        m[f"{prefix}.maximums"] = _torch_fn("maximum", 2)
        m[f"{prefix}.minimums"] = _torch_fn("minimum", 2)
        m[f"{prefix}.rems"] = _binop("%")
        m[f"{prefix}.fmods"] = _torch_fn("fmod", 2)

        # unary
        m[f"{prefix}.neg"] = _torch_fn("neg")
        m[f"{prefix}.exp"] = _torch_fn("exp")
        m[f"{prefix}.log"] = _torch_fn("log")
        m[f"{prefix}.sqrt"] = _torch_fn("sqrt")
        # rsqrt in tile form may carry an optional tmp_tile arg for the high-precision
        # path; torch.rsqrt takes only the input, so ignore any extra operands.
        m[f"{prefix}.rsqrt"] = lambda a, _kw: f"torch.rsqrt({a[0]})"
        m[f"{prefix}.recip"] = _torch_fn("reciprocal")
        m[f"{prefix}.abs"] = _torch_fn("abs")

        # cast
        m[f"{prefix}.cast"] = _handle_cast

        # row / col reductions (tile forms may carry an ignored tmp_tile)
        _register_reductions(m, prefix)

        # reshape / transpose / slice / concat
        m[f"{prefix}.reshape"] = lambda a, _kw: f"{a[0]}.reshape({a[1]})"
        m[f"{prefix}.transpose"] = lambda a, _kw: f"{a[0]}.transpose({a[1]}, {a[2]})"
        # transpose_view: zero-copy reinterpret swapping the trailing two dims.
        m[f"{prefix}.transpose_view"] = lambda a, _kw: f"{a[0]}.mT"
        m[f"{prefix}.concat"] = lambda a, _kw: f"torch.cat([{a[0]}, {a[1]}], dim=-1)"

        # fillpad
        m[f"{prefix}.fillpad"] = _handle_fillpad

        # assemble -> write source into target at offset
        m[f"{prefix}.assemble"] = lambda a, kw: (
            f"_assemble({a[0]}, {a[1]}, {a[2]}, atomic={int(kw.get('atomic', 0))})"
        )

        # scatter_update
        m[f"{prefix}.scatter_update"] = lambda a, kw: f"{a[0]}.scatter_(-2, {a[1]}.expand_as({a[2]}), {a[2]})"

        # broadcast ops - torch broadcasting handles these naturally
        m[f"{prefix}.row_expand_add"] = _binop("+")
        m[f"{prefix}.row_expand_sub"] = _binop("-")
        m[f"{prefix}.row_expand_mul"] = _binop("*")
        m[f"{prefix}.row_expand_div"] = _binop("/")
        m[f"{prefix}.col_expand_add"] = _binop("+")
        m[f"{prefix}.col_expand_mul"] = _binop("*")
        m[f"{prefix}.col_expand_sub"] = _binop("-")
        m[f"{prefix}.col_expand_div"] = _binop("/")
        m[f"{prefix}.col_expand"] = _expand_as_target()
        m[f"{prefix}.row_expand"] = _expand_as_target()
        m[f"{prefix}.expands"] = lambda a, _kw: f"torch.full_like({a[0]}, {a[1]})"
        _register_expands(m, prefix)

    # --- Tensor-only ops ---
    m["tensor.matmul"] = _handle_tensor_matmul
    m["tensor.matmul_acc"] = _handle_tensor_matmul_acc
    m["tensor.dim"] = lambda a, _kw: f"{a[0]}.shape[{a[1]}]"
    m["tensor.create"] = _handle_create
    m["tensor.full"] = _handle_full
    m["tensor.slice"] = _handle_slice
    m["tensor.mrgsort_format2"] = _handle_tensor_mrgsort_format2
    m["tensor.read"] = lambda a, _kw: f"{a[0]}[{a[1]}]"
    m["tensor.write"] = lambda a, _kw: f"_write_and_return({a[0]}, {a[1]}, {a[2]})"

    # --- Tile-only ops ---
    m["tile.load"] = _handle_tile_load
    m["tile.store"] = _handle_tile_store
    m["tile.create"] = _handle_create
    m["tile.full"] = _handle_full
    m["tile.alloc"] = _handle_create
    m["tile.move"] = _handle_tile_move
    m["tile.slice"] = _handle_slice
    m["tile.mrgsort_format2"] = _handle_tile_mrgsort_format2
    m["tile.sort32"] = lambda a, _kw: f"_tile_sort32({', '.join(a)})"
    m["tile.extract"] = _handle_tile_extract
    m["tile.extract_into"] = lambda a, _kw: (
        f"{a[0]}.copy_(_tensor_slice({a[1]}, [{a[2]}, {a[3]}], {a[0]}.shape))"
    )
    m["tile.read"] = lambda a, _kw: f"{a[0]}[{a[1]}]"
    m["tile.write"] = lambda a, _kw: f"_write_and_return({a[0]}, {a[1]}, {a[2]})"
    m["tile.get_block_idx"] = lambda _a, _kw: "0"

    # Tile-only ops not covered by the shared tensor/tile loop above.
    m["tile.relu"] = _torch_fn("relu")
    m["tile.rem"] = _binop("%")

    # tile cmp
    m["tile.cmp"] = _handle_cmp
    m["tile.cmps"] = _handle_cmp

    # GEMV is the M==1 Cube form. All tile forms yield the accumulator
    # dtype (INT32 for INT8 operands, FP32 for floating-point operands).
    for op in ("matmul", "gemv", "batch_matmul"):
        m[f"tile.{op}"] = lambda a, kw: _matmul_expr(a[0], a[1], kw, accumulator=True)
        m[f"tile.{op}_acc"] = _tile_matmul_acc
    for op in ("matmul_bias", "gemv_bias"):
        m[f"tile.{op}"] = lambda a, kw: f"({_matmul_expr(a[0], a[1], kw, accumulator=True)} + {a[2]})"

    # tile ternary ops (third arg is workspace/tmp, ignore it)
    m["tile.prelu"] = lambda a, _kw: f"torch.where({a[0]} > 0, {a[0]}, {a[0]} * {a[1]})"

    # tile selection
    m["tile.sel"] = lambda a, _kw: f"torch.where({a[0]}, {a[1]}, {a[2]})"
    m["tile.sels"] = lambda a, _kw: f"torch.where({a[0]}, {a[1]}, {a[3]})"
    # tile.select's condition is a value (truth = non-zero) unless it came
    # straight from a compare, so reduce it the same way the lowering does.
    m["tile.select"] = lambda a, _kw: f"torch.where({a[0]} != 0, {a[1]}, {a[2]})"
    m["tile.lrelu"] = lambda a, _kw: f"torch.where({a[0]} > 0, {a[0]}, {a[0]} * {a[1]})"

    # tile ternary add/sub with carry
    m["tile.addc"] = lambda a, _kw: f"({a[0]} + {a[1]} + {a[2]})"
    m["tile.subc"] = lambda a, _kw: f"({a[0]} - {a[1]} + {a[2]})"
    m["tile.addsc"] = lambda a, _kw: f"({a[0]} + {a[1]} + {a[2]})"
    m["tile.subsc"] = lambda a, _kw: f"({a[0]} - {a[1]} + {a[2]})"

    # --- Default Buffer rollout: explicit destination writes ---
    m["buffer.load"] = lambda a, _kw: f"_buffer_load({', '.join(a)})"
    m["buffer.store"] = lambda a, _kw: f"_buffer_store({', '.join(a)})"
    m["buffer.set_validshape"] = lambda a, _kw: f"_buffer_set_valid({a[0]}, {a[1]})"
    m["buffer.copy"] = lambda a, _kw: f"_buffer_copy({', '.join(a)})"
    m["buffer.extract"] = lambda a, _kw: f"_buffer_extract({', '.join(a)})"
    m["buffer.matmul"] = lambda a, kw: f"_buffer_matmul({', '.join(a)}, False, {kw.get('tf32_mode')!r})"
    m["buffer.matmul_acc"] = lambda a, kw: f"_buffer_matmul({', '.join(a)}, True, {kw.get('tf32_mode')!r})"
    # Evaluate all inputs before copy_ so exact source/destination aliases remain safe.
    for suffix in (
        "add",
        "sub",
        "mul",
        "div",
        "maximum",
        "minimum",
        "abs",
        "exp",
        "sqrt",
        "neg",
        "relu",
        "log",
        "recip",
    ):
        handler = m[f"tile.{suffix}"]
        m[f"buffer.{suffix}"] = lambda a, kw, fn=handler: (
            f"_buffer_active({a[-1]}).copy_({fn([f'_buffer_active({v})' for v in a[:-1]], kw)})"
        )
    for suffix in ("adds", "subs", "muls", "divs", "maximums", "minimums", "lrelu"):
        handler = m[f"tile.{suffix}"]
        m[f"buffer.{suffix}"] = lambda a, kw, fn=handler: (
            f"_buffer_active({a[-1]}).copy_("
            f"{fn([f'_buffer_active({a[0]})', f'torch.as_tensor({a[1]}, dtype={a[0]}.dtype)'], kw)})"
        )
    m["buffer.full"] = lambda a, _kw: f"_buffer_active({a[1]}).fill_({a[0]})"
    m["buffer.gather_compare"] = lambda a, kw: (
        f"_buffer_gather_compare({a[0]}, {a[1]}, {a[4]}, {a[5]}, {kw['cmp_mode']}, {kw.get('offset', 0)})"
    )
    m["buffer.gather"] = lambda a, _kw: f"_buffer_gather({a[0]}, {a[1]}, {a[3]})"
    m["buffer.scatter"] = lambda a, _kw: f"_buffer_scatter({a[0]}, {a[1]}, {a[2]})"
    m["buffer.cast"] = lambda a, _kw: f"_buffer_write({a[1]}, _buffer_active({a[0]}).to({a[1]}.dtype))"
    m["buffer.cmp"] = lambda a, kw: (
        "_buffer_pack_predicate("
        f"{_handle_cmp([f'_buffer_active({a[0]})', f'_buffer_active({a[1]})'], kw)}, {a[2]})"
    )
    m["buffer.cmps"] = lambda a, kw: (
        f"_buffer_pack_predicate({_handle_cmp([f'_buffer_active({a[0]})', a[1]], kw)}, {a[2]})"
    )
    m["buffer.sel"] = lambda a, _kw: f"_buffer_select({a[0]}, {a[1]}, _buffer_active({a[2]}), {a[4]})"
    m["buffer.sels"] = lambda a, _kw: f"_buffer_select({a[0]}, {a[1]}, {a[3]}, {a[4]})"

    for suffix, reduction in (
        ("row_max", "amax"),
        ("row_sum", "sum"),
        ("row_min", "amin"),
        ("row_prod", "prod"),
    ):
        m[f"buffer.{suffix}"] = lambda a, _kw, fn=reduction: (
            f"_buffer_write({a[2]}, torch.{fn}(_buffer_active({a[0]}), dim=-1, keepdim=True))"
        )
    for suffix, reduction in (
        ("col_max", "amax"),
        ("col_sum", "sum"),
        ("col_min", "amin"),
        ("col_prod", "prod"),
    ):
        m[f"buffer.{suffix}"] = lambda a, _kw, fn=reduction: (
            f"_buffer_write({a[1]}, torch.{fn}(_buffer_active({a[0]}), dim=0, keepdim=True))"
        )
    for suffix, operation in (
        ("col_expand_add", "+"),
        ("col_expand_sub", "-"),
        ("col_expand_mul", "*"),
        ("col_expand_div", "/"),
        ("row_expand_add", "+"),
        ("row_expand_sub", "-"),
        ("row_expand_mul", "*"),
        ("row_expand_div", "/"),
    ):
        m[f"buffer.{suffix}"] = lambda a, _kw, op=operation: (
            f"_buffer_write({a[2]}, _buffer_active({a[0]}) {op} _buffer_active({a[1]}))"
        )

    for suffix, operation in (
        ("row_expand_max", "maximum"),
        ("row_expand_min", "minimum"),
        ("col_expand_max", "maximum"),
        ("col_expand_min", "minimum"),
    ):
        m[f"buffer.{suffix}"] = lambda a, _kw, op=operation: (
            f"_buffer_write({a[2]}, torch.{op}(_buffer_active({a[0]}), _buffer_active({a[1]})))"
        )
    m["buffer.transpose"] = lambda a, _kw: (f"_buffer_write({a[2]}, _buffer_active({a[0]}).transpose(0, 1))")

    m["buffer.get_block_idx"] = lambda _a, _kw: "0"
    m["buffer.get_block_num"] = lambda _a, _kw: "1"
    m["buffer.get_subblock_idx"] = lambda _a, _kw: "_get_subblock_idx()"

    # --- Cross-core pipe ops ---
    m["tile.tpush_to_aiv"] = _handle_tpush_to_aiv
    m["tile.tpush_to_aic"] = _handle_tpush_to_aic
    m["tile.tpop_from_aic"] = _handle_tpop_from_aic
    m["tile.tpop_from_aiv"] = _handle_tpop_from_aiv
    m["tile.get_subblock_idx"] = lambda _a, _kw: "_get_subblock_idx()"

    m["system.set_intra_block"] = _reject_named_intra_block
    m["system.wait_intra_block"] = _reject_named_intra_block

    # --- System ops (no-ops) ---
    for op_name in (
        "system.sync_src",
        "system.sync_dst",
        "system.sync_set",
        "system.sync_wait",
        "system.set_flag",
        "system.wait_flag",
        "system.get_buf",
        "system.rls_buf",
        "system.set_ffts",
        "system.bar_v",
        "system.bar_m",
        "system.bar_mte1",
        "system.bar_mte2",
        "system.bar_mte3",
        "system.bar_fix",
        "system.bar_s",
        "system.bar_all",
        "system.fence",
        "system.cacheinvalid",
        "system.aic_initialize_pipe",
        "system.aiv_initialize_pipe",
        "system.reserve_buffer",
        "system.import_peer_buffer",
        "system.tfree_to_aic",
        "system.tfree_to_aiv",
    ):
        m[op_name] = _noop(op_name.split(".")[-1])

    m["buffer.peer_reserve"] = lambda _a, kw: f"_PeerReserve({kw['size']})"
    m["buffer.peer_reserve_addr"] = lambda a, _kw: a[0]
    m["buffer.peer_free"] = lambda a, _kw: f"{a[0]}._peer_reserve.free({a[0]})"
    m["buffer.peer_push"] = lambda a, kw: _handle_tpush_to_aiv([f"_buffer_read({a[0]}, {a[1]})"], kw)
    m["system.aic_initialize_pipe"] = _handle_aic_initialize_pipe


_register_ops()


# ---------------------------------------------------------------------------
# Binary / unary IR expression -> Python operator string
# ---------------------------------------------------------------------------
_BINARY_OP_STR: dict[type, str] = {
    _ir.Add: "+",
    _ir.Sub: "-",
    _ir.Mul: "*",
    _ir.FloorDiv: "//",
    _ir.FloorMod: "%",
    _ir.FloatDiv: "/",
    _ir.Min: "min",
    _ir.Max: "max",
    _ir.Pow: "**",
    _ir.Eq: "==",
    _ir.Ne: "!=",
    _ir.Lt: "<",
    _ir.Le: "<=",
    _ir.Gt: ">",
    _ir.Ge: ">=",
    _ir.And: "and",
    _ir.Or: "or",
    _ir.Xor: "^",
    _ir.BitAnd: "&",
    _ir.BitOr: "|",
    _ir.BitXor: "^",
    _ir.BitShiftLeft: "<<",
    _ir.BitShiftRight: ">>",
}


# ---------------------------------------------------------------------------
# TorchCodegen - IRVisitor subclass
# ---------------------------------------------------------------------------


class _BufferAllocationSizes(_ir.IRVisitor):
    """Index addressed allocations once so overlapping descriptors share bytes."""

    def __init__(self) -> None:
        super().__init__()
        self.sizes: dict[int, int] = {}
        self.has_buffer = False

    def visit_iter_arg(self, op: _ir.IterArg) -> None:
        pass

    def visit_call(self, op: _ir.Call) -> None:
        descriptor = op.type
        if op.op.name in (_ir.get_op("buffer.alloc").name, _ir.get_op("buffer.alloc_multi").name):
            slots = 1
            if isinstance(descriptor, _ir.MultiBufferType):
                slots = descriptor.slot_count
                descriptor = descriptor.element_type
            if not isinstance(descriptor, _ir.BufferType):
                raise ValueError("torch_codegen requires a Buffer descriptor")
            self.has_buffer = True
            if len(op.args) == 2:
                address = op.args[1]
                if not isinstance(address, _ir.ConstInt) or address.value < 0:
                    raise ValueError("torch_codegen requires static nonnegative buffer allocation addresses")
                size = descriptor.dtype.get_bit() // 8
                for extent in descriptor.shape:
                    size *= extent
                space = descriptor.memory_space.value
                self.sizes[space] = max(self.sizes.get(space, 0), address.value + slots * size)
        super().visit_call(op)


class TorchCodegen(_ir.IRVisitor):
    """Emit executable PyTorch code from PyPTO IR."""

    def __init__(
        self,
        *,
        check_shapes: bool = False,
        group_meta: dict[str, dict[str, Any]] | None = None,
        backend_type: _backend.BackendType | None = None,
    ) -> None:
        super().__init__()
        self._lines: list[str] = []
        self._indent: int = 0
        self._expr_result: str = ""
        # Fast-path name cache keyed by Python wrapper id.
        self._var_names_by_id: dict[int, str] = {}
        # Stable name cache keyed by semantic variable identity.
        self._var_names_by_key: dict[tuple[Any, ...], str] = {}
        # Keep wrapper refs alive during one function emission to avoid Python
        # reusing object ids for short-lived nanobind wrappers.
        self._seen_var_refs: list[_ir.Var] = []
        self._name_counter: dict[str, int] = {}
        self._buffer_pools_name = "buffer_storage"
        self._has_buffer_reserve = False
        self._yield_targets: list[str] = []  # names to assign on yield
        self._check_shapes: bool = check_shapes
        self._group_meta: dict[str, dict[str, Any]] = group_meta or {}
        if backend_type is None and _backend.is_backend_configured():
            backend_type = _backend.get_backend_type()
        self._a5_fixpipe = backend_type == _backend.BackendType.Ascend950
        self._backend: _backend.Backend | None = None
        self._hardware_c2v_split = False
        if backend_type is not None:
            self._backend = _backend.get_backend_instance(backend_type)
            spec = _backend.get_ascend_cross_core_spec(self._backend)
            self._hardware_c2v_split = spec is not None and spec.splits_cube_to_vector_transport_in_hardware

    # -- helpers --

    def _emit(self, line: str) -> None:
        self._lines.append("    " * self._indent + line)

    def _unique_name(self, hint: str) -> str:
        base = hint or "v"
        # Sanitize: replace non-identifier chars with underscore
        base = re.sub(r"[^a-zA-Z0-9_]", "_", base)
        # Collapse consecutive underscores
        base = re.sub(r"__+", "_", base).strip("_") or "v"
        # Ensure doesn't start with digit
        if base[0].isdigit():
            base = f"v_{base}"
        # Avoid Python keywords
        if keyword.iskeyword(base):
            base = f"{base}_v"
        count = self._name_counter.get(base, 0)
        if count == 0:
            self._name_counter[base] = 1
            return base
        self._name_counter[base] = count + 1
        return f"{base}_{count}"

    def _name_of(self, var: _ir.Var) -> str:
        key = self._var_semantic_key(var)
        vid = id(var)
        if vid in self._var_names_by_id:
            return self._var_names_by_id[vid]

        if key in self._var_names_by_key:
            name = self._var_names_by_key[key]
        else:
            name = self._unique_name(var.name_hint)
            self._var_names_by_key[key] = name

        self._var_names_by_id[vid] = name
        self._seen_var_refs.append(var)
        return name

    @staticmethod
    def _var_semantic_key(var: _ir.Var) -> tuple[Any, ...]:
        """Build a stable key for nanobind-backed IR vars.

        IR callbacks may wrap the same underlying C++ Var with different Python
        objects, so ``id(var)`` alone is not stable across visits. ``Var`` carries
        a ``unique_id`` for exactly this purpose -- a process-unique counter
        assigned at construction, documented as the key to use when deduplicating
        wrappers of the same underlying object. ``IterArg`` shares the counter.

        Keying on it is both stricter and looser than the surrounding fields in
        the ways we need: two wrappers of one Var always agree, and two distinct
        Vars never collide, including when both carry ``Span.unknown()`` and the
        same name and type -- a case name/type/span fields cannot separate.
        """
        unique_id = getattr(var, "unique_id", None)
        if unique_id is not None:
            return (type(var).__name__, int(unique_id))

        # No identity available (a non-Var duck type): fall back to the
        # descriptive fields rather than merging everything onto one key.
        var_type = getattr(var, "type", None)
        return (
            type(var).__name__,
            getattr(var, "name_hint", ""),
            id(var),
            str(var_type) if var_type is not None else "",
        )

    def _visit_expr_str(self, expr: _ir.Expr) -> str:
        # Force nested Call nodes through our Python visit_call implementation.
        # Some C++ visitor dispatch paths can bypass visit_call for nested calls
        # and leave only the last-visited argument string in _expr_result.
        if isinstance(expr, _ir.Call):
            self.visit_call(expr)
        else:
            self.visit_expr(expr)
        return self._expr_result

    def _emit_body(self, body: _ir.ControlFlowBody) -> None:
        """Emit an indented suite, including pass when its IR emits no statements."""
        self._indent += 1
        start = len(self._lines)
        self.visit_control_flow_body(body)
        if len(self._lines) == start:
            self._emit("pass")
        self._indent -= 1

    def _emit_iter_arg_inits(self, iter_args: list[_ir.IterArg]) -> list[str]:
        """Emit init assignments for SSA iter_args and return their names."""
        names: list[str] = []
        for ia in iter_args:
            name = self._name_of(ia)
            names.append(name)
            init_val = self._visit_expr_str(ia.initValue)
            self._emit(f"{name} = {init_val}")
        return names

    def _alias_return_vars(self, return_vars: list[_ir.Var], names: list[str]) -> None:
        """Map return_vars to the same names as iter_args after a loop."""
        for rv, name in zip(return_vars, names):
            self._var_names_by_id[id(rv)] = name
            self._var_names_by_key[self._var_semantic_key(rv)] = name
            self._seen_var_refs.append(rv)

    # -- top-level --

    def visit_program(self, program: _ir.Program) -> None:
        for _gv, func in program.functions.items():
            self.visit_function(func)

    def _emit_dyn_dim_symbols(self, func: _ir.Function) -> None:
        """Define the dyn-dim symbols this signature declares.

        A ``pl.dynamic("M")`` symbol names the runtime extent of the argument
        declaring it, and an Orchestration body may use it as a *value* — a folded
        ``pl.tensor.dim``, a loop bound, a ``pl.create_tensor`` extent. Emitted as a
        bare name it would simply be undefined at ``exec``, so read it from the
        first parameter declaring it.

        Orchestration only: a kernel is handed partial data for boundary tiles (see
        the shape check above), so there a parameter's runtime shape is not the
        extent its type declares.
        """
        if not _ir.is_orchestration_like(func.func_type):
            return
        defined: set[str] = set()
        for param in func.params:
            if not isinstance(param.type, _ir.TensorType):
                continue
            param_name = self._name_of(param)
            for axis, extent in enumerate(param.type.shape):
                if not isinstance(extent, _ir.Var):
                    continue
                name = self._name_of(extent)
                if name == param_name or name in defined:
                    continue
                defined.add(name)
                self._emit(f"{name} = {param_name}.shape[{axis}]")

    def visit_function(self, func: _ir.Function) -> None:
        self._has_buffer_reserve = False
        for param in func.params:
            _validate_reference_type(param.type)
        for result_type in func.return_types:
            _validate_reference_type(result_type)
        # Keep names function-local. IR may reuse object ids across functions;
        # sharing maps at program scope can emit stale names.
        self._var_names_by_id = {}
        self._var_names_by_key = {}
        self._seen_var_refs = []
        self._name_counter = {}
        self._yield_targets = []

        params = [self._name_of(p) for p in func.params]
        self._emit(f"def {func.name}({', '.join(params)}):")
        self._indent += 1
        if self._check_shapes:
            for p in func.params:
                # InCore kernel params may receive partial data (boundary tiles),
                # so only check dtype — not shape — for all function params.
                self._emit_shape_dtype_check(self._name_of(p), p.type, shape=False)
        self._emit_dyn_dim_symbols(func)
        allocations = _BufferAllocationSizes()
        allocations.visit_stmt(func.body)
        self._buffer_pools_name = self._unique_name("buffer_storage")
        if allocations.has_buffer:
            self._emit(
                f"{self._buffer_pools_name} = "
                f"{{space: torch.empty(size, dtype=torch.uint8) "
                f"for space, size in {allocations.sizes!r}.items()}}"
            )
        n_before = len(self._lines)
        self.visit_stmt(func.body)
        if len(self._lines) == n_before:
            self._emit("pass")
        self._indent -= 1
        self._emit("")

    # -- expression visitors --

    def visit_var(self, op: _ir.Var) -> None:
        self._expr_result = self._name_of(op)

    def visit_iter_arg(self, op: _ir.IterArg) -> None:
        self._expr_result = self._name_of(op)

    def visit_mem_ref(self, op: _ir.MemRef) -> None:
        self._expr_result = self._name_of(op)

    def visit_const_int(self, op: _ir.ConstInt) -> None:
        self._expr_result = str(op.value)

    def visit_const_float(self, op: _ir.ConstFloat) -> None:
        self._expr_result = repr(op.value)

    def visit_const_bool(self, op: _ir.ConstBool) -> None:
        self._expr_result = "True" if op.value else "False"

    def visit_make_tuple(self, op: _ir.MakeTuple) -> None:
        elems = [self._visit_expr_str(e) for e in op.elements]
        self._expr_result = f"({', '.join(elems)},)" if len(elems) == 1 else f"({', '.join(elems)})"

    def visit_tuple_get_item_expr(self, op: _ir.TupleGetItemExpr) -> None:
        tup = self._visit_expr_str(op.tuple)
        self._expr_result = f"{tup}[{op.index}]"

    def visit_binary_expr(self, op: _ir.BinaryExpr) -> None:
        left = self._visit_expr_str(op.left)
        right = self._visit_expr_str(op.right)
        op_str = _BINARY_OP_STR.get(type(op), "+")
        if op_str in ("min", "max"):
            self._expr_result = f"{op_str}({left}, {right})"
        else:
            self._expr_result = f"({left} {op_str} {right})"

    def visit_unary_expr(self, op: _ir.UnaryExpr) -> None:
        operand = self._visit_expr_str(op.operand)
        if isinstance(op, _ir.Neg):
            self._expr_result = f"(-{operand})"
        elif isinstance(op, _ir.Not):
            self._expr_result = f"(not {operand})"
        elif isinstance(op, _ir.BitNot):
            self._expr_result = f"(~{operand})"
        elif isinstance(op, _ir.Abs):
            self._expr_result = f"abs({operand})"
        elif isinstance(op, _ir.Cast):
            self._expr_result = (
                f"torch.as_tensor({operand}).to({_torch_dtype(op.dtype)})"
                if hasattr(op, "dtype")
                else f"int({operand})"
            )
        else:
            self._expr_result = operand

    def _buffer_descriptor(self, op: _ir.Call) -> _ir.BufferType:
        """Validate the Vec and ordinary cube descriptors modeled by Torch."""
        descriptor = op.type.element_type if isinstance(op.type, _ir.MultiBufferType) else op.type
        if not isinstance(descriptor, _ir.BufferType):
            raise ValueError("torch_codegen requires a Buffer descriptor")
        if descriptor.memory_space == _ir.MemorySpace.Vec:
            # A single physical column is contiguous in both tensor views;
            # retaining its descriptor layout still matters to native codegen.
            column_vector = (
                descriptor.dtype == DataType.FP32
                and len(descriptor.shape) == 2
                and descriptor.shape[1] == 1
                and descriptor.blayout == _ir.TileLayout.col_major
            )
            if (
                descriptor.blayout != _ir.TileLayout.row_major and not column_vector
            ) or descriptor.slayout != _ir.TileLayout.none_box:
                raise ValueError(
                    "torch_codegen requires dense row-major Vec or FP32 column-vector descriptors"
                )
        elif (
            descriptor.memory_space
            not in (_ir.MemorySpace.Mat, _ir.MemorySpace.Left, _ir.MemorySpace.Right, _ir.MemorySpace.Acc)
            or descriptor.fractal not in (512, 1024)
            or descriptor.blayout not in (_ir.TileLayout.row_major, _ir.TileLayout.col_major)
            or descriptor.slayout not in (_ir.TileLayout.row_major, _ir.TileLayout.col_major)
            or any(extent < 0 for extent in descriptor.valid_shape)
        ):
            raise ValueError("torch_codegen requires static boxed matrix Buffer descriptors")
        return descriptor

    @staticmethod
    def _matrix_descriptor_args(descriptor: _ir.BufferType) -> str:
        return (
            f"{tuple(descriptor.shape)!r}, {_torch_buffer_dtype(descriptor.dtype)}, "
            f"{tuple(descriptor.valid_shape)!r}, "
            f"{descriptor.blayout == _ir.TileLayout.row_major}, "
            f"{descriptor.slayout == _ir.TileLayout.row_major}, {descriptor.fractal}"
        )

    def _visit_buffer_call(self, op: _ir.Call, arg_strs: list[str], kw: dict[str, Any]) -> bool:
        op_name = op.op.name
        if op_name == _ir.get_op("buffer.peer_reserve").name:
            self._has_buffer_reserve = True
        if op_name in (_ir.get_op("buffer.alloc").name, _ir.get_op("buffer.alloc_multi").name):
            descriptor = self._buffer_descriptor(op)
            address = arg_strs[1] if len(arg_strs) == 2 else "None"
            if descriptor.memory_space == _ir.MemorySpace.Vec:
                allocate = "_buffer_alloc"
                args = (
                    f"{tuple(descriptor.shape)!r}, {_torch_buffer_dtype(descriptor.dtype)}, "
                    f"{tuple(descriptor.valid_shape)!r}, {arg_strs[0]}"
                )
            else:
                allocate = "_matrix_alloc"
                args = self._matrix_descriptor_args(descriptor)
            prefix = f"{allocate}("
            if isinstance(op.type, _ir.MultiBufferType):
                stride = descriptor.dtype.get_bit() // 8
                for extent in descriptor.shape:
                    stride *= extent
                prefix = f"_buffer_alloc_slots({allocate}, {op.type.slot_count}, {stride}, "
            self._expr_result = (
                f"{prefix}{self._buffer_pools_name}, {descriptor.memory_space.value}, {address}, {args})"
            )
        elif (
            self._has_buffer_reserve
            and op_name == _ir.get_op("system.aiv_initialize_pipe").name
            and kw.get("dir_mask") == 1
        ):
            depth = kw.get("local_slot_num", kw.get("slot_num", 8))
            self._expr_result = f"{arg_strs[0]}.initialize({kw['slot_size']}, {depth})"
        elif op_name == _ir.get_op("buffer.peer_pop").name:
            payload = _handle_tpop_from_aic([], kw)
            descriptor = self._buffer_descriptor(op)
            self._expr_result = f"{arg_strs[0]}.pop({payload}, {tuple(descriptor.shape)!r}, {arg_strs[1]})"
        elif op_name == _ir.get_op("buffer.slot").name:
            self._expr_result = f"{arg_strs[0]}[{arg_strs[1]}]"
        elif op_name == _ir.get_op("buffer.subview").name:
            descriptor = self._buffer_descriptor(op)
            valid = arg_strs[2] if len(arg_strs) == 3 else repr(tuple(descriptor.valid_shape))
            self._expr_result = (
                f"_buffer_subview({arg_strs[0]}, {arg_strs[1]}, {tuple(descriptor.shape)!r}, {valid})"
            )
        elif op_name == _ir.get_op("buffer.reshape").name:
            descriptor = self._buffer_descriptor(op)
            if descriptor.memory_space == _ir.MemorySpace.Vec:
                self._expr_result = (
                    f"_buffer_set_valid({arg_strs[0]}.view({_torch_buffer_dtype(descriptor.dtype)})"
                    f".view({tuple(descriptor.shape)!r}), {tuple(descriptor.valid_shape)!r})"
                )
            else:
                self._expr_result = (
                    f"_matrix_reshape({arg_strs[0]}, {self._matrix_descriptor_args(descriptor)})"
                )
        else:
            return False
        return True

    def _tpush_valid_shape(self, tile_type: _ir.Type, kw: dict[str, Any]) -> str | None:
        if not self._hardware_c2v_split or kw.get("split") != 1 or "lane_stride" in kw:
            return None
        if (
            not isinstance(tile_type, _ir.TileType)
            or _ir_core._get_a5_c2v_row_tail_box_stride(tile_type) is None
        ):
            return None
        view = tile_type.get_effective_tile_view()
        rows, cols = (self._visit_expr_str(dim) for dim in view.valid_shape)
        return f"({rows}, {cols})"

    def visit_call(self, op: _ir.Call) -> None:
        _validate_reference_call(op, self._backend)
        op_name = op.op.name
        handler = _OP_MAP.get(op_name)

        # Evaluate arguments
        arg_strs = [self._visit_expr_str(a) for a in op.args]
        kw = _reference_call_kwargs(op, arg_strs, self._a5_fixpipe)

        if self._visit_buffer_call(op, arg_strs, kw):
            return
        if op_name == _ir.get_op("tensor.view").name:
            if len(arg_strs) >= 4:
                self._expr_result = f"_tensor_window({', '.join(arg_strs)})"
            elif len(arg_strs) >= 2:
                result_view = getattr(op.type, "tensor_view", None)
                is_dn = result_view is not None and result_view.layout == _ir.TensorLayout.DN
                valid_shape = f", {arg_strs[2]}" if len(arg_strs) == 3 else ""
                self._expr_result = f"_tensor_view({arg_strs[0]}, {arg_strs[1]}, {is_dn}{valid_shape})"
            else:
                src_view = getattr(op.args[0].type, "tensor_view", None)
                result_view = getattr(op.type, "tensor_view", None)
                src_layout = src_view.layout if src_view is not None else _ir.TensorLayout.ND
                if result_view is not None and result_view.layout != src_layout:
                    self._expr_result = f"{arg_strs[0]}.mT"
                else:
                    self._expr_result = arg_strs[0]
        elif op_name == _ir.get_op("tile.tpush_to_aiv").name:
            valid_shape = self._tpush_valid_shape(op.args[0].type, kw)
            self._expr_result = _handle_tpush_to_aiv(arg_strs, kw, valid_shape=valid_shape)
        elif handler is not None:
            self._expr_result = handler(arg_strs, kw)
        elif isinstance(op.op, _ir.GlobalVar):
            # Cross-function call
            if op_name in self._group_meta:
                args_str = ", ".join(arg_strs)
                if args_str:
                    self._expr_result = f"_run_group_call('{op_name}', {args_str})"
                else:
                    self._expr_result = f"_run_group_call('{op_name}')"
            else:
                self._expr_result = f"{op_name}({', '.join(arg_strs)})"
        else:
            raise ValueError(
                f"Unsupported op '{op_name}' in torch_codegen. "
                f"Register a handler in _OP_MAP or use a GlobalVar for cross-function calls."
            )

    # -- statement visitors --

    def _emit_shape_dtype_check(self, var_name: str, var_type: _ir.Type, *, shape: bool = True) -> None:
        """Emit runtime assertions for tensor/tile shape and dtype.

        Args:
            var_name: The Python variable name to check.
            var_type: The IR type annotation.
            shape: If True, also check shape (not just dtype).  Function
                parameters may receive partial tiles so shape checks are
                skipped for them.
        """
        if not isinstance(var_type, (_ir.TensorType, _ir.TileType)):
            return

        ir_shape = var_type.shape
        dtype = var_type.dtype
        torch_dt = _torch_dtype(dtype)

        self._emit(
            f"assert isinstance({var_name}, torch.Tensor), "
            f'f"Expected {var_name} to be a Tensor, got {{type({var_name}).__name__}}"'
        )
        if shape:
            # Check if all dimensions are ConstInt.  Non-ConstInt dimensions
            # (including Vars from pl.dynamic()) cause us to fall back to an
            # ndim-only check plus per-static-dim assertions.
            all_static = all(isinstance(d, _ir.ConstInt) for d in ir_shape)
            if all_static:
                dim_strs = [self._visit_expr_str(d) for d in ir_shape]
                shape_expr = f"({', '.join(dim_strs)},)" if len(dim_strs) == 1 else f"({', '.join(dim_strs)})"
                self._emit(
                    f"assert {var_name}.shape == {shape_expr}, "
                    f'f"Shape mismatch for {var_name}: expected {shape_expr}, got {{{var_name}.shape}}"'
                )
            else:
                # At least one dynamic dim — only check rank and static dims
                ndim = len(ir_shape)
                self._emit(
                    f"assert {var_name}.ndim == {ndim}, "
                    f'f"Rank mismatch for {var_name}: expected {ndim}D, got {{{var_name}.ndim}}D"'
                )
                for i, d in enumerate(ir_shape):
                    if isinstance(d, _ir.ConstInt):
                        self._emit(
                            f"assert {var_name}.shape[{i}] == {d.value}, "
                            f'f"Dim {i} mismatch for {var_name}: expected {d.value}, '
                            f'got {{{var_name}.shape[{i}]}}"'
                        )
        self._emit(
            f"assert {var_name}.dtype == {torch_dt}, "
            f'f"Dtype mismatch for {var_name}: expected {torch_dt}, got {{{var_name}.dtype}}"'
        )

    def visit_assign_stmt(self, op: _ir.AssignStmt) -> None:
        name = self._name_of(op.var)
        val = self._visit_expr_str(op.value)
        self._emit(f"{name} = {val}")
        if self._check_shapes:
            self._emit_shape_dtype_check(name, op.var.type)

    def visit_eval_stmt(self, op: _ir.EvalStmt) -> None:
        val = self._visit_expr_str(op.expr)
        self._emit(val)

    def visit_return_stmt(self, op: _ir.ReturnStmt) -> None:
        if op.value:
            vals = [self._visit_expr_str(v) for v in op.value]
            if len(vals) == 1:
                self._emit(f"return {vals[0]}")
            else:
                self._emit(f"return {', '.join(vals)}")
        else:
            self._emit("return")

    def visit_seq_stmts(self, op: _ir.SeqStmts) -> None:
        for s in op.stmts:
            self.visit_stmt(s)

    def visit_break_stmt(self, op: _ir.BreakStmt) -> None:
        self._emit("break")

    def visit_continue_stmt(self, op: _ir.ContinueStmt) -> None:
        self._emit("continue")

    def visit_control_flow_body(self, body: _ir.ControlFlowBody) -> None:
        self.visit_stmt(body.stmts)
        if self._yield_targets and body.yield_values:
            # Region yields assign simultaneously. Sequential writes corrupt swaps
            # when a later operand reads an earlier target (including scalar carries).
            values = [self._visit_expr_str(value) for value in body.yield_values]
            self._emit(f"{', '.join(self._yield_targets)} = {', '.join(values)}")

    def visit_for_stmt(self, op: _ir.ForStmt) -> None:
        loop_var = self._name_of(op.loop_var)
        start = self._visit_expr_str(op.start)
        stop = self._visit_expr_str(op.stop)
        step = self._visit_expr_str(op.step)

        iter_arg_names = self._emit_iter_arg_inits(op.iter_args)

        old_targets = self._yield_targets
        self._yield_targets = iter_arg_names

        self._emit(f"for {loop_var} in range({start}, {stop}, {step}):")
        self._emit_body(op.body)

        self._yield_targets = old_targets
        self._alias_return_vars(op.return_vars, iter_arg_names)

    def visit_while_stmt(self, op: _ir.WhileStmt) -> None:
        iter_arg_names = self._emit_iter_arg_inits(op.iter_args)

        old_targets = self._yield_targets
        self._yield_targets = iter_arg_names

        cond = self._visit_expr_str(op.condition)
        self._emit(f"while {cond}:")
        self._emit_body(op.body)

        self._yield_targets = old_targets
        self._alias_return_vars(op.return_vars, iter_arg_names)

    def visit_if_stmt(self, op: _ir.IfStmt) -> None:
        cond = self._visit_expr_str(op.condition)

        return_var_names = [self._name_of(rv) for rv in op.return_vars]

        old_targets = self._yield_targets
        self._yield_targets = return_var_names

        self._emit(f"if {cond}:")
        self._emit_body(op.then_body)

        if op.has_else():
            self._emit("else:")
            self._emit_body(op.else_body)

        self._yield_targets = old_targets

    def get_output(self) -> str:
        return "\n".join(self._lines)


# The C++ IRVisitor dispatches to specific visit_add, visit_mul, etc. rather
# than the generic visit_binary_expr / visit_unary_expr.  Generate thin
# delegates so the codegen in those generic methods is actually reached.
for _method_name in (
    "visit_add",
    "visit_sub",
    "visit_mul",
    "visit_floor_div",
    "visit_floor_mod",
    "visit_float_div",
    "visit_min",
    "visit_max",
    "visit_pow",
    "visit_eq",
    "visit_ne",
    "visit_lt",
    "visit_le",
    "visit_gt",
    "visit_ge",
    "visit_and",
    "visit_or",
    "visit_xor",
    "visit_bit_and",
    "visit_bit_or",
    "visit_bit_xor",
    "visit_bit_shift_left",
    "visit_bit_shift_right",
):
    setattr(TorchCodegen, _method_name, TorchCodegen.visit_binary_expr)

for _method_name in ("visit_neg", "visit_not", "visit_bit_not", "visit_abs", "visit_cast"):
    setattr(TorchCodegen, _method_name, TorchCodegen.visit_unary_expr)


def _select_entry_function(node: _ir.Program | _ir.Function) -> _ir.Function:
    """Choose the callable entry function for runtime validation."""
    if isinstance(node, _ir.Function):
        return node

    funcs = list(node.functions.values())
    if not funcs:
        raise ValueError(f"Program {node.name!r} has no functions")
    if len(funcs) == 1:
        return funcs[0]

    for func in funcs:
        if func.func_type == _ir.FunctionType.Orchestration:
            return func
    raise ValueError(f"Program {node.name!r} has {len(funcs)} functions but no Orchestration entry")


def _resolve_tensor_from_dict(param_name: str, tensors: dict[str, Any]) -> Any:
    """Resolve a parameter name against tensor dict keys with SSA fallback."""
    if param_name in tensors:
        return tensors[param_name]

    base_name = _SSA_SUFFIX_RE.sub("", param_name)
    if base_name in tensors:
        return tensors[base_name]

    raise KeyError(
        f"Cannot resolve tensor for parameter {param_name!r}. Available keys: {sorted(tensors.keys())}"
    )


def _validate_tensor_dict_arg(name: str, value: Any) -> dict[str, torch.Tensor]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be dict[str, Tensor], got {type(value).__name__}")

    # isinstance on Any narrows to dict[Unknown, Unknown]; a declared type would
    # kill the key/value guards, so cast the container after the check and keep
    # the per-entry isinstance validation below.
    raw = cast("dict[object, object]", value)
    for key, tensor in raw.items():
        if not isinstance(key, str):
            raise TypeError(f"{name} key must be str, got {type(key).__name__}")
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name}[{key!r}] must be torch.Tensor, got {type(tensor).__name__}")
    return cast("dict[str, torch.Tensor]", value)


def _validate_non_negative_float_arg(name: str, value: Any) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a non-negative float, got {value!r}")
    casted = float(value)
    if casted < 0:
        raise ValueError(f"{name} must be a non-negative float, got {value!r}")
    return casted


def _collect_pass_ir_files(ir_dir: str) -> list[Path]:
    ir_path = Path(ir_dir)
    if not ir_path.exists():
        raise FileNotFoundError(f"IR path does not exist: {ir_dir}")

    if ir_path.is_file():
        if ir_path.suffix != ".py":
            raise ValueError(f"IR file must be a .py file, got: {ir_path}")
        return [ir_path]

    ir_files = sorted(p for p in ir_path.iterdir() if p.is_file() and p.suffix == ".py")
    if not ir_files:
        raise ValueError(f"No .py IR files found under: {ir_dir}")
    return ir_files


def _build_codegen_entry(
    ir_file: Path,
    backend_type: _backend.BackendType | None,
) -> tuple[_ir.Function, Callable[..., Any]]:
    binary_path = ir_file.with_suffix(".msgpack")
    parsed = _ir.deserialize(binary_path.read_bytes()) if binary_path.is_file() else pl.loads(str(ir_file))
    if not isinstance(parsed, (_ir.Program, _ir.Function)):
        raise ValueError(
            f"Parsed object from {ir_file} must be Program/Function, got {type(parsed).__name__}"
        )

    entry_func = _select_entry_function(parsed)
    code = torch_codegen(parsed, check_shapes=True, backend_type=backend_type)
    namespace: dict[str, Any] = {}
    exec(code, namespace)  # noqa: S102

    entry = namespace.get(entry_func.name)
    if not callable(entry):
        raise ValueError(f"Generated code from {ir_file} has no callable entry {entry_func.name!r}")
    return entry_func, entry


def _compare_expected_tensors(
    ir_file: Path,
    run_tensors: dict[str, torch.Tensor],
    expected: dict[str, torch.Tensor],
    *,
    rtol: float,
    atol: float,
) -> None:
    pass_name = ir_file.stem
    print("=" * 20, f"{pass_name}", "=" * 20)
    for key, exp_tensor in expected.items():
        actual = run_tensors.get(key)
        if actual is None:
            raise ValueError(
                f"{ir_file}: expected key {key!r} not found in tensors after execution; "
                f"available keys: {sorted(run_tensors.keys())}"
            )
        if not isinstance(actual, torch.Tensor):  # pyright: ignore[reportUnnecessaryIsInstance] -- mistyped-input guard: values come from exec'd generated code
            raise TypeError(
                f"{ir_file}: tensors[{key!r}] must be torch.Tensor after execution, "
                f"got {type(actual).__name__}"
            )
        ok = torch.allclose(actual, exp_tensor, rtol=rtol, atol=atol)
        diff = float((actual - exp_tensor).abs().max().item())
        print(f"validate tensor: {key!r}, max_abs_diff: {diff:.6e}, pass: {ok}")
        if not ok:
            raise AssertionError(
                f"{ir_file}: tensor mismatch for key {key!r}, "
                f"max abs diff {diff:.6e} exceeds tolerance "
                f"(rtol={rtol:.3e}, atol={atol:.3e})"
            )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def torch_codegen(
    node: _ir.Program | _ir.Function,
    *,
    check_shapes: bool = False,
    backend_type: _backend.BackendType | None = None,
) -> str:
    """Emit executable PyTorch code from a PyPTO IR Program or Function.

    The generated code can be exec()'d with torch available to numerically
    verify IR semantics at any pipeline stage.

    Args:
        node: A Program or Function IR node
        check_shapes: If True, emit runtime assertions to verify that every
            tensor/tile variable's shape and dtype match the IR type annotations.
        backend_type: Target used to validate FIXPIPE extracts and replay cross-core transport. Defaults to
            the configured backend.

    Returns:
        String of executable Python/PyTorch code
    """
    group_meta: dict[str, dict[str, Any]] = {}
    if isinstance(node, _ir.Program):
        group_meta = _build_group_meta(node)

    cg = TorchCodegen(check_shapes=check_shapes, group_meta=group_meta, backend_type=backend_type)
    lines = [_PREAMBLE]
    if group_meta:
        lines.append(f"_GROUP_META.update({group_meta!r})")
        lines.append("")

    if isinstance(node, _ir.Program):
        cg.visit_program(node)
    # Provably true under the declared union, but a deliberate dispatch guard:
    # out-of-contract types must reach the TypeError below, not this branch.
    elif isinstance(node, _ir.Function):  # pyright: ignore[reportUnnecessaryIsInstance]
        cg.visit_function(node)
    else:
        raise TypeError(f"torch_codegen expects Program or Function, got {type(node).__name__}")

    lines.append(cg.get_output())
    return "\n".join(lines)


def validate_pass_ir_codegen_results(
    ir_dir: str,
    tensors: dict[str, torch.Tensor],
    expected: dict[str, torch.Tensor],
    *,
    rtol: float = 5e-2,
    atol: float = 5e-2,
    backend_type: _backend.BackendType | None = None,
) -> None:
    """Validate torch_codegen correctness on each pass IR file in a directory.

    Args:
        ir_dir: Directory that contains IR Python files (for example,
            PassManager dump files like ``00_frontend.py``, ``01_after_xxx.py``).
            A single ``.py`` file path is also accepted.
        tensors: Input tensors for executing generated functions, keyed by
            function parameter name.
        expected: Expected tensors keyed by tensor name.
        rtol: Relative tolerance for ``torch.allclose``.
        atol: Absolute tolerance for ``torch.allclose``.
        backend_type: Backend whose cross-core transport is replayed.

    Prints:
        Per-pass validation summary with max absolute differences.

    Raises:
        FileNotFoundError: If ``ir_dir`` does not exist.
        ValueError: If no IR files found, parse result invalid, output missing,
            or tolerance arguments are invalid.
        TypeError: If ``tensors``/``expected`` are not
            ``dict[str, torch.Tensor]``.
        RuntimeError: If generated code execution fails.
        AssertionError: If numeric comparison fails.
    """
    validated_tensors = _validate_tensor_dict_arg("tensors", tensors)
    validated_expected = _validate_tensor_dict_arg("expected", expected)
    validated_rtol = _validate_non_negative_float_arg("rtol", rtol)
    validated_atol = _validate_non_negative_float_arg("atol", atol)
    ir_files = _collect_pass_ir_files(ir_dir)

    for ir_file in ir_files:
        entry_func, entry = _build_codegen_entry(ir_file, backend_type)
        run_tensors = {k: v.clone() for k, v in validated_tensors.items()}
        args = [_resolve_tensor_from_dict(param.name_hint, run_tensors) for param in entry_func.params]
        entry(*args)
        _compare_expected_tensors(
            ir_file,
            run_tensors,
            validated_expected,
            rtol=validated_rtol,
            atol=validated_atol,
        )
