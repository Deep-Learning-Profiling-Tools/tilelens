"""Opt-in checks of the declared partition extent at NKI ISA operand use.

This is a partial ISA contract checker, not a compiler or allocation oracle. Large
free dimensions and HBM tensors are unrestricted by this particular check.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import inspect

_ENABLED: ContextVar[bool] = ContextVar("nki_partition_contract_checks", default=False)


class ISAContractError(ValueError):
    """A witnessed violation with machine-readable operand geometry."""

    def __init__(self, finding: dict):
        self.finding = finding
        if finding["kind"] == "matmul_partition_mismatch":
            message = (
                f"nc_matmul partition mismatch: stationary={finding['stationary_extent']} "
                f"!= moving={finding['moving_extent']}; "
                f"stationary shape={finding['stationary_shape']}, moving shape={finding['moving_shape']}"
            )
        elif finding["kind"] == "activation_copy_tensor_bias":
            message = ("activation with op=copy accepts only an immediate (Python number) bias; "
                       f"a tensor bias of shape {finding['bias_shape']} was passed (compiler rule NCC_IBVF043)")
        elif finding["kind"] == "partition_start_alignment":
            message = (f"{finding['operation']} {finding['operand']} accesses {finding['partition_extent']} partitions "
                       f"starting at partition {finding['partition_start']}; the start must be a multiple of "
                       f"{finding['required_multiple']}")
        elif finding["kind"] == "tensor_tensor_partition_start_mismatch":
            message = (f"tensor_tensor inputs start at different partitions "
                       f"({finding['data1_start']} vs {finding['data2_start']})")
        else:
            message = (
                f"{finding['operation']} {finding['operand']} partition axis "
                f"{finding['partition_axis']} has extent {finding['partition_extent']}, "
                f"exceeding {finding['limit']}; shape={finding['shape']}"
            )
        super().__init__(message)


def checks_enabled() -> bool:
    return _ENABLED.get()


@contextmanager
def partition_contract_checks(enabled: bool = True):
    """Enable checks within a launch; nested and exceptional exits restore state."""
    token = _ENABLED.set(enabled)
    try:
        yield
    finally:
        _ENABLED.reset(token)



def partition_preserving_view(array, keys, partition_axis):
    """Basic SDK view semantics: preserve an indexed on-chip partition dimension.

    Convert integer selections to slices before squeezing free axes so even scalar
    HBM selections remain shared-storage arrays. None/fancy indexing is unvalidated.
    """
    import numpy as np

    keys = keys if isinstance(keys, tuple) else (keys,)
    if sum(k is Ellipsis for k in keys) > 1:
        raise IndexError("at most one ellipsis is supported")
    if any(k is Ellipsis for k in keys):
        index = next(i for i, k in enumerate(keys) if k is Ellipsis)
        keys = keys[:index] + (slice(None),) * (array.ndim - len(keys) + 1) + keys[index + 1:]
    if len(keys) > array.ndim:
        raise IndexError("too many indices")
    keys = keys + (slice(None),) * (array.ndim - len(keys))
    converted, dropped = [], []
    for axis, key in enumerate(keys):
        if isinstance(key, int):
            index = key + array.shape[axis] if key < 0 else key
            if not 0 <= index < array.shape[axis]:
                raise IndexError(f"index {key} out of bounds for axis {axis}")
            converted.append(slice(index, index + 1))
            if axis != partition_axis:
                dropped.append(axis)
        elif isinstance(key, slice):
            converted.append(key)
        else:
            raise NotImplementedError("partition view checks support basic integer/slice indexing only")
    value = array[tuple(converted)]
    if dropped:
        value = np.squeeze(value, axis=tuple(dropped))
    axis = partition_axis
    if axis is not None:
        axis -= sum(i < axis for i in dropped)
    minimum_rank = 2 if axis is not None else 1
    while value.ndim < minimum_rank:
        value = np.expand_dims(value, -1)
    return value, axis

def partition_start_rule_enabled() -> bool:
    import os

    return os.environ.get("NKI_ISA_PARTITION_START_RULE") == "1"


def _partition_start(tile):
    """First partition of an on-chip view inside its root allocation, or None when it cannot be derived."""
    root = tile
    while getattr(root, "_parent", None) is not None:
        root = root._parent
    data, base = getattr(tile, "data", None), getattr(root, "data", None)
    if data is None or base is None or not base.size or not data.size:
        return None
    axis = root.partition_axis if getattr(root, "partition_axis", None) is not None else 0
    if axis >= base.ndim:
        return None
    stride = int(base.strides[axis])
    row = int(base.dtype.itemsize)
    for extent in base.shape[axis + 1:]:
        row *= int(extent)
    if stride != row or any(int(s) < 0 for s in data.strides):
        return None  # not a plain partition-major allocation, or a reversed view
    offset = int(data.ctypes.data) - int(base.ctypes.data)
    if offset < 0 or offset >= base.nbytes:
        return None
    return (offset // stride) % int(base.shape[axis])


def checked_operation(operation: str, function):
    """Check actual on-chip operands, including the explicit partition-axis marker."""
    signature = inspect.signature(function)

    @wraps(function)
    def checked(*args, **kwargs):
        if checks_enabled():
            from triton_viz.core.simulation.nki_beta2 import NDArray

            operands = signature.bind(*args, **kwargs).arguments
            for name, tile in operands.items():
                if not isinstance(tile, NDArray) or tile.buffer not in ("sbuf", "psum"):
                    continue
                # Bare nl.ndarray currently records None for an unmarked shape.
                # The ISA default is the leading axis; explicit par_dim survives
                # in partition_axis and must take precedence over this default.
                axis = tile.partition_axis if tile.partition_axis is not None else 0
                if not tile.shape:
                    continue
                extent = tile.shape[axis]
                if extent > 128:
                    raise ISAContractError(
                        {
                            "kind": "partition_extent_limit",
                            "operation": operation,
                            "operand": name,
                            "buffer": tile.buffer,
                            "shape": list(tile.shape),
                            "partition_axis": axis,
                            "partition_extent": extent,
                            "limit": 128,
                            "confidence": "witnessed_isa_constraint",
                            "guidance": (
                                "Keep the on-chip partition extent <=128. Increase contiguous "
                                "free-axis bytes or use partition-sized slices; do not place "
                                "extra rows on the partition axis. Check slicing and matmul "
                                "contraction semantics after changing the layout."
                            ),
                        }
                    )
            if partition_start_rule_enabled() and operation != "dma_copy":
                # Development rule (found on the stencil drafts of the new-operator study, not yet
                # validated against every compiled source; enabled by NKI_ISA_PARTITION_START_RULE=1).
                # The compiler rejected on-chip accesses of (count, start) = (127, 1), (63, 1), (16, 16),
                # (1, 127) with "Invalid access of N partitions starting at partition S", and
                # tensor_tensor operands whose views start at different partitions. The rejected instructions
                # were TensorTensor, TensorCopy and Memset; a DMA endpoint of 127 partitions starting at
                # partition 1 compiled and ran, so DMA transfers are exempt.
                starts = {}
                for name, tile in operands.items():
                    if not isinstance(tile, NDArray) or tile.buffer not in ("sbuf", "psum") or not tile.shape:
                        continue
                    start = _partition_start(tile)
                    if start is None:
                        continue
                    axis = tile.partition_axis if tile.partition_axis is not None else 0
                    extent = tile.shape[axis]
                    starts[name] = start
                    quantum = 128 if extent > 64 else 64 if extent > 32 else 32
                    if start % quantum:
                        raise ISAContractError({
                            "kind": "partition_start_alignment", "operation": operation, "operand": name,
                            "partition_start": start, "partition_extent": extent, "required_multiple": quantum,
                            "confidence": "development_rule_from_compiler_rejections",
                            "guidance": "An on-chip operand of up to 32 partitions must start at partition 0, 32, 64 "
                                        "or 96, one of up to 64 partitions at 0 or 64, a larger one at 0. Shift rows "
                                        "with separate DMA loads into tiles that start at partition 0 instead of "
                                        "slicing the partition axis at an offset.",
                        })
                if operation == "tensor_tensor" and "data1" in starts and "data2" in starts \
                        and starts["data1"] != starts["data2"]:
                    raise ISAContractError({
                        "kind": "tensor_tensor_partition_start_mismatch", "operation": operation,
                        "data1_start": starts["data1"], "data2_start": starts["data2"],
                        "confidence": "development_rule_from_compiler_rejections",
                        "guidance": "Both tensor_tensor inputs must start at the same partition. Load the shifted "
                                    "rows into their own tile so that both operands start at partition 0.",
                    })
            if operation == "activation":
                # neuronx-cc rejects this instruction (NCC_IBVF043: "Activation function with type Copy only
                # supports immediate bias"): observed on every such draft that reached the compiler.
                op, bias = operands.get("op"), operands.get("bias")
                if getattr(op, "name", None) == "copy" and isinstance(bias, NDArray):
                    raise ISAContractError({
                        "kind": "activation_copy_tensor_bias", "operation": operation,
                        "bias_shape": list(bias.shape), "confidence": "witnessed_compiler_rule",
                        "guidance": "Add or subtract a per-partition tensor with nisa.tensor_tensor or "
                                    "nisa.tensor_scalar, or use an activation op other than copy; a Python "
                                    "number bias is accepted.",
                    })
            if operation == "nc_matmul":
                stationary, moving = operands.get("stationary"), operands.get("moving")
                if isinstance(stationary, NDArray) and isinstance(moving, NDArray):
                    sp = stationary.partition_axis if stationary.partition_axis is not None else 0
                    mp = moving.partition_axis if moving.partition_axis is not None else 0
                    if stationary.shape[sp] != moving.shape[mp]:
                        raise ISAContractError({
                            "kind": "matmul_partition_mismatch", "operation": operation,
                            "stationary_extent": stationary.shape[sp], "moving_extent": moving.shape[mp],
                            "stationary_shape": list(stationary.shape), "moving_shape": list(moving.shape),
                            "confidence": "witnessed_isa_constraint",
                            "guidance": "Both matmul operands need the same contraction partition extent. "
                                        "Integer selection of an on-chip partition axis retains a size-1 "
                                        "partition; it does not expose the next free axis as 128 partitions. "
                                        "Keep contraction rows on the partition axis and reuse/batching on free axes.",
                        })
        return function(*args, **kwargs)

    return checked
