from tilelens.utils.traceback_utils import CODE_KEYS, get_code_key
import numpy as np

try:
    import neuronxcc.nki.language as nl
    import neuronxcc.nki.isa as nisa
except (
    ModuleNotFoundError
) as exc:  # pragma: no cover - only hit when optional deps missing
    raise ModuleNotFoundError(
        "NeuronX dependencies are missing. Install tilelens[nki] to enable the NKI interpreter."
    ) from exc
import inspect
import os
import textwrap
from ..frontend.nki_transform import transform_code
from ..masked_load_store import masked_load, masked_store, tile_mask, tile_shape


_PACKAGE_DIR = (
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    + os.sep
)


def _value(x):
    """The numpy value of an NDArray operand; other operands (scalars) as is."""
    return x.data if isinstance(x, NDArray) else x


def _axis(axis):
    """NKI accepts a list of axes; numpy needs an int or a tuple."""
    return tuple(axis) if isinstance(axis, list) else axis


_UFUNCS = {
    "add": np.add,
    "subtract": np.subtract,
    "multiply": np.multiply,
    "divide": np.divide,
    "maximum": np.maximum,
    "minimum": np.minimum,
    "max": np.maximum,
    "sum": np.add,
    "prod": np.multiply,
    "min": np.minimum,
    "power": np.power,
    "pow": np.power,
    "equal": np.equal,
    "not_equal": np.not_equal,
    "less": np.less,
    "less_equal": np.less_equal,
    "greater": np.greater,
    "greater_equal": np.greater_equal,
    "bitwise_and": np.bitwise_and,
    "bitwise_or": np.bitwise_or,
    "bitwise_xor": np.bitwise_xor,
    "logical_and": np.logical_and,
    "logical_or": np.logical_or,
}


def _ufunc(op):
    """The numpy ufunc of an NKI arithmetic operator: a numpy ufunc itself, or an
    `nl` function such as `nl.add` (patched or not), looked up by name."""
    if isinstance(op, np.ufunc):
        return op
    name = getattr(op, "__name__", None)
    if name in _UFUNCS:
        return _UFUNCS[name]
    raise NotImplementedError(
        f"NKI operator {op!r} is not supported by the interpreter"
    )


def _int(x):
    """A Python int from an index value (an NDArray scalar, a numpy scalar, or an int)."""
    return x if x is None or isinstance(x, int) else int(np.asarray(_value(x)))


def _free_axes(ndim):
    return tuple(range(1, ndim))


def _extreme(dtype, lowest):
    """Identity of a masked max (lowest) or min (highest) reduction over `dtype`."""
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return info.min if lowest else info.max
    return -np.inf if lowest else np.inf


def _shape(shape):
    """A shape with `par_dim(n)` entries (imported directly from NKI) as plain ints."""
    if isinstance(shape, (tuple, list)):
        return tuple(int(getattr(d, "value", d)) for d in shape)
    return int(getattr(shape, "value", shape))


def _partition_aligned(operand, ndim):
    """NKI broadcasts a 1-D tile, which has only the partition dimension, along the free
    dimensions of an N-D tile: as an array it is [P, 1, ...], not [P] aligned to the last axis."""
    value = _value(operand)
    if np.ndim(value) == 1 and ndim >= 2:
        return np.reshape(value, (np.shape(value)[0],) + (1,) * (ndim - 1))
    return value


def _is_index(x):
    return getattr(x, "is_index", False)


def _aligned_pair(a, b):
    """The values of two operands as NKI broadcasts them: a 1-D tile along the partition
    axis of an N-D tile (see _partition_aligned). Index expressions, built from `nl.arange`
    or `nl.mgrid`, broadcast as numpy does: `nl.arange(128)[:, None] * 128 + nl.arange(128)`
    is [128, 128]."""
    va, vb = _value(a), _value(b)
    if _is_index(a) or _is_index(b):
        return va, vb
    return _partition_aligned(va, np.ndim(vb)), _partition_aligned(vb, np.ndim(va))


def _fit_to_slot(value, shape):
    """`value` reshaped to a slot of `shape` when both have the same partition dimension and
    differ only in free dimensions of size 1, as when a [P, 1] reduction result goes into a
    [P] slot. Any other value is returned as is, for numpy to broadcast or reject: a [8, 4]
    tile put into a [4, 8] slot is a layout error, not a reshape."""
    shape = tuple(shape)
    free = lambda s: tuple(d for d in s[1:] if d != 1)
    if (
        value.shape != shape
        and value.ndim
        and shape
        and value.shape[0] == shape[0]
        and free(value.shape) == free(shape)
    ):
        return value.reshape(shape)
    return value


def _key(key):
    """One NKI index as numpy indexes with it: an NDArray as its array (a 0-d integer one
    as an int), and a slice with computed bounds (`nl.ds(start, size)`) with int bounds."""
    if isinstance(key, slice):
        return slice(_int(key.start), _int(key.stop), _int(key.step))
    key = _value(key)
    if isinstance(key, np.ndarray) and key.ndim == 0 and key.dtype.kind in "iu":
        return int(key)
    return key


def _expand_oob_slices(keys, shape):
    """NKI tiles keep their size when a slice runs past the tensor; numpy truncates the slice.
    If a key of ints and slices has a slice out of range, index with one array per slice
    instead (laid out like the slices' outer product), so the tile keeps its shape and the
    out-of-bounds lanes reach masked_load's checks. A negative bound counts from the end,
    as in numpy."""
    if not all(isinstance(k, (slice, int, np.integer)) for k in keys):
        return keys
    slices = []  # (dim, start, step, length) of each slice
    out_of_range = False
    for dim, k in enumerate(keys):
        if not isinstance(k, slice) or dim >= len(shape):
            continue
        size = shape[dim]
        step = 1 if k.step is None else k.step
        if step <= 0:  # leave reversed slices to numpy
            return keys
        start = 0 if k.start is None else k.start
        stop = size if k.stop is None else k.stop
        start = max(0, start + size) if start < 0 else start
        stop = max(0, stop + size) if stop < 0 else stop
        length = max(0, -(-(stop - start) // step))
        out_of_range |= length > 0 and start + (length - 1) * step >= size
        slices.append((dim, start, step, length))
    if not out_of_range:
        return keys
    out = list(keys)
    for i, (dim, start, step, length) in enumerate(slices):
        r = start + step * np.arange(length)
        out[dim] = r.reshape((1,) * i + (-1,) + (1,) * (len(slices) - i - 1))
    return tuple(out)


def convert_nki_keys(keys, shape):
    """The numpy keys of the NKI access `tensor[keys]` to a tensor of `shape`. The
    interpreter and the analysis clients (through the Load / Store adapters) both use it,
    so they see the same tile."""
    keys = keys if isinstance(keys, tuple) else (keys,)
    return _expand_oob_slices(tuple(_key(k) for k in keys), shape)


def _check_oob_mode(oob_mode):
    if oob_mode != nisa.oob_mode.error:
        raise NotImplementedError(
            f"DMA with oob_mode={oob_mode!r} is not supported by the interpreter"
        )


def _dma_access(tensor, keys):
    """The tensor and keys that a DMA accesses. A tile the kernel subscripted itself, as
    `dst=o[i]` in a call that NKITransformer did not rewrite, stands for `o` and `i`, so
    clients see the access to `o`."""
    base = getattr(tensor, "_base", None)
    if keys is None and base is not None and base._base is None:
        return base, tensor._keys
    return tensor, keys


def _cast(value, dtype):
    return np.asarray(value) if dtype is None else np.asarray(value).astype(dtype)


class NDArray:
    def __init__(self, buffer=None, name="", *, is_index=False, **kwargs):
        self.buffer = buffer
        self.name = name
        # An index expression (from nl.arange or nl.mgrid), not a tile
        self.is_index = is_index
        self.kwargs = kwargs
        val = None
        if "shape" in kwargs and "dtype" in kwargs:
            shape = kwargs.pop("shape")
            dtype = kwargs.pop("dtype")
            val = np.ndarray(shape, dtype=dtype)
        if "value" in kwargs:
            # Normalize scalars to 0-d numpy arrays so downstream code (e.g. visualizer)
            # can rely on ndarray attributes like `.ctypes`, `.shape`, `.dtype`, `.strides`.
            assert val is None or val.shape == kwargs["value"].shape
            val = kwargs["value"]
        self._data_ptr = None
        self.data = val
        # For a tile subscripted from another (`t[keys]`): `t` and the numpy keys.
        self._base = None
        self._keys = None

    @property
    def shape(self):
        return self.data.shape if self.data is not None else None

    @property
    def dtype(self):
        return self.data.dtype if self.data is not None else None

    def data_ptr(self):
        if self._data_ptr is None:
            self._data_ptr = self.data.ctypes.data
        return self._data_ptr

    def stride(self):
        return self.data.strides

    def element_size(self):
        return self.dtype.itemsize

    def cpu(self):
        return self

    def detach(self):
        return self

    def numpy(self):
        return self.data

    def get_offsets(self):
        """
        Generate offset arrays for each dimension based on shape and stride.
        Given array with shape (A, ..., Z) and strides (a, ..., z), return offsets:
        a * arange(A)[:, None, ..., None] + ... + z * arange(Z)[None, None, ..., :]
        """
        offsets = 0
        for dim_size, stride in zip(self.shape, self.stride()):
            offsets = np.expand_dims(offsets, -1) + np.arange(dim_size) * stride
        return NDArray(value=offsets, name=self.name)

    def __repr__(self):
        return f"NDArray(shape={self.shape}, dtype={self.dtype}, name={self.name})"

    def __getitem__(self, keys):
        """Implement slicing operations for NDArray"""
        if self.data is None:
            raise AttributeError("NDArray has no value to slice")
        keys = convert_nki_keys(keys, self.data.shape)
        sliced = NDArray(
            value=self.data[keys], name=f"{self.name}_slice", is_index=self.is_index
        )
        sliced._base, sliced._keys = self, keys
        return sliced

    def __setitem__(self, keys, value):
        keys = convert_nki_keys(keys, self.data.shape)
        value = np.asarray(_value(value))
        try:
            self.data[keys] = value
        except ValueError:
            # e.g. a [P, 1] result into a [P] slot, which numpy does not broadcast
            fitted = _fit_to_slot(value, self.data[keys].shape)
            if fitted is value:
                raise
            self.data[keys] = fitted
        return self

    def _assign(self, value):
        """Write `value` to every element of this tile, and through to the tiles it was
        subscripted from: in NKI, `acc[i_p, 1]` names elements of `acc`, where numpy's
        fancy indexing made a copy."""
        self[...] = value
        self._write_through()

    def _write_through(self):
        """Write this tile's elements to the tiles it was subscripted from, where numpy
        made a copy."""
        tile = self
        while tile._base is not None:
            if not np.may_share_memory(tile.data, tile._base.data):
                tile._base[tile._keys] = tile.data
            tile = tile._base

    def _binary_op(self, other, op_func, op_name, op_symbol):
        if isinstance(other, NDArray):
            return NDArray(
                value=op_func(*_aligned_pair(self, other)),
                name=f"{self.name}_{op_name}_{other.name}",
                is_index=self.is_index or other.is_index,
            )
        elif np.isscalar(other):
            return NDArray(
                value=op_func(self.data, other),
                name=f"{self.name}_{op_name}_scalar",
                is_index=self.is_index,
            )
        raise TypeError(
            f"Unsupported operand type(s) for {op_symbol}: 'NDArray' and '{type(other).__name__}'"
        )

    def _rbinary_op(self, other, op_func, op_name, op_symbol):
        if isinstance(other, NDArray):
            return NDArray(
                value=op_func(*_aligned_pair(other, self)),
                name=f"{other.name}_{op_name}_{self.name}",
                is_index=self.is_index or other.is_index,
            )
        elif np.isscalar(other):
            return NDArray(
                value=op_func(other, self.data),
                name=f"scalar_{op_name}_{self.name}",
                is_index=self.is_index,
            )
        raise TypeError(
            f"Unsupported operand type(s) for {op_symbol}: '{type(other).__name__}' and 'NDArray'"
        )

    # Define operator +/-/*//
    def __add__(self, other):
        return self._binary_op(other, lambda a, b: a + b, "add", "+")

    def __radd__(self, other):
        return self._rbinary_op(other, lambda a, b: a + b, "add", "+")

    def __sub__(self, other):
        return self._binary_op(other, lambda a, b: a - b, "sub", "-")

    def __rsub__(self, other):
        return self._rbinary_op(other, lambda a, b: a - b, "sub", "-")

    def __mul__(self, other):
        return self._binary_op(other, lambda a, b: a * b, "mul", "*")

    def __rmul__(self, other):
        return self._rbinary_op(other, lambda a, b: a * b, "mul", "*")

    def __truediv__(self, other):
        return self._binary_op(other, lambda a, b: a / b, "div", "/")

    def __rtruediv__(self, other):
        return self._rbinary_op(other, lambda a, b: a / b, "div", "/")

    def __lt__(self, other):
        return self._binary_op(other, lambda a, b: a < b, "lt", "<")

    def __gt__(self, other):
        return self._binary_op(other, lambda a, b: a > b, "gt", ">")

    def __le__(self, other):
        return self._binary_op(other, lambda a, b: a <= b, "le", "<=")

    def __ge__(self, other):
        return self._binary_op(other, lambda a, b: a >= b, "ge", ">=")

    def __and__(self, other):
        return self._binary_op(other, lambda a, b: a & b, "and", "&")

    def __or__(self, other):
        return self._binary_op(other, lambda a, b: a | b, "or", "|")

    def reshape(self, *args, **kwargs):
        return NDArray(
            value=self.data.reshape(*args),
            name=f"{self.name}_reshape",
            is_index=self.is_index,
            **kwargs,
        )

    def broadcast_to(self, *args, **kwargs):
        return NDArray(
            value=np.broadcast_to(self.data, *args),
            name=f"{self.name}_broadcast_to",
            is_index=self.is_index,
            **kwargs,
        )


class GridIndices(NDArray):
    """The result of `nl.mgrid[...]`: unpacks into one index array per axis, and, as in NKI,
    also names them `.p` (the partition axis), `.x`, `.y`, and `.z` (the free axes)."""

    def _axis(self, i):
        return NDArray(value=self.data[i], name=f"{self.name}_{i}", is_index=True)

    def __iter__(self):
        return (self._axis(i) for i in range(self.data.shape[0]))

    p = property(lambda self: self._axis(0))
    x = property(lambda self: self._axis(1))
    y = property(lambda self: self._axis(2))
    z = property(lambda self: self._axis(3))


class MGrid:
    def __getitem__(self, keys):
        keys = keys if isinstance(keys, tuple) else (keys,)
        keys = tuple(
            slice(_int(k.start), _int(k.stop), _int(k.step))
            if isinstance(k, slice)
            else k
            for k in keys
        )
        return GridIndices(value=np.mgrid[keys], name="mgrid", is_index=True)


class Builder:
    def __init__(self, grid_dims=None):
        # TODO: infinite grid dims for NKI
        self.grid_dims = grid_dims if grid_dims is not None else (1, 1, 1)
        self.grid_ndim = 1
        self.grid_x = None
        self.grid_y = None
        self.grid_z = None
        self.fn = None
        self.shared_hbm_arrays = {}

    def set_grid_dim(self, *grid_dims):
        self.grid_dims = grid_dims

    def set_grid_idx(self, x, y, z):
        self.grid_x = x
        self.grid_y = y
        self.grid_z = z

    def ndarray(self, shape, dtype, *, buffer=None, name=None, **kwargs):
        shape = _shape(shape)
        if buffer == nl.shared_hbm:
            if name is None:
                # file name + function name + line number of the allocation in the kernel,
                # so every program of the grid gets the same array. Skip TileLens's own
                # frames (the op patching wraps this method), or every shared HBM tensor
                # of a kernel would share one name, and one array.
                frame = inspect.currentframe().f_back
                while frame is not None and frame.f_code.co_filename.startswith(
                    _PACKAGE_DIR
                ):
                    frame = frame.f_back
                file_name = frame.f_code.co_filename
                function_name = frame.f_code.co_name
                line_number = frame.f_lineno
                name = f"{file_name}_{function_name}_{line_number}"
            if name in self.shared_hbm_arrays:
                # Return the existing shared HBM array
                ret = self.shared_hbm_arrays[name]
            else:
                # Create a new shared HBM array and store it
                ret = NDArray(
                    buffer=buffer, name=name, shape=shape, dtype=dtype, **kwargs
                )
                self.shared_hbm_arrays[name] = ret
        else:
            ret = NDArray(buffer=buffer, name=name, shape=shape, dtype=dtype, **kwargs)
        return ret

    def zeros(self, shape, dtype, *, buffer=None, name=None, **kwargs):
        shape = _shape(shape)
        value = np.zeros(shape, dtype=dtype)
        return self.ndarray(
            shape, dtype, buffer=buffer, name=name, value=value, **kwargs
        )

    def arange(self, *args):
        return NDArray(value=np.arange(*args), is_index=True)

    def program_id(self, axis: int):
        if axis == 0:
            return self.grid_x
        elif axis == 1:
            return self.grid_y
        elif axis == 2:
            return self.grid_z
        else:
            raise ValueError(f"Invalid axis: {axis}. Must be 0, 1, or 2.")

    def load(self, src: NDArray, keys=None, *, mask=None, **kwargs):
        """Load array elements with masking for out-of-bounds errors."""
        # Convert NDArray to numpy array
        ndarray = src.data
        mask_value = getattr(mask, "data", mask) if mask is not None else None
        dtype = kwargs.pop("dtype", None)
        keys = full_keys(src) if keys is None else keys
        numpy_keys = convert_nki_keys(keys, ndarray.shape)

        # Call the actual masked_load function
        mask_value = tile_mask(ndarray, numpy_keys, mask_value)
        result = masked_load(ndarray, numpy_keys, mask=mask_value)

        # Convert result back to NDArray
        return NDArray(
            value=_cast(result, dtype), name=f"{src.name}_masked_load", **kwargs
        )

    def store(
        self, dst: NDArray, keys=None, value: NDArray = None, *, mask=None, **kwargs
    ):
        """Store array elements with masking for out-of-bounds errors."""
        # Convert NDArrays to numpy arrays
        ndarray = dst.data
        mask_value = getattr(mask, "data", mask) if mask is not None else None
        keys = full_keys(dst) if keys is None else keys
        numpy_keys = convert_nki_keys(keys, ndarray.shape)

        # NKI broadcasts the stored value and the mask to the tile shape
        tile_shape_ = tile_shape(ndarray, numpy_keys)
        # e.g. a [P, 1] reduction stored into a 1-D slice
        value_array = _fit_to_slot(np.asarray(_value(value)), tile_shape_)
        value_array = np.broadcast_to(value_array, tile_shape_).astype(ndarray.dtype)
        mask_value = tile_mask(ndarray, numpy_keys, mask_value)

        # Call the actual masked_store function
        masked_store(ndarray, numpy_keys, value_array, mask=mask_value)

        return dst

    def load_transpose2d(
        self, src: NDArray, keys=None, *, mask=None, dtype=None, **kwargs
    ):
        if keys is None:
            keys = tuple(slice(None) for _ in range(src.data.ndim))
        loaded = self.load(src, keys, mask=mask, **kwargs)
        value = loaded.data.astype(dtype) if dtype is not None else loaded.data
        return NDArray(value=value.T, name=f"{src.name}_load_transpose2d", **kwargs)

    def _unary_op(
        self, x: NDArray, np_func, op_name, *, dtype=None, mask=None, **kwargs
    ):
        return NDArray(
            value=_cast(np_func(x.data), dtype), name=f"{x.name}_{op_name}", **kwargs
        )

    def _binary_op(self, x, y, np_func, op_name, *, dtype=None, mask=None, **kwargs):
        return NDArray(
            value=_cast(np_func(*_aligned_pair(x, y)), dtype),
            name=f"{getattr(x, 'name', 'scalar')}_{op_name}_{getattr(y, 'name', 'scalar')}",
            **kwargs,
        )

    def _reduce(
        self,
        x,
        axis,
        np_func,
        op_name,
        *,
        dtype=None,
        mask=None,
        keepdims=False,
        initial=None,
        **kwargs,
    ):
        reduce_kwargs = {}
        if mask is not None:
            reduce_kwargs["where"] = np.asarray(_value(mask), dtype=bool)
            if initial is not None:
                reduce_kwargs["initial"] = initial
        value = np_func(x.data, axis=_axis(axis), keepdims=keepdims, **reduce_kwargs)
        if not keepdims and np.ndim(value) == 1 and x.data.ndim >= 2:
            # NKI keeps a free dimension: reducing all free axes of a [P, ...] tile gives [P, 1]
            value = value[:, None]
        return NDArray(value=_cast(value, dtype), name=f"{x.name}_{op_name}", **kwargs)

    # Elementwise operator implementations
    def exp(self, x: NDArray, **kwargs):
        return self._unary_op(x, np.exp, "exp", **kwargs)

    def relu(self, x: NDArray, **kwargs):
        return self._unary_op(x, lambda v: np.maximum(v, 0), "relu", **kwargs)

    def sigmoid(self, x: NDArray, **kwargs):
        return self._unary_op(x, lambda v: 1 / (1 + np.exp(-v)), "sigmoid", **kwargs)

    def tanh(self, x: NDArray, **kwargs):
        return self._unary_op(x, np.tanh, "tanh", **kwargs)

    def silu(self, x: NDArray, **kwargs):
        # SiLU(x) = x * sigmoid(x)
        sigmoid_x = 1 / (1 + np.exp(-x.data))
        return NDArray(value=x.data * sigmoid_x, name=f"{x.name}_silu", **kwargs)

    def gelu(self, x: NDArray, **kwargs):
        # GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        sqrt_2_pi = np.sqrt(2 / np.pi)
        inner = sqrt_2_pi * (x.data + 0.044715 * np.power(x.data, 3))
        return NDArray(
            value=0.5 * x.data * (1 + np.tanh(inner)), name=f"{x.name}_gelu", **kwargs
        )

    def sqrt(self, x: NDArray, **kwargs):
        return self._unary_op(x, np.sqrt, "sqrt", **kwargs)

    def abs(self, x: NDArray, **kwargs):
        return self._unary_op(x, np.abs, "abs", **kwargs)

    def log(self, x: NDArray, **kwargs):
        return self._unary_op(x, np.log, "log", **kwargs)

    def pow(self, x: NDArray, exponent, **kwargs):
        if isinstance(exponent, NDArray):
            return NDArray(
                value=np.power(x.data, exponent.data),
                name=f"{x.name}_pow_{exponent.name}",
                **kwargs,
            )
        elif np.isscalar(exponent):
            return NDArray(
                value=np.power(x.data, exponent),
                name=f"{x.name}_pow_{exponent}",
                **kwargs,
            )
        else:
            raise TypeError(f"Unsupported exponent type: {type(exponent)}")

    def reciprocal(self, x: NDArray, **kwargs):
        return self._unary_op(x, lambda v: 1 / v, "reciprocal", **kwargs)

    def matmul(self, x: NDArray, y: NDArray, transpose_x=False, mask=None, **kwargs):
        x_value = x.data
        if transpose_x:
            x_value = x_value.T
        y_value = y.data
        return NDArray(
            value=(x_value @ y_value), name=f"{x.name}_{y.name}_matmul", **kwargs
        )

    def copy(self, x: NDArray, **kwargs):
        return self._unary_op(x, np.copy, "copy", **kwargs)

    def sum(self, x: NDArray, *args, **kwargs):
        axis = args[0] if args else kwargs.pop("axis", None)
        kwargs.setdefault("keepdims", kwargs.pop("keep_dims", False))
        return self._reduce(x, axis, np.sum, "sum", **kwargs)

    def max(self, x: NDArray, axis, **kwargs):
        lowest = _extreme(x.data.dtype, lowest=True)
        return self._reduce(x, axis, np.max, "max", initial=lowest, **kwargs)

    def min(self, x: NDArray, axis, **kwargs):
        highest = _extreme(x.data.dtype, lowest=False)
        return self._reduce(x, axis, np.min, "min", initial=highest, **kwargs)

    def mean(self, x: NDArray, axis, **kwargs):
        return self._reduce(x, axis, np.mean, "mean", **kwargs)

    def add(self, x, y, **kwargs):
        return self._binary_op(x, y, np.add, "add", **kwargs)

    def subtract(self, x, y, **kwargs):
        return self._binary_op(x, y, np.subtract, "subtract", **kwargs)

    def divide(self, x, y, **kwargs):
        return self._binary_op(x, y, np.divide, "divide", **kwargs)

    def maximum(self, x, y, **kwargs):
        return self._binary_op(x, y, np.maximum, "maximum", **kwargs)

    def minimum(self, x, y, **kwargs):
        return self._binary_op(x, y, np.minimum, "minimum", **kwargs)

    def static_cast(self, x, dtype):
        return NDArray(
            value=_cast(_value(x), dtype), name=f"{getattr(x, 'name', 'scalar')}_cast"
        )

    def par_dim(self, value):
        # Marks a partition dimension for the compiler; the size is all the simulator needs.
        return value

    def square(self, x: NDArray, **kwargs):
        return self._unary_op(x, np.square, "square", **kwargs)

    def rsqrt(self, x: NDArray, **kwargs):
        return self._unary_op(x, lambda v: 1 / np.sqrt(v), "rsqrt", **kwargs)

    def multiply(self, x, y, **kwargs):
        return self._binary_op(x, y, np.multiply, "multiply", **kwargs)

    # ---- nl: tensor creation, slicing, grid ------------------------------
    def full(self, shape, fill_value, dtype, *, buffer=None, name=None, **kwargs):
        shape = _shape(shape)
        value = np.full(shape, fill_value, dtype=dtype)
        return self.ndarray(
            shape, dtype, buffer=buffer, name=name, value=value, **kwargs
        )

    def ones(self, shape, dtype, *, buffer=None, name=None, **kwargs):
        return self.full(shape, 1, dtype, buffer=buffer, name=name, **kwargs)

    def shared_constant(self, constant, dtype=None, **kwargs):
        value = (
            np.asarray(constant) if dtype is None else np.asarray(constant, dtype=dtype)
        )
        return NDArray(value=value, buffer=nl.shared_hbm, name="shared_constant")

    def transpose(self, x, *, dtype=None, mask=None, **kwargs):
        return NDArray(
            value=_cast(np.transpose(x.data), dtype), name=f"{x.name}_transpose"
        )

    def ds(self, start, size):
        # A slice that keeps a computed start as is, so clients can see where it came from.
        return slice(start, start + size)

    def program_ndim(self):
        return self.grid_ndim

    def shared_identity_matrix(self, n, dtype=np.uint8, **kwargs):
        return NDArray(
            value=np.eye(n, dtype=dtype),
            buffer=nl.shared_hbm,
            name="shared_identity_matrix",
        )

    def floor(self, x, **kwargs):
        return self._unary_op(x, np.floor, "floor", **kwargs)

    def mod(self, x, y, **kwargs):
        return self._binary_op(x, y, np.mod, "mod", **kwargs)

    def num_programs(self, axes=None):
        dims = [d for d in self.grid_dims]
        if axes is None:
            return int(np.prod(dims))
        if isinstance(axes, (list, tuple)):
            return int(np.prod([dims[_int(a)] for a in axes]))
        return dims[_int(axes)]

    # ---- nisa: instructions -------------------------------------------
    def _activate(self, op, value):
        if isinstance(op, np.ufunc):
            return op(value)
        name = getattr(op, "__name__", None)
        impl = getattr(self, name, None) if name else None
        if impl is None or not callable(impl):
            raise NotImplementedError(
                f"NKI activation {op!r} is not supported by the interpreter"
            )
        return impl(NDArray(value=np.asarray(value))).data

    def _reduce_into(self, reduce_op, value, reduce_res):
        # Reduce along the free axes into `reduce_res`, a [P, 1] tile, which may be a
        # subscript of another tile, such as `acc[i_p, 1]`.
        if reduce_op is None or reduce_res is None:
            return
        reduced = _ufunc(reduce_op).reduce(
            value, axis=_free_axes(value.ndim), keepdims=True
        )
        reduce_res._assign(reduced)

    def nc_matmul(self, stationary, moving, *, mask=None, **kwargs):
        # stationary.T @ moving on the Tensor Engine, accumulated in fp32 (PSUM). The other
        # arguments are hints that leave the result as is: `is_transpose` says that `moving`
        # is an identity matrix, `is_*_onezero` that an operand holds only ones and zeros,
        # and `tile_position` / `tile_size` place the matmul on the PE array.
        value = np.matmul(
            stationary.data.astype(np.float32).T, moving.data.astype(np.float32)
        )
        return NDArray(value=value, name=f"{stationary.name}_{moving.name}_nc_matmul")

    def nc_transpose(self, data, *, mask=None, dtype=None, **kwargs):
        return NDArray(
            value=_cast(np.transpose(data.data), dtype),
            name=f"{data.name}_nc_transpose",
        )

    def activation(
        self,
        op,
        data,
        *,
        bias=None,
        scale=1.0,
        reduce_op=None,
        reduce_res=None,
        reduce_cmd=nisa.reduce_cmd.idle,
        mask=None,
        dtype=None,
        **kwargs,
    ):
        if reduce_cmd not in (nisa.reduce_cmd.idle, nisa.reduce_cmd.reset_reduce):
            # These keep the Scalar Engine's accumulators across instructions, which the
            # interpreter does not model (NKI's simulator ignores them).
            raise NotImplementedError(
                f"nisa.activation with reduce_cmd={reduce_cmd!r} is not supported by "
                "the interpreter"
            )
        ndim = data.data.ndim
        value = data.data.astype(np.float32) * np.asarray(
            _partition_aligned(scale, ndim), dtype=np.float32
        )
        if bias is not None:
            value = value + _partition_aligned(bias, ndim)
        value = self._activate(op, value)
        self._reduce_into(reduce_op, value, reduce_res)
        return NDArray(
            value=_cast(value, dtype if dtype is not None else data.data.dtype),
            name=f"{data.name}_activation",
        )

    def activation_reduce(
        self,
        op,
        data,
        *,
        reduce_op,
        reduce_res,
        bias=None,
        scale=1.0,
        mask=None,
        dtype=None,
        **kwargs,
    ):
        return self.activation(
            op,
            data,
            bias=bias,
            scale=scale,
            reduce_op=reduce_op,
            reduce_res=reduce_res,
            mask=mask,
            dtype=dtype,
        )

    def tensor_tensor(self, data1, data2, op, *, dtype=None, mask=None, **kwargs):
        value = _ufunc(op)(*_aligned_pair(data1, data2))
        return NDArray(value=_cast(value, dtype), name="tensor_tensor")

    def tensor_scalar(
        self,
        data,
        op0,
        operand0,
        reverse0=False,
        op1=None,
        operand1=None,
        reverse1=False,
        *,
        dtype=None,
        mask=None,
        **kwargs,
    ):
        def apply(op, x, operand, reverse):
            u = _ufunc(op)
            operand = _partition_aligned(operand, np.ndim(x))
            return u(operand, x) if reverse else u(x, operand)

        value = apply(op0, data.data, operand0, reverse0)
        if op1 is not None:
            value = apply(op1, value, operand1, reverse1)
        return NDArray(
            value=_cast(value, dtype if dtype is not None else data.data.dtype),
            name=f"{data.name}_tensor_scalar",
        )

    def tensor_scalar_reduce(
        self,
        *,
        data,
        op0,
        operand0,
        reduce_op,
        reduce_res,
        reverse0=False,
        dtype=None,
        mask=None,
        **kwargs,
    ):
        out = self.tensor_scalar(data, op0, operand0, reverse0, dtype=dtype)
        self._reduce_into(reduce_op, out.data, reduce_res)
        return out

    def tensor_reduce(
        self,
        op,
        data,
        axis,
        *,
        mask=None,
        dtype=None,
        negate=False,
        keepdims=False,
        **kwargs,
    ):
        value = _ufunc(op).reduce(data.data, axis=_axis(axis), keepdims=keepdims)
        if not keepdims and np.ndim(value) == 1 and data.data.ndim >= 2:
            value = value[:, None]  # NKI keeps a free dimension, as in nl reductions
        if negate:
            value = -value
        return NDArray(value=_cast(value, dtype), name=f"{data.name}_tensor_reduce")

    def tensor_copy(self, src, *, mask=None, dtype=None, **kwargs):
        return NDArray(
            value=_cast(np.copy(src.data), dtype), name=f"{src.name}_tensor_copy"
        )

    def memset(self, shape, value, dtype, *, mask=None, **kwargs):
        return NDArray(value=np.full(_shape(shape), value, dtype=dtype), name="memset")

    def affine_select(
        self, pred, on_true_tile, on_false_value, *, mask=None, dtype=None, **kwargs
    ):
        value = np.where(
            np.asarray(_value(pred), dtype=bool), _value(on_true_tile), on_false_value
        )
        return NDArray(
            value=_cast(value, dtype if dtype is not None else on_true_tile.data.dtype),
            name="affine_select",
        )

    def dma_copy(
        self,
        *,
        dst,
        src,
        dst_keys=None,
        src_keys=None,
        mask=None,
        dst_rmw_op=None,
        oob_mode=nisa.oob_mode.error,
        **kwargs,
    ):
        # A DMA transfer reads `src[src_keys]` and writes `dst[dst_keys]`; both go through
        # load/store, so analysis clients see them as a load and a store.
        _check_oob_mode(oob_mode)
        src, src_keys = _dma_access(src, src_keys)
        dst, dst_keys = _dma_access(dst, dst_keys)
        value = self.load(src, src_keys, mask=mask)
        if dst_rmw_op is not None:
            current = self.load(dst, dst_keys, mask=mask)
            value = NDArray(value=_ufunc(dst_rmw_op)(current.data, value.data))
        self.store(dst, dst_keys, value, mask=mask)
        dst._write_through()  # e.g. dst=t[i][j], of which numpy's indexing made copies

    def scalar_tensor_tensor(
        self,
        *,
        data,
        op0,
        operand0,
        op1,
        operand1,
        reverse0=False,
        reverse1=False,
        dtype=None,
        mask=None,
        **kwargs,
    ):
        # (data <op0> operand0) <op1> operand1
        first = self.tensor_scalar(data, op0, operand0, reverse0)
        u = _ufunc(op1)
        a, b = _aligned_pair(first.data, operand1)
        value = u(b, a) if reverse1 else u(a, b)
        return NDArray(
            value=_cast(value, dtype if dtype is not None else data.data.dtype),
            name=f"{data.name}_scalar_tensor_tensor",
        )

    def nisa_reciprocal(self, data, *, dtype=None, mask=None, **kwargs):
        return NDArray(
            value=_cast(
                1 / np.asarray(data.data, dtype=np.float32), dtype or data.data.dtype
            ),
            name=f"{data.name}_reciprocal",
        )

    def tensor_tensor_scan(
        self,
        data0,
        data1,
        initial,
        op0,
        op1,
        reverse0=False,
        reverse1=False,
        *,
        dtype=None,
        mask=None,
        **kwargs,
    ):
        # Per partition, along the free axis:
        #   result[:, i] = op1(op0(data0[:, i], result[:, i-1]), data1[:, i]), result[:, -1] = initial
        u0, u1 = _ufunc(op0), _ufunc(op1)
        d0 = data0.data.reshape(data0.data.shape[0], -1).astype(np.float32)
        d1 = data1.data.reshape(data1.data.shape[0], -1).astype(np.float32)
        prev = np.broadcast_to(
            np.asarray(_partition_aligned(initial, 2), dtype=np.float32),
            (d0.shape[0], 1),
        )[:, 0]
        result = np.empty_like(d0)
        for i in range(d0.shape[1]):
            first = u0(prev, d0[:, i]) if reverse0 else u0(d0[:, i], prev)
            prev = u1(d1[:, i], first) if reverse1 else u1(first, d1[:, i])
            result[:, i] = prev
        out_dtype = dtype if dtype is not None else data0.data.dtype
        return NDArray(
            value=_cast(result.reshape(data0.data.shape), out_dtype),
            name=f"{data0.name}_scan",
        )

    def iota(self, expr, dtype, *, mask=None, **kwargs):
        # A constant tile built from an index expression.
        return NDArray(value=_cast(_value(expr), dtype), name="iota")

    def dma_transpose(
        self,
        src,
        *,
        src_keys=None,
        axes=None,
        mask=None,
        dtype=None,
        oob_mode=nisa.oob_mode.error,
        **kwargs,
    ):
        # A DMA read of `src[src_keys]` (seen by clients as a load), transposed.
        _check_oob_mode(oob_mode)
        src, src_keys = _dma_access(src, src_keys)
        value = self.load(src, src_keys, mask=mask).data
        value = np.transpose(value) if axes is None else np.transpose(value, axes)
        return NDArray(value=_cast(value, dtype), name=f"{src.name}_dma_transpose")

    def get_nc_version(self):
        # The interpreter models a Trn1 NeuronCore.
        return nisa.nc_version.gen2

    def range(self, *args, **kwargs):
        # affine_range, sequential_range, and static_range all iterate like range()
        return range(*args)


nki_builder = Builder()


def nki_patch_lang(scope=None):
    def _set_attr(obj, name, value):
        if scope is None:
            setattr(obj, name, value)
        else:
            scope.set_attr(obj, name, value)

    _set_attr(nl, "ndarray", nki_builder.ndarray)
    _set_attr(nl, "program_id", nki_builder.program_id)
    _set_attr(nl, "arange", nki_builder.arange)

    _set_attr(nl, "load", nki_builder.load)
    _set_attr(nl, "store", nki_builder.store)
    # see https://awsdocs-neuron.readthedocs-hosted.com/en/latest/general/nki/api/nki.language.html

    # TODO: implement
    # matmul-specific
    # nl.shared_hbm
    # nl.psum
    _set_attr(nl, "affine_range", nki_builder.range)
    _set_attr(nl, "sequential_range", nki_builder.range)
    _set_attr(nl, "static_range", nki_builder.range)
    _set_attr(nl, "par_dim", nki_builder.par_dim)
    _set_attr(nl, "zeros", nki_builder.zeros)
    _set_attr(nl, "mgrid", MGrid())
    _set_attr(nl, "matmul", nki_builder.matmul)
    _set_attr(nl, "copy", nki_builder.copy)
    _set_attr(nl, "sum", nki_builder.sum)
    _set_attr(nl, "square", nki_builder.square)
    _set_attr(nl, "rsqrt", nki_builder.rsqrt)
    _set_attr(nl, "multiply", nki_builder.multiply)
    for name in (
        "full",
        "ones",
        "shared_constant",
        "shared_identity_matrix",
        "transpose",
        "ds",
        "num_programs",
        "program_ndim",
        "floor",
        "mod",
    ):
        _set_attr(nl, name, getattr(nki_builder, name))
    for name in (
        "nc_matmul",
        "nc_transpose",
        "activation",
        "activation_reduce",
        "tensor_tensor",
        "tensor_scalar",
        "tensor_scalar_reduce",
        "tensor_reduce",
        "tensor_copy",
        "memset",
        "affine_select",
        "dma_copy",
        "dma_transpose",
        "scalar_tensor_tensor",
        "iota",
        "tensor_tensor_scan",
        "get_nc_version",
    ):
        _set_attr(nisa, name, getattr(nki_builder, name))
    _set_attr(nisa, "reciprocal", nki_builder.nisa_reciprocal)
    for name in (
        "max",
        "min",
        "mean",
        "add",
        "subtract",
        "divide",
        "maximum",
        "minimum",
        "static_cast",
    ):
        _set_attr(nl, name, getattr(nki_builder, name))

    # attention-specific
    _set_attr(nl, "load_transpose2d", nki_builder.load_transpose2d)
    # nisa.affine_select
    # nl.tensor_reduce
    # nisa.activation
    nl.broadcast_to
    # nisa.nc_transpose

    # Elementwise operators
    _set_attr(nl, "exp", nki_builder.exp)
    _set_attr(nl, "relu", nki_builder.relu)
    _set_attr(nl, "sigmoid", nki_builder.sigmoid)
    _set_attr(nl, "tanh", nki_builder.tanh)
    _set_attr(nl, "silu", nki_builder.silu)
    _set_attr(nl, "gelu", nki_builder.gelu)
    _set_attr(nl, "sqrt", nki_builder.sqrt)
    _set_attr(nl, "abs", nki_builder.abs)
    _set_attr(nl, "log", nki_builder.log)
    _set_attr(nl, "pow", nki_builder.pow)
    _set_attr(nl, "reciprocal", nki_builder.reciprocal)

    _set_attr(nl, "device_print", print)


def nki_unpatch_lang(scope=None):
    if scope is not None and hasattr(scope, "restore"):
        scope.restore()


def full_keys(tensor):
    """Keys of a whole-tensor access such as `nl.load(t)` or `nl.store(t, value=v)`."""
    return tuple(slice(None) for _ in range(tensor.data.ndim))


def _to_numpy(ret):
    if isinstance(ret, NDArray):
        return ret.data
    if isinstance(ret, (tuple, list)):
        return type(ret)(_to_numpy(r) for r in ret)
    return ret


class NKIInterpretedFunction:
    def __init__(self, fn):
        self.fn = fn

    def run(self, *args, **kwargs):
        grid_dims = kwargs.pop(
            "grid", (1, 1, 1)
        )  # Remove grid from kwargs to avoid passing it to the function
        nki_builder.grid_ndim = len(grid_dims)
        # make it 3d if not
        if len(grid_dims) == 1:
            grid_dims = (grid_dims[0], 1, 1)
        elif len(grid_dims) == 2:
            grid_dims = (grid_dims[0], grid_dims[1], 1)
        elif len(grid_dims) != 3:
            raise ValueError(
                f"Grid must be 1, 2, or 3 dimensions, got {len(grid_dims)}"
            )
        nki_builder.set_grid_dim(*grid_dims)
        nki_builder.shared_hbm_arrays = {}
        nki_builder.fn = self.fn

        kwargs.pop("warmup", None)  # Remove warmup from kwargs if it exists
        client_manager = kwargs.pop(
            "client_manager", None
        )  # Remove client_manager from kwargs if it exists

        # Call grid_callback once before grid execution (similar to Triton)
        if client_manager is not None:
            client_manager.grid_callback(grid_dims)

        # Apply the NKI frontend AST transformer.
        if hasattr(self.fn, "__code__"):
            # Get the source code of the function (stripped of leading indents in case it was defined in scope)
            source_code = textwrap.dedent(inspect.getsource(self.fn))
            # Transform the source code using the AST transformer
            transformed_code = transform_code(source_code, self.fn.__globals__)
            # Create a new function from the transformed code
            exec_globals = self.fn.__globals__.copy()
            import random
            import string
            import os

            rand_str = "".join(
                random.choices(string.ascii_letters + string.digits, k=16)
            )
            os.makedirs("/tmp/tilelens", exist_ok=True)
            filename = f"/tmp/tilelens/{rand_str}.py"
            with open(filename, "w") as f:
                f.write(transformed_code)
            code_obj = compile(transformed_code, filename=filename, mode="exec")
            exec(code_obj, exec_globals)
            self.fn = exec_globals[self.fn.__name__]
            CODE_KEYS.add(get_code_key(self.fn))  # trace rewritten function for clients

        # convert args to NDArray if they are not already
        args = [
            NDArray(value=arg) if isinstance(arg, np.ndarray) else arg for arg in args
        ]

        name_args = inspect.getcallargs(self.fn, *args)
        call_args = {}
        for name, arg in name_args.items():
            call_args[name] = arg
            ret = arg
            client_manager.arg_callback(name, arg, ret)

        ret = None
        for x in range(grid_dims[0]):
            for y in range(grid_dims[1]):
                for z in range(grid_dims[2]):
                    nki_builder.set_grid_idx(x, y, z)

                    # Call grid_idx_callback for each grid iteration (similar to Triton)
                    if client_manager is not None:
                        client_manager.grid_idx_callback((x, y, z))

                    if not client_manager.pre_run_callback(self.fn):
                        return _to_numpy(ret)
                    ret = self.fn(*args, **kwargs)
                    if not client_manager.post_run_callback(self.fn):
                        # a client that needs no more programs stops the grid early
                        return _to_numpy(ret)
        # Kernels that allocate their outputs in shared HBM return them; every program
        # returns the same arrays, so return the last program's, as numpy arrays.
        return _to_numpy(ret)
