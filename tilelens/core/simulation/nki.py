from tilelens.utils.traceback_utils import CODE_KEYS, get_code_key
import numpy as np

try:
    import neuronxcc.nki.language as nl
except (
    ModuleNotFoundError
) as exc:  # pragma: no cover - only hit when optional deps missing
    raise ModuleNotFoundError(
        "NeuronX dependencies are missing. Install tilelens[nki] to enable the NKI interpreter."
    ) from exc
import inspect
import textwrap
from ..frontend.nki_transform import transform_code
from ..masked_load_store import (
    masked_load,
    masked_store,
    nki_broadcast_to,
    tile_mask,
    tile_shape,
)


def _value(x):
    """The numpy value of an NDArray operand; other operands (scalars) as is."""
    return x.data if isinstance(x, NDArray) else x


def _reduce_axes(axis, ndim):
    """The sorted, non-negative axes of a reduction over an ``ndim``-D tile. NKI takes an
    int or a list of axes; numpy needs an int or a tuple."""
    if axis is None:
        return tuple(range(ndim))
    axes = [int(a) for a in (axis if isinstance(axis, (list, tuple)) else (axis,))]
    for a in axes:
        if not -ndim <= a < ndim:
            raise ValueError(f"axis {a} is out of bounds for a {ndim}-D tile")
    return tuple(sorted(a % ndim for a in axes))


def resolve_access(tensor, keys):
    """The tensor and keys of an NKI load or store. NKITransformer passes the keys of
    `nl.load(x[k])` as `keys=k`; a call it does not rewrite (e.g. in a helper function
    outside the kernel, or with the tensor in `**kwargs`) gets the NDArray that `x[k]`
    made, which remembers `x` and `k`, or else accesses the whole tensor (`...`)."""
    if keys is not None:
        if isinstance(tensor, (list, tuple)):
            # e.g. `nl.load(tensors[0])`: indexing a Python list of tensors
            return tensor[keys], ...
        return tensor, keys
    parent = getattr(tensor, "_parent", None)
    if parent is not None:
        return parent, tensor._keys
    return tensor, ...


def _extreme(dtype, lowest):
    """Identity of a masked max (lowest) or min (highest) reduction over `dtype`."""
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return info.min if lowest else info.max
    return -np.inf if lowest else np.inf


def _cast(value, dtype):
    return np.asarray(value) if dtype is None else np.asarray(value).astype(dtype)


class NDArray:
    def __init__(self, buffer=None, name="", **kwargs):
        self.buffer = buffer
        self.name = name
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
        # set by __getitem__: the NDArray and keys this one was indexed from
        self._parent = None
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
        if not isinstance(keys, tuple):
            keys = (keys,)

        # Apply the slicing to the underlying numpy array
        new_keys = [k.data if isinstance(k, NDArray) else k for k in keys]
        sliced_value = self.data[tuple(new_keys)]

        # Create a new NDArray with the sliced data; it remembers where it came from, so
        # that a load or store of it accesses this NDArray (see resolve_access)
        ret = NDArray(value=sliced_value, name=f"{self.name}_slice")
        ret._parent, ret._keys = self, keys
        return ret

    def __setitem__(self, keys, value):
        if not isinstance(keys, tuple):
            keys = (keys,)

        # Apply the slicing to the underlying numpy array
        new_keys = [k.data if isinstance(k, NDArray) else k for k in keys]
        self.data[tuple(new_keys)] = value.data

        return self

    def _binary_op(self, other, op_func, op_name, op_symbol):
        if isinstance(other, NDArray):
            return NDArray(
                value=op_func(self.data, other.data),
                name=f"{self.name}_{op_name}_{other.name}",
            )
        elif np.isscalar(other):
            return NDArray(
                value=op_func(self.data, other), name=f"{self.name}_{op_name}_scalar"
            )
        raise TypeError(
            f"Unsupported operand type(s) for {op_symbol}: 'NDArray' and '{type(other).__name__}'"
        )

    def _rbinary_op(self, other, op_func, op_name, op_symbol):
        if isinstance(other, NDArray):
            return NDArray(
                value=op_func(other.data, self.data),
                name=f"{other.name}_{op_name}_{self.name}",
            )
        elif np.isscalar(other):
            return NDArray(
                value=op_func(other, self.data), name=f"scalar_{op_name}_{self.name}"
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
            value=self.data.reshape(*args), name=f"{self.name}_reshape", **kwargs
        )

    def broadcast_to(self, *args, **kwargs):
        return NDArray(
            value=np.broadcast_to(self.data, *args),
            name=f"{self.name}_broadcast_to",
            **kwargs,
        )


class Builder:
    def __init__(self, grid_dims=None):
        # TODO: infinite grid dims for NKI
        self.grid_dims = grid_dims if grid_dims is not None else (1, 1, 1)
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
        if buffer == nl.shared_hbm:
            if name is None:
                # file name + function name + line number
                frame = inspect.currentframe().f_back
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
        value = np.zeros(shape, dtype=dtype)
        return self.ndarray(
            shape, dtype, buffer=buffer, name=name, value=value, **kwargs
        )

    def arange(self, *args):
        return NDArray(value=np.arange(*args))

    def program_id(self, axis: int):
        if axis == 0:
            return self.grid_x
        elif axis == 1:
            return self.grid_y
        elif axis == 2:
            return self.grid_z
        else:
            raise ValueError(f"Invalid axis: {axis}. Must be 0, 1, or 2.")

    def _convert_keys_to_numpy(self, keys):
        """Convert any NDArrays in keys to numpy arrays."""
        if isinstance(keys, (tuple, list)):
            return tuple(self._convert_keys_to_numpy(k) for k in keys)
        elif isinstance(keys, NDArray):
            return keys.data
        else:
            return keys

    def load(self, src: NDArray, keys=None, *, mask=None, **kwargs):
        """Load array elements with masking for out-of-bounds errors."""
        src, keys = resolve_access(src, keys)
        # Convert NDArray to numpy array
        ndarray = src.data
        mask_value = getattr(mask, "data", mask) if mask is not None else None
        dtype = kwargs.pop("dtype", None)

        # Convert any NDArrays in keys to numpy arrays
        numpy_keys = self._convert_keys_to_numpy(keys)

        # Call the actual masked_load function
        mask_value = tile_mask(ndarray, numpy_keys, mask_value)
        result = masked_load(ndarray, numpy_keys, mask=mask_value)

        # Convert result back to NDArray
        return NDArray(
            value=_cast(result, dtype), name=f"{src.name}_masked_load", **kwargs
        )

    def store(self, dst: NDArray, value, *, keys=None, mask=None, **kwargs):
        """Store array elements with masking for out-of-bounds errors. The signature
        follows NKI's `store(dst, value, *, mask)`; NKITransformer adds `keys=`."""
        dst, keys = resolve_access(dst, keys)
        # Convert NDArrays to numpy arrays
        ndarray = dst.data
        mask_value = getattr(mask, "data", mask) if mask is not None else None

        # Convert any NDArrays in keys to numpy arrays
        numpy_keys = self._convert_keys_to_numpy(keys)

        # NKI broadcasts the stored value and the mask to the tile shape
        tile_shape_ = tile_shape(ndarray, numpy_keys)
        value_array = nki_broadcast_to(
            _value(value), tile_shape_, what="nl.store: value"
        ).astype(ndarray.dtype)
        mask_value = tile_mask(ndarray, numpy_keys, mask_value, shape=tile_shape_)

        # Call the actual masked_store function
        masked_store(ndarray, numpy_keys, value_array, mask=mask_value)

        return dst

    def load_transpose2d(
        self, src: NDArray, keys=None, *, mask=None, dtype=None, **kwargs
    ):
        src, keys = resolve_access(src, keys)
        loaded = self.load(src, keys=keys, mask=mask, **kwargs)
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
            value=_cast(np_func(_value(x), _value(y)), dtype),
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
        if "keep_dims" in kwargs:
            # NKI's reductions take `keepdims`, and NKI rejects `keep_dims`
            raise TypeError(
                f"{op_name}() got an unexpected keyword argument 'keep_dims'"
            )
        data = x.data
        if data.ndim == 1:
            data = data[:, None]  # as in NKI: a 1-D tile [P] is a [P, 1] tile
        ndim = data.ndim
        axes = _reduce_axes(axis, ndim)
        if 0 in axes:
            # as in NKI: axis 0 of a [P, ...] tile is its partition axis
            raise ValueError(
                f"{op_name}: reduction on the partition axis (axis 0) is not supported"
            )
        reduce_kwargs = {}
        if mask is not None:
            reduce_kwargs["where"] = nki_broadcast_to(
                np.asarray(_value(mask), dtype=bool), data.shape, what="mask"
            )
            if initial is not None:
                reduce_kwargs["initial"] = initial
        value = np_func(data, axis=axes, keepdims=keepdims, **reduce_kwargs)
        if not keepdims and axes == tuple(range(1, ndim)):
            # NKI keeps a free dimension: reducing all free axes of a [P, ...] tile gives [P, 1]
            value = np.reshape(value, (data.shape[0], 1))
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

    def sum(self, x: NDArray, axis, **kwargs):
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
    _set_attr(nl, "mgrid", NDArray(value=np.mgrid, buffer=nl.sbuf, name="mgrid"))
    _set_attr(nl, "matmul", nki_builder.matmul)
    _set_attr(nl, "copy", nki_builder.copy)
    _set_attr(nl, "sum", nki_builder.sum)
    _set_attr(nl, "square", nki_builder.square)
    _set_attr(nl, "rsqrt", nki_builder.rsqrt)
    _set_attr(nl, "multiply", nki_builder.multiply)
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
            transformed_code = transform_code(source_code)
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
