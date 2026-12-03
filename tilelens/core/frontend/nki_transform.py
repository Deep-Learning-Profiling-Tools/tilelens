import ast
from typing import cast


# For each NKI memory access: the name of its tensor parameter, and the parameters
# that can follow the tensor positionally (`nki.language` takes `value` and `mask`
# positionally; neuronxcc's `mask` and `dtype` are keyword-only, so passing them by
# name is equivalent).
_TENSOR_PARAM = {"load": "src", "load_transpose2d": "src", "store": "dst"}
_TRAILING_PARAMS = {
    "load": ("mask", "dtype"),
    "load_transpose2d": ("mask", "dtype"),
    "store": ("value", "mask"),
}


class NKITransformer(ast.NodeTransformer):
    """
    AST transformer for NKI simulation.

    Transformations:
    - `nl.<func>(x[k], ...)` -> `nl.<func>(x, keys=k, ...)` where <func> is one of
      {load, store, load_transpose2d}, wherever the call appears (e.g. nested in another
      call, as in `nl.store(o[i], nl.load(x[i]))`) and whether the tensor is passed
      positionally or as `src=` / `dst=`:
        `nl.load(x[k], m)`, `nl.load(src=x[k], mask=m)` -> `nl.load(x, keys=k, mask=m)`
        `nl.store(o[k], v)`                       -> `nl.store(o, keys=k, value=v)`
        `nl.store(dst=o[k], value=v)`             -> `nl.store(dst=o, keys=k, value=v)`
      so a masked out-of-bounds access reaches the builder instead of failing in
      `x[k]`. The builder's signatures follow NKI's, so the calls it does not rewrite
      (a whole tensor, a call in a helper function) work as written.
    - strips out kernel decorators
    """

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.decorator_list = []
        return self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> ast.AST:
        node = cast(ast.Call, self.generic_visit(node))
        new_call = self._rewrite_nl_slice_call(node)
        return node if new_call is None else new_call

    def _rewrite_nl_slice_call(self, call_node: ast.Call) -> ast.Call | None:
        if not (
            isinstance(call_node.func, ast.Attribute)
            and isinstance(call_node.func.value, ast.Name)
            and call_node.func.value.id == "nl"
            and call_node.func.attr in _TENSOR_PARAM
        ):
            return None
        func = call_node.func.attr
        if any(isinstance(arg, ast.Starred) for arg in call_node.args):
            return None  # `*args` cannot be bound statically
        args = list(call_node.args)
        keywords = list(call_node.keywords)
        tensor_param = _TENSOR_PARAM[func]
        tensor_kw = None
        if args:
            tensor = args[0]
        else:
            tensor_kw = next((kw for kw in keywords if kw.arg == tensor_param), None)
            if tensor_kw is None:
                return None  # e.g. the tensor is passed in `**kwargs`
            tensor = tensor_kw.value
        if not isinstance(tensor, ast.Subscript):
            return None
        trailing = _TRAILING_PARAMS[func]
        if len(args) > 1 + len(trailing):
            return None  # too many positional arguments: let the call raise

        keys = ast.keyword(
            arg="keys",
            value=cast(ast.expr, self._create_slice_value_node(tensor.slice)),
        )
        if tensor_kw is None:
            # Pass the parameters after the tensor by name, after the keys, so the
            # arguments are evaluated in the order they are written.
            named = [ast.keyword(arg=n, value=a) for n, a in zip(trailing, args[1:])]
            return ast.Call(
                func=call_node.func,
                args=[tensor.value],
                keywords=[keys, *named, *keywords],
            )
        i = keywords.index(tensor_kw)
        new_keywords = [
            *keywords[:i],
            ast.keyword(arg=tensor_param, value=tensor.value),
            keys,
            *keywords[i + 1 :],
        ]
        return ast.Call(func=call_node.func, args=[], keywords=new_keywords)

    def _create_slice_value_node(self, node: ast.AST) -> ast.AST:
        def process_key(key: ast.AST):
            if isinstance(key, ast.Slice):
                return ast.Call(
                    func=ast.Name(id="slice", ctx=ast.Load()),
                    args=[
                        key.lower or ast.Constant(value=None),
                        key.upper or ast.Constant(value=None),
                        key.step or ast.Constant(value=None),
                    ],
                    keywords=[],
                )
            return key

        if isinstance(node, ast.Tuple):
            return ast.Tuple(elts=[process_key(e) for e in node.elts], ctx=ast.Load())
        return process_key(node)


def transform_code(source_code: str) -> str:
    tree = ast.parse(source_code)
    transformer = NKITransformer()
    new_tree = transformer.visit(tree)
    ast.fix_missing_locations(new_tree)
    return ast.unparse(new_tree)
