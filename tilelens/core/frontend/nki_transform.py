import ast
import types
from typing import Any, cast

_ISA_MODULE = "neuronxcc.nki.isa"


def _dotted_name(node: ast.AST) -> list[str] | None:
    """`["a", "b", "c"]` for the expression `a.b.c`; None for any other expression."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return parts[::-1]


class NKITransformer(ast.NodeTransformer):
    """
    AST transformer for NKI simulation.

    Transformations:
    - `nl.<func>(x[...], ...)` -> `nl.<func>(x, slice_obj, ...)`
       where <func> is one of {load, store, load_transpose2d}, wherever the call
       appears (e.g. nested in another call, as in `nl.store(o[i], nl.load(x[i]))`)
    - `nisa.dma_copy(dst=o[...], src=x[...])` and `nisa.dma_transpose(x[...])` -> keys passed
       as `dst_keys` / `src_keys`, wherever the kernel names the ISA module: `nisa`, `nki.isa`,
       or an alias that `namespace` (the kernel's globals) binds to it
    - strips out kernel decorators
    """

    def __init__(self, namespace: dict[str, Any] | None = None):
        super().__init__()
        self.namespace = namespace or {}

    def _is_isa_module(self, node: ast.AST) -> bool:
        parts = _dotted_name(node)
        if parts is None:
            return False
        if parts[0] in self.namespace:
            obj = self.namespace[parts[0]]
            for attr in parts[1:]:
                obj = getattr(obj, attr, None)
            if isinstance(obj, types.ModuleType):
                return obj.__name__ == _ISA_MODULE
        # A name the globals do not bind (e.g. imported inside an enclosing function)
        return parts[-1] in ("isa", "nisa")

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.decorator_list = []
        return self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> ast.AST:
        node = cast(ast.Call, self.generic_visit(node))
        new_call = self._rewrite_nl_slice_call(node)
        if new_call is None:
            new_call = self._rewrite_dma_copy_call(node)
        return node if new_call is None else new_call

    def _rewrite_dma_copy_call(self, call_node: ast.Call) -> ast.Call | None:
        """`nisa.dma_copy(dst=o[...], src=x[...])` -> `nisa.dma_copy(dst=o, dst_keys=..., src=x, src_keys=...)`"""
        if not (
            isinstance(call_node.func, ast.Attribute)
            and call_node.func.attr in ("dma_copy", "dma_transpose")
            and self._is_isa_module(call_node.func.value)
        ):
            return None
        args = list(call_node.args)
        keywords = []
        changed = False
        if (
            call_node.func.attr == "dma_transpose"
            and args
            and isinstance(args[0], ast.Subscript)
        ):
            # `nisa.dma_transpose(x[...])` -> `nisa.dma_transpose(x, src_keys=...)`
            keywords.append(
                ast.keyword(
                    arg="src_keys",
                    value=cast(ast.expr, self._create_slice_value_node(args[0].slice)),
                )
            )
            args[0] = args[0].value
            changed = True
        for kw in call_node.keywords:
            if kw.arg in ("dst", "src") and isinstance(kw.value, ast.Subscript):
                keywords.append(ast.keyword(arg=kw.arg, value=kw.value.value))
                keywords.append(
                    ast.keyword(
                        arg=f"{kw.arg}_keys",
                        value=cast(
                            ast.expr, self._create_slice_value_node(kw.value.slice)
                        ),
                    )
                )
                changed = True
            else:
                keywords.append(kw)
        if not changed:
            return None
        return ast.Call(func=call_node.func, args=args, keywords=keywords)

    def _rewrite_nl_slice_call(self, call_node: ast.Call) -> ast.Call | None:
        if not (
            isinstance(call_node.func, ast.Attribute)
            and isinstance(call_node.func.value, ast.Name)
            and call_node.func.value.id == "nl"
            and call_node.func.attr in ("store", "load", "load_transpose2d")
        ):
            return None

        if not call_node.args or not isinstance(call_node.args[0], ast.Subscript):
            return None

        slice_node = call_node.args[0]
        return ast.Call(
            func=call_node.func,
            args=[
                slice_node.value,
                cast(ast.expr, self._create_slice_value_node(slice_node.slice)),
                *call_node.args[1:],
            ],
            keywords=call_node.keywords,
        )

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


def transform_code(source_code: str, namespace: dict[str, Any] | None = None) -> str:
    """`source_code` rewritten by NKITransformer; `namespace` holds the globals it runs in."""
    tree = ast.parse(source_code)
    transformer = NKITransformer(namespace)
    new_tree = transformer.visit(tree)
    ast.fix_missing_locations(new_tree)
    return ast.unparse(new_tree)
