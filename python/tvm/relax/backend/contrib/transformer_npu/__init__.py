"""TVM Relax integration for the project CModel NPU backend.

The backend deliberately keeps the TVM-facing part small.  Relax performs
graph partitioning and host lowering, while the project compiler turns the
selected fixed-shape matmul function into the C instruction/weight package.
The returned TVM source module is a DPS wrapper around that package, so
``relax.build`` can link it with the normal CModel and driver sources.
"""

from __future__ import annotations

from typing import Any

import tvm
from tvm_ffi import register_global_func
from tvm import relax
from tvm.relax.dpl.pattern import is_op, wildcard
from tvm.relax.transform import FuseOpsByPattern


_CODEGEN = "transformer_npu"
_ARTIFACT_CALLBACK = None
_PENDING_DESCRIPTIONS: dict[str, dict[str, Any]] = {}


def set_artifact_callback(callback):
    """Install the Python-side artifact writer and return the old callback."""

    global _ARTIFACT_CALLBACK
    previous = _ARTIFACT_CALLBACK
    _ARTIFACT_CALLBACK = callback
    return previous


def _shape_dtype(struct_info):
    if not isinstance(struct_info, relax.TensorStructInfo):
        raise TypeError(f"expected a tensor struct info, got {struct_info!r}")
    shape = struct_info.shape
    if not isinstance(shape, relax.ShapeExpr):
        raise TypeError("Transformer NPU requires static tensor shapes")
    dimensions = []
    for item in shape.values:
        value = getattr(item, "value", None)
        if value is None:
            raise TypeError("Transformer NPU requires constant dimensions")
        dimensions.append(int(value))
    return dimensions, str(struct_info.dtype)


def _constant_record(constant, name: str) -> dict[str, Any]:
    array = constant.data.numpy()
    return {
        "name": name,
        "shape": [int(item) for item in array.shape],
        "dtype": str(array.dtype),
        "data": array.reshape(-1).tolist(),
    }


def _expr_name(expr, constants, records):
    if isinstance(expr, relax.Var):
        return expr.name_hint
    if isinstance(expr, relax.Constant):
        key = id(expr)
        if key not in constants:
            name = f"const_{len(constants)}"
            constants[key] = name
            records.append(_constant_record(expr, name))
        return constants[key]
    raise TypeError(f"unsupported matmul operand {expr!r}")


def _walk_expr(expr, callback):
    if isinstance(expr, relax.SeqExpr):
        for block in expr.blocks:
            for binding in block.bindings:
                if isinstance(binding, relax.VarBinding):
                    callback(binding.var, binding.value)
                    _walk_expr(binding.value, callback)
        _walk_expr(expr.body, callback)
    elif isinstance(expr, relax.Call):
        for arg in expr.args:
            _walk_expr(arg, callback)
    elif isinstance(expr, relax.Tuple):
        for field in expr.fields:
            _walk_expr(field, callback)


def _description_template(mod) -> dict[str, Any]:
    """Serialize the static matmul calls in ``main`` before partitioning."""

    main = mod["main"]
    inputs = []
    for param in main.params:
        shape, dtype = _shape_dtype(param.struct_info)
        inputs.append({"name": param.name_hint, "shape": shape, "dtype": dtype})

    constants: dict[int, str] = {}
    constant_records = []
    nodes = []
    output_names = []

    def on_binding(var, value):
        if not isinstance(value, relax.Call):
            return
        op = getattr(value.op, "name", "")
        if op != "relax.matmul":
            return
        if len(value.args) != 2:
            raise TypeError("relax.matmul must have two operands")
        left = _expr_name(value.args[0], constants, constant_records)
        right = _expr_name(value.args[1], constants, constant_records)
        shape, dtype = _shape_dtype(var.struct_info)
        attrs = {"out_dtype": dtype}
        out_dtype = getattr(value.attrs, "out_dtype", None)
        if out_dtype not in (None, "", "void"):
            attrs["out_dtype"] = str(out_dtype)
        nodes.append(
            {
                "name": var.name_hint,
                "op": "relax.matmul",
                "inputs": [left, right],
                "outputs": [
                    {"name": var.name_hint, "shape": shape, "dtype": dtype}
                ],
                "attrs": attrs,
            }
        )
        output_names.append(var.name_hint)

    _walk_expr(main.body, on_binding)
    if not nodes:
        raise TypeError("no static relax.matmul was selected for Transformer NPU")

    used_inputs = {
        name for node in nodes for name in node["inputs"] if any(
            item["name"] == name for item in inputs
        )
    }
    inputs = [item for item in inputs if item["name"] in used_inputs]
    return {
        "schema_version": 1,
        "codegen": _CODEGEN,
        "attrs": {"Codegen": _CODEGEN},
        "global_symbol": "",
        "inputs": inputs,
        "constants": constant_records,
        "nodes": nodes,
        "outputs": output_names,
    }


def partition_for_transformer_npu(mod, **_kwargs):
    """Partition static matmul calls and annotate them for this backend."""

    try:
        template = _description_template(mod)
    except TypeError as error:
        if str(error) == "no static relax.matmul was selected for Transformer NPU":
            return mod
        raise
    pattern = (
        f"{_CODEGEN}.matmul",
        is_op("relax.matmul")(wildcard(), wildcard()),
        {},
        None,
    )
    partitioned = FuseOpsByPattern(
        [pattern],
        bind_constants=False,
        annotate_codegen=True,
    )(mod)
    for _, function in partitioned.functions.items():
        attrs = getattr(function, "attrs", None)
        if attrs is None or attrs.get("Codegen") != _CODEGEN:
            continue
        symbol = str(attrs["global_symbol"])
        description = dict(template)
        description["global_symbol"] = symbol
        description["attrs"] = {
            "Codegen": _CODEGEN,
            "global_symbol": symbol,
        }
        _PENDING_DESCRIPTIONS[symbol] = description
    return partitioned


def _wrapper_source(
    symbol: str,
    entry_symbol: str,
    function_arg_count: int,
    runtime_input_count: int,
    output_count: int,
):
    input_names = [f"input_{index}" for index in range(function_arg_count)]
    output_names = [f"output_{index}" for index in range(output_count)]
    arguments = input_names + output_names
    signature = ", ".join(f"DLTensor *{name}" for name in arguments)
    input_array = ", ".join(input_names[:runtime_input_count]) or "0"
    output_array = ", ".join(output_names) or "0"
    ignored_inputs = "\n".join(
        f"    (void){name};" for name in input_names[runtime_input_count:]
    )
    return f"""
#include <dlpack/dlpack.h>
#include <stdint.h>
#include <tvm/ffi/function.h>

extern "C" int32_t {entry_symbol}(
    DLTensor *const *inputs, int32_t num_inputs,
    DLTensor *const *outputs, int32_t num_outputs);

static int transformer_npu_invoke({signature}) {{
{ignored_inputs}
    DLTensor *inputs[] = {{{input_array}}};
    DLTensor *outputs[] = {{{output_array}}};
    return {entry_symbol}(
        inputs, {runtime_input_count}, outputs, {output_count});
}}

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#endif
TVM_FFI_DLL_EXPORT_TYPED_FUNC({symbol}, transformer_npu_invoke);
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
"""


def _default_callback():
    import sys
    from pathlib import Path

    compiler_root = Path(__file__).resolve().parents[7]
    if str(compiler_root) not in sys.path:
        sys.path.insert(0, str(compiler_root))
    import tvm_relax_backend

    return tvm_relax_backend.make_artifact_callback(embed_artifacts=True)


@register_global_func("relax.ext.transformer_npu", override=True)
def _compile(functions, options, constant_names):
    del constant_names
    import sys
    from pathlib import Path

    compiler_root = Path(__file__).resolve().parents[7]
    if str(compiler_root) not in sys.path:
        sys.path.insert(0, str(compiler_root))
    import tvm_relax_backend

    try:
        target_options = dict(options)
    except (TypeError, ValueError):
        target_options = {}
    callback = _ARTIFACT_CALLBACK or _default_callback()
    modules = []
    create_source = tvm.get_global_func("runtime.CSourceModuleCreate")
    if create_source is None:
        raise RuntimeError("TVM C source module support is unavailable")
    for function in functions:
        attrs = function.attrs
        symbol = str(attrs["global_symbol"])
        description = _PENDING_DESCRIPTIONS.get(symbol)
        if description is None:
            raise RuntimeError(f"no serialized graph for {symbol}")
        artifact = callback(description, target_options)
        target = tvm_relax_backend.target_from_codegen_options(target_options)
        result = tvm_relax_backend.compile_relax_function(description, target)
        entry_symbol = str(artifact["entry_symbol"])
        source = tvm_relax_backend.build_tvm_aot_translation_unit(
            str(artifact["artifact_key"]), result, entry_symbol
        ).decode("ascii")
        function_arg_count = len(function.params)
        runtime_input_count = len(description["inputs"])
        output_count = len(description["outputs"])
        if not artifact["c_source"]:
            source = _wrapper_source(
                symbol,
                entry_symbol,
                function_arg_count,
                runtime_input_count,
                output_count,
            )
        else:
            source += _wrapper_source(
                symbol,
                entry_symbol,
                function_arg_count,
                runtime_input_count,
                output_count,
            )
        modules.append(
            create_source(
                source,
                "cc",
                [symbol],
                [],
            )
        )
    return modules


__all__ = [
    "partition_for_transformer_npu",
    "set_artifact_callback",
]
