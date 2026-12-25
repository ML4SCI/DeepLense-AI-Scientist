# tools/_code_param_check.py
"""AST-based verification that generated code used the validated parameters.

Closes the loop flagged in docs/PARAMETER_EXTRACTION.md: the validated
``LensParameterSet`` used to bind only via prompt. This module parses the
lenstronomy input dictionaries back OUT of the generated script (``ast``, not
regex) and diffs them against the validated set, field by field.

Resolution rules (in order):
* literals (including unary minus and constant-folding of + - * / ** on
  resolved operands, so ``10**3`` and ``-0.1`` work);
* names, through a symbol table of ``name = value`` assignments, including
  annotated (``name: int = value``) and augmented (``name += value``) ones;
* constant subscripts of resolved dicts and lists (gpt-5.2 routinely routes
  literals through kwargs dicts, e.g. ``kwargs_data["exposure_time"]``), and
  ``**`` expansions of resolved dicts, applied in order;
* the lenstronomy objects a name holds: ``LensModel``, ``LightModel``, ``PSF``,
  ``data_configure_simple``, ``ImageData`` and ``ImageModel`` calls are followed
  through assignments.
Anything else (other calls, loop variables, attribute reads) is reported as
UNRESOLVED — never guessed, and unresolved values do NOT pass. In-place edits to
tracked containers or lenstronomy objects (subscript/attribute assignments,
``del``, mutating methods like ``update``/``append``/``pop``/``__init__``,
in-place augmented assignments, any non-``image()`` method call on a tracked
lenstronomy object, writes reaching inside ``kwargs_data`` values, or tracked
objects escaping into unmodeled calls/expressions/non-call method reads) are not
evaluated symbolically; the mutated or escaped object and any aliases become
UNRESOLVED so stale pre-mutation values cannot silently pass.
Similarly, any script that mentions dynamic execution or namespace/module access
(``exec``, ``eval``, ``globals``, ``locals``, ``vars``, ``__import__``,
``sys._getframe``, ``modules``, ``builtins``, ``importlib``, ``inspect``,
``gc``, ``__main__``, ``__globals__``, ``__builtins__``, ``f_globals``,
``f_locals``, ``attrgetter``, ``ctypes``, ``__getattribute__``, ``__self__``,
``__subclasses__``) leaves every checked parameter UNRESOLVED. This is a
best-effort denylist, not a sandbox. Calls to
``getattr``, ``setattr`` or ``delattr`` with a non-constant attribute name do
the same; constant-name ``getattr`` calls remain analyzable. String constants
inside an unmodified ``if __name__ == "__main__":`` guard are excluded from
these checks.
A None the script passes, explicitly or as lenstronomy's default, is compared
like any other value; a field is missing only when nothing in the script sets it.

The script is followed the way it runs. A branch whose condition is known
statically (``if False:``, ``if DEBUG:`` with ``DEBUG = True``, ``if __name__ ==
"__main__":``) contributes only the side that runs; a function body counts
only where the function is called, in its own scope (a generator or ``async def``
body runs when it is advanced or awaited, if ever, so it counts like a function
passed along to code the check cannot follow), and nothing after a return,
break, continue or sys.exit() runs (a path that raises renders nothing, so it is
dropped). When the path depends on runtime values (another condition, a loop, an
exception), a value that differs between the possible paths is UNRESOLVED.

Where each field is looked for:
* ``kwargs_lens``/``kwargs_source``: the arguments of the last
  ``ImageModel.image(...)`` call, positional or by keyword, since that is what
  is rendered (an argument the call leaves out is missing); without such a
  call, assignments to those names.
* ``lens_model_list``/``source_model_list``: the ``LensModel``/``LightModel``
  passed to the ``ImageModel`` that renders (UNRESOLVED if that argument, or the
  ImageModel itself, cannot be followed); with no ImageModel at all, the only one
  the script builds, else an assignment to that name (``light_model_list`` is
  accepted for the source too).
* ``numPix``/``deltaPix``/``exposure_time``/``background_rms``: the arguments of
  the ``data_configure_simple(...)`` behind the ``ImageData(**...)`` given to that
  ``ImageModel`` (same rules), positional or by keyword in either the 1.9.2
  (``numPix``) or 1.14.1+ (``num_pix``) spelling, falling back to assignments to
  either name.
* PSF ``psf_type``/``fwhm``/``pixel_size``: the ``PSF(...)`` passed to that
  ``ImageModel``, under the same rules. lenstronomy's default ``psf_type`` is
  ``'NONE'``, so leaving it out counts as ``'NONE'``.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from dlens.schemas._lens_params import CodeParamComparison, FieldComparison, LensParameterSet
from dlens.tools._param_validator import PROFILE_PARAMS, REQUIRED_PARAMS

UNRESOLVED = "<unresolved>"

_REL_TOL = 1e-6

# data_configure_simple's grid arguments: lenstronomy 1.9.2 spelling, 1.14+ spelling.
_GRID_ALIASES = (("numPix", "num_pix"), ("deltaPix", "delta_pix"))

# The leading parameters of the calls the check follows (identical in 1.9.2 and 1.14).
_PARAMETERS = {
    "LensModel": ("lens_model_list",),
    "LightModel": ("light_model_list",),
    "PSF": ("psf_type", "fwhm", "truncation", "pixel_size"),
    "ImageModel": ("data_class", "psf_class", "lens_model_class", "source_model_class"),
    "data_configure_simple": ("numPix", "deltaPix", "exposure_time", "background_rms"),
    "image": (
        "kwargs_lens", "kwargs_source", "kwargs_lens_light", "kwargs_ps",
        "kwargs_extinction", "kwargs_special", "unconvolved", "source_add",
        "lens_light_add", "point_source_add",
    ),
}
_PSF_DEFAULT_TYPE = "NONE"
_RENDER_FLAG_DEFAULTS = {"unconvolved": False, "source_add": True}
_EXTRA_RENDER_KWARGS = ("kwargs_lens_light", "kwargs_ps", "kwargs_extinction", "kwargs_special")
# The calls whose results the check follows through names.
_BUILDERS = ("LensModel", "LightModel", "PSF", "ImageModel", "ImageData", "data_configure_simple")
_LENSTRONOMY_OBJECTS = frozenset({"LensModel", "LightModel", "PSF", "ImageModel", "ImageData"})
_COPY_BUILTINS = frozenset({"list", "dict", "tuple"})

# Names whose assignments stand in for a field when nothing more direct is found.
_CONVENTIONAL = {"lens_model_list": "lens_model_list", "source_model_list": "source_model_list",
                 "light_model_list": "source_model_list", "kwargs_lens": "kwargs_lens",
                 "kwargs_source": "kwargs_source"}

# Container and array methods that mutate their receiver in place.
_MUTATING_METHODS = frozenset({
    "clear", "pop", "popitem", "setdefault", "update",
    "append", "extend", "insert", "remove", "reverse", "sort",
    "fill", "itemset", "put", "partition", "resize", "byteswap", "setfield", "setflags",
    "__init__", "__setitem__", "__delitem__", "__setattr__", "__delattr__",
    "__iadd__", "__isub__", "__imul__", "__itruediv__", "__ifloordiv__", "__imod__",
    "__ipow__", "__imatmul__", "__iand__", "__ior__", "__ixor__", "__ilshift__", "__irshift__",
})
_MUTATING_FUNCS = frozenset({
    "setattr", "delattr", "setitem", "delitem", "iconcat",
    "iadd", "isub", "imul", "itruediv", "ifloordiv", "imod", "ipow", "imatmul",
    "iand", "ior", "ixor", "ilshift", "irshift",
    "copyto", "fill_diagonal", "place", "put", "putmask", "put_along_axis",
})
_DYNAMIC_ESCAPE_UNAMBIGUOUS = frozenset({
    "__import__", "_getframe", "__main__", "f_globals", "f_locals", "f_builtins",
    "__globals__", "__builtins__", "__getattribute__", "__self__", "__subclasses__",
    "__code__", "FunctionType", "CodeType", "LambdaType",
})
_DYNAMIC_ESCAPE_NAMES = frozenset({
    "exec", "eval", "globals", "locals", "vars", "builtins", "importlib",
    "inspect", "gc", "modules", "attrgetter", "ctypes",
}) | _DYNAMIC_ESCAPE_UNAMBIGUOUS
_UNSAFE_SERIALIZATION_MODULES = frozenset({
    "pickle", "_pickle", "cPickle", "marshal", "dill", "cloudpickle", "shelve",
})
_IDENT_RE = re.compile(r"[A-Za-z_]\w*")
_ALL_EXTRACTED_FIELDS = (
    "lens_model_list", "source_model_list", "kwargs_lens", "kwargs_source",
    "numPix", "deltaPix", "exposure_time", "background_rms",
    "psf_type", "psf_fwhm", "psf_pixel_size",
    "unconvolved", "source_add",
)
_UNBOUND_MUTATOR_TYPES = frozenset({"dict", "list", "object", "ndarray"}) | _LENSTRONOMY_OBJECTS
_ITER_WRAPPERS = frozenset({"iter", "list", "reversed", "tuple"})
_LOOP_ITER_BUILTINS = frozenset({"iter", "reversed", "enumerate", "zip"})
_SAFE_READONLY_CONTAINER_METHODS = frozenset({"get", "keys", "values", "items", "count", "index", "copy"})
_SAFE_PURE_BUILTINS = frozenset({
    "print", "len", "repr", "str", "bool", "id", "isinstance", "issubclass",
    "int", "float", "abs", "round", "hash",
})
_SPECIAL_BUILTINS = _COPY_BUILTINS | _LOOP_ITER_BUILTINS | _SAFE_PURE_BUILTINS | frozenset({"getattr"})
_EXIT_TARGETS = frozenset({"exit", "quit", "sys", "os"})
_EXIT_META_ATTRS = frozenset({"__dict__", "__setattr__", "__delattr__", "__class__", "__call__"})
_READONLY_SCALAR_ATTRS = frozenset({"shape", "dtype", "ndim", "size", "itemsize", "nbytes", "strides"})
_CONTAINER_AUG_OPS = (ast.Add, ast.Mult, ast.BitOr)
_CONTAINER_BIN_OPS = (ast.Add, ast.Mult, ast.BitOr, ast.BitAnd, ast.Sub, ast.BitXor)
_MUTABLE_ATTR_VIEWS = frozenset({"__dict__", "T", "flat", "real", "imag", "data"})
_TYPE_PARAM_NODES = tuple(
    getattr(ast, name) for name in ("TypeVar", "ParamSpec", "TypeVarTuple") if hasattr(ast, name)
)

_ABSENT = object()  # marks a key missing on one control-flow path


class _Missing:
    def __repr__(self) -> str:
        return "<missing>"


# Not found in the script (or not given to the rendering ImageModel), as distinct from
# an explicit None, which is a value the script passes and is compared like any other.
_MISSING = _Missing()
_MAX_CALL_DEPTH = 20


class _TrackedList(list):
    """A resolved list carrying stable monotonic identities for alias tracking."""

    def __init__(self, items: Any = (), obj_ids: frozenset[int] = frozenset()) -> None:
        super().__init__(items)
        self.obj_ids = obj_ids


class _TrackedDict(dict):
    """A resolved dict carrying stable monotonic identities for alias tracking."""

    def __init__(self, items: Any = (), obj_ids: frozenset[int] = frozenset()) -> None:
        super().__init__(items)
        self.obj_ids = obj_ids


@dataclass
class _Built:
    """A lenstronomy object the script builds, with the arguments the check follows."""

    kind: str
    fields: dict[str, Any]
    obj_ids: frozenset[int] = field(default_factory=frozenset, compare=False)
    value_ids: frozenset[int] = field(default_factory=frozenset, compare=False)


def _obj_ids(value: Any) -> frozenset[int]:
    if isinstance(value, (_TrackedList, _TrackedDict, _Built)):
        return value.obj_ids
    return frozenset()


def _all_tracked_ids(value: Any, *, include_self: bool = False) -> set[int]:
    """All tracked object ids nested inside ``value`` (optionally including ``value`` itself)."""
    ids: set[int] = set()
    if include_self:
        ids.update(_obj_ids(value))
    if isinstance(value, (list, tuple)):
        for el in value:
            ids.update(_all_tracked_ids(el, include_self=True))
    elif isinstance(value, dict):
        for v in value.values():
            ids.update(_all_tracked_ids(v, include_self=True))
    elif isinstance(value, _Built):
        ids.update(value.value_ids)
        for v in value.fields.values():
            ids.update(_all_tracked_ids(v, include_self=True))
    return ids


def _is_scalar(value: Any) -> bool:
    """True for immutable scalar literals (and tuples thereof), never UNRESOLVED or containers."""
    if value == UNRESOLVED:
        return False
    if isinstance(value, (int, float, str, bool, type(None))):
        return True
    if isinstance(value, tuple):
        return all(_is_scalar(el) for el in value)
    return False


def _has_unresolved(value: Any) -> bool:
    """True when ``value`` is or contains UNRESOLVED."""
    if value == UNRESOLVED:
        return True
    if isinstance(value, (list, tuple)):
        return any(_has_unresolved(el) for el in value)
    if isinstance(value, dict):
        return any(_has_unresolved(v) for v in value.values())
    if isinstance(value, _Built):
        return any(_has_unresolved(v) for v in value.fields.values())
    return False


def _replace_mutated(value: Any, bad_ids: set[int], memo: dict[int, Any]) -> Any:
    """Copy-on-write replacement of mutated tracked objects with UNRESOLVED."""
    if not bad_ids:
        return value
    oids = _obj_ids(value)
    if oids and (oids & bad_ids):
        return UNRESOLVED
    if isinstance(value, _Built) and (value.value_ids & bad_ids):
        return UNRESOLVED
    key = id(value)
    if key in memo:
        return memo[key]
    if isinstance(value, _TrackedList):
        out = [_replace_mutated(el, bad_ids, memo) for el in value]
        res = value if all(a is b for a, b in zip(out, value)) else _TrackedList(out, value.obj_ids)
        memo[key] = res
        return res
    if isinstance(value, list):
        out = [_replace_mutated(el, bad_ids, memo) for el in value]
        return value if all(a is b for a, b in zip(out, value)) else out
    if isinstance(value, tuple):
        out = tuple(_replace_mutated(el, bad_ids, memo) for el in value)
        return value if all(a is b for a, b in zip(out, value)) else out
    if isinstance(value, _TrackedDict):
        out = {k: _replace_mutated(v, bad_ids, memo) for k, v in value.items()}
        res = value if all(out[k] is value[k] for k in value) else _TrackedDict(out, value.obj_ids)
        memo[key] = res
        return res
    if isinstance(value, dict):
        out = {k: _replace_mutated(v, bad_ids, memo) for k, v in value.items()}
        return value if all(out[k] is value[k] for k in value) else out
    if isinstance(value, _Built):
        fields = {k: _replace_mutated(v, bad_ids, memo) for k, v in value.fields.items()}
        res = value if all(fields[k] is value.fields[k] for k in value.fields) else _Built(
            value.kind, fields, value.obj_ids, value.value_ids
        )
        memo[key] = res
        return res
    return value


def _merge_equal(values: list[Any]) -> Any:
    """Merge structurally equal values while preserving every branch's tracked object identities."""
    first = values[0]
    if len(values) == 1:
        return first
    if isinstance(first, _TrackedList) and all(isinstance(v, list) for v in values[1:]):
        items = [_merge_equal([v[i] for v in values]) for i in range(len(first))]
        oids = frozenset().union(*(_obj_ids(v) for v in values))
        return _TrackedList(items, oids)
    if isinstance(first, list) and all(isinstance(v, list) for v in values[1:]):
        return [_merge_equal([v[i] for v in values]) for i in range(len(first))]
    if isinstance(first, tuple) and all(isinstance(v, tuple) for v in values[1:]):
        return tuple(_merge_equal([v[i] for v in values]) for i in range(len(first)))
    if isinstance(first, _TrackedDict) and all(isinstance(v, dict) for v in values[1:]):
        items = {k: _merge_equal([v[k] for v in values]) for k in first}
        oids = frozenset().union(*(_obj_ids(v) for v in values))
        return _TrackedDict(items, oids)
    if isinstance(first, dict) and all(isinstance(v, dict) for v in values[1:]):
        return {k: _merge_equal([v[k] for v in values]) for k in first}
    if isinstance(first, _Built) and all(isinstance(v, _Built) for v in values[1:]):
        fields = {k: _merge_equal([v.fields[k] for v in values]) for k in first.fields}
        oids = frozenset().union(*(_obj_ids(v) for v in values))
        vids = frozenset().union(*(v.value_ids for v in values))
        return _Built(first.kind, fields, oids, vids)
    return first


def _unwrap(value: Any) -> Any:
    """Convert internal tracked containers back to plain lists/dicts at the public boundary."""
    if isinstance(value, _TrackedList):
        return [_unwrap(el) for el in value]
    if isinstance(value, list):
        return [_unwrap(el) for el in value]
    if isinstance(value, tuple):
        return tuple(_unwrap(el) for el in value)
    if isinstance(value, _TrackedDict):
        return {k: _unwrap(v) for k, v in value.items()}
    if isinstance(value, dict):
        return {k: _unwrap(v) for k, v in value.items()}
    return value


class _Extracted:
    """What the AST walk recovered from the script (_MISSING = not found)."""

    def __init__(self) -> None:
        self.lens_model_list: Any = _MISSING
        self.source_model_list: Any = _MISSING
        self.kwargs_lens: Any = _MISSING
        self.kwargs_source: Any = _MISSING
        self.numPix: Any = _MISSING
        self.deltaPix: Any = _MISSING
        self.exposure_time: Any = _MISSING
        self.background_rms: Any = _MISSING
        self.psf_type: Any = _MISSING
        self.psf_fwhm: Any = _MISSING
        self.psf_pixel_size: Any = _MISSING
        self.unconvolved: Any = _MISSING
        self.source_add: Any = _MISSING
        self.extra_render_kwargs: dict[str, Any] = {}


def _new_ids(alloc: Callable[[], int] | None) -> frozenset[int]:
    return frozenset((alloc(),)) if alloc else frozenset()


def _bindings(tree: ast.Module) -> Iterator[str]:
    """The name at every binding site in ``tree`` (assignments, defs, classes, imports, params, targets)."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            yield node.id
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield node.name
        elif isinstance(node, ast.arg):
            yield node.arg
        elif isinstance(node, ast.alias):
            if node.asname:
                yield node.asname
            elif node.name == "*":
                yield from _SPECIAL_BUILTINS
            else:
                yield node.name.split(".")[0]
        elif isinstance(node, ast.ExceptHandler) and node.name:
            yield node.name
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            yield node.name
        elif isinstance(node, ast.MatchMapping) and node.rest:
            yield node.rest
        elif _TYPE_PARAM_NODES and isinstance(node, _TYPE_PARAM_NODES):
            yield node.name


def _bound_names(tree: ast.Module) -> frozenset[str]:
    """Every identifier bound anywhere in ``tree``."""
    return frozenset(_bindings(tree))


def _binding_sites(tree: ast.Module) -> Counter[str]:
    """How many places in ``tree`` bind or delete each name."""
    sites = Counter(_bindings(tree))
    sites.update(n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Del))
    return sites


def _numpy_aliases(tree: ast.Module) -> frozenset[str]:
    """Return NumPy module aliases that are not rebound or mutated."""
    aliases: set[str] = set()

    # Identify aliases introduced by importing NumPy.
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "numpy":
                    aliases.add(alias.asname or "numpy")

    unsafe_aliases: set[str] = set()

    for node in ast.walk(tree):
        # Ordinary assignments and deletions.
        if isinstance(node, ast.Name) and node.id in aliases:
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                unsafe_aliases.add(node.id)

        # Attribute mutation, e.g. np.clip = custom_function.
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id in aliases and isinstance(
                node.ctx, (ast.Store, ast.Del)
            ):
                unsafe_aliases.add(node.value.id)

        # Import rebinding, e.g. import mymod as np.
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound_name = alias.asname or alias.name.split(".")[0]
                if bound_name in aliases and alias.name != "numpy":
                    unsafe_aliases.add(bound_name)

        # From-import rebinding, e.g. from mymod import thing as np.
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    continue

                bound_name = alias.asname or alias.name
                if bound_name in aliases:
                    unsafe_aliases.add(bound_name)

        # Exception-handler rebinding, e.g. except Exception as np.
        if isinstance(node, ast.ExceptHandler) and node.name in aliases:
            unsafe_aliases.add(node.name)

        # Function/class definitions that shadow an alias.
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name in aliases:
                unsafe_aliases.add(node.name)

        # Parameters that shadow an alias.
        if isinstance(node, ast.arg) and node.arg in aliases:
            unsafe_aliases.add(node.arg)

        # Structural pattern matching bindings.
        if isinstance(node, (ast.MatchAs, ast.MatchStar)):
            if node.name in aliases:
                unsafe_aliases.add(node.name)

        if isinstance(node, ast.MatchMapping) and node.rest in aliases:
            unsafe_aliases.add(node.rest)

        if _TYPE_PARAM_NODES and isinstance(node, _TYPE_PARAM_NODES):
            if node.name in aliases:
                unsafe_aliases.add(node.name)

    return frozenset(aliases - unsafe_aliases)


def _shadowed_exit_names(tree: ast.Module) -> frozenset[str]:
    """Exit/module names in ``{"exit", "quit", "sys", "os"}`` that may be shadowed or mutated.

    Real imports (``import sys``, ``import os``, ``import os.path``, ``import sys as sys``,
    ``import os as os``, ``from sys import exit``) do not shadow the target. Any other
    binding, ``import *``, attribute mutation on ``.exit``/``.quit``/``._exit``, any
    ``__dict__``/``__setattr__``/``__delattr__``/``__class__``/``__call__`` access, any
    string constant whose last dotted part names one of those attributes, any bare
    ``sys``/``os`` reference, or ``exit``/``quit`` used other than as the callee marks
    the target shadowed so calls are treated as possible (not guaranteed) exits.
    """
    shadowed: set[str] = set()
    attr_bases: set[int] = set()
    call_funcs: set[int] = set()
    has_from_sys_exit = False

    def _mark_attr(attr: str) -> None:
        if attr in _EXIT_META_ATTRS:
            shadowed.update(_EXIT_TARGETS)
        elif attr == "exit":
            shadowed.update(("sys", "exit"))
        elif attr == "quit":
            shadowed.add("quit")
        elif attr == "_exit":
            shadowed.add("os")

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            call_funcs.add(id(node.func))
        elif isinstance(node, ast.Attribute):
            attr_bases.add(id(node.value))
            if node.attr in _EXIT_META_ATTRS or isinstance(node.ctx, (ast.Store, ast.Del)):
                _mark_attr(node.attr)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            parts = node.value.strip().split(".")
            if all(part.isidentifier() for part in parts):
                _mark_attr(parts[-1])
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Store) and node.id in _EXIT_TARGETS:
                shadowed.add(node.id)
            elif isinstance(node.ctx, ast.Load):
                if node.id in ("sys", "os") and id(node) not in attr_bases:
                    shadowed.add(node.id)
                elif node.id in ("exit", "quit") and id(node) not in call_funcs:
                    shadowed.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name in _EXIT_TARGETS:
                shadowed.add(node.name)
        elif isinstance(node, ast.arg):
            if node.arg in _EXIT_TARGETS:
                shadowed.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name in _EXIT_TARGETS:
            shadowed.add(node.name)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name in _EXIT_TARGETS:
            shadowed.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest in _EXIT_TARGETS:
            shadowed.add(node.rest)
        elif _TYPE_PARAM_NODES and isinstance(node, _TYPE_PARAM_NODES) and node.name in _EXIT_TARGETS:
            shadowed.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname is None:
                    top = alias.name.split(".")[0]
                    if top in ("exit", "quit"):
                        shadowed.add(top)
                elif alias.asname in _EXIT_TARGETS:
                    if not (alias.asname in ("sys", "os") and alias.name == alias.asname):
                        shadowed.add(alias.asname)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    shadowed.update(_EXIT_TARGETS)
                    continue
                bound = alias.asname or alias.name
                if bound not in _EXIT_TARGETS:
                    continue
                if bound == "exit" and node.level == 0 and node.module == "sys" and alias.name == "exit":
                    has_from_sys_exit = True
                    continue
                shadowed.add(bound)
    if "sys" in shadowed and has_from_sys_exit:
        shadowed.add("exit")
    return frozenset(shadowed)


def _resolve(
    node: ast.AST,
    symbols: dict[str, Any],
    alloc: Callable[[], int] | None = None,
    built: dict[int, Any] | None = None,
    mutated: set[int] | None = None,
    bound: frozenset[str] = frozenset(),
) -> Any:
    """Resolve a node to a Python value, UNRESOLVED, or containers thereof."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        val = _resolve(node.operand, symbols, alloc, built, mutated, bound)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return -val if isinstance(node.op, ast.USub) else val
        return UNRESOLVED
    if isinstance(node, ast.Name):
        return symbols.get(node.id, UNRESOLVED)
    if isinstance(node, ast.NamedExpr):
        return _resolve(node.target, symbols, alloc, built, mutated, bound)
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
    ):
        left = _resolve(node.left, symbols, alloc, built, mutated, bound)
        right = _resolve(node.right, symbols, alloc, built, mutated, bound)
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (left, right)):
            try:
                if isinstance(node.op, ast.Add):
                    return left + right
                if isinstance(node.op, ast.Sub):
                    return left - right
                if isinstance(node.op, ast.Mult):
                    return left * right
                if isinstance(node.op, ast.Div):
                    return left / right
                return left**right
            except (ZeroDivisionError, OverflowError):
                return UNRESOLVED
        return UNRESOLVED
    if isinstance(node, ast.Subscript):
        # Still fully static: a dict or list literal reached through a name and
        # indexed by a constant (including negative indices or constant slices).
        base = _resolve(node.value, symbols, alloc, built, mutated, bound)
        if isinstance(node.slice, ast.Slice) and isinstance(base, (list, tuple)):
            bounds: list[int | None] = []
            for bound_node in (node.slice.lower, node.slice.upper, node.slice.step):
                if bound_node is None:
                    bounds.append(None)
                else:
                    val = _resolve(bound_node, symbols, alloc, built, mutated, bound)
                    if val is None:
                        bounds.append(None)
                    elif isinstance(val, int) and not isinstance(val, bool):
                        bounds.append(val)
                    else:
                        return UNRESOLVED
            if bounds[2] == 0:
                return UNRESOLVED
            sliced = base[slice(*bounds)]
            if isinstance(base, list):
                return _TrackedList(sliced, _new_ids(alloc)) if alloc else list(sliced)
            return tuple(sliced)
        key = _resolve(node.slice, symbols, alloc, built, mutated, bound)
        if isinstance(base, dict) and isinstance(key, (str, int, float)) and key in base:
            return base[key]
        if (
            isinstance(base, (list, tuple))
            and isinstance(key, int)
            and not isinstance(key, bool)
            and -len(base) <= key < len(base)
        ):
            return base[key]
        return UNRESOLVED
    if isinstance(node, (ast.List, ast.Tuple)):
        items: list[Any] = []
        for el in node.elts:
            if isinstance(el, ast.Starred):
                seq = _resolve(el.value, symbols, alloc, built, mutated, bound)
                if not isinstance(seq, (list, tuple)):
                    return UNRESOLVED
                items.extend(seq)
            else:
                items.append(_resolve(el, symbols, alloc, built, mutated, bound))
        if isinstance(node, ast.Tuple):
            return tuple(items)
        return _TrackedList(items, _new_ids(alloc)) if alloc else items
    if isinstance(node, ast.Dict):
        out: dict[Any, Any] = {}
        for k, v in zip(node.keys, node.values):
            if k is None:
                # **mapping: merged in order, so it can override an earlier key.
                mapping = _resolve(v, symbols, alloc, built, mutated, bound)
                if not isinstance(mapping, dict):
                    return UNRESOLVED
                out.update(mapping)
                continue
            key = _resolve(k, symbols, alloc, built, mutated, bound)
            if key == UNRESOLVED or not isinstance(key, (str, int, float, bool, type(None))):
                return UNRESOLVED  # an unknown key could override any of the others
            out[key] = _resolve(v, symbols, alloc, built, mutated, bound)
        return _TrackedDict(out, _new_ids(alloc)) if alloc else out
    if isinstance(node, ast.Call):
        if built is not None and id(node) in built:
            cached = built[id(node)]
            return _replace_mutated(cached, mutated, {}) if mutated else cached
        # Shallow-copy container idioms keep shared references to nested mutable elements
        # while giving the new outer container its own fresh identity.
        if (isinstance(node.func, ast.Attribute) and node.func.attr == "copy"
                and not node.args and not node.keywords):
            recv = _resolve(node.func.value, symbols, alloc, built, mutated, bound)
            if isinstance(recv, list):
                return _TrackedList(recv, _new_ids(alloc)) if alloc else list(recv)
            if isinstance(recv, dict):
                return _TrackedDict(recv, _new_ids(alloc)) if alloc else dict(recv)
        if (isinstance(node.func, ast.Name) and node.func.id in _COPY_BUILTINS
                and node.func.id not in bound and len(node.args) == 1 and not node.keywords):
            if not isinstance(node.args[0], ast.Starred):
                arg_val = _resolve(node.args[0], symbols, alloc, built, mutated, bound)
                if node.func.id == "list" and isinstance(arg_val, (list, tuple)):
                    return _TrackedList(arg_val, _new_ids(alloc)) if alloc else list(arg_val)
                if node.func.id == "tuple" and isinstance(arg_val, (list, tuple)):
                    return tuple(arg_val)
                if node.func.id == "dict" and isinstance(arg_val, dict):
                    return _TrackedDict(arg_val, _new_ids(alloc)) if alloc else dict(arg_val)
        return _build(node, symbols, alloc, built, mutated, bound)
    return UNRESOLVED


def _call_name(call: ast.Call) -> str:
    func = call.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return ""


def _main_guard_constant(node: ast.AST) -> ast.Constant | None:
    """Return the ``'__main__'`` constant in ``__name__ == '__main__'`` / ``!=``, else None."""
    if (isinstance(node, ast.Compare) and len(node.ops) == 1
            and isinstance(node.ops[0], (ast.Eq, ast.NotEq))
            and isinstance(node.left, ast.Name) and node.left.id == "__name__"
            and isinstance(node.comparators[0], ast.Constant)
            and node.comparators[0].value == "__main__"):
        return node.comparators[0]
    return None


def _safe_plain_dict_owners(tree: ast.Module) -> set[str]:
    """Return variable names strictly bound to ``<name> = C(...)`` for a plain local class ``C``."""
    binding_counts: dict[str, int] = {}

    def record_binding(name: str | None) -> None:
        if name:
            binding_counts[name] = binding_counts.get(name, 0) + 1

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            record_binding(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            record_binding(node.name)
        elif isinstance(node, ast.arg):
            record_binding(node.arg)
        elif isinstance(node, ast.alias):
            if node.name != "*":
                record_binding(node.asname or node.name.split(".", 1)[0])
        elif isinstance(node, ast.ExceptHandler):
            record_binding(node.name)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)):
            record_binding(node.name)
        elif isinstance(node, ast.MatchMapping):
            record_binding(node.rest)

    plain_classes: set[str] = set()
    for stmt in tree.body:
        if (isinstance(stmt, ast.ClassDef)
                and binding_counts.get(stmt.name) == 1
                and not stmt.decorator_list
                and not stmt.bases
                and not stmt.keywords):
            has_new = any(
                isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == "__new__"
                for item in stmt.body
            )
            mentions_dict = any(
                (isinstance(sub, ast.Attribute) and sub.attr == "__dict__")
                or (isinstance(sub, ast.Constant) and sub.value == "__dict__")
                for item in stmt.body
                for sub in ast.walk(item)
            )
            if not has_new and not mentions_dict:
                plain_classes.add(stmt.name)

    safe_owners: set[str] = set()
    for stmt in tree.body:
        if (isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and binding_counts.get(stmt.targets[0].id) == 1
                and isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Name)
                and stmt.value.func.id in plain_classes):
            safe_owners.add(stmt.targets[0].id)
    return safe_owners


def _has_dynamic_escape(tree: ast.Module) -> bool:
    """True when the script mentions dynamic execution or namespace/frame access anywhere.

    This is a best-effort denylist, not a sandbox: a script can still reach module
    state through a route that is not listed here. When a script mentions any listed
    name, every checked parameter is reported UNRESOLVED rather than matched.
    """
    dynamic_attribute_accessors = {"getattr", "setattr", "delattr"}
    direct_accessor_calls = {
        id(node.func) for node in ast.walk(tree)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in dynamic_attribute_accessors)
    }
    rebinds_name = any(
        isinstance(node, ast.Name) and node.id == "__name__"
        and isinstance(node.ctx, (ast.Store, ast.Del))
        for node in ast.walk(tree)
    )
    main_guard_consts = set() if rebinds_name else {
        id(const) for node in ast.walk(tree)
        if (const := _main_guard_constant(node)) is not None
    }
    safe_dict_owners = _safe_plain_dict_owners(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and (
            node.id in _DYNAMIC_ESCAPE_NAMES or node.id == "compile"
        ):
            return True
        if isinstance(node, ast.Attribute):
            if node.attr in _DYNAMIC_ESCAPE_NAMES:
                return True
            if node.attr == "compile" and (
                isinstance(node.value, ast.Name) and node.value.id == "builtins"
            ):
                return True
            if node.attr == "__dict__" and not (
                isinstance(node.value, ast.Name) and node.value.id in safe_dict_owners
            ):
                return True
        if isinstance(node, ast.keyword) and node.arg in _DYNAMIC_ESCAPE_NAMES:
            return True
        # An accessor referenced outside a direct call can be saved as an alias.
        if (isinstance(node, ast.Name) and node.id in dynamic_attribute_accessors
                and id(node) not in direct_accessor_calls):
            return True
        # getattr/setattr/delattr need a constant attribute name; __dict__ is always an escape.
        if isinstance(node, ast.Call) and _call_name(node) in dynamic_attribute_accessors:
            if (len(node.args) < 2 or not isinstance(node.args[1], ast.Constant)
                    or not isinstance(node.args[1].value, str)):
                return True
            if node.args[1].value == "__dict__":
                return True
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".", 1)[0] in _UNSAFE_SERIALIZATION_MODULES:
                    return True
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".", 1)[0] in _UNSAFE_SERIALIZATION_MODULES:
                return True
            if any(part in _DYNAMIC_ESCAPE_NAMES for part in node.module.split(".")):
                return True
        if isinstance(node, ast.alias):
            if any(part in _DYNAMIC_ESCAPE_NAMES for part in node.name.split(".")):
                return True
            if node.asname in _DYNAMIC_ESCAPE_NAMES:
                return True
            if node.name.rsplit(".", 1)[-1] in dynamic_attribute_accessors:
                return True
        if (isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes))
                and id(node) not in main_guard_consts):
            text = (
                node.value.decode("latin-1")
                if isinstance(node.value, bytes)
                else node.value
            )
            if any(tok in _DYNAMIC_ESCAPE_UNAMBIGUOUS for tok in _IDENT_RE.findall(text)):
                return True
            stripped = text.strip()
            parts = stripped.split(".")
            if all(part.isidentifier() for part in parts) and parts[-1] in _DYNAMIC_ESCAPE_NAMES:
                return True
    return False


def _arguments(
    call: ast.Call,
    symbols: dict[str, Any],
    names: tuple[str, ...],
    alloc: Callable[[], int] | None = None,
    built: dict[int, Any] | None = None,
    mutated: set[int] | None = None,
    bound: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """The call's arguments, resolved and bound to the callee's leading parameter ``names``.

    Keyword arguments are kept under their own names. An argument the call does
    not pass is absent, or UNRESOLVED when a ``*`` or ``**`` expansion that cannot
    be resolved might be passing it.
    """
    out: dict[str, Any] = {}
    opaque = False
    for i, arg in enumerate(call.args):
        if isinstance(arg, ast.Starred):
            opaque = True
            break
        if i < len(names):
            out[names[i]] = _resolve(arg, symbols, alloc, built, mutated, bound)
    for keyword in call.keywords:
        if keyword.arg is not None:
            out[keyword.arg] = _resolve(keyword.value, symbols, alloc, built, mutated, bound)
            continue
        mapping = _resolve(keyword.value, symbols, alloc, built, mutated, bound)
        if isinstance(mapping, dict):
            out.update({k: v for k, v in mapping.items() if isinstance(k, str)})
        else:
            opaque = True
    if opaque:
        for name in names:
            out.setdefault(name, UNRESOLVED)
    return out


def _build(
    call: ast.Call,
    symbols: dict[str, Any],
    alloc: Callable[[], int] | None = None,
    built: dict[int, Any] | None = None,
    mutated: set[int] | None = None,
    bound: frozenset[str] = frozenset(),
) -> Any:
    """What a call returns, as far as the check follows it."""
    name = _call_name(call)
    if name not in _BUILDERS:
        return UNRESOLVED
    if name == "ImageData":
        # Followed when built as ImageData(**kwargs_data) from data_configure_simple.
        # **kwargs_data unpacks at call time, so snapshot its config into a fresh _Built:
        # top-level edits to kwargs_data (e.g. kwargs_data["image_data"] = image) do not
        # alter an already-constructed ImageData, while writes reaching inside shared
        # array values of kwargs_data (tracked via value_ids) still invalidate it.
        expansions = [k.value for k in call.keywords if k.arg is None]
        config = (
            _resolve(expansions[0], symbols, alloc, built, mutated, bound)
            if len(expansions) == 1 and not call.args
            else UNRESOLVED
        )
        is_config = isinstance(config, _Built) and config.kind == "data_configure_simple"
        snapshot = (
            _Built(config.kind, dict(config.fields), _new_ids(alloc), config.value_ids)
            if is_config
            else UNRESOLVED
        )
        return _Built("ImageData", {"config": snapshot}, _new_ids(alloc))
    args = _arguments(call, symbols, _PARAMETERS[name], alloc, built, mutated, bound)
    if name == "data_configure_simple":
        for camel, snake in _GRID_ALIASES:
            if snake in args:
                args[camel] = args.pop(snake)
        # numPix and deltaPix are required; exposure_time and background_rms default to None.
        return _Built(
            name,
            {k: args.get(k, _MISSING if k in ("numPix", "deltaPix") else None) for k in _PARAMETERS[name]},
            _new_ids(alloc),
            _new_ids(alloc),
        )
    if name == "PSF":
        return _Built(
            "PSF",
            {"psf_type": args.get("psf_type", _PSF_DEFAULT_TYPE),
             "fwhm": args.get("fwhm"), "pixel_size": args.get("pixel_size")},
            _new_ids(alloc),
        )
    if name == "ImageModel":
        return _Built(
            "ImageModel",
            {"data": args.get("data_class"), "psf": args.get("psf_class"),
             "lens": args.get("lens_model_class"), "source": args.get("source_model_class")},
            _new_ids(alloc),
        )
    # LensModel/LightModel read the model-name list at construction time, so snapshot it.
    models = args.get(_PARAMETERS[name][0], _MISSING)
    if isinstance(models, list):
        models = _TrackedList(models, _new_ids(alloc)) if alloc else list(models)
    return _Built(name, {"models": models}, _new_ids(alloc))


def _truth(node: ast.AST, symbols: dict[str, Any], bound: frozenset[str] = frozenset()) -> bool | None:
    """The condition's value when it is known statically, else None."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        value = _truth(node.operand, symbols, bound)
        return None if value is None else not value
    if isinstance(node, ast.BoolOp):
        values = [_truth(v, symbols, bound) for v in node.values]
        decisive = isinstance(node.op, ast.Or)  # True decides an `or`, False an `and`
        if decisive in values:
            return decisive
        return (not decisive) if all(v is not None for v in values) else None
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        left, right = node.left, node.comparators[0]
        if (isinstance(left, ast.Name) and left.id == "__name__"
                and isinstance(right, ast.Constant) and right.value == "__main__"
                and isinstance(node.ops[0], (ast.Eq, ast.NotEq))):
            # The check is about the script run directly.
            return isinstance(node.ops[0], ast.Eq)
        a, b = _resolve(left, symbols, bound=bound), _resolve(right, symbols, bound=bound)
        scalars = (str, int, float, bool, type(None))
        if a == UNRESOLVED or b == UNRESOLVED or not (isinstance(a, scalars) and isinstance(b, scalars)):
            return None
        op = node.ops[0]
        try:
            if isinstance(op, ast.Eq):
                return a == b
            if isinstance(op, ast.NotEq):
                return a != b
            if isinstance(op, (ast.Is, ast.IsNot)):
                # Identity is only certain against None/True/False: two equal
                # literals (1000 is 1000) may or may not be the same object.
                if not any(v is None or isinstance(v, bool) for v in (a, b)):
                    return None
                return (a is b) if isinstance(op, ast.Is) else (a is not b)
            if isinstance(op, ast.Lt):
                return a < b
            if isinstance(op, ast.LtE):
                return a <= b
            if isinstance(op, ast.Gt):
                return a > b
            if isinstance(op, ast.GtE):
                return a >= b
        except TypeError:
            return None
        return None
    value = _resolve(node, symbols, bound=bound)
    if value == UNRESOLVED or isinstance(value, _Built):
        return None
    return bool(value)


def _pattern_names(pattern: ast.AST) -> list[str]:
    """Every variable name captured by a ``match``/``case`` pattern."""
    names: list[str] = []
    for node in ast.walk(pattern):
        if isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            names.append(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            names.append(node.rest)
    return names


def _direct_local_bindings(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """Names bound locally in ``fn`` itself (params, assignments, defs, imports, targets)."""
    a = fn.args
    names = {
        p.arg
        for p in (
            *a.posonlyargs, *a.args, *a.kwonlyargs,
            *([a.vararg] if a.vararg else ()),
            *([a.kwarg] if a.kwarg else ()),
        )
    }
    declared_external: set[str] = set()
    stack: list[ast.AST] = list(fn.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            continue
        if isinstance(node, ast.Lambda):
            continue
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            # Comprehension loop targets stay local to the comprehension, while walrus
            # targets bind in the enclosing function scope.
            for sub in ast.walk(node):
                if isinstance(sub, ast.NamedExpr):
                    names.add(sub.target.id)
            continue
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            declared_external.update(node.names)
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, ast.alias):
            names.add(node.asname or node.name.split(".")[0])
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            names.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            names.add(node.rest)
        stack.extend(ast.iter_child_nodes(node))
    return names - declared_external


def _runs_later(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """True for an ``async def`` or a generator function, whose body does not run at the call.

    A ``yield`` anywhere in the function's own scope makes it a generator, even one that can
    never run. The body of a nested def, lambda or class is another scope, but its decorators,
    defaults, annotations and bases are evaluated in this one.
    """
    if isinstance(fn, ast.AsyncFunctionDef):
        return True
    todo: list[ast.AST] = list(fn.body)
    while todo:
        node = todo.pop()
        if isinstance(node, (ast.Yield, ast.YieldFrom)):
            return True
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            todo.extend(getattr(node, "decorator_list", ()))
            a = node.args
            todo.extend(d for d in (*a.defaults, *a.kw_defaults) if d is not None)
            params = (*a.posonlyargs, *a.args, *a.kwonlyargs, *(p for p in (a.vararg, a.kwarg) if p))
            todo.extend(p.annotation for p in params if p.annotation is not None)
            if getattr(node, "returns", None) is not None:
                todo.append(node.returns)
        elif isinstance(node, ast.ClassDef):
            todo.extend((*node.decorator_list, *node.bases, *(kw.value for kw in node.keywords)))
        else:
            todo.extend(ast.iter_child_nodes(node))
    return False


def _direct_nonlocals(stmts: list[ast.stmt]) -> set[str]:
    """Return names declared ``nonlocal`` directly in ``stmts`` (not nested defs/classes)."""
    names: set[str] = set()
    stack: list[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, ast.Nonlocal):
            names.update(node.names)
        else:
            stack.extend(ast.iter_child_nodes(node))
    return names


def _reachable_shared_writes(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
) -> tuple[set[str], set[tuple[str, int]], set[str], set[int]]:
    """Return ``(globals, nonlocals, free_reads, reached_fn_ids)`` reachable from ``fn``."""
    g_names: set[str] = set()
    nl_names: set[tuple[str, int]] = set()
    free_reads: set[str] = set()
    seen: set[int] = {id(fn)}
    todo: list[ast.FunctionDef | ast.AsyncFunctionDef] = [fn]
    while todo:
        cur = todo.pop()
        cur_locals = _direct_local_bindings(cur)
        for node in ast.walk(cur):
            if isinstance(node, ast.Global):
                g_names.update(node.names)
            elif isinstance(node, ast.Nonlocal):
                nl_names.update((name, id(cur)) for name in node.names)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                if node.id not in cur_locals:
                    free_reads.add(node.id)
                callee = functions.get(node.id)
                if callee is not None and id(callee) not in seen:
                    seen.add(id(callee))
                    todo.append(callee)
    return g_names, nl_names, free_reads, seen


def _propagated_nonlocals(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
) -> set[tuple[str, int]]:
    """``(name, id(declaring_scope))`` pairs declared ``nonlocal`` in ``fn`` or nested defs resolving outside ``fn``."""
    direct: set[tuple[str, int]] = set()
    nested: set[tuple[str, int]] = set()
    stack: list[ast.AST] = list(fn.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            nested.update(_propagated_nonlocals(node))
        elif isinstance(node, ast.ClassDef):
            continue
        elif isinstance(node, ast.Nonlocal):
            direct.update((name, id(fn)) for name in node.names)
        else:
            stack.extend(ast.iter_child_nodes(node))
    local_names = _direct_local_bindings(fn)
    return direct | {(name, decl_id) for name, decl_id in nested if name not in local_names}


def _is_modeled_loop_iter_call(call: ast.Call, bound_names: frozenset[str]) -> bool:
    """True for plain ``iter``/``reversed``/``enumerate``/``zip`` calls in a loop header."""
    if not isinstance(call.func, ast.Name) or call.func.id in bound_names:
        return False
    if any(isinstance(arg, ast.Starred) for arg in call.args):
        return False
    name = call.func.id
    if name in ("iter", "reversed"):
        return len(call.args) == 1 and not call.keywords
    if name == "enumerate":
        return 1 <= len(call.args) <= 2 and all(kw.arg == "start" for kw in call.keywords)
    if name == "zip":
        return len(call.args) >= 1 and all(kw.arg == "strict" for kw in call.keywords)
    return False


def _target_names(target: ast.AST) -> list[str]:
    """Plain variable names bound by an assignment or loop target (excluding subscript/attribute bases)."""
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, ast.Starred):
        return _target_names(target.value)
    if isinstance(target, (ast.Tuple, ast.List)):
        out: list[str] = []
        for el in target.elts:
            out.extend(_target_names(el))
        return out
    return []


def _snapshot(state: _State, names: tuple[str, ...]) -> tuple[Any, ...]:
    """What each name holds: its value, and the tracked objects it may alias or share values with."""
    return tuple(
        (
            state.symbols.get(n, _ABSENT),
            frozenset(state.aliases.get(n, ())),
            frozenset(state.value_aliases.get(n, ())),
        )
        for n in names
    )


def _same_snapshot(a: tuple[Any, ...], b: tuple[Any, ...]) -> bool:
    return len(a) == len(b) and all(x[0] is y[0] and x[1] == y[1] and x[2] == y[2] for x, y in zip(a, b))


class _State:
    """The names bound on one control-flow path, and what that path built and rendered."""

    def __init__(self, symbols: dict[str, Any] | None = None,
                 found: dict[str, Any] | None = None,
                 mutated: set[int] | None = None,
                 aliases: dict[str, set[int]] | None = None,
                 value_aliases: dict[str, set[int]] | None = None) -> None:
        self.symbols: dict[str, Any] = dict(symbols or {})
        self.found: dict[str, Any] = dict(found or {})
        self.mutated: set[int] = set(mutated or ())
        self.aliases: dict[str, set[int]] = {k: set(v) for k, v in (aliases or {}).items()}
        self.value_aliases: dict[str, set[int]] = {k: set(v) for k, v in (value_aliases or {}).items()}
        # For each escaped function walked on this path, the names it reads and what each held at
        # that time (see _snapshot): it is walked again only once one of them has changed
        # (see run_escaped).
        self.walked: dict[int, tuple[tuple[str, ...], tuple[Any, ...]]] = {}

    def copy(self) -> _State:
        out = _State(self.symbols, self.found, self.mutated, self.aliases, self.value_aliases)
        out.walked = dict(self.walked)
        return out

    def take(self, other: _State) -> None:
        self.symbols, self.found = other.symbols, other.found
        self.mutated, self.aliases = other.mutated, other.aliases
        self.value_aliases = other.value_aliases
        self.walked = other.walked


def _merge(paths: list[_State]) -> _State:
    """Join control-flow paths: anything that differs between them is UNRESOLVED."""
    merged = _State()
    for attr in ("symbols", "found"):
        tables = [getattr(p, attr) for p in paths]
        out = getattr(merged, attr)
        for key in {k for t in tables for k in t}:
            values = [t.get(key, _ABSENT) for t in tables]
            same = values[0] is not _ABSENT and all(v == values[0] for v in values[1:])
            out[key] = _merge_equal(values) if same else UNRESOLVED
    merged.mutated = set().union(*(p.mutated for p in paths))
    for key in {k for p in paths for k in (*p.symbols, *p.aliases)}:
        ids: set[int] = set()
        for p in paths:
            ids.update(p.aliases.get(key, ()))
            ids.update(_obj_ids(p.symbols.get(key)))
        cur_oids = _obj_ids(merged.symbols.get(key))
        if ids and (not cur_oids or not ids <= cur_oids):
            merged.aliases[key] = ids
    for key in {k for p in paths for k in (*p.symbols, *p.value_aliases)}:
        vids: set[int] = set()
        for p in paths:
            vids.update(p.value_aliases.get(key, ()))
            vids.update(_all_tracked_ids(p.symbols.get(key)))
        cur_vids = _all_tracked_ids(merged.symbols.get(key))
        if vids and (not cur_vids or not vids <= cur_vids):
            merged.value_aliases[key] = vids
    # An escaped function stays walked for the joined state only if it is still walked on every
    # path: its names hold now what they held at the walk, whichever branch was taken.
    for key, (names, _snap) in paths[0].walked.items():
        if all(
            key in p.walked
            and p.walked[key][0] == names
            and _same_snapshot(p.walked[key][1], _snapshot(p, names))
            for p in paths
        ):
            merged.walked[key] = (names, _snapshot(merged, names))
    return merged


def _merge_into(dst: _State, src: _State) -> None:
    """Fold ``src`` into ``dst`` in place (equivalent to ``dst = _merge([dst, src])``)."""
    kept_walked: list[tuple[int, tuple[str, ...]]] = []
    if dst.walked:
        for key, (names, d_snap) in dst.walked.items():
            s_entry = src.walked.get(key)
            if (
                s_entry is not None
                and s_entry[0] == names
                and _same_snapshot(d_snap, _snapshot(dst, names))
                and _same_snapshot(s_entry[1], _snapshot(src, names))
            ):
                kept_walked.append((key, names))

    for attr in ("symbols", "found"):
        d_tbl, s_tbl = getattr(dst, attr), getattr(src, attr)
        is_sym = attr == "symbols"
        for k in list(d_tbl):
            dv = d_tbl[k]
            if k not in s_tbl:
                if dv != UNRESOLVED:
                    if is_sym:
                        oids = _obj_ids(dv)
                        if oids:
                            dst.aliases.setdefault(k, set()).update(oids)
                        vids = _all_tracked_ids(dv)
                        if vids:
                            dst.value_aliases.setdefault(k, set()).update(vids)
                    d_tbl[k] = UNRESOLVED
                continue
            sv = s_tbl[k]
            if sv is dv:
                continue
            if dv == UNRESOLVED:
                if is_sym:
                    oids = _obj_ids(sv)
                    if oids:
                        dst.aliases.setdefault(k, set()).update(oids)
                    vids = _all_tracked_ids(sv)
                    if vids:
                        dst.value_aliases.setdefault(k, set()).update(vids)
            elif sv == UNRESOLVED or sv != dv:
                if is_sym:
                    oids = _obj_ids(dv) | _obj_ids(sv)
                    if oids:
                        dst.aliases.setdefault(k, set()).update(oids)
                    vids = _all_tracked_ids(dv) | _all_tracked_ids(sv)
                    if vids:
                        dst.value_aliases.setdefault(k, set()).update(vids)
                d_tbl[k] = UNRESOLVED
            else:
                d_tbl[k] = _merge_equal([dv, sv])
        for k, sv in s_tbl.items():
            if k not in d_tbl:
                d_tbl[k] = UNRESOLVED
                if is_sym:
                    oids = _obj_ids(sv)
                    if oids:
                        dst.aliases.setdefault(k, set()).update(oids)
                    vids = _all_tracked_ids(sv)
                    if vids:
                        dst.value_aliases.setdefault(k, set()).update(vids)

    if src.mutated:
        dst.mutated.update(src.mutated)
    for k, ids in src.aliases.items():
        if ids:
            merged_ids = ids | dst.aliases.get(k, set()) | _obj_ids(dst.symbols.get(k))
            cur_oids = _obj_ids(dst.symbols.get(k))
            if not cur_oids or not merged_ids <= cur_oids:
                dst.aliases[k] = merged_ids
    for k, vids in src.value_aliases.items():
        if vids:
            merged_vids = vids | dst.value_aliases.get(k, set()) | _all_tracked_ids(dst.symbols.get(k))
            cur_vids = _all_tracked_ids(dst.symbols.get(k))
            if not cur_vids or not merged_vids <= cur_vids:
                dst.value_aliases[k] = merged_vids
    if dst.walked:
        dst.walked = {key: (names, _snapshot(dst, names)) for key, names in kept_walked}


class _ExcScope:
    """Running exception-state accumulator for an active ``try`` or ``with`` body.

    ``full`` merges ``before`` and every intermediate state reached inside the body
    (used by ``except`` handlers, propagating-exception ``finally`` paths, and
    raising ``with`` bodies).

    When ``track_conflicts`` is True (non-raising ``with`` bodies), ``seen_symbols``
    and ``seen_found`` record the first non-absent value observed for each key while
    ``conflicted_symbols`` and ``conflicted_found`` record any key that took a second
    distinct value, was deleted, or was mutated in place — so a name absent before the
    ``with`` may pass with a single definition inside it, while any rebinding cycle,
    mutation, or bad-then-good render becomes UNRESOLVED.
    """

    def __init__(
        self,
        before: _State,
        depth: int,
        isolated_depth: int,
        *,
        track_conflicts: bool = False,
    ) -> None:
        self.depth = depth
        self.isolated_depth = isolated_depth
        self.before = before
        self.full: _State = before.copy()
        self.track_conflicts = track_conflicts
        self.seen_symbols: dict[str, Any] = dict(before.symbols) if track_conflicts else {}
        self.seen_found: dict[str, Any] = dict(before.found) if track_conflicts else {}
        self.conflicted_symbols: set[str] = set()
        self.conflicted_found: set[str] = set()
        self.aliases: dict[str, set[int]] = (
            {k: set(v) for k, v in before.aliases.items()} if track_conflicts else {}
        )
        self.value_aliases: dict[str, set[int]] = (
            {k: set(v) for k, v in before.value_aliases.items()} if track_conflicts else {}
        )
        self.mutated: set[int] = set(before.mutated) if track_conflicts else set()


def _finalbody_can_swallow(stmts: list[ast.stmt]) -> bool:
    """True when ``finalbody`` has abrupt control flow that can swallow a propagating exception."""
    stack: list[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, (ast.Return, ast.Break, ast.Continue)):
            return True
        if isinstance(node, ast.Call) and _exit_kind(node) is not None:
            return True
        stack.extend(ast.iter_child_nodes(node))
    return False


def _own_names(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[set[str], set[str]]:
    """The names bound in the function's own scope, and those it declares global or nonlocal.

    Nested functions, lambdas, classes and comprehensions are other scopes: only the names they
    bind in this one (a nested def's own name) count.
    """
    a = fn.args
    own = {p.arg for p in (*a.posonlyargs, *a.args, *a.kwonlyargs)}
    own.update(x.arg for x in (a.vararg, a.kwarg) if x is not None)
    declared: set[str] = set()
    todo: list[ast.AST] = list(fn.body)
    scopes = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    inner = (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
    while todo:
        node = todo.pop()
        if isinstance(node, scopes):
            own.add(node.name)
            continue
        if isinstance(node, inner):
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            own.add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            own.update((al.asname or al.name.split(".")[0]) for al in node.names if al.name != "*")
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            own.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            own.add(node.rest)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            declared.update(node.names)
        todo.extend(ast.iter_child_nodes(node))
    return own - declared, declared


class _Walker:
    """Follows the script statement by statement, the way it runs.

    ``block`` and ``statement`` return True when control cannot fall through: after a
    return, raise, break or continue, or a call that never returns. A return keeps
    its path's state for the function's caller, a break for the loop's exit (skipping
    ``else``), a continue for the next iteration, and sys.exit()/os._exit() for the
    end of the program. A raise drops its path: a script that raises renders nothing.
    """

    def __init__(
        self,
        bound_names: frozenset[str] = frozenset(),
        shadowed_exits: frozenset[str] = frozenset(),
        numpy_aliases: frozenset[str] = frozenset(),
        binding_sites: Counter[str] | None = None,
    ) -> None:
        self.bound_names = bound_names
        self.binding_sites = binding_sites or Counter()
        self.shadowed_exits = shadowed_exits
        self.numpy_aliases = numpy_aliases
        self.functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
        self._shadowed_builders: set[str] = set()
        self.active: list[str] = []
        self.returns: list[list[_State]] = []  # one list per running function
        self.loop_breaks: list[list[_State]] = []  # break exits per running loop
        self.loop_continues: list[list[_State]] = []  # continue edges per running loop
        self.program_exits: list[_State] = []  # sys.exit/exit/quit (run enclosing finally)
        self.hard_exits: list[_State] = []  # os._exit (skips enclosing finally)
        self.maybe_exited = False  # True once a shadowed possible exit has been recorded
        self._raises = 0  # raise statements walked so far; a with body that raises may be swallowed
        self._next_obj_id = 0
        self._lenstronomy_ids: set[int] = set()
        self._image_model_ids: set[int] = set()
        self._data_value_ids: set[int] = set()
        self._flat_dict_ids: set[int] = set()
        self._flat_list_ids: set[int] = set()
        self._comp_value_ids: dict[int, set[int]] = {}
        self._escaped: dict[int, ast.FunctionDef | ast.AsyncFunctionDef] = {}  # may run anywhere
        self._escaping = False
        self._escape_seen: set[int] = set()  # walked during the escape in progress
        self._lambdas: dict[int, ast.FunctionDef] = {}
        # Tracked objects each parameter default held when its def or lambda ran, by id(fn).
        self._default_ids: dict[int, dict[str, frozenset[int]]] = {}
        # Values of those defaults that are scalar or unknown when the def runs, by id(fn).
        self._default_values: dict[int, dict[str, Any]] = {}
        self._defs = 0  # function definitions seen, to refresh the cached reads
        self._reads: dict[int, tuple[int, frozenset[str]]] = {}
        self._safe_reads: dict[int, tuple[int, frozenset[str]]] = {}
        self._own_names_cache: dict[
            ast.FunctionDef | ast.AsyncFunctionDef,
            tuple[frozenset[str], frozenset[str]],
        ] = {}
        self._exc_scopes: list[_ExcScope] = []
        self._call_frames: list[tuple[frozenset[str], frozenset[str], frozenset[str], int]] = []
        self._isolated_scope_depth = 0
        self._walrus_iso_depth = 0
        self._global_writes: list[set[str]] = []
        self._nonlocal_writes: list[set[tuple[str, int]]] = []
        self._frame_defs: list[list[ast.FunctionDef | ast.AsyncFunctionDef]] = []

    def _alloc(self) -> int:
        self._next_obj_id += 1
        return self._next_obj_id

    def _own_names_cached(
        self, fn: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> tuple[frozenset[str], frozenset[str]]:
        cached = self._own_names_cache.get(fn)
        if cached is not None:
            return cached

        own, declared = _own_names(fn)
        cached = (frozenset(own), frozenset(declared))
        self._own_names_cache[fn] = cached
        return cached

    def _record_built(self, value: Any) -> None:
        if isinstance(value, _Built):
            if value.kind in _LENSTRONOMY_OBJECTS:
                self._lenstronomy_ids.update(value.obj_ids)
                if value.kind == "ImageModel":
                    self._image_model_ids.update(value.obj_ids)
            if value.value_ids:
                self._data_value_ids.update(value.value_ids)
            for v in value.fields.values():
                self._record_built(v)
        elif isinstance(value, _TrackedDict):
            if value.obj_ids and all(_is_scalar(k) and _is_scalar(v) for k, v in value.items()):
                self._flat_dict_ids.update(value.obj_ids)
            else:
                for v in value.values():
                    self._record_built(v)
        elif isinstance(value, _TrackedList):
            if value.obj_ids and all(_is_scalar(el) for el in value):
                self._flat_list_ids.update(value.obj_ids)
            else:
                for el in value:
                    self._record_built(el)
        elif isinstance(value, (list, tuple)):
            for el in value:
                self._record_built(el)
        elif isinstance(value, dict):
            for v in value.values():
                self._record_built(v)

    def _is_flat_container_expr(
        self,
        expr: ast.AST,
        state: _State,
        *,
        dicts_only: bool = False,
    ) -> bool:
        """True when ``expr`` can only evaluate to an unmodified container of immutable scalars."""
        val = _resolve(expr, state.symbols, bound=self.bound_names)
        if val != UNRESOLVED:
            if self._expr_value_aliases(expr, state):
                return False
            if isinstance(val, dict):
                return (
                    all(_is_scalar(k) and _is_scalar(v) for k, v in val.items())
                    and not (_obj_ids(val) & state.mutated)
                )
            if not dicts_only and isinstance(val, list):
                return (
                    all(_is_scalar(el) for el in val)
                    and not (_obj_ids(val) & state.mutated)
                )
            return False
        if self._expr_value_aliases(expr, state):
            return False
        aids = self._expr_aliases(expr, state)
        if not aids:
            return False
        flat = self._flat_dict_ids if dicts_only else (self._flat_dict_ids | self._flat_list_ids)
        return aids <= (flat - state.mutated)

    def _expr_tracked_ids(
        self,
        expr: ast.AST,
        state: _State,
        built: dict[int, Any] | None = None,
        *,
        include_self: bool = True,
    ) -> set[int]:
        """All tracked object ids reachable through the value of ``expr``."""
        if isinstance(expr, ast.Starred):
            expr = expr.value
        val = _resolve(expr, state.symbols, built=built, mutated=state.mutated, bound=self.bound_names)
        if val != UNRESOLVED:
            ids = _all_tracked_ids(val, include_self=include_self)
            ids.update(self._expr_value_aliases(expr, state))
            return ids
        ids = set(self._expr_value_aliases(expr, state))
        if include_self:
            ids.update(self._expr_aliases(expr, state))
        return ids

    def _mutable_target_ids(
        self,
        node: ast.AST,
        state: _State,
        built: dict[int, Any] | None = None,
    ) -> set[int]:
        """Object ids of the mutable container/object mutated when editing ``node``."""
        cur: ast.AST = node
        reached_inside = False
        while True:
            val = _resolve(cur, state.symbols, built=built, mutated=state.mutated, bound=self.bound_names)
            ids = set(_obj_ids(val))
            if isinstance(cur, ast.Name):
                ids.update(state.aliases.get(cur.id, ()))
            elif isinstance(cur, (ast.Call, ast.IfExp, ast.BoolOp, ast.NamedExpr)):
                ids.update(self._expr_aliases(cur, state))
            if reached_inside:
                if val != UNRESOLVED:
                    ids.update(_all_tracked_ids(val))
                if isinstance(cur, ast.Name):
                    ids.update(state.value_aliases.get(cur.id, ()))
                elif isinstance(
                    cur,
                    (
                        ast.Call, ast.Dict, ast.List, ast.Tuple, ast.Set, ast.IfExp, ast.BoolOp, ast.BinOp,
                        ast.NamedExpr, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp,
                    ),
                ):
                    ids.update(self._expr_value_aliases(cur, state))
            if ids:
                if reached_inside and _has_unresolved(val):
                    anc = cur
                    while isinstance(anc, (ast.Subscript, ast.Attribute)):
                        anc = anc.value
                        if isinstance(anc, ast.Name):
                            ids.update(state.value_aliases.get(anc.id, ()))
                        else:
                            ids.update(self._expr_value_aliases(anc, state))
                return ids
            if isinstance(cur, (ast.Subscript, ast.Attribute)):
                reached_inside = True
                cur = cur.value
                continue
            return set()

    def _expr_aliases(self, expr: ast.AST, state: _State) -> set[int]:
        """Tracked object ids aliased by ``expr`` when ``expr`` resolves to UNRESOLVED."""
        if isinstance(expr, ast.Name):
            return set(state.aliases.get(expr.id, ()))
        if isinstance(expr, ast.NamedExpr):
            return self._expr_aliases(expr.target, state) | self._expr_aliases(expr.value, state)
        if isinstance(expr, ast.IfExp):
            return (
                self._expr_tracked_ids(expr.body, state, include_self=True)
                | self._expr_tracked_ids(expr.orelse, state, include_self=True)
            )
        if isinstance(expr, ast.BoolOp):
            ids: set[int] = set()
            for v in expr.values:
                ids.update(self._expr_tracked_ids(v, state, include_self=True))
            return ids
        if isinstance(expr, ast.Subscript):
            base = _resolve(expr.value, state.symbols, bound=self.bound_names)
            if base != UNRESOLVED:
                return _all_tracked_ids(base) | self._expr_value_aliases(expr.value, state)
            vids = self._expr_value_aliases(expr.value, state)
            aids = self._expr_aliases(expr.value, state)
            if (not isinstance(expr.slice, ast.Slice) and not vids and aids
                    and aids <= ((self._flat_dict_ids | self._flat_list_ids) - state.mutated)):
                return set()
            return vids | aids
        if isinstance(expr, ast.Attribute) and expr.attr in _MUTABLE_ATTR_VIEWS:
            base = _resolve(expr.value, state.symbols, bound=self.bound_names)
            if base != UNRESOLVED:
                return set(_obj_ids(base)) if expr.attr == "__dict__" else _all_tracked_ids(base)
            return self._expr_aliases(expr.value, state)
        if isinstance(expr, ast.Call):
            if isinstance(expr.func, ast.Attribute) and expr.func.attr in ("get", "pop", "setdefault", "popitem"):
                recv = _resolve(expr.func.value, state.symbols, bound=self.bound_names)
                default_ids: set[int] = set()
                if (expr.func.attr in ("get", "pop", "setdefault")
                        and len(expr.args) >= 2 and not isinstance(expr.args[1], ast.Starred)):
                    default_ids = self._expr_tracked_ids(expr.args[1], state, include_self=True)
                if recv != UNRESOLVED:
                    recv_vids = self._expr_value_aliases(expr.func.value, state)
                    if (expr.func.attr == "get" and isinstance(recv, dict)
                            and expr.args and not isinstance(expr.args[0], ast.Starred)):
                        key = _resolve(expr.args[0], state.symbols, bound=self.bound_names)
                        if key != UNRESOLVED:
                            try:
                                present = key in recv
                            except TypeError:
                                present = False
                            if present:
                                return (
                                    recv_vids
                                    if recv[key] == UNRESOLVED
                                    else _all_tracked_ids(recv[key], include_self=True)
                                )
                            return default_ids
                    return _all_tracked_ids(recv) | recv_vids | default_ids
                vids = self._expr_value_aliases(expr.func.value, state)
                aids = self._expr_aliases(expr.func.value, state)
                if not vids and aids and aids <= (self._flat_dict_ids - state.mutated):
                    return default_ids
                return vids | aids | default_ids
            if (isinstance(expr.func, ast.Attribute) and expr.func.attr == "copy"
                    and not expr.args and not expr.keywords):
                inner_aliases = self._expr_aliases(expr.func.value, state)
                if (inner_aliases
                        and inner_aliases <= ((self._flat_dict_ids | self._flat_list_ids) - state.mutated)
                        and not self._expr_value_aliases(expr.func.value, state)):
                    return set()
                return inner_aliases
            if (isinstance(expr.func, ast.Name) and expr.func.id in _COPY_BUILTINS
                    and len(expr.args) == 1 and not isinstance(expr.args[0], ast.Starred)):
                inner_aliases = self._expr_aliases(expr.args[0], state)
                flat = self._flat_dict_ids if expr.func.id == "dict" else (self._flat_dict_ids | self._flat_list_ids)
                if (expr.func.id not in self.bound_names
                        and inner_aliases and inner_aliases <= (flat - state.mutated)
                        and not self._expr_value_aliases(expr.args[0], state)):
                    return set()
                return inner_aliases
        return set()

    def _expr_value_aliases(self, expr: ast.AST, state: _State) -> set[int]:
        """Tracked nested value ids preserved inside a container expression."""
        if isinstance(expr, ast.Name):
            return set(state.value_aliases.get(expr.id, ()))
        if isinstance(expr, ast.NamedExpr):
            return self._expr_value_aliases(expr.target, state) | self._expr_value_aliases(expr.value, state)
        if isinstance(expr, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            return set(self._comp_value_ids.get(id(expr), ()))
        if isinstance(expr, ast.IfExp):
            return (
                self._expr_tracked_ids(expr.body, state, include_self=False)
                | self._expr_tracked_ids(expr.orelse, state, include_self=False)
            )
        if isinstance(expr, ast.BoolOp):
            ids: set[int] = set()
            for v in expr.values:
                ids.update(self._expr_tracked_ids(v, state, include_self=False))
            return ids
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, _CONTAINER_BIN_OPS):
            return (
                self._expr_tracked_ids(expr.left, state, include_self=False)
                | self._expr_tracked_ids(expr.right, state, include_self=False)
            )
        if isinstance(expr, ast.Dict):
            ids = set()
            for k, v in zip(expr.keys, expr.values):
                if k is None:
                    vids = self._expr_tracked_ids(v, state, include_self=False)
                    ids.update(vids)
                    if _resolve(v, state.symbols, bound=self.bound_names) == UNRESOLVED:
                        aids = self._expr_aliases(v, state)
                        if not (not vids and aids and aids <= (self._flat_dict_ids - state.mutated)):
                            ids.update(aids)
                else:
                    ids.update(self._expr_tracked_ids(k, state, include_self=True))
                    ids.update(self._expr_tracked_ids(v, state, include_self=True))
            return ids
        if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
            ids = set()
            for el in expr.elts:
                if isinstance(el, ast.Starred):
                    vids = self._expr_tracked_ids(el.value, state, include_self=False)
                    ids.update(vids)
                    if _resolve(el.value, state.symbols, bound=self.bound_names) == UNRESOLVED:
                        aids = self._expr_aliases(el.value, state)
                        if not (not vids and aids and aids <= (self._flat_list_ids - state.mutated)):
                            ids.update(aids)
                else:
                    ids.update(self._expr_tracked_ids(el, state, include_self=True))
            return ids
        if isinstance(expr, ast.Call):
            if (isinstance(expr.func, ast.Attribute) and expr.func.attr == "copy"
                    and not expr.args and not expr.keywords):
                return self._expr_tracked_ids(expr.func.value, state, include_self=False)
            if (isinstance(expr.func, ast.Name) and expr.func.id in _COPY_BUILTINS
                    and len(expr.args) == 1 and not isinstance(expr.args[0], ast.Starred)):
                return self._expr_tracked_ids(expr.args[0], state, include_self=False)
        return set()

    def _dict_value_ids(self, dict_node: ast.AST, state: _State) -> set[int]:
        val = _resolve(dict_node, state.symbols, bound=self.bound_names)
        if isinstance(val, dict):
            return _all_tracked_ids(val) | self._expr_value_aliases(dict_node, state)
        if isinstance(val, _Built) and val.kind == "data_configure_simple":
            return set(val.value_ids)
        if isinstance(dict_node, ast.Name):
            vids = set(state.value_aliases.get(dict_node.id, ()))
            aids = set(state.aliases.get(dict_node.id, ()))
            if not vids and aids and aids <= (self._flat_dict_ids - state.mutated):
                return set()
            return vids | aids
        vids = self._expr_value_aliases(dict_node, state)
        aids = self._expr_aliases(dict_node, state)
        if not vids and aids and aids <= (self._flat_dict_ids - state.mutated):
            return set()
        return vids | aids

    def _iter_element_ids(self, iter_node: ast.AST, state: _State) -> set[int]:
        """Tracked mutable element ids yielded by iterating ``iter_node``."""
        if isinstance(iter_node, ast.Call):
            name = _call_name(iter_node)
            if name in _ITER_WRAPPERS and iter_node.args:
                return self._iter_element_ids(iter_node.args[0], state)
            if name == "enumerate" and iter_node.args:
                return self._iter_element_ids(iter_node.args[0], state)
            if name == "zip":
                ids: set[int] = set()
                for arg in iter_node.args:
                    ids.update(self._iter_element_ids(arg, state))
                return ids
            if name in ("values", "items") and isinstance(iter_node.func, ast.Attribute):
                return self._dict_value_ids(iter_node.func.value, state)
            if name == "keys" and isinstance(iter_node.func, ast.Attribute):
                recv_val = _resolve(iter_node.func.value, state.symbols, bound=self.bound_names)
                if recv_val == UNRESOLVED:
                    return self._dict_value_ids(iter_node.func.value, state)
                return set()
        val = _resolve(iter_node, state.symbols, bound=self.bound_names)
        if isinstance(val, dict) or (isinstance(val, _Built) and val.kind == "data_configure_simple"):
            return set()  # iterating a dict yields keys, not its mutable values
        ids = _all_tracked_ids(val) | self._expr_value_aliases(iter_node, state)
        if ids:
            return ids
        return self._expr_aliases(iter_node, state)

    def _assign_aliases(self, target: ast.AST, alias_ids: set[int], state: _State) -> None:
        if not alias_ids:
            return
        for name in _target_names(target):
            state.aliases[name] = set(alias_ids)

    def _bind_loop_target(self, target: ast.AST, iter_node: ast.AST, state: _State) -> None:
        self.bind(target, UNRESOLVED, state)
        paired = (isinstance(target, (ast.Tuple, ast.List))
                  and not any(isinstance(el, ast.Starred) for el in target.elts))
        if isinstance(iter_node, ast.Call):
            name = _call_name(iter_node)
            if name == "enumerate" and iter_node.args:
                elem_ids = self._iter_element_ids(iter_node.args[0], state)
                if paired and len(target.elts) == 2:
                    self._assign_aliases(target.elts[1], elem_ids, state)
                else:
                    self._assign_aliases(target, elem_ids, state)
                return
            if name == "items" and isinstance(iter_node.func, ast.Attribute):
                val_ids = self._dict_value_ids(iter_node.func.value, state)
                if paired and len(target.elts) == 2:
                    self._assign_aliases(target.elts[1], val_ids, state)
                else:
                    self._assign_aliases(target, val_ids, state)
                return
            if name == "zip" and paired and len(target.elts) == len(iter_node.args):
                for el, arg in zip(target.elts, iter_node.args):
                    self._assign_aliases(el, self._iter_element_ids(arg, state), state)
                return
        val = _resolve(iter_node, state.symbols, bound=self.bound_names)
        if (paired and isinstance(val, (list, tuple)) and val
                and all(isinstance(row, (list, tuple)) and len(row) == len(target.elts) for row in val)):
            for idx, el in enumerate(target.elts):
                col_ids: set[int] = set()
                for row in val:
                    col_ids.update(_all_tracked_ids(row[idx], include_self=True))
                self._assign_aliases(el, col_ids, state)
            return
        self._assign_aliases(target, self._iter_element_ids(iter_node, state), state)

    def _invalidate_in_place(self, bad_ids: set[int], state: _State) -> None:
        """Mark mutated objects UNRESOLVED across ``state`` without notifying exception scopes."""
        if not bad_ids:
            return
        tainted = set(bad_ids)
        state.mutated.update(tainted)
        memo: dict[int, Any] = {}
        for name in list(state.symbols):
            old_val = state.symbols[name]
            if state.aliases.get(name, set()) & tainted:
                state.symbols[name] = UNRESOLVED
                if name in _CONVENTIONAL:
                    state.found[f"assigned:{_CONVENTIONAL[name]}"] = UNRESOLVED
            else:
                state.symbols[name] = _replace_mutated(old_val, tainted, memo)
            if old_val != UNRESOLVED and state.symbols[name] == UNRESOLVED:
                nested = _all_tracked_ids(old_val) - tainted
                if nested:
                    state.value_aliases.setdefault(name, set()).update(nested)
        for key in list(state.found):
            if key == "rendered":
                continue
            state.found[key] = _replace_mutated(state.found[key], tainted, memo)

    def invalidate(self, bad_ids: set[int], state: _State) -> None:
        """Mark mutated objects UNRESOLVED across the current path without altering rendered snapshots."""
        if not bad_ids:
            return
        self._invalidate_in_place(bad_ids, state)
        self._record_exc_point(state)

    def _visible_names_for_scope(self, scope: _ExcScope) -> frozenset[str] | None:
        """Names in the current state visible to ``scope``, or None when in the same scope."""
        cur_depth = len(self._call_frames)
        if cur_depth == scope.depth:
            return None if self._isolated_scope_depth == scope.isolated_depth else frozenset()
        if cur_depth < scope.depth:
            return frozenset()
        cur_globals, cur_nonlocals, _, frame_iso = self._call_frames[-1]
        if self._isolated_scope_depth > frame_iso:
            return frozenset()
        if scope.depth == 0:
            return cur_globals
        scope_locals = self._call_frames[scope.depth - 1][2]
        vis_globals = cur_globals - scope_locals
        vis_nonlocals = set(cur_nonlocals)
        for i in range(cur_depth - 2, scope.depth - 1, -1):
            vis_nonlocals &= self._call_frames[i][1]
        return vis_globals | vis_nonlocals

    def _fold_into_scope(
        self,
        scope: _ExcScope,
        state: _State,
        visible: frozenset[str] | None,
    ) -> None:
        if visible is None:
            _merge_into(scope.full, state)
        else:
            projected = scope.full.copy()
            new_mut = state.mutated - projected.mutated
            if new_mut:
                self._invalidate_in_place(new_mut, projected)
            for k in visible:
                if k in state.symbols:
                    projected.symbols[k] = state.symbols[k]
                    if k in state.aliases:
                        projected.aliases[k] = set(state.aliases[k])
                    else:
                        projected.aliases.pop(k, None)
                    if k in state.value_aliases:
                        projected.value_aliases[k] = set(state.value_aliases[k])
                    else:
                        projected.value_aliases.pop(k, None)
                    if k in _CONVENTIONAL:
                        projected.found[f"assigned:{_CONVENTIONAL[k]}"] = state.symbols[k]
                else:
                    projected.symbols.pop(k, None)
                    projected.aliases.pop(k, None)
                    projected.value_aliases.pop(k, None)
                    if k in _CONVENTIONAL:
                        projected.found.pop(f"assigned:{_CONVENTIONAL[k]}", None)
            for k, v in state.found.items():
                if k == "rendered" or k.startswith("built:"):
                    projected.found[k] = v
            _merge_into(scope.full, projected)

        if not scope.track_conflicts:
            return

        new_mut = state.mutated - scope.mutated
        if new_mut:
            scope.mutated.update(new_mut)
            memo: dict[int, Any] = {}
            for k in list(scope.seen_symbols):
                if k in scope.conflicted_symbols:
                    continue
                prev = scope.seen_symbols[k]
                extra_aliases = scope.aliases.get(k, set()) - _obj_ids(prev)
                extra_val_aliases = scope.value_aliases.get(k, set()) - _all_tracked_ids(prev)
                if (extra_aliases & new_mut) or (extra_val_aliases & new_mut):
                    scope.conflicted_symbols.add(k)
                    continue
                replaced = _replace_mutated(prev, new_mut, memo)
                if replaced != prev:
                    if replaced == UNRESOLVED:
                        scope.conflicted_symbols.add(k)
                    else:
                        scope.seen_symbols[k] = replaced
            for k in list(scope.seen_found):
                if k == "rendered" or k in scope.conflicted_found:
                    continue
                prev = scope.seen_found[k]
                replaced = _replace_mutated(prev, new_mut, memo)
                if replaced != prev:
                    if replaced == UNRESOLVED:
                        scope.conflicted_found.add(k)
                    else:
                        scope.seen_found[k] = replaced

        sym_keys = state.symbols.keys() if visible is None else visible
        for k in sym_keys:
            if k not in state.symbols:
                if k in scope.seen_symbols:
                    scope.conflicted_symbols.add(k)
                continue
            val = state.symbols[k]
            prev = scope.seen_symbols.get(k, _ABSENT)
            if prev is _ABSENT:
                scope.seen_symbols[k] = val
            elif val is prev:
                s_ids = state.aliases.get(k)
                if s_ids:
                    scope.aliases.setdefault(k, set()).update(s_ids)
                s_vids = state.value_aliases.get(k)
                if s_vids:
                    scope.value_aliases.setdefault(k, set()).update(s_vids)
                continue
            elif k not in scope.conflicted_symbols:
                if val == UNRESOLVED or prev == UNRESOLVED or val != prev:
                    scope.conflicted_symbols.add(k)
                else:
                    scope.seen_symbols[k] = _merge_equal([prev, val])
            ids = set(state.aliases.get(k, ())) | set(_obj_ids(val))
            if ids:
                scope.aliases.setdefault(k, set()).update(ids)
            vids = set(state.value_aliases.get(k, ())) | _all_tracked_ids(val)
            if vids:
                scope.value_aliases.setdefault(k, set()).update(vids)

        if visible is None:
            found_items: Any = state.found.items()
        else:
            conv_targets = {f"assigned:{_CONVENTIONAL[k]}" for k in visible if k in _CONVENTIONAL}
            found_items = [
                (k, v) for k, v in state.found.items()
                if k == "rendered" or k.startswith("built:") or k in conv_targets
            ]
        for k, val in found_items:
            prev = scope.seen_found.get(k, _ABSENT)
            if prev is _ABSENT:
                scope.seen_found[k] = val
            elif val is prev or k in scope.conflicted_found:
                continue
            elif val == UNRESOLVED or prev == UNRESOLVED or val != prev:
                scope.conflicted_found.add(k)
            else:
                scope.seen_found[k] = _merge_equal([prev, val])

    def _record_exc_point(self, state: _State) -> None:
        if not self._exc_scopes:
            return
        for scope in self._exc_scopes:
            visible = self._visible_names_for_scope(scope)
            self._fold_into_scope(scope, state, visible)

    def _record_exc_delete(self, name: str) -> None:
        if not self._exc_scopes:
            return
        for scope in self._exc_scopes:
            visible = self._visible_names_for_scope(scope)
            if visible is not None and name not in visible:
                continue
            if scope.track_conflicts:
                scope.conflicted_symbols.add(name)
                if name in _CONVENTIONAL:
                    scope.conflicted_found.add(f"assigned:{_CONVENTIONAL[name]}")

    def _apply_with_conflicts(
        self, scope: _ExcScope, state: _State, *, notify: bool = True
    ) -> None:
        """Apply Option B conflict-only merge from a non-raising ``with`` scope onto ``state``."""
        conflicted_symbols = set(scope.conflicted_symbols)
        conflicted_found = set(scope.conflicted_found)
        for k in scope.seen_symbols:
            if k not in state.symbols:
                conflicted_symbols.add(k)
        for k in scope.seen_found:
            if k not in state.found:
                conflicted_found.add(k)
        new_mut = scope.mutated - scope.before.mutated
        if new_mut:
            self._invalidate_in_place(new_mut, state)
        for k in conflicted_symbols:
            state.symbols[k] = UNRESOLVED
            if k in _CONVENTIONAL:
                state.found[f"assigned:{_CONVENTIONAL[k]}"] = UNRESOLVED
        for k in conflicted_found:
            state.found[k] = UNRESOLVED
        for k, ids in scope.aliases.items():
            if k in state.symbols or k in state.aliases:
                merged_ids = ids | state.aliases.get(k, set())
                cur_oids = _obj_ids(state.symbols.get(k))
                if merged_ids and (not cur_oids or not merged_ids <= cur_oids):
                    state.aliases[k] = merged_ids
        for k, vids in scope.value_aliases.items():
            if k in state.symbols or k in state.value_aliases:
                merged_vids = vids | state.value_aliases.get(k, set())
                cur_vids = _all_tracked_ids(state.symbols.get(k))
                if merged_vids and (not cur_vids or not merged_vids <= cur_vids):
                    state.value_aliases[k] = merged_vids
        if notify:
            self._record_exc_point(state)

    def delete(self, target: ast.AST, state: _State) -> None:
        if isinstance(target, ast.Name):
            state.symbols.pop(target.id, None)
            state.aliases.pop(target.id, None)
            state.value_aliases.pop(target.id, None)
            if target.id in _CONVENTIONAL:
                state.found.pop(f"assigned:{_CONVENTIONAL[target.id]}", None)
            self._record_exc_delete(target.id)
            self._record_exc_point(state)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for el in target.elts:
                self.delete(el, state)
        elif isinstance(target, (ast.Subscript, ast.Attribute)):
            self.invalidate(self._mutable_target_ids(target.value, state), state)

    def block(self, stmts: list[ast.stmt], state: _State) -> bool:
        for stmt in stmts:
            if self.statement(stmt, state):
                return True  # the rest of the block never runs
        return False

    def statement(self, node: ast.stmt, state: _State) -> bool:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            a = node.args
            for expr in (*a.defaults, *(d for d in a.kw_defaults if d is not None)):
                if self.calls(expr, state):  # default values run when the def does
                    return True
            self._capture_defaults(node, state)
            self.functions[node.name] = node  # the body runs only where it is called
            if self._frame_defs:
                self._frame_defs[-1].append(node)
            self._defs += 1
            for deco in reversed(node.decorator_list):
                # A decorator is called with the function: the function escapes into it.
                apply = ast.Call(func=deco, args=[ast.Name(id=node.name, ctx=ast.Load())], keywords=[])
                if self.calls(apply, state):
                    return True
            if node.decorator_list:
                self.functions.pop(node.name, None)  # the name now holds what the decorators returned
            state.symbols[node.name] = UNRESOLVED
            state.aliases.pop(node.name, None)
            state.value_aliases.pop(node.name, None)
            self._record_exc_point(state)
            return False
        if isinstance(node, ast.ClassDef):
            return self.class_def(node, state)
        if isinstance(node, ast.If):
            if self.calls(node.test, state):
                return True
            value = _truth(node.test, state.symbols, self.bound_names)
            if value is not None:
                return self.block(node.body if value else node.orelse, state)
            return self.branches([(node.body, state.copy()), (node.orelse, state.copy())], state)
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            return self.loop(node, state)
        if isinstance(node, (ast.With, ast.AsyncWith)):
            return self.with_stmt(node, state)
        if isinstance(node, ast.Try) or type(node).__name__ == "TryStar":
            return self.attempt(node, state)
        if isinstance(node, ast.Match):
            if self.calls(node.subject, state):
                return True
            subject_ids = self._expr_tracked_ids(node.subject, state)
            cases = []
            for case in node.cases:
                path = state.copy()
                for name in _pattern_names(case.pattern):
                    self.bind(
                        ast.Name(id=name, ctx=ast.Store()),
                        UNRESOLVED,
                        path,
                        alias_ids=subject_ids,
                    )
                if case.guard is not None:
                    if self.calls(case.guard, path):
                        continue
                    # If the pattern matched and the guard returned falsy, guard side effects
                    # (mutations or walrus bindings) persist into later cases / fallthrough.
                    state.take(_merge([state, path]))
                    self.invalidate(path.mutated, state)
                cases.append((case.body, path))
            return self.branches([*cases, ([], state.copy())], state)  # or no case matches
        built_now: dict[int, Any] = {}
        # Python reads an augmented target before it evaluates the right-hand side,
        # which may rebind the target (t += (t := 0.5)).
        old_value, old_mut_ids = UNRESOLVED, set()
        if isinstance(node, ast.AugAssign):
            if isinstance(node.target, ast.Name):
                # A name not seen bound (say, from a star import) has an unknown old value.
                old_value = state.symbols.get(node.target.id, UNRESOLVED)
                old_mut_ids = self._mutable_target_ids(node.target, state, {})
            elif isinstance(node.target, (ast.Subscript, ast.Attribute)):
                old_mut_ids = self._mutable_target_ids(node.target.value, state, {})
        if self.calls(node, state, built_now):
            return True
        if isinstance(node, ast.Assign):
            value = _resolve(node.value, state.symbols, self._alloc, built_now, state.mutated, self.bound_names)
            alias_ids = self._expr_aliases(node.value, state) if value == UNRESOLVED else set()
            value_alias_ids = self._expr_value_aliases(node.value, state) - _all_tracked_ids(value)
            for target in node.targets:
                self.bind(target, value, state, alias_ids=alias_ids, value_alias_ids=value_alias_ids)
        elif isinstance(node, ast.AnnAssign):
            if node.value is not None:  # a bare annotation binds nothing
                value = _resolve(node.value, state.symbols, self._alloc, built_now, state.mutated, self.bound_names)
                alias_ids = self._expr_aliases(node.value, state) if value == UNRESOLVED else set()
                value_alias_ids = self._expr_value_aliases(node.value, state) - _all_tracked_ids(value)
                self.bind(node.target, value, state, alias_ids=alias_ids, value_alias_ids=value_alias_ids)
        elif isinstance(node, ast.AugAssign):
            if isinstance(node.op, _CONTAINER_AUG_OPS):
                # Merging a tracked object into a mutable container (e.g. bag += kwargs_lens
                # or bag |= {'a': kwargs_lens[0]}) escapes it into that container and any aliases.
                rhs_ids = self._expr_tracked_ids(node.value, state, built_now, include_self=True)
                if rhs_ids:
                    self.invalidate(rhs_ids, state)
            if isinstance(node.target, ast.Name):
                # x += v is x = x + v for numbers, but mutates containers in place (list +=, list *=, dict |=);
                # NumPy arrays inside kwargs_data mutate in place on any augmented arithmetic operator.
                mut_ids = self._mutable_target_ids(node.target, state, built_now)
                mut_ids |= old_mut_ids
                if not isinstance(node.op, _CONTAINER_AUG_OPS):
                    mut_ids &= self._data_value_ids
                if mut_ids:
                    self.invalidate(mut_ids, state)
                # A placeholder keeps the old value apart from reads of the name on the right.
                symbols, left = state.symbols.copy(), "<augmented target>"
                symbols[left] = old_value
                current = ast.BinOp(left=ast.Name(id=left, ctx=ast.Load()), op=node.op, right=node.value)
                self.bind(
                    node.target,
                    _resolve(current, symbols, self._alloc, built_now, state.mutated, self.bound_names),
                    state,
                )
            elif isinstance(node.target, (ast.Subscript, ast.Attribute)):
                mut_ids = self._mutable_target_ids(node.target.value, state, built_now)
                mut_ids |= old_mut_ids
                direct_val = _resolve(
                    node.target, state.symbols, built=built_now, mutated=state.mutated, bound=self.bound_names
                )
                direct_ids = _obj_ids(direct_val)
                if direct_ids:
                    mut_ids.update(direct_ids)
                elif isinstance(node.target, ast.Subscript):
                    base_val = _resolve(
                        node.target.value, state.symbols, built=built_now, mutated=state.mutated, bound=self.bound_names
                    )
                    nested = _all_tracked_ids(base_val)
                    if isinstance(node.target.value, ast.Name):
                        nested |= state.value_aliases.get(node.target.value.id, set())
                    if isinstance(node.op, _CONTAINER_AUG_OPS):
                        # Unresolved subscript target (e.g. wrapper[idx] |= ...) may mutate any nested element.
                        mut_ids.update(nested)
                    else:
                        # NumPy arrays inside kwargs_data mutate in place on any AugAssign (-=, /=, etc.).
                        mut_ids.update(nested & self._data_value_ids)
                self.invalidate(mut_ids, state)
        elif isinstance(node, ast.Delete):
            for target in node.targets:
                self.delete(target, state)
        elif isinstance(node, ast.Return):
            if self.returns:
                if node.value is not None:
                    # A helper returning a tracked object/alias escapes it to the caller.
                    self.invalidate(self._expr_tracked_ids(node.value, state, built_now), state)
                self.returns[-1].append(state.copy())
            return True
        elif isinstance(node, ast.Raise):
            self._raises += 1
            return True
        elif isinstance(node, ast.Break):
            if self.loop_breaks:
                self.loop_breaks[-1].append(state.copy())
            return True
        elif isinstance(node, ast.Continue):
            if self.loop_continues:
                self.loop_continues[-1].append(state.copy())
            return True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.asname or alias.name.split(".")[0]
                self._shadowed_builders.discard(name)
                self.bind(ast.Name(id=name, ctx=ast.Store()), UNRESOLVED, state)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    self.functions.clear()
                    self._shadowed_builders.update(state.symbols)
                    for name in list(state.symbols):
                        self.bind(ast.Name(id=name, ctx=ast.Store()), UNRESOLVED, state)
                    continue
                name = alias.asname or alias.name
                self._shadowed_builders.discard(name)
                self.bind(ast.Name(id=name, ctx=ast.Store()), UNRESOLVED, state)
        return False

    def with_stmt(self, node: ast.With | ast.AsyncWith, state: _State) -> bool:
        """Run a ``with`` block; a context manager (e.g. suppress) may swallow exceptions."""
        if len(node.items) > 1:
            inner = type(node)(items=node.items[1:], body=node.body)
            return self.with_stmt(type(node)(items=[node.items[0]], body=[inner]), state)
        item = node.items[0]
        if self.calls(item.context_expr, state):
            return True
        if item.optional_vars is not None:
            self.bind(item.optional_vars, UNRESOLVED, state)
        before, raises = state.copy(), self._raises
        ret_start = len(self.returns[-1]) if self.returns else 0
        brk_start = len(self.loop_breaks[-1]) if self.loop_breaks else 0
        cont_start = len(self.loop_continues[-1]) if self.loop_continues else 0
        exit_start = len(self.program_exits)
        hard_start = len(self.hard_exits)
        scope = _ExcScope(
            before,
            len(self._call_frames),
            self._isolated_scope_depth,
            track_conflicts=True,
        )
        self._exc_scopes.append(scope)
        try:
            ended = self.block(node.body, state)
        finally:
            self._exc_scopes.pop()
        self._fold_into_scope(scope, state, None)
        for queue, start in (
            (self.returns[-1] if self.returns else None, ret_start),
            (self.loop_breaks[-1] if self.loop_breaks else None, brk_start),
            (self.loop_continues[-1] if self.loop_continues else None, cont_start),
            (self.program_exits, exit_start),
            (self.hard_exits, hard_start),
        ):
            if queue is not None and len(queue) > start:
                for snap in queue[start:]:
                    self._apply_with_conflicts(scope, snap)
        if ended and self._raises != raises:
            # A body that raises does not end the path: a context manager such as
            # contextlib.suppress may swallow the exception, so the code after the block can run
            # from any point in the body, as with an except handler (see attempt()).
            state.take(_merge([scope.full, state]))
            self._record_exc_point(state)
            return False
        # Even when the body ends with return/break/continue/exit, an earlier runtime exception
        # (or SystemExit itself) may be suppressed by the context manager and fall through.
        self._apply_with_conflicts(scope, state)
        return False

    def class_def(self, node: ast.ClassDef, state: _State) -> bool:
        """A class body runs at definition time; explicit globals escape its local namespace."""
        for expr in (*node.bases, *(k.value for k in node.keywords)):
            if self.calls(expr, state):
                return True
        saved = dict(self.functions)
        body = state.copy()
        class_globals = _direct_globals(node.body)
        class_nonlocals = {(name, id(node)) for name in _direct_nonlocals(node.body)}
        self._isolated_scope_depth += 1
        self._global_writes.append(set(class_globals))
        self._nonlocal_writes.append(set(class_nonlocals))
        self._frame_defs.append([])
        try:
            ended = self.block(node.body, body)  # class scope: local bindings stay in the class
        finally:
            self._isolated_scope_depth -= 1
            frame_defs = self._frame_defs.pop()
            if self._frame_defs:
                self._frame_defs[-1].extend(frame_defs)
            propagated_class_globals = self._global_writes.pop()
            if self._global_writes:
                self._global_writes[-1].update(propagated_class_globals)
            propagated_class_nonlocals = self._nonlocal_writes.pop()
            if self._nonlocal_writes:
                self._nonlocal_writes[-1].update(propagated_class_nonlocals)
        class_bindings = _direct_local_bindings(
            ast.FunctionDef(
                name=node.name,
                args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]),
                body=node.body,
                decorator_list=[],
            )
        )
        overwritten_globals = (propagated_class_globals - class_globals) & class_bindings
        overwritten_nonlocals = (
            {name for name, _ in propagated_class_nonlocals} - _direct_nonlocals(node.body)
        ) & class_bindings
        overwritten_shared = overwritten_globals | overwritten_nonlocals
        class_globals |= propagated_class_globals
        class_nonlocals |= propagated_class_nonlocals
        class_shared = class_globals | {name for name, _ in class_nonlocals}
        changed_shared = self._restore_functions(saved, class_shared)
        self._defs += 1
        self.invalidate(body.mutated, state)
        state.found = _merge([state, body]).found
        if class_shared:
            # Literal-only class writes cannot fail between assignment and class creation.
            safe_literal_globals = all(
                isinstance(stmt, (ast.Global, ast.Nonlocal, ast.Pass))
                or (
                    isinstance(stmt, ast.Assign)
                    and all(
                        isinstance(target, ast.Name) and target.id in class_shared
                        for target in stmt.targets
                    )
                    and _is_literal_expression(stmt.value)
                )
                or (
                    isinstance(stmt, ast.AnnAssign)
                    and isinstance(stmt.target, ast.Name)
                    and stmt.target.id in class_shared
                    and stmt.value is not None
                    and _is_literal_expression(stmt.value)
                )
                for stmt in node.body
            )
            if self._exc_scopes and not safe_literal_globals:
                for name in class_shared:
                    state.symbols[name] = UNRESOLVED
                    state.aliases.pop(name, None)
                    state.value_aliases.pop(name, None)
            else:
                _copy_shared_bindings(class_shared - overwritten_shared, body, state)
                for name in overwritten_shared:
                    state.symbols[name] = UNRESOLVED
                    state.aliases.pop(name, None)
                    state.value_aliases.pop(name, None)
                    if name in _CONVENTIONAL:
                        state.found[f"assigned:{_CONVENTIONAL[name]}"] = UNRESOLVED
        if ended:
            return True
        for d in frame_defs:
            if d.name in changed_shared:
                self.escape_function(d, state)
        for stmt in node.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.escape_function(stmt, state)
        self.functions.pop(node.name, None)
        state.symbols[node.name] = UNRESOLVED
        state.aliases.pop(node.name, None)
        state.value_aliases.pop(node.name, None)
        self._record_exc_point(state)
        for deco in reversed(node.decorator_list):
            if self.calls(ast.Call(func=deco, args=[ast.Name(id=node.name, ctx=ast.Load())], keywords=[]), state):
                return True
        return False

    def escape_function(self, fn: ast.FunctionDef | ast.AsyncFunctionDef, state: _State) -> None:
        """Walk a function that is used other than as a direct call by name (decorated, aliased,
        passed along, a lambda, a method, a nested def): it may run anywhere, with arguments the
        check cannot see.

        What its body changes in tracked objects is invalidated, as if it had run here, and it
        runs again at each later call the check cannot follow once a name it reads has been
        rebound (see run_escaped).
        """
        self._escaped[id(fn)] = fn

        names = tuple(sorted(self.read_names(fn) - self.safe_rebound_names(fn)))
        before = state.walked.get(id(fn))
        if (
            before is not None
            and before[0] == names
            and _same_snapshot(before[1], _snapshot(state, names))
        ):
            return

        if not self._escaping:
            self._escape_seen = set()
        if fn.name in self.active or id(fn) in self._escape_seen:
            return
        self._escape_seen.add(id(fn))
        trial = state.copy()
        was, self._escaping = self._escaping, True
        self._global_writes.append(set())
        self._nonlocal_writes.append(set())
        try:
            self.run(fn, ast.Call(func=ast.Name(id=fn.name, ctx=ast.Load()), args=[], keywords=[]), trial,
                     escaped=True)
        finally:
            self._escaping = was
            escaped_globals = self._global_writes.pop()
            if self._global_writes:
                self._global_writes[-1].update(escaped_globals)
            escaped_nonlocals = self._nonlocal_writes.pop()
            if self._nonlocal_writes:
                self._nonlocal_writes[-1].update(escaped_nonlocals)
        state.walked = trial.walked
        self.invalidate(trial.mutated, state)
        state.found = _merge([state, trial]).found
        shared = {n for node in ast.walk(fn) if isinstance(node, ast.Global) for n in node.names}
        shared |= {name for name, _ in _propagated_nonlocals(fn) | escaped_nonlocals} | escaped_globals
        # Escaping only means the function could run later. Its trial walk is not
        # evidence that its global assignments have already happened.
        for name in shared:
            state.symbols[name] = UNRESOLVED
            state.aliases.pop(name, None)
            state.value_aliases.pop(name, None)
        names = tuple(sorted(self.read_names(fn) - self.safe_rebound_names(fn)))
        state.walked[id(fn)] = (names, _snapshot(state, names))
        self._record_exc_point(state)

    def _default_target_ids(self, expr: ast.expr, state: _State, built: dict[int, Any] | None) -> set[int]:
        """The tracked objects a default expression holds: editing the parameter edits them."""
        ids = self._mutable_target_ids(expr, state, built)
        ids.update(_all_tracked_ids(_resolve(expr, state.symbols, bound=self.bound_names), include_self=True))
        ids.update(self._expr_aliases(expr, state))
        ids.update(self._expr_value_aliases(expr, state))
        return ids

    def _capture_defaults(
        self, fn: ast.FunctionDef | ast.AsyncFunctionDef, state: _State, built: dict[int, Any] | None = None
    ) -> None:
        """Record what each default holds when the def or lambda runs.

        Python evaluates a default once, at definition time, so rebinding a name the default
        reads before the call does not change the object the parameter starts with.
        """
        a = fn.args
        positional = [p.arg for p in (*a.posonlyargs, *a.args)]
        pairs = list(zip(positional[len(positional) - len(a.defaults):], a.defaults))
        pairs += [(p.arg, d) for p, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None]
        if self.loop_breaks or self.binding_sites[fn.name] > 1 or id(fn) in self._default_ids:
            # The call may not reach the def as it ran here: a name bound more than once may
            # hold something else, a loop may run more passes than are walked, and a def walked
            # before (a `finally` body is walked once for each path that reaches it) may have
            # run with other values. Trust no default that reads a name and fall back to the
            # call-time ids.
            reads = {name for name, expr in pairs if any(isinstance(n, ast.Name) for n in ast.walk(expr))}
            pairs = [(name, expr) for name, expr in pairs if name not in reads]
        else:
            reads = set()
        self._default_ids[id(fn)] = {
            name: frozenset(self._default_target_ids(expr, state, built)) for name, expr in pairs
        }
        # A scalar, or a value not known when the def runs, is kept as it was then:
        # resolving the default again at the call would read names rebound since.
        values: dict[str, Any] = dict.fromkeys(reads, UNRESOLVED)
        for name, expr in pairs:
            value = _resolve(expr, state.symbols, mutated=state.mutated, bound=self.bound_names)
            if _is_scalar(value):
                values[name] = value
            elif _has_unresolved(value):
                values[name] = UNRESOLVED
        self._default_values[id(fn)] = values

    def lambda_def(self, node: ast.Lambda) -> ast.FunctionDef:
        """A lambda as a function, so that it can be walked and re-run like a def."""
        fn = self._lambdas.get(id(node))
        if fn is None:
            fn = ast.FunctionDef(
                name=f"<lambda@{getattr(node, 'lineno', 0)}:{getattr(node, 'col_offset', 0)}:{id(node)}>",
                args=node.args, body=[ast.Return(value=node.body)], decorator_list=[], returns=None,
                type_comment=None, type_params=[],
            )
            self._lambdas[id(node)] = ast.fix_missing_locations(ast.copy_location(fn, node))
            fn = self._lambdas[id(node)]
        return fn

    def read_names(self, fn: ast.FunctionDef | ast.AsyncFunctionDef) -> frozenset[str]:
        """Every outside name the function's body reads, and those read by the functions it names.

        A function's own parameters and locals are not outside names: rebinding a module-level
        name that only shares their spelling cannot change what the function does.
        """
        cached = self._reads.get(id(fn))
        if cached and cached[0] == self._defs:
            return cached[1]
        names: set[str] = set()
        todo, seen = [fn], {id(fn)}
        while todo:
            current = todo.pop()
            own, declared = self._own_names_cached(current)
            for node in ast.walk(current):
                if isinstance(node, ast.Name):
                    if node.id in own:
                        continue
                    names.add(node.id)
                    other = self.functions.get(node.id)
                    if other is not None and id(other) not in seen:
                        seen.add(id(other))
                        todo.append(other)
                elif isinstance(node, (ast.Global, ast.Nonlocal)):
                    names.update(node.names)
            names.update(declared)
        out = frozenset(names)
        self._reads[id(fn)] = (self._defs, out)
        return out


    def safe_rebound_names(
        self, fn: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> frozenset[str]:
        """Names used only in values that flow to local assignments or returns."""
        cached = self._safe_reads.get(id(fn))
        if cached and cached[0] == self._defs:
            return cached[1]

        safe: set[str] = set()
        unsafe: set[str] = set()
        functions: list[ast.FunctionDef | ast.AsyncFunctionDef] = [fn]
        seen_functions: set[int] = set()

        while functions:
            current = functions.pop()
            if id(current) in seen_functions:
                continue
            seen_functions.add(id(current))

            own, _ = self._own_names_cached(current)
            nodes = list(ast.walk(current))
            parents: dict[ast.AST, ast.AST] = {}
            loads_by_name: dict[str, list[ast.Name]] = {}

            for parent in nodes:
                for child in ast.iter_child_nodes(parent):
                    parents[child] = parent

                if isinstance(parent, ast.Name) and isinstance(parent.ctx, ast.Load):
                    loads_by_name.setdefault(parent.id, []).append(parent)

            def is_within(node: ast.AST, ancestor: ast.AST) -> bool:
                current = node
                if current is ancestor:
                    return True

                while current in parents:
                    current = parents[current]
                    if current is ancestor:
                        return True
                return False

            def pure_numpy_call(node: ast.Call) -> bool:
                func = node.func
                if not (
                    isinstance(func, ast.Attribute)
                    and isinstance(func.value, ast.Name)
                    and func.value.id in self.numpy_aliases
                    and func.value.id not in own
                    and func.attr in {"asarray", "clip"}
                ):
                    return False

                 # NumPy calls with an output argument may mutate external state.
                if any(keyword.arg == "out" for keyword in node.keywords):
                    return False

                return True

            def uses_are_safe(
                name: str, active: frozenset[str]
            ) -> tuple[bool, bool]:
                """Return (all uses safe, at least one terminal return found)."""
                if name in active:
                    return True, False

                loads = loads_by_name.get(name, [])
                if not loads:
                    return False, False

                all_safe = True
                has_return = False
                next_active = active | {name}

                for load in loads:
                    result, returned = safe_use(load, next_active)
                    all_safe &= result
                    has_return |= returned

                return all_safe and has_return, has_return

            def safe_use(
                node: ast.Name, active: frozenset[str]
            ) -> tuple[bool, bool]:
                current_node: ast.AST = node

                while current_node in parents:
                    parent = parents[current_node]

                    if isinstance(parent, ast.Return):
                        return True, True

                    if isinstance(
                        parent,
                        (ast.List, ast.Tuple, ast.Set, ast.BinOp, ast.UnaryOp),
                    ):
                        current_node = parent
                        continue

                    if isinstance(parent, ast.Call) and pure_numpy_call(parent):
                        if current_node is parent.func:
                            return True, False
                        current_node = parent
                        continue

                    if isinstance(parent, (ast.Assign, ast.AnnAssign)):
                        value = parent.value
                        targets = parent.targets if isinstance(parent, ast.Assign) else [parent.target]

                        if not is_within(current_node, value):
                            return False, False

                        if len(targets) == 1 and isinstance(targets[0], ast.Name):
                            target = targets[0].id
                            if target in own:
                                return uses_are_safe(target, active)

                        return False, False

                    return False, False

                return False, False

            for node in nodes:
                if not isinstance(node, ast.Name) or not isinstance(node.ctx, ast.Load):
                    continue
                if node.id in own:
                    continue

                other = self.functions.get(node.id)
                if other is not None:
                    functions.append(other)

                allowed, returned = safe_use(node, frozenset())
                if allowed and returned:
                    safe.add(node.id)
                else:
                    unsafe.add(node.id)

        out = frozenset(safe - unsafe)
        self._safe_reads[id(fn)] = (self._defs, out)
        return out


    def run_escaped(self, state: _State) -> None:
        """A call the check cannot follow may run any function that escaped earlier.

        An escaped function is walked again only if a name it reads has changed since its last
        walk on this path: otherwise the walk would find what it found before.
        """
        if self._escaping:
            return
        for fn in list(self._escaped.values()):
            before = state.walked.get(id(fn))
            names = tuple(sorted(self.read_names(fn) - self.safe_rebound_names(fn)))
            if before is not None and before[0] == names and _same_snapshot(before[1], _snapshot(state, names)):
                continue
            self.escape_function(fn, state)

    def branches(self, paths: list[tuple[list[ast.stmt], _State]], state: _State) -> bool:
        """Run alternative blocks, each from its own copy of the state; join the ones that fall through."""
        through = [path for body, path in paths if not self.block(body, path)]
        if not through:
            return True
        state.take(_merge(through))
        return False

    def loop(self, node: ast.For | ast.AsyncFor | ast.While, state: _State) -> bool:
        """The body runs zero or more times: iterate until the joined state is stable."""
        if isinstance(node, ast.While):
            if self.calls(node.test, state):
                return True
            if _truth(node.test, state.symbols, self.bound_names) is False:
                return self.block(node.orelse, state)
        elif self.calls(node.iter, state, in_loop_iter=True):
            return True
        entry = state.copy()
        all_breaks: list[_State] = []
        converged = False
        before_last = entry.copy()
        loop_global_writes: set[str] = set()
        for _ in range(8):
            before_last = entry.copy()
            body = entry.copy()
            self.loop_breaks.append([])
            self.loop_continues.append([])
            self._global_writes.append(set())
            try:
                if isinstance(node, ast.While):
                    ended = self.calls(node.test, body) or self.block(node.body, body)
                else:
                    self._bind_loop_target(node.target, node.iter, body)
                    ended = self.block(node.body, body)
            finally:
                iteration_globals = self._global_writes.pop()
                loop_global_writes.update(iteration_globals)
                if self._global_writes:
                    self._global_writes[-1].update(iteration_globals)
            breaks = self.loop_breaks.pop()
            continues = self.loop_continues.pop()
            all_breaks.extend(breaks)
            next_iters = ([body] if not ended else []) + continues
            joined = _merge([state, *next_iters])
            if isinstance(node, ast.While):
                self.invalidate(body.mutated, joined)
            if (joined.symbols == entry.symbols and joined.found == entry.found
                    and joined.mutated == entry.mutated and joined.aliases == entry.aliases
                    and joined.value_aliases == entry.value_aliases):
                converged = True
                entry = joined
                break
            entry = joined
        if not converged:
            dependencies: dict[str, set[str]] = {}
            for statement in node.body:
                for child in ast.walk(statement):
                    if isinstance(child, ast.Assign):
                        targets, value = child.targets, child.value
                    elif isinstance(child, ast.AnnAssign) and child.value is not None:
                        targets, value = [child.target], child.value
                    elif isinstance(child, ast.AugAssign):
                        targets, value = [child.target], child.value
                    elif isinstance(child, ast.NamedExpr):
                        targets, value = [child.target], child.value
                    else:
                        continue
                    sources = {
                        name.id
                        for name in ast.walk(value)
                        if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Load)
                    }
                    for target in targets:
                        for name in ast.walk(target):
                            if isinstance(name, ast.Name) and isinstance(
                                name.ctx, ast.Store
                            ):
                                dependencies.setdefault(name.id, set()).update(sources)
                                if isinstance(child, ast.AugAssign):
                                    dependencies[name.id].add(name.id)
            unsettled = {
                name
                for name in set(before_last.symbols) | set(entry.symbols)
                if before_last.symbols.get(name, _MISSING)
                != entry.symbols.get(name, _MISSING)
            }
            changed = True
            while changed:
                changed = False
                for target, sources in dependencies.items():
                    if target not in unsettled and sources & unsettled:
                        unsettled.add(target)
                        changed = True

            class _LoopStores(ast.NodeVisitor):
                def __init__(self) -> None:
                    self.names: set[str] = set()

                def visit_Name(self, name: ast.Name) -> None:
                    if isinstance(name.ctx, ast.Store):
                        self.names.add(name.id)

                def visit_FunctionDef(self, function: ast.FunctionDef) -> None:
                    self.names.add(function.name)

                visit_AsyncFunctionDef = visit_FunctionDef

                def visit_ClassDef(self, class_node: ast.ClassDef) -> None:
                    self.names.add(class_node.name)

                def visit_Lambda(self, _: ast.Lambda) -> None:
                    return

            stores = _LoopStores()
            stores.visit(node.target) if isinstance(node, (ast.For, ast.AsyncFor)) else None
            for statement in node.body:
                stores.visit(statement)
            stores.names.update(loop_global_writes)
            unsettled.update(loop_global_writes)
            for candidate in [entry, *all_breaks]:
                for name in unsettled & stores.names:
                    old_symbol = candidate.symbols.get(name, _MISSING)
                    if name in candidate.symbols:
                        candidate.symbols[name] = UNRESOLVED
                    possible_objects = _obj_ids(old_symbol)
                    if possible_objects:
                        candidate.aliases[name] = candidate.aliases.get(name, set()) | possible_objects
                    possible_values = _all_tracked_ids(old_symbol)
                    if possible_values:
                        candidate.value_aliases[name] = (
                            candidate.value_aliases.get(name, set()) | possible_values
                        )
                    if name in _CONVENTIONAL:
                        candidate.found[f"assigned:{_CONVENTIONAL[name]}"] = UNRESOLVED
        # A break exits the loop directly and skips orelse; normal completion runs orelse.
        post: list[_State] = list(all_breaks)
        always_true = (
            isinstance(node, ast.While)
            and _truth(node.test, entry.symbols, self.bound_names) is True
        )
        if not always_true:
            normal = entry.copy()
            if not self.block(node.orelse, normal):
                post.append(normal)
        if not post:
            state.take(entry)
            self._raises += 1
            return True
        state.take(_merge(post))
        return False

    def _merge_final_effects(
        self,
        dst: _State,
        effects: list[tuple[dict[str, Any], dict[str, Any], set[int]]],
    ) -> None:
        """Fold state changes performed by ``finally`` on conflicted exception states into ``dst``."""
        for changed_syms, changed_found, final_mut in effects:
            if final_mut:
                self._invalidate_in_place(final_mut - dst.mutated, dst)
            for k, v in changed_syms.items():
                if k not in dst.symbols or dst.symbols[k] != v:
                    dst.symbols[k] = UNRESOLVED
                    if k in _CONVENTIONAL:
                        dst.found[f"assigned:{_CONVENTIONAL[k]}"] = UNRESOLVED
            for k, v in changed_found.items():
                if k not in dst.found:
                    dst.found[k] = UNRESOLVED
                elif k == "rendered":
                    cur = dst.found[k]
                    if cur != v:
                        if isinstance(cur, dict) and isinstance(v, dict):
                            dst.found[k] = {
                                rk: (
                                    _merge_equal([cur[rk], v[rk]])
                                    if rk in cur and rk in v and cur[rk] == v[rk]
                                    else UNRESOLVED
                                )
                                for rk in set(cur) | set(v)
                            }
                        else:
                            dst.found[k] = UNRESOLVED
                elif dst.found[k] != v:
                    dst.found[k] = UNRESOLVED

    def attempt(self, node: ast.AST, state: _State) -> bool:
        """try/except/else/finally: handlers see any point in body; finally runs on non-hard exits."""
        before = state.copy()
        ret_start = len(self.returns[-1]) if self.returns else 0
        brk_start = len(self.loop_breaks[-1]) if self.loop_breaks else 0
        cont_start = len(self.loop_continues[-1]) if self.loop_continues else 0
        exit_start = len(self.program_exits)
        hard_start = len(self.hard_exits)
        raises_before = self._raises
        has_finally = bool(node.finalbody)
        can_swallow = has_finally and _finalbody_can_swallow(node.finalbody)

        body_state = state.copy()
        body_scope = _ExcScope(
            before,
            len(self._call_frames),
            self._isolated_scope_depth,
            track_conflicts=has_finally,
        )
        self._exc_scopes.append(body_scope)
        try:
            body_ended = self.block(node.body, body_state)
        finally:
            self._exc_scopes.pop()
        self._fold_into_scope(body_scope, body_state, None)
        body_exc = body_scope.full
        body_clause_raised = self._raises != raises_before

        paths: list[_State] = []
        exc_states: list[_State] = [body_exc]
        final_scopes: list[tuple[_ExcScope, _State, bool]] = (
            [(body_scope, body_state, body_clause_raised)] if has_finally else []
        )
        if not body_ended:
            else_state = body_state.copy()
            else_raises = self._raises
            if has_finally:
                else_scope = _ExcScope(
                    else_state.copy(),
                    len(self._call_frames),
                    self._isolated_scope_depth,
                    track_conflicts=True,
                )
                self._exc_scopes.append(else_scope)
                try:
                    else_ended = self.block(node.orelse, else_state)
                finally:
                    self._exc_scopes.pop()
                self._fold_into_scope(else_scope, else_state, None)
                else_clause_raised = self._raises != else_raises
                final_scopes.append((else_scope, else_state, else_clause_raised))
                if not else_ended:
                    paths.append(else_state)
                if else_clause_raised or can_swallow:
                    exc_states.append(else_scope.full)
            else:
                if not self.block(node.orelse, else_state):
                    paths.append(else_state)
                elif self._raises != else_raises:
                    exc_states.append(else_state)
        for handler in node.handlers:
            path = body_exc.copy()
            if handler.name:
                path.symbols[handler.name] = UNRESOLVED
                path.aliases.pop(handler.name, None)
                path.value_aliases.pop(handler.name, None)
                self._record_exc_point(path)
            h_raises = self._raises
            if has_finally:
                h_scope = _ExcScope(
                    path.copy(),
                    len(self._call_frames),
                    self._isolated_scope_depth,
                    track_conflicts=True,
                )
                self._exc_scopes.append(h_scope)
                try:
                    h_ended = self.block(handler.body, path)
                finally:
                    self._exc_scopes.pop()
                self._fold_into_scope(h_scope, path, None)
                h_clause_raised = self._raises != h_raises
                final_scopes.append((h_scope, path, h_clause_raised))
                if not h_ended:
                    paths.append(path)
                if h_clause_raised or can_swallow:
                    exc_states.append(h_scope.full)
            else:
                if not self.block(handler.body, path):
                    paths.append(path)
                elif self._raises != h_raises:
                    exc_states.append(path)

        body_raised = self._raises != raises_before
        if not has_finally:
            if paths:
                state.take(_merge(paths))
                self._record_exc_point(state)
                return False
            if body_raised:
                state.take(_merge(exc_states))
                self._record_exc_point(state)
            return True

        # Slice all abrupt exits queued inside try/else/except before running finalbody so
        # exits produced by finalbody itself are not re-processed.
        queued: list[tuple[list[_State], list[_State]]] = []
        for queue, start in (
            (self.returns[-1] if self.returns else None, ret_start),
            (self.loop_breaks[-1] if self.loop_breaks else None, brk_start),
            (self.loop_continues[-1] if self.loop_continues else None, cont_start),
            (self.program_exits, exit_start),
        ):
            if queue is not None and len(queue) > start:
                queued.append((queue, queue[start:]))
                del queue[start:]

        raised_in_finally: list[_State] = []
        queued_out: list[_State] = []
        for queue, snaps in queued:
            snap = _merge(snaps)
            f_raises = self._raises
            if not self.block(node.finalbody, snap):
                queue.append(snap)
                queued_out.append(snap)
            elif self._raises != f_raises:
                raised_in_finally.append(snap)

        has_any_conflict = any(
            not clause_raised and (
                sc.conflicted_symbols
                or sc.conflicted_found
                or (sc.mutated - sc.before.mutated)
            )
            for sc, _, clause_raised in final_scopes
        )
        if body_raised:
            # An unhandled raise from try/else/except still runs finally; if finally
            # returns/breaks/continues/exits, self.block() records that overriding exit.
            exc_snap = _merge(exc_states)
            self.block(node.finalbody, exc_snap)
            raised_in_finally.append(exc_snap)
        elif can_swallow and (paths or queued or (has_any_conflict and len(self.hard_exits) > hard_start)):
            # A runtime exception inside try/else/except can be swallowed by abrupt control
            # flow in finally; walk finally on the accumulated exception state without faking a raise.
            exc_snap = _merge(exc_states)
            saved_raises = self._raises
            self.block(node.finalbody, exc_snap)
            self._raises = saved_raises

        conflict_effects: list[tuple[dict[str, Any], dict[str, Any], set[int]]] = []
        if not can_swallow:
            for sc, end_state, clause_raised in final_scopes:
                if clause_raised or not (
                    sc.conflicted_symbols
                    or sc.conflicted_found
                    or (sc.mutated - sc.before.mutated)
                ):
                    continue
                # Mid-body/else/except conflicts can reach finally on a runtime exception even
                # when that clause ends in return/break/continue/exit or another clause raised.
                c_snap = end_state.copy()
                self._apply_with_conflicts(sc, c_snap, notify=False)
                pre_sym = dict(c_snap.symbols)
                pre_found = dict(c_snap.found)
                pre_mut = set(c_snap.mutated)
                saved_raises = self._raises
                self.block(node.finalbody, c_snap)
                self._raises = saved_raises
                changed_syms = {k: v for k, v in c_snap.symbols.items() if pre_sym.get(k, _ABSENT) != v}
                changed_found = {k: v for k, v in c_snap.found.items() if pre_found.get(k, _ABSENT) != v}
                final_mut = c_snap.mutated - pre_mut
                if changed_syms or changed_found or final_mut:
                    conflict_effects.append((changed_syms, changed_found, final_mut))

        if conflict_effects:
            for snap in queued_out:
                self._merge_final_effects(snap, conflict_effects)
            for snap in self.hard_exits[hard_start:]:
                self._merge_final_effects(snap, conflict_effects)

        if paths:
            fallthrough = _merge(paths)
            f_raises = self._raises
            if not self.block(node.finalbody, fallthrough):
                if conflict_effects:
                    self._merge_final_effects(fallthrough, conflict_effects)
                state.take(fallthrough)
                self._record_exc_point(state)
                return False
            if self._raises != f_raises:
                raised_in_finally.append(fallthrough)

        if raised_in_finally:
            state.take(_merge(raised_in_finally))
            self._record_exc_point(state)
        return True

    def bind(
        self,
        target: ast.AST,
        value: Any,
        state: _State,
        *,
        alias_ids: set[int] | None = None,
        value_alias_ids: set[int] | None = None,
    ) -> None:
        self._record_built(value)
        if isinstance(target, ast.Name):
            self.functions.pop(target.id, None)  # no longer the def that was bound to this name
            state.symbols[target.id] = value
            if alias_ids:
                state.aliases[target.id] = set(alias_ids)
            else:
                state.aliases.pop(target.id, None)
            if value_alias_ids:
                state.value_aliases[target.id] = set(value_alias_ids)
            else:
                state.value_aliases.pop(target.id, None)
            if target.id in _CONVENTIONAL:
                state.found[f"assigned:{_CONVENTIONAL[target.id]}"] = value
            self._record_exc_point(state)
        elif isinstance(target, (ast.Tuple, ast.List)):
            parts = list(value) if isinstance(value, (list, tuple)) else None
            starred = any(isinstance(el, ast.Starred) for el in target.elts)
            if parts is None or starred or len(parts) != len(target.elts):
                elem_ids = _all_tracked_ids(value) | set(alias_ids or ()) | set(value_alias_ids or ())
                for el in target.elts:
                    inner = el.value if isinstance(el, ast.Starred) else el
                    self.bind(inner, UNRESOLVED, state, alias_ids=elem_ids)
            else:
                extra_ids = set(alias_ids or ()) | set(value_alias_ids or ())
                for el, part in zip(target.elts, parts):
                    if part == UNRESOLVED:
                        self.bind(el, part, state, alias_ids=extra_ids or None)
                    elif extra_ids and isinstance(part, (list, tuple, dict, _Built)):
                        part_vids = extra_ids - _all_tracked_ids(part)
                        self.bind(el, part, state, value_alias_ids=part_vids or None)
                    else:
                        self.bind(el, part, state)
        elif isinstance(target, (ast.Subscript, ast.Attribute)):
            self.invalidate(self._mutable_target_ids(target.value, state), state)
            # Storing a tracked object on an attribute or subscript escapes it into an
            # untracked container/object whose subsequent reads aren't followed.
            rhs_ids = _all_tracked_ids(value, include_self=True) | set(alias_ids or ()) | set(value_alias_ids or ())
            if rhs_ids:
                self.invalidate(rhs_ids, state)

    def _check_noncall_attribute(
        self,
        node: ast.Attribute,
        state: _State,
        built: dict[int, Any] | None = None,
    ) -> None:
        """Invalidate tracked objects whose method or lenstronomy attribute is read without calling."""
        lenstronomy_ids = (
            self._mutable_target_ids(node.value, state, built) | self._expr_aliases(node.value, state)
        ) & self._lenstronomy_ids
        if lenstronomy_ids:
            self.invalidate(lenstronomy_ids, state)
            if node.attr == "image":
                state.found["rendered"] = UNRESOLVED
                self._record_exc_point(state)
            return
        if node.attr in _READONLY_SCALAR_ATTRS or node.attr in _MUTABLE_ATTR_VIEWS:
            return
        if node.attr in _SAFE_READONLY_CONTAINER_METHODS:
            nested = self._expr_tracked_ids(node.value, state, built, include_self=False)
            if nested:
                self.invalidate(nested, state)
            return
        ids = (
            self._mutable_target_ids(node.value, state, built)
            | self._expr_tracked_ids(node.value, state, built, include_self=True)
        )
        if ids:
            self.invalidate(ids, state)

    def _escape_call_args(
        self,
        call: ast.Call,
        state: _State,
        built: dict[int, Any] | None = None,
        *,
        include_receiver: bool = False,
    ) -> None:
        escaped: set[int] = set()
        for arg in call.args:
            escaped.update(self._expr_tracked_ids(arg, state, built, include_self=True))
        for kw in call.keywords:
            escaped.update(self._expr_tracked_ids(kw.value, state, built, include_self=True))
        if include_receiver and isinstance(call.func, ast.Attribute):
            escaped.update(self._mutable_target_ids(call.func.value, state, built))
            escaped.update(self._expr_tracked_ids(call.func.value, state, built, include_self=True))
        if escaped:
            self.invalidate(escaped, state)

    def calls(
        self,
        node: ast.AST,
        state: _State,
        built: dict[int, Any] | None = None,
        *,
        in_loop_iter: bool = False,
        walrus_state: _State | None = None,
    ) -> bool:
        """Follow the calls in an expression or simple statement; True if one never returns."""
        if isinstance(node, ast.Lambda):
            a = node.args
            for expr in (*a.defaults, *(d for d in a.kw_defaults if d is not None)):
                if self.calls(expr, state, built, walrus_state=walrus_state):
                    return True
            self._capture_defaults(self.lambda_def(node), state, built)
            # The body runs only when called, perhaps later or elsewhere: what it changes counts now.
            self.escape_function(self.lambda_def(node), state)
            return False
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in self.functions:
            self.escape_function(self.functions[node.id], state)  # used other than as a direct call
            return False
        if isinstance(node, ast.NamedExpr):
            if self.calls(node.value, state, built, walrus_state=walrus_state):
                return True
            value = _resolve(node.value, state.symbols, self._alloc, built, state.mutated, self.bound_names)
            alias_ids = self._expr_aliases(node.value, state) if value == UNRESOLVED else set()
            value_alias_ids = self._expr_value_aliases(node.value, state) - _all_tracked_ids(value)
            self.bind(node.target, value, state, alias_ids=alias_ids, value_alias_ids=value_alias_ids)
            if walrus_state is not None and walrus_state is not state:
                # Walrus inside a comprehension binds in the enclosing scope (0 or more iterations).
                after = walrus_state.copy()
                saved_iso = self._isolated_scope_depth
                self._isolated_scope_depth = self._walrus_iso_depth
                try:
                    self.bind(node.target, value, after, alias_ids=alias_ids, value_alias_ids=value_alias_ids)
                finally:
                    self._isolated_scope_depth = saved_iso
                walrus_state.take(_merge([walrus_state, after]))
            return False
        if isinstance(node, ast.Compare) and len(node.ops) > 1:
            # In a < b < c, a and b always run; each later operand runs only if
            # every comparison before it was true.
            operands = [node.left, *node.comparators]
            for operand in operands[:2]:
                if self.calls(operand, state, built, walrus_state=walrus_state):
                    return True
            certain = True
            for i in range(2, len(operands)):
                left, right = operands[i - 2], operands[i - 1]
                truth = None
                if isinstance(left, ast.Constant) and isinstance(right, ast.Constant):
                    link = ast.Compare(left=left, ops=[node.ops[i - 2]], comparators=[right])
                    truth = _truth(link, state.symbols, self.bound_names)
                if truth is False:
                    break
                certain = certain and truth is True
                if certain:
                    if self.calls(operands[i], state, built, walrus_state=walrus_state):
                        return True
                else:
                    branch = state.copy()
                    if not self.calls(operands[i], branch, built, walrus_state=walrus_state):
                        state.take(_merge([state, branch]))
                    else:
                        self.invalidate(branch.mutated, state)
            return False
        if isinstance(node, ast.BoolOp):
            if self.calls(node.values[0], state, built, walrus_state=walrus_state):
                return True
            decisive = isinstance(node.op, ast.Or)
            first_truth = _truth(node.values[0], state.symbols, self.bound_names)
            if first_truth is decisive:
                return False
            for operand in node.values[1:]:
                if first_truth is (not decisive):
                    if self.calls(operand, state, built, walrus_state=walrus_state):
                        return True
                    first_truth = _truth(operand, state.symbols, self.bound_names)
                    if first_truth is decisive:
                        return False
                else:
                    branch = state.copy()
                    if not self.calls(operand, branch, built, walrus_state=walrus_state):
                        state.take(_merge([state, branch]))
                    else:
                        self.invalidate(branch.mutated, state)
            return False
        if isinstance(node, ast.IfExp):
            if self.calls(node.test, state, built, walrus_state=walrus_state):
                return True
            cond = _truth(node.test, state.symbols, self.bound_names)
            if cond is True:
                return self.calls(node.body, state, built, walrus_state=walrus_state)
            if cond is False:
                return self.calls(node.orelse, state, built, walrus_state=walrus_state)
            b_true, b_false = state.copy(), state.copy()
            e_true = self.calls(node.body, b_true, built, walrus_state=walrus_state)
            e_false = self.calls(node.orelse, b_false, built, walrus_state=walrus_state)
            through = [p for ended, p in ((e_true, b_true), (e_false, b_false)) if not ended]
            if not through:
                return True
            state.take(_merge(through))
            return False
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            enclosing = walrus_state if walrus_state is not None else state
            prev_walrus_iso = self._walrus_iso_depth
            if walrus_state is None:
                self._walrus_iso_depth = self._isolated_scope_depth
            comp = state.copy()
            self._isolated_scope_depth += 1
            self._global_writes.append(set())
            self._nonlocal_writes.append(set())
            try:
                for gen in node.generators:
                    if self.calls(gen.iter, comp, built, in_loop_iter=True, walrus_state=enclosing):
                        self.invalidate(comp.mutated, state)
                        state.found = _merge([state, comp]).found
                        return True
                    self._bind_loop_target(gen.target, gen.iter, comp)
                    for cond in gen.ifs:
                        if self.calls(cond, comp, built, walrus_state=enclosing):
                            self.invalidate(comp.mutated, state)
                            state.found = _merge([state, comp]).found
                            return True
                elements = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
                comp_ids: set[int] = set()
                for elem in elements:
                    if self.calls(elem, comp, built, walrus_state=enclosing):
                        self.invalidate(comp.mutated, state)
                        state.found = _merge([state, comp]).found
                        return True
                    comp_ids.update(self._expr_tracked_ids(elem, comp, built, include_self=True))
            finally:
                self._isolated_scope_depth -= 1
                self._walrus_iso_depth = prev_walrus_iso
                comp_globals = self._global_writes.pop()
                if self._global_writes:
                    self._global_writes[-1].update(comp_globals)
                comp_nonlocals = self._nonlocal_writes.pop()
                if self._nonlocal_writes:
                    self._nonlocal_writes[-1].update(comp_nonlocals)
            self._comp_value_ids[id(node)] = comp_ids
            self.invalidate(comp.mutated, state)
            state.found = _merge([state, comp]).found
            for name in comp_globals | {n for n, _ in comp_nonlocals}:
                state.symbols[name] = UNRESOLVED
                state.aliases.pop(name, None)
                state.value_aliases.pop(name, None)
            return False
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                recv_iter = in_loop_iter and node.func.attr in ("keys", "values", "items")
                if self.calls(node.func.value, state, built, in_loop_iter=recv_iter, walrus_state=walrus_state):
                    return True
                for arg in node.args:
                    if self.calls(arg, state, built, walrus_state=walrus_state):
                        return True
                for kw in node.keywords:
                    if self.calls(kw.value, state, built, walrus_state=walrus_state):
                        return True
            else:
                direct = isinstance(node.func, ast.Name) and node.func.id in self.functions
                if not direct and self.calls(node.func, state, built, walrus_state=walrus_state):
                    return True
                arg_iter = in_loop_iter and (
                    _is_modeled_loop_iter_call(node, self.bound_names)
                    or (
                        isinstance(node.func, ast.Name)
                        and node.func.id in _ITER_WRAPPERS
                        and node.func.id not in self.bound_names
                        and len(node.args) == 1
                        and not node.keywords
                        and not isinstance(node.args[0], ast.Starred)
                    )
                )
                for arg in node.args:
                    if self.calls(arg, state, built, in_loop_iter=arg_iter, walrus_state=walrus_state):
                        return True
                for kw in node.keywords:
                    if self.calls(kw.value, state, built, walrus_state=walrus_state):
                        return True
            return self.call(node, state, built, in_loop_iter=in_loop_iter)
        # Python evaluates RHS before LHS target expressions in assignments.
        if isinstance(node, ast.Assign):
            children = [node.value, *node.targets]
        elif isinstance(node, ast.AnnAssign):
            children = ([node.value] if node.value is not None else []) + [node.target]
        else:
            children = list(ast.iter_child_nodes(node))
        for child in children:
            if self.calls(child, state, built, walrus_state=walrus_state):
                return True
        if isinstance(node, (ast.Yield, ast.YieldFrom)) and node.value is not None:
            self.invalidate(self._expr_tracked_ids(node.value, state, built, include_self=True), state)
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            self._check_noncall_attribute(node, state, built)
        return False

    def _first_arg_target_ids(
        self,
        call: ast.Call,
        state: _State,
        built: dict[int, Any] | None = None,
    ) -> set[int]:
        if not call.args:
            return set()
        first_arg = call.args[0]
        if isinstance(first_arg, ast.Starred):
            arg_val = _resolve(
                first_arg.value, state.symbols, built=built, mutated=state.mutated, bound=self.bound_names
            )
            return (
                _all_tracked_ids(arg_val, include_self=True)
                | self._expr_aliases(first_arg.value, state)
                | self._expr_value_aliases(first_arg.value, state)
            )
        return self._mutable_target_ids(first_arg, state, built)

    def _handle_getattr_call(
        self,
        call: ast.Call,
        state: _State,
        built: dict[int, Any] | None = None,
    ) -> None:
        """Allow only getattr(plain_container, '<readonly>') with no nested tracked objects."""
        if len(call.args) < 2 or call.keywords or any(isinstance(a, ast.Starred) for a in call.args):
            self._escape_call_args(call, state, built)
            return
        for extra in call.args[2:]:
            extra_ids = self._expr_tracked_ids(extra, state, built, include_self=True)
            if extra_ids:
                self.invalidate(extra_ids, state)
        obj_node, attr_node = call.args[0], call.args[1]
        attr_val = _resolve(attr_node, state.symbols, built=built, mutated=state.mutated, bound=self.bound_names)
        obj_ids = self._expr_tracked_ids(obj_node, state, built, include_self=True)
        if obj_ids & self._lenstronomy_ids:
            self.invalidate(obj_ids & self._lenstronomy_ids, state)
            if attr_val == "image" or (attr_val == UNRESOLVED and (obj_ids & self._image_model_ids)):
                state.found["rendered"] = UNRESOLVED
                self._record_exc_point(state)
            return
        if isinstance(attr_val, str) and attr_val in _SAFE_READONLY_CONTAINER_METHODS:
            if attr_val in ("get", "values", "items", "copy"):
                nested = self._expr_tracked_ids(obj_node, state, built, include_self=False)
                if nested:
                    self.invalidate(nested, state)
            elif attr_val == "keys":
                obj_val = _resolve(obj_node, state.symbols, built=built, mutated=state.mutated, bound=self.bound_names)
                if obj_val == UNRESOLVED:
                    nested = self._expr_tracked_ids(obj_node, state, built, include_self=False)
                    if nested:
                        self.invalidate(nested, state)
            return
        self._escape_call_args(call, state, built)

    def call(
        self,
        call: ast.Call,
        state: _State,
        built: dict[int, Any] | None = None,
        *,
        in_loop_iter: bool = False,
    ) -> bool:
        name = _call_name(call)
        shadowed = (
            isinstance(call.func, ast.Name) and call.func.id in self._shadowed_builders
        ) or (
            isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id in self._shadowed_builders
        )
        if name in _BUILDERS and not shadowed:
            self._model_builder_call(call, name, state, built)
            modeled = True
        elif name == "image" and isinstance(call.func, ast.Attribute):
            self._model_image_call(call, state, built)
            modeled = True
        else:
            modeled = self._model_other_call(call, name, state, built, in_loop_iter)
        self._invalidate_out_argument(call, state, built)
        if self._record_exit(call, state):
            return True
        if isinstance(call.func, ast.Name) and call.func.id in self.functions:
            fn = self.functions[call.func.id]
            if _runs_later(fn):
                # The call only creates a generator or coroutine: the body runs when that is
                # advanced or awaited, if ever, with the names as they are then.
                self._escape_call_args(call, state, built)
                self.escape_function(fn, state)
                return False
            return self.run(fn, call, state, built)
        if not modeled and not self._is_safe_unmodeled_builtin(call, state, built, in_loop_iter):
            self._escape_call_args(call, state, built, include_receiver=True)
            self.run_escaped(state)
        return False

    def _model_builder_call(self, call: ast.Call, name: str, state: _State, built: dict[int, Any] | None) -> None:
        """Record a lenstronomy builder call (ImageData(...), LensModel(...), ...)."""
        found = state.found
        key = f"built:{name}"
        previous = found.get(key, ())
        obj = _build(call, state.symbols, self._alloc, built, state.mutated, self.bound_names)
        self._record_built(obj)
        if built is not None:
            built[id(call)] = obj
        found[key] = UNRESOLVED if previous == UNRESOLVED else previous + (obj,)
        self._record_exc_point(state)

    def _model_image_call(self, call: ast.Call, state: _State, built: dict[int, Any] | None) -> None:
        """Record a render call, <receiver>.image(...)."""
        found = state.found
        recv_val = _resolve(call.func.value, state.symbols, self._alloc, built, state.mutated, self.bound_names)
        args = _arguments(
            call, state.symbols, _PARAMETERS["image"], self._alloc, built, state.mutated, self.bound_names
        )
        found["rendered"] = {
            "kwargs_lens": args.get("kwargs_lens", _MISSING),
            "kwargs_source": args.get("kwargs_source", _MISSING),
            "unconvolved": args.get("unconvolved", _RENDER_FLAG_DEFAULTS["unconvolved"]),
            "source_add": args.get("source_add", _RENDER_FLAG_DEFAULTS["source_add"]),
            "image_model": recv_val,
            **{k: args.get(k) for k in _EXTRA_RENDER_KWARGS},
        }
        self._record_exc_point(state)
        if isinstance(recv_val, _Built) and recv_val.kind in _LENSTRONOMY_OBJECTS and recv_val.kind != "ImageModel":
            self.invalidate(set(recv_val.obj_ids), state)

    def _model_other_call(
        self, call: ast.Call, name: str, state: _State, built: dict[int, Any] | None, in_loop_iter: bool
    ) -> bool:
        """Apply the effects of any other method or function call; return whether the call is modeled."""
        modeled = False
        handled_method = False
        if isinstance(call.func, ast.Attribute):
            modeled, handled_method = self._model_method_call(call, name, state, built, in_loop_iter)
        if not handled_method and name in _MUTATING_FUNCS and call.args:
            mut_ids = self._first_arg_target_ids(call, state, built)
            if mut_ids:
                self.invalidate(mut_ids, state)
                modeled = True
        return modeled

    def _model_method_call(
        self, call: ast.Call, name: str, state: _State, built: dict[int, Any] | None, in_loop_iter: bool
    ) -> tuple[bool, bool]:
        """Apply the effects of <receiver>.<name>(...); return (modeled, handled_method)."""
        recv = call.func.value
        recv_name = recv.attr if isinstance(recv, ast.Attribute) else (
            recv.id if isinstance(recv, ast.Name) else ""
        )
        if name in _MUTATING_METHODS:
            handled_method = False
            if recv_name in _UNBOUND_MUTATOR_TYPES and call.args:
                method_ids = self._first_arg_target_ids(call, state, built)
            else:
                method_ids = self._mutable_target_ids(recv, state, built)
            if method_ids:
                self.invalidate(method_ids, state)
                handled_method = True
            # Any tracked object passed into a mutating container call (e.g. bag.append(d),
            # box[0].update({'a': d}), d_type.update(d, ...)) escapes into the receiver.
            self._escape_call_args(call, state, built, include_receiver=False)
            return handled_method or name not in _MUTATING_FUNCS, handled_method
        # Any method call on a tracked lenstronomy object other than image()
        # makes that object unresolved.
        if recv_name in _LENSTRONOMY_OBJECTS and call.args:
            target_ids = self._first_arg_target_ids(call, state, built) & self._lenstronomy_ids
        else:
            target_ids = (
                self._mutable_target_ids(recv, state, built) | self._expr_aliases(recv, state)
            ) & self._lenstronomy_ids
        if target_ids:
            self.invalidate(target_ids, state)
            return True, False
        if name in _SAFE_READONLY_CONTAINER_METHODS:
            return self._model_readonly_container_call(call, name, recv, state, built, in_loop_iter), False
        return False, False

    def _model_readonly_container_call(
        self,
        call: ast.Call,
        name: str,
        recv: ast.expr,
        state: _State,
        built: dict[int, Any] | None,
        in_loop_iter: bool,
    ) -> bool:
        """Model get/keys/values/items/count/index/copy on a container; return whether it is modeled."""
        if name in ("keys", "values", "items", "copy"):
            if call.args or call.keywords:
                return False
            if name in ("values", "items") and not in_loop_iter:
                self.invalidate(self._dict_value_ids(recv, state), state)
            elif name == "keys" and not in_loop_iter:
                recv_val = _resolve(
                    recv, state.symbols, built=built, mutated=state.mutated, bound=self.bound_names
                )
                is_known_dict = isinstance(recv_val, dict) or (
                    isinstance(recv_val, _Built) and recv_val.kind == "data_configure_simple"
                )
                if not is_known_dict:
                    self.invalidate(self._dict_value_ids(recv, state), state)
            return True
        if call.keywords or any(isinstance(a, ast.Starred) for a in call.args):
            return False
        recv_val = _resolve(
            recv, state.symbols, built=built, mutated=state.mutated, bound=self.bound_names
        )
        is_tracked_recv = bool(self._expr_tracked_ids(recv, state, built, include_self=True))
        if name == "get":
            is_known_dict = isinstance(recv_val, dict) or (
                isinstance(recv_val, _Built) and recv_val.kind == "data_configure_simple"
            )
            return bool((is_known_dict or is_tracked_recv) and 1 <= len(call.args) <= 2)
        if name in ("count", "index"):
            return bool(
                (recv_val != UNRESOLVED and isinstance(recv_val, (list, tuple, str)))
                or is_tracked_recv
            )
        return False

    def _invalidate_out_argument(self, call: ast.Call, state: _State, built: dict[int, Any] | None) -> None:
        """A tracked data value passed as out= (e.g. np.add(a, b, out=x)) is overwritten."""
        for kw in call.keywords:
            if kw.arg == "out":
                out_ids = self._mutable_target_ids(kw.value, state, built) & self._data_value_ids
                if out_ids:
                    self.invalidate(out_ids, state)

    def _record_exit(self, call: ast.Call, state: _State) -> bool:
        """Record a program exit at this call; return True when the call always exits."""
        exit_kind = _exit_kind(call, self.shadowed_exits)
        if exit_kind == "soft":
            self.program_exits.append(state.copy())
            return True
        if exit_kind == "hard":
            self.hard_exits.append(state.copy())
            return True
        maybe_exit = _exit_kind(call)
        if maybe_exit is not None:
            self.maybe_exited = True
            (self.program_exits if maybe_exit == "soft" else self.hard_exits).append(state.copy())
        return False

    def _is_safe_unmodeled_builtin(
        self, call: ast.Call, state: _State, built: dict[int, Any] | None, in_loop_iter: bool
    ) -> bool:
        """True when an unmodeled call is a builtin that lets no tracked object escape.

        getattr(...) calls are handled here as well.
        """
        if not (isinstance(call.func, ast.Name) and call.func.id not in self.bound_names):
            return False
        if call.func.id in _SAFE_PURE_BUILTINS:
            return True
        if in_loop_iter and _is_modeled_loop_iter_call(call, self.bound_names):
            return True
        if call.func.id == "getattr":
            self._handle_getattr_call(call, state, built)
            return True
        if (call.func.id in _COPY_BUILTINS and len(call.args) == 1
                and not isinstance(call.args[0], ast.Starred)):
            arg0 = call.args[0]
            arg_val = _resolve(
                arg0, state.symbols, built=built, mutated=state.mutated, bound=self.bound_names
            )
            if not call.keywords:
                is_modeled_copy = (
                    (call.func.id in ("list", "tuple") and (
                        isinstance(arg_val, (list, tuple))
                        or self._is_flat_container_expr(arg0, state)
                    ))
                    or (call.func.id == "dict" and (
                        isinstance(arg_val, dict)
                        or (isinstance(arg_val, _Built) and arg_val.kind == "data_configure_simple")
                        or self._is_flat_container_expr(arg0, state, dicts_only=True)
                    ))
                    or not self._expr_tracked_ids(arg0, state, built, include_self=True)
                )
                return bool(is_modeled_copy or (in_loop_iter and call.func.id in _ITER_WRAPPERS))
            return bool(
                call.func.id == "dict"
                and (
                    self._is_flat_container_expr(arg0, state, dicts_only=True)
                    or not self._expr_tracked_ids(arg0, state, built, include_self=True)
                )
                and all(
                    (self._is_flat_container_expr(kw.value, state, dicts_only=True)
                     if kw.arg is None else False)
                    or not self._expr_tracked_ids(kw.value, state, built, include_self=True)
                    for kw in call.keywords
                )
            )
        return bool(
            call.func.id == "dict" and not call.args and call.keywords
            and all(
                (self._is_flat_container_expr(kw.value, state, dicts_only=True)
                 if kw.arg is None else False)
                or not self._expr_tracked_ids(kw.value, state, built, include_self=True)
                for kw in call.keywords
            )
        )

    def _restore_functions(
        self,
        saved: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
        shared: set[str],
    ) -> set[str]:
        """Restore ``self.functions`` to ``saved``, dropping any ``shared`` entries that changed."""
        changed = {name for name in shared if self.functions.get(name) is not saved.get(name)}
        self.functions = saved
        for name in changed:
            self.functions.pop(name, None)
        return changed

    def run(
        self,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        call: ast.Call,
        state: _State,
        built: dict[int, Any] | None = None,
        *,
        escaped: bool = False,
    ) -> bool:
        """Run a called function's body in its own scope; what it builds still counts.

        ``escaped`` means the caller is unknown, so every parameter is unresolved, defaults included.

        Returns True when the function never returns (every path raises or exits).
        """
        if fn.name in self.active or len(self.active) >= _MAX_CALL_DEPTH:
            self._escape_call_args(call, state, built)
            cut_globals, cut_nonlocals, cut_reads, cut_reached = _reachable_shared_writes(fn, self.functions)
            escaped_ids: set[int] = set()
            for name in cut_reads:
                escaped_ids.update(
                    self._expr_tracked_ids(ast.Name(id=name, ctx=ast.Load()), state, built, include_self=True)
                )
            for fn_id in cut_reached:
                for ids in self._default_ids.get(fn_id, {}).values():
                    escaped_ids.update(ids)
            if escaped_ids:
                self.invalidate(escaped_ids, state)
            if self._global_writes:
                self._global_writes[-1].update(cut_globals)
            if self._nonlocal_writes:
                self._nonlocal_writes[-1].update(cut_nonlocals)
            for name in cut_globals | {n for n, _ in cut_nonlocals}:
                self.functions.pop(name, None)
                state.symbols[name] = UNRESOLVED
                state.aliases.pop(name, None)
                state.value_aliases.pop(name, None)
            return False
        a = fn.args
        positional = [p.arg for p in (*a.posonlyargs, *a.args)]
        given = _arguments(call, state.symbols, tuple(positional), self._alloc, built, state.mutated, self.bound_names)
        for v in given.values():
            self._record_built(v)
        local = _State(state.symbols, state.found, aliases=state.aliases, value_aliases=state.value_aliases)
        local.walked = dict(state.walked)  # what is already walked for these names stays walked
        defaults = dict(zip(positional[len(positional) - len(a.defaults):], a.defaults))
        defaults.update({p.arg: d for p, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None})
        captured = self._default_ids.get(id(fn), {})
        captured_values = self._default_values.get(id(fn), {})

        # Collect alias ids for arguments passed by position, keyword, *, or **.
        arg_aliases: dict[str, set[int]] = {}
        arg_value_aliases: dict[str, set[int]] = {}
        starred_ids: set[int] = set()
        seen_star = False
        for i, arg in enumerate(call.args):
            if isinstance(arg, ast.Starred):
                seen_star = True
                starred_ids.update(self._mutable_target_ids(arg.value, state, built))
                starred_ids.update(
                    _all_tracked_ids(_resolve(arg.value, state.symbols, bound=self.bound_names), include_self=True)
                )
                starred_ids.update(self._expr_aliases(arg.value, state))
                starred_ids.update(self._expr_value_aliases(arg.value, state))
            elif not seen_star and i < len(positional):
                arg_aliases[positional[i]] = self._expr_aliases(arg, state)
                arg_value_aliases[positional[i]] = self._expr_value_aliases(arg, state)
        kw_star_ids: set[int] = set()
        for kw in call.keywords:
            if kw.arg is not None:
                arg_aliases[kw.arg] = self._expr_aliases(kw.value, state)
                arg_value_aliases[kw.arg] = self._expr_value_aliases(kw.value, state)
            else:
                kw_star_ids.update(self._mutable_target_ids(kw.value, state, built))
                kw_star_ids.update(
                    _all_tracked_ids(_resolve(kw.value, state.symbols, bound=self.bound_names), include_self=True)
                )
                kw_star_ids.update(self._expr_aliases(kw.value, state))
                kw_star_ids.update(self._expr_value_aliases(kw.value, state))

        for p in (*positional, *(k.arg for k in a.kwonlyargs)):
            local.aliases.pop(p, None)
            local.value_aliases.pop(p, None)
            if p in given:
                local.symbols[p] = given[p]
                if given[p] == UNRESOLVED:
                    p_ids = set(arg_aliases.get(p, ()))
                    if p not in arg_aliases:
                        if p in positional and seen_star:
                            p_ids.update(starred_ids)
                        p_ids.update(kw_star_ids)
                    if p_ids:
                        local.aliases[p] = p_ids
                p_vids = set(arg_value_aliases.get(p, ())) - _all_tracked_ids(given[p])
                if p_vids:
                    local.value_aliases[p] = p_vids
            elif p in defaults and not escaped and (
                p in captured_values
                or p not in captured
                or captured[p] == self._default_target_ids(defaults[p], state, built)
            ):
                if p in captured_values:
                    # A scalar has no tracked objects, so the ids can't tell whether a name the
                    # default reads was rebound; use the value it had when the def ran (or
                    # UNRESOLVED, if it wasn't known then).
                    default_val = captured_values[p]
                else:
                    default_val = _resolve(
                        defaults[p], state.symbols, self._alloc, built, state.mutated, self.bound_names
                    )
                    self._record_built(default_val)
                local.symbols[p] = default_val
                if _has_unresolved(default_val):
                    # The value is unknown, but the objects it may hold are not: an edit
                    # through the parameter can still reach them.
                    d_ids = (
                        set(captured[p]) if p in captured
                        else self._default_target_ids(defaults[p], state, built)
                    )
                    if d_ids:
                        local.aliases[p] = d_ids
            else:
                local.symbols[p] = UNRESOLVED
                if p in defaults:
                    # An unknown caller may leave the default in place, and the default is
                    # the object itself, so editing the parameter edits what it was built from.
                    # That is the object the default held when the def ran: a name it reads
                    # may have been rebound since.
                    d_ids = (
                        set(captured[p]) if p in captured
                        else self._default_target_ids(defaults[p], state, built)
                    )
                    if d_ids:
                        local.aliases[p] = d_ids
        if a.vararg is not None:
            local.symbols[a.vararg.arg] = UNRESOLVED
            local.value_aliases.pop(a.vararg.arg, None)
            var_ids = set(starred_ids)
            for arg in call.args[len(positional):]:
                inner = arg.value if isinstance(arg, ast.Starred) else arg
                var_ids.update(self._mutable_target_ids(inner, state, built))
                var_ids.update(
                    _all_tracked_ids(_resolve(inner, state.symbols, bound=self.bound_names), include_self=True)
                )
                var_ids.update(self._expr_aliases(inner, state))
                var_ids.update(self._expr_value_aliases(inner, state))
            if var_ids:
                local.aliases[a.vararg.arg] = var_ids
            else:
                local.aliases.pop(a.vararg.arg, None)
        if a.kwarg is not None:
            local.symbols[a.kwarg.arg] = UNRESOLVED
            local.value_aliases.pop(a.kwarg.arg, None)
            named = set(positional) | {k.arg for k in a.kwonlyargs}
            kw_ids = set(kw_star_ids)
            for kw in call.keywords:
                if kw.arg is None or kw.arg not in named:
                    kw_ids.update(self._mutable_target_ids(kw.value, state, built))
                    kw_ids.update(
                        _all_tracked_ids(_resolve(kw.value, state.symbols, bound=self.bound_names), include_self=True)
                    )
                    kw_ids.update(self._expr_aliases(kw.value, state))
                    kw_ids.update(self._expr_value_aliases(kw.value, state))
            if kw_ids:
                local.aliases[a.kwarg.arg] = kw_ids
            else:
                local.aliases.pop(a.kwarg.arg, None)
        fn_globals = frozenset(n for node in ast.walk(fn) if isinstance(node, ast.Global) for n in node.names)
        fn_nonlocal_pairs = _propagated_nonlocals(fn)
        fn_nonlocals = frozenset(name for name, _ in fn_nonlocal_pairs)
        fn_locals = frozenset(_direct_local_bindings(fn))
        shared = set(fn_globals | fn_nonlocals)
        self._global_writes.append(set(fn_globals))
        self._nonlocal_writes.append(set(fn_nonlocal_pairs))
        self._frame_defs.append([])
        saved_functions = dict(self.functions)
        self.active.append(fn.name)
        self._call_frames.append((fn_globals, fn_nonlocals, fn_locals, self._isolated_scope_depth))
        self.returns.append([])
        ended = self.block(fn.body, local)
        paths = self.returns.pop() + ([] if ended else [local])
        self._call_frames.pop()
        self.active.pop()
        frame_defs = self._frame_defs.pop()
        if self._frame_defs:
            self._frame_defs[-1].extend(frame_defs)
        functions_changed = self.functions != saved_functions
        propagated_globals = self._global_writes.pop()
        if self._global_writes:
            self._global_writes[-1].update(propagated_globals)
        propagated_nonlocals = self._nonlocal_writes.pop()
        nested_scopes = {
            id(n)
            for n in ast.walk(fn)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n is not fn
        }
        propagated_nonlocals = {
            (name, decl_id)
            for name, decl_id in propagated_nonlocals
            if not (name in fn_locals and decl_id in nested_scopes)
        }
        if self._nonlocal_writes:
            self._nonlocal_writes[-1].update(propagated_nonlocals)
        shared |= propagated_globals | {name for name, _ in propagated_nonlocals}
        changed_shared = self._restore_functions(saved_functions, shared)
        if functions_changed:
            self._defs += 1
        if not paths:
            # It never returns, but what it changed and rendered before raising still counts.
            state.found = local.found
            self.invalidate(local.mutated, state)
            self._record_exc_point(state)
            return True
        final = _merge(paths)
        state.walked = final.walked
        state.found = final.found
        self.invalidate(final.mutated, state)
        overwritten_globals = (propagated_globals - fn_globals) & fn_locals
        _copy_shared_bindings(shared - overwritten_globals, final, state)
        for name in overwritten_globals:
            state.symbols[name] = UNRESOLVED
            state.aliases.pop(name, None)
            state.value_aliases.pop(name, None)
        for d in frame_defs:
            if d.name in changed_shared:
                self.escape_function(d, state)
        self._record_exc_point(state)
        return False


def _is_literal_expression(node: ast.AST) -> bool:
    """Whether an expression can be evaluated without executing user code."""
    try:
        ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return False
    return True


def _direct_globals(stmts: list[ast.stmt]) -> set[str]:
    """Return names declared ``global`` directly in ``stmts`` (not nested defs/classes)."""
    names: set[str] = set()
    stack: list[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, ast.Global):
            names.update(node.names)
        else:
            stack.extend(ast.iter_child_nodes(node))
    return names


def _copy_shared_bindings(names: set[str], src: _State, dst: _State) -> None:
    """Copy ``global``/``nonlocal`` variable bindings from ``src`` back to ``dst``."""
    for name in names:
        if name in src.symbols:
            dst.symbols[name] = src.symbols[name]
            if name in src.aliases:
                dst.aliases[name] = set(src.aliases[name])
            else:
                dst.aliases.pop(name, None)
            if name in src.value_aliases:
                dst.value_aliases[name] = set(src.value_aliases[name])
            else:
                dst.value_aliases.pop(name, None)
            if name in _CONVENTIONAL:
                dst.found[f"assigned:{_CONVENTIONAL[name]}"] = src.symbols[name]
        else:
            dst.symbols.pop(name, None)
            dst.aliases.pop(name, None)
            dst.value_aliases.pop(name, None)
            if name in _CONVENTIONAL:
                dst.found.pop(f"assigned:{_CONVENTIONAL[name]}", None)


def _exit_kind(call: ast.Call, shadowed: frozenset[str] = frozenset()) -> str | None:
    """'soft' for sys.exit/exit/quit (runs finally); 'hard' for os._exit (skips finally)."""
    func = call.func
    if isinstance(func, ast.Name) and func.id in ("exit", "quit") and func.id not in shadowed:
        return "soft"
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id not in shadowed:
        if (func.value.id, func.attr) == ("sys", "exit"):
            return "soft"
        if (func.value.id, func.attr) == ("os", "_exit"):
            return "hard"
    return None


def _only(built: Any) -> Any:
    """The one object of a kind the script builds: None if none, UNRESOLVED if several differ."""
    if built is None or built == UNRESOLVED:
        return built
    distinct: list[Any] = []
    for b in built:
        if b not in distinct:
            distinct.append(b)
    return distinct[0] if len(distinct) == 1 else UNRESOLVED


def _component(image_model: Any, role: str, kind: str, found: dict[str, Any]) -> Any:
    """The ``kind`` object the rendering ImageModel was given as ``role``.

    Only a script that builds no ImageModel at all falls back to the one ``kind``
    object it builds. An argument the check cannot follow, or an ImageModel it
    cannot identify, leaves the component UNRESOLVED rather than guessing.
    """
    if isinstance(image_model, _Built):
        given = image_model.fields[role]
        if given is None:
            return _MISSING
        return given if isinstance(given, _Built) and given.kind == kind else UNRESOLVED
    if image_model == UNRESOLVED:
        return UNRESOLVED
    return _only(found.get(f"built:{kind}"))


def extract_lenstronomy_inputs(code: str) -> _Extracted:
    """Walk the script and recover the lenstronomy input values."""
    tree = ast.parse(code)
    if _has_dynamic_escape(tree):
        found = _Extracted()
        for attr in _ALL_EXTRACTED_FIELDS:
            setattr(found, attr, UNRESOLVED)
        return found
    state = _State()
    walker = _Walker(
        _bound_names(tree),
        _shadowed_exit_names(tree),
        _numpy_aliases(tree),
        _binding_sites(tree),
    )
    ended = walker.block(tree.body, state)
    # The script ends where it falls off the end or calls sys.exit(); if every path
    # raises (or a shadowed possible exit preceded a raise), keep the walked state too.
    paths = walker.program_exits + walker.hard_exits + ([] if ended and not walker.maybe_exited else [state])
    if paths:
        state = _merge(paths)
    symbols, f = state.symbols, state.found
    found = _Extracted()

    rendered = f.get("rendered")
    image_model: Any = None
    if rendered == UNRESOLVED:
        found.kwargs_lens = found.kwargs_source = image_model = UNRESOLVED
        found.unconvolved = found.source_add = UNRESOLVED
    elif rendered is not None:
        # The arguments of the last image() call outrank same-named assignments.
        found.kwargs_lens, found.kwargs_source = rendered["kwargs_lens"], rendered["kwargs_source"]
        found.unconvolved, found.source_add = rendered["unconvolved"], rendered["source_add"]
        found.extra_render_kwargs = {
            k: _unwrap(rendered[k]) for k in _EXTRA_RENDER_KWARGS if rendered.get(k) is not None
        }
        image_model = rendered["image_model"]
        if not (isinstance(image_model, _Built) and image_model.kind == "ImageModel"):
            image_model = UNRESOLVED  # the image() call's ImageModel cannot be identified
    else:
        found.kwargs_lens = f.get("assigned:kwargs_lens", _MISSING)
        found.kwargs_source = f.get("assigned:kwargs_source", _MISSING)
        image_model = _only(f.get("built:ImageModel"))

    for attr, role, kind in (("lens_model_list", "lens", "LensModel"),
                             ("source_model_list", "source", "LightModel")):
        model = _component(image_model, role, kind, f)
        if isinstance(model, _Built):
            setattr(found, attr, model.fields["models"])
        elif model == UNRESOLVED:
            setattr(found, attr, UNRESOLVED)
        elif model is None:
            setattr(found, attr, f.get(f"assigned:{attr}", _MISSING))

    psf = _component(image_model, "psf", "PSF", f)
    if isinstance(psf, _Built):
        found.psf_type, found.psf_fwhm = psf.fields["psf_type"], psf.fields["fwhm"]
        found.psf_pixel_size = psf.fields["pixel_size"]
    elif psf == UNRESOLVED:
        found.psf_type = found.psf_fwhm = found.psf_pixel_size = UNRESOLVED

    data = _component(image_model, "data", "ImageData", f)
    config = data.fields["config"] if isinstance(data, _Built) else data
    if config is None:  # no ImageModel or ImageData: the only data_configure_simple call
        config = _only(f.get("built:data_configure_simple"))
    for attr, alias in (*_GRID_ALIASES, ("exposure_time", None), ("background_rms", None)):
        if isinstance(config, _Built):
            value = config.fields[attr]  # an explicit or default None is what lenstronomy gets
        elif config is None:  # no call found: fall back to plain assignments
            value = symbols.get(attr, symbols.get(alias, _MISSING) if alias else _MISSING)
        elif config is _MISSING:
            value = _MISSING
        else:
            value = UNRESOLVED
        setattr(found, attr, value)
    for attr in ("lens_model_list", "source_model_list", "kwargs_lens", "kwargs_source"):
        setattr(found, attr, _unwrap(getattr(found, attr)))
    return found


def _render_flag_is_default(flag: str, actual: Any) -> bool:
    if flag == "source_add":
        return actual is True
    return not actual


def _numbers_match(expected: float, actual: Any) -> bool:
    if not isinstance(actual, (int, float)) or isinstance(actual, bool):
        return False
    try:
        # Relative to max(1.0, |expected|), which has two effects: a parameter below 1
        # keeps an absolute tolerance of 1e-6, so a literal written to six decimals
        # still matches; and an expected value below 1e-6 is compared absolutely, so
        # 5e-7 matches 0.0. The same floor is what lets a constant-folded zero such as
        # 0.3 - 0.1 - 0.2 match 0.0, which the omitted-default path in #730 relies on.
        return abs(float(actual) - float(expected)) <= _REL_TOL * max(1.0, abs(float(expected)))
    except OverflowError:
        return False


def _optional_zero_keys(profile: str | None) -> frozenset[str]:
    """Optional profile kwargs that default to 0.0 in lenstronomy."""
    if not profile or profile not in PROFILE_PARAMS:
        return frozenset()
    return frozenset(PROFILE_PARAMS[profile]) - frozenset(REQUIRED_PARAMS.get(profile, ()))


def compare_code_to_params(code: str, params: LensParameterSet) -> CodeParamComparison:
    """Diff the script's lenstronomy inputs against the validated parameter set.

    Extra keys in ``kwargs_lens[i]`` or ``kwargs_source[i]`` that were omitted
    from the validated set are also checked: known optional coordinates
    (``PROFILE_PARAMS[p]`` minus ``REQUIRED_PARAMS[p]``) equal to ``0.0`` pass
    without being added to ``matched``, non-zero literals are ``diverged``,
    runtime values are ``unresolved``, and any other extra key is
    ``unresolved``. ``passed`` requires every checked field to match —
    diverged, missing, and unresolved all block, so a script that computes
    values at runtime cannot silently pass.
    """
    try:
        found = extract_lenstronomy_inputs(code)
    except SyntaxError as exc:
        return CodeParamComparison(
            passed=False, matched=[], diverged=[], missing=["<script>"],
            unresolved=[], messages=[f"script is not parseable: {exc}"],
        )

    matched: list[str] = []
    diverged: list[FieldComparison] = []
    missing: list[str] = []
    unresolved: list[str] = []
    omitted_default_fields: set[str] = set()
    extra_unknown_fields: set[str] = set()

    def record(field: str, expected: Any, actual: Any) -> None:
        if actual is _MISSING:
            missing.append(field)
        elif actual == UNRESOLVED:
            unresolved.append(field)
        elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
            if _numbers_match(expected, actual):
                matched.append(field)
            else:
                diverged.append(
                    FieldComparison(field=field, expected=expected, actual=actual)
                )
        elif expected == actual:
            matched.append(field)
        else:
            diverged.append(FieldComparison(field=field, expected=expected, actual=actual))

    record("lens_model_list", params.lens_model_list, found.lens_model_list)
    record("source_model_list", params.source_model_list, found.source_model_list)

    for label, model_list, expected_kwargs, actual_kwargs in (
        ("kwargs_lens", params.lens_model_list, params.kwargs_lens, found.kwargs_lens),
        ("kwargs_source", params.source_model_list, params.kwargs_source, found.kwargs_source),
    ):
        if actual_kwargs is _MISSING:
            missing.append(label)
            continue
        if actual_kwargs == UNRESOLVED:
            unresolved.append(label)
            continue
        if not isinstance(actual_kwargs, (list, tuple)):
            diverged.append(FieldComparison(field=label, expected=expected_kwargs, actual=actual_kwargs))
            continue
        for i, exp_dict in enumerate(expected_kwargs):
            if i < len(actual_kwargs) and actual_kwargs[i] == UNRESOLVED:
                unresolved.append(f"{label}[{i}]")
                continue
            if i >= len(actual_kwargs) or not isinstance(actual_kwargs[i], dict):
                missing.append(f"{label}[{i}]")
                continue
            for key, exp_val in exp_dict.items():
                field = f"{label}[{i}].{key}"
                record(field, exp_val, actual_kwargs[i].get(key, _MISSING))
            profile = model_list[i] if i < len(model_list) else None
            optional_keys = _optional_zero_keys(profile)
            for key in sorted((k for k in actual_kwargs[i] if k not in exp_dict), key=str):
                field = f"{label}[{i}].{key}"
                actual_val = actual_kwargs[i][key]
                if key in optional_keys:
                    if actual_val == UNRESOLVED:
                        unresolved.append(field)
                    elif not _numbers_match(0.0, actual_val):
                        omitted_default_fields.add(field)
                        diverged.append(FieldComparison(field=field, expected=0.0, actual=actual_val))
                else:
                    if actual_val != UNRESOLVED:
                        extra_unknown_fields.add(field)
                    unresolved.append(field)

    data = params.kwargs_data
    record("numPix", data.numPix, found.numPix)
    record("deltaPix", data.deltaPix, found.deltaPix)
    if data.exposure_time is not None:
        record("exposure_time", data.exposure_time, found.exposure_time)
    if data.background_rms is not None:
        record("background_rms", data.background_rms, found.background_rms)
    for flag, default in _RENDER_FLAG_DEFAULTS.items():
        actual = getattr(found, flag)
        if actual is _MISSING:
            continue
        if actual == UNRESOLVED:
            unresolved.append(flag)
        elif _render_flag_is_default(flag, actual):
            matched.append(flag)
        else:
            diverged.append(FieldComparison(field=flag, expected=default, actual=actual))

    psf = params.kwargs_psf
    for field, expected, actual in (("psf_type", psf.psf_type, found.psf_type),
                                    ("psf_fwhm", psf.fwhm, found.psf_fwhm),
                                    ("psf_pixel_size", psf.pixel_size, found.psf_pixel_size)):
        if expected is not None:
            record(field, expected, actual)

    messages: list[str] = []
    for d in diverged:
        if d.field in omitted_default_fields:
            messages.append(
                f"{d.field}: script uses {d.actual!r} but the validated set leaves it at "
                f"lenstronomy's {d.expected!r} default — omit it or use {d.expected!r}."
            )
        else:
            messages.append(
                f"{d.field}: script uses {d.actual!r} but the validated value is "
                f"{d.expected!r} — use the validated value exactly."
            )
    for f in missing:
        messages.append(
            f"{f}: not found in the script — write it explicitly (raw lenstronomy "
            "with the validated values, not a wrapper that hides them)."
        )
    for f in unresolved:
        if f in extra_unknown_fields:
            messages.append(
                f"{f}: extra key not in the validated set cannot be verified — "
                "remove it or use only the validated profile parameters."
            )
        else:
            messages.append(
                f"{f}: value is computed at runtime and cannot be verified — write the "
                "validated value as a literal."
            )
    extra_messages: list[str] = []
    for name, actual in found.extra_render_kwargs.items():
        if actual == UNRESOLVED:
            extra_messages.append(
                f"{name}: value is computed at runtime and cannot be verified — "
                f"omit {name} or pass None (the validated parameter set does not include it)."
            )
        else:
            extra_messages.append(
                f"{name}: script passes {actual!r}, but the validated parameter set does not "
                f"include {name} — omit it or pass None."
            )
    messages.extend(extra_messages)

    return CodeParamComparison(
        passed=not (diverged or missing or unresolved or extra_messages),
        matched=sorted(matched),
        diverged=diverged,
        missing=sorted(missing),
        unresolved=sorted(unresolved),
        messages=messages,
    )
