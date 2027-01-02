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
Static output-write analysis only follows the writer APIs modeled by this
check. Other writers, including ``io.FileIO``, logging handlers, and
``numpy.savetxt``, may not be detected when their destinations cannot be
resolved.
Static destination analysis may not follow imported or rebound aliases of
NumPy memory-map APIs such as ``numpy.load``, ``numpy.memmap``, and
``numpy.lib.format.open_memmap``. It may also miss destination-taking
filesystem calls when destinations are supplied through keyword arguments or
unpacked ``*args``/``**kwargs``, including imported aliases of those writers
when the destination cannot be resolved.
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
  call, assignments to those names. The other render arguments
  (``kwargs_lens_light``, ``kwargs_ps``, ``kwargs_extinction``,
  ``kwargs_special``) must be absent or ``None``.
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
* PSF kernel: ``PSFBlock`` has no kernel field, so a ``'PIXEL'`` PSF is rendered
  from a ``kernel_point_source`` the check cannot compare to anything. Whenever the
  rendering PSF is ``'PIXEL'``, ``psf_kernel`` is reported UNRESOLVED.
* Builder arguments: ``data_configure_simple``, ``ImageData``, ``PSF``, ``LensModel``,
  ``LightModel`` and ``ImageModel`` take more arguments than the parameter set
  describes (``center_ra``, ``ra_shift``, ``truncation``, ``multi_plane``, ...), and
  ``kwargs_numerics`` holds the arguments of ``Numerics``. Each one the script
  passes, by keyword, by position or through a ``**`` dict, must equal lenstronomy
  1.9.2's default; otherwise it diverges. A name the table does not know, a
  positional argument past the end of the signature, or a value computed at
  runtime is UNRESOLVED, never skipped. ``z_lens`` and ``z_source`` are described
  by the parameter set and left to the redshift check.
"""

from __future__ import annotations

import ast
import builtins
import re
import warnings
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from dlens.schemas._lens_params import CodeParamComparison, FieldComparison, LensParameterSet
from dlens.tools._param_validator import PROFILE_PARAMS, REQUIRED_PARAMS

UNRESOLVED = "<unresolved>"

_REL_TOL = 1e-6

# data_configure_simple's grid arguments: lenstronomy 1.9.2 spelling, 1.14+ spelling.
_GRID_ALIASES = (("numPix", "num_pix"), ("deltaPix", "delta_pix"))

_NO_DEFAULT = object()  # a required argument: there is no default to compare against

# lenstronomy 1.9.2 call signatures, as (name, default) in call order, of the builders
# whose every argument is judged. tests/test_code_param_check.py checks this table
# against the installed lenstronomy when that is exactly 1.9.2.
_BUILDER_SIGNATURES = {
    "data_configure_simple": (
        ("numPix", _NO_DEFAULT), ("deltaPix", _NO_DEFAULT),
        ("exposure_time", None), ("background_rms", None),
        ("center_ra", 0), ("center_dec", 0), ("inverse", False),
    ),
    "PSF": (
        ("psf_type", "NONE"), ("fwhm", None), ("truncation", 5), ("pixel_size", None),
        ("kernel_point_source", None), ("psf_error_map", None),
        ("point_source_supersampling_factor", 1), ("kernel_point_source_init", None),
    ),
    "ImageData": (
        ("image_data", _NO_DEFAULT), ("exposure_time", None), ("background_rms", None),
        ("noise_map", None), ("gradient_boost_factor", None),
        ("ra_at_xy_0", 0), ("dec_at_xy_0", 0), ("transform_pix2angle", None),
        ("ra_shift", 0), ("dec_shift", 0),
    ),
    "LensModel": (
        ("lens_model_list", _NO_DEFAULT), ("z_lens", None), ("z_source", None),
        ("lens_redshift_list", None), ("cosmo", None), ("multi_plane", False),
        ("numerical_alpha_class", None), ("observed_convention_index", None),
        ("z_source_convention", None), ("cosmo_interp", False), ("z_interp_stop", None),
        ("num_z_interp", 100), ("kwargs_interp", None),
    ),
    "LightModel": (
        ("light_model_list", _NO_DEFAULT), ("deflection_scaling_list", None),
        ("source_redshift_list", None), ("smoothing", 0.001), ("sersic_major_axis", None),
    ),
    "ImageModel": (
        ("data_class", _NO_DEFAULT), ("psf_class", _NO_DEFAULT), ("lens_model_class", None),
        ("source_model_class", None), ("lens_light_model_class", None),
        ("point_source_class", None), ("extinction_class", None),
        ("kwargs_numerics", None), ("kwargs_pixelbased", None),
    ),
    # The keys kwargs_numerics may hold: Numerics.__init__ without pixel_grid and psf.
    "kwargs_numerics": (
        ("supersampling_factor", 1), ("compute_mode", "regular"),
        ("supersampling_convolution", False), ("supersampling_kernel_size", 5),
        ("flux_evaluate_indexes", None), ("supersampled_indexes", None),
        ("compute_indexes", None), ("point_source_supersampling_factor", 1),
        ("convolution_kernel_size", None), ("convolution_type", "fft_static"),
        ("truncation", 4),
    ),
}
# The arguments the field comparisons already judge. kernel_point_source is judged by
# the PIXEL rule below; GAUSSIAN and NONE never read it.
_DESCRIBED_ARGUMENTS = {
    "data_configure_simple": frozenset({"numPix", "deltaPix", "exposure_time", "background_rms"}),
    "PSF": frozenset({"psf_type", "fwhm", "pixel_size", "kernel_point_source"}),
    "ImageData": frozenset(),
    # z_lens and z_source are in the parameter set: the redshift check judges them, not these defaults.
    "LensModel": frozenset({"lens_model_list", "z_lens", "z_source"}),
    "LightModel": frozenset({"light_model_list"}),
    # lens_light_model_class, point_source_class and extinction_class change the image only when
    # image() also gets kwargs_lens_light, kwargs_ps or kwargs_extinction, which the extra-render-kwargs
    # check already judges. kwargs_numerics is judged key by key.
    "ImageModel": frozenset({
        "data_class", "psf_class", "lens_model_class", "source_model_class", "kwargs_numerics",
        "lens_light_model_class", "point_source_class", "extinction_class",
    }),
    "kwargs_numerics": frozenset(),
}
_EXTRA_POSITIONAL = "<positional>"  # stands for arguments past the end of a signature
_OPAQUE_NUMERICS = "<kwargs_numerics>"  # stands for a kwargs_numerics the check cannot read
# The keys of data_configure_simple's dict: ImageData(**kwargs_data, background_rms=None) gives
# background_rms twice, and Python raises TypeError.
_KWARGS_DATA_KEYS = frozenset({
    "image_data", "exposure_time", "background_rms", "ra_at_xy_0", "dec_at_xy_0", "transform_pix2angle",
})

# The leading parameters of the calls the check follows (identical in 1.9.2 and 1.14).
_PARAMETERS = {
    "LensModel": tuple(name for name, _ in _BUILDER_SIGNATURES["LensModel"]),
    "LightModel": tuple(name for name, _ in _BUILDER_SIGNATURES["LightModel"]),
    "PSF": tuple(name for name, _ in _BUILDER_SIGNATURES["PSF"]),
    "ImageModel": tuple(name for name, _ in _BUILDER_SIGNATURES["ImageModel"]),
    "data_configure_simple": tuple(name for name, _ in _BUILDER_SIGNATURES["data_configure_simple"]),
    "image": (
        "kwargs_lens", "kwargs_source", "kwargs_lens_light", "kwargs_ps",
        "kwargs_extinction", "kwargs_special", "unconvolved", "source_add",
        "lens_light_add", "point_source_add",
    ),
}
_PSF_DEFAULT_TYPE = "NONE"
_PIXEL_PSF_TYPE = "PIXEL"
_PSF_KERNEL_FIELD = "psf_kernel"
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
    "__code__", "__closure__", "cell_contents", "FunctionType", "CodeType", "LambdaType",
})
_DYNAMIC_ESCAPE_NAMES = frozenset({
    "get_type_hints", "ForwardRef",
    "exec", "eval", "globals", "locals", "vars", "builtins", "importlib",
    "inspect", "gc", "modules", "attrgetter", "ctypes",
}) | _DYNAMIC_ESCAPE_UNAMBIGUOUS
_UNSAFE_SERIALIZATION_MODULES = frozenset({
    "pickle", "_pickle", "cPickle", "marshal", "dill", "cloudpickle", "shelve",
})
# Modules that find or patch an object by its name. Only importing one counts: "mock" and
# "patch" are ordinary words in a lensing script (a mock image, a matplotlib patch).
_LOOKUP_MODULES = frozenset({"pkgutil", "pydoc", "unittest", "mock"})
_ESCAPE_MODULES = _UNSAFE_SERIALIZATION_MODULES | _LOOKUP_MODULES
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


@dataclass(frozen=True)
class _RenderDict:
    entries: tuple[tuple[Any, Any], ...]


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
        self.builder_extras: dict[str, dict[str, Any]] = {}
        self.unconvolved: Any = _MISSING
        self.source_add: Any = _MISSING
        self.extra_render_kwargs: dict[str, Any] = {}
        self.output_errors: list[str] = []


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


_BUILTIN_NAMES = frozenset(dir(builtins))


def _binding_sites(tree: ast.Module) -> Counter[str]:
    """How many places in ``tree`` bind or delete each name."""
    sites = Counter(_bindings(tree))
    sites.update(n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Del))
    return sites


def _skippable_defs(tree: ast.Module) -> frozenset[int]:
    """Ids of the defs inside an if, loop, try, with or match: they may not run."""
    blocks = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With, ast.AsyncWith, ast.Match)
    found: set[int] = set()
    todo: list[tuple[ast.AST, bool]] = [(tree, False)]
    while todo:
        node, inside = todo.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if inside:
                found.add(id(node))
            inside = False  # the body of a def is a scope of its own
        elif isinstance(node, blocks) or type(node).__name__ == "TryStar":
            inside = True
        todo.extend((child, inside) for child in ast.iter_child_nodes(node))
    return frozenset(found)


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


def _numpy_save_aliases(tree: ast.Module) -> frozenset[str]:
    """Find names imported directly from numpy.save.

    Keep rebound names in this set so their calls are still recorded, while
    ``_numpy_save_usage_errors`` separately rejects the ambiguous rebinding.
    """
    return frozenset(
        item.asname or item.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "numpy"
        for item in node.names
        if item.name == "save"
    )


def _numpy_save_module_aliases(
    tree: ast.Module,
) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """Return imported NumPy names plus one-hop simple aliases used only for save detection.

    This intentionally does not feed ``_numpy_aliases``: save provenance must not change the
    general parameter check's alias/shadowing rules.
    """
    imported = {
        item.asname or "numpy"
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for item in node.names
        if item.name == "numpy"
    }
    aliases = set(imported)
    bindings: dict[str, list[ast.Name]] = {}
    source_nodes: set[int] = set()
    processed_assignments: set[int] = set()
    changed = True
    while changed:
        changed = False
        for node in ast.walk(tree):
            if id(node) in processed_assignments:
                continue
            if isinstance(node, ast.Assign):
                value, targets = node.value, node.targets
            elif isinstance(node, ast.AnnAssign):
                value, targets = node.value, [node.target]
            else:
                continue
            if not isinstance(value, ast.Name) or value.id not in aliases:
                continue
            processed_assignments.add(id(node))
            source_nodes.add(id(value))
            for target in targets:
                if isinstance(target, ast.Name):
                    bindings.setdefault(target.id, []).append(target)
                    if target.id not in aliases:
                        aliases.add(target.id)
                        changed = True

    unsafe: set[str] = set()
    allowed_stores = {id(nodes[0]) for nodes in bindings.values() if len(nodes) == 1}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in aliases:
            if (
                isinstance(node.ctx, (ast.Store, ast.Del))
                and id(node) not in allowed_stores
            ):
                unsafe.add(node.id)
        elif isinstance(node, ast.arg) and node.arg in aliases:
            unsafe.add(node.arg)
        elif (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and node.name in aliases
        ):
            unsafe.add(node.name)
        elif isinstance(node, ast.ExceptHandler) and node.name in aliases:
            unsafe.add(node.name)
        elif isinstance(node, ast.Import):
            for item in node.names:
                bound = item.asname or item.name.split(".")[0]
                if bound in aliases and item.name != "numpy":
                    unsafe.add(bound)
        elif isinstance(node, ast.ImportFrom):
            for item in node.names:
                bound = item.asname or item.name
                if bound in aliases and not (
                    node.module == "numpy" and item.name == "save"
                ):
                    unsafe.add(bound)
    return frozenset(aliases), frozenset(source_nodes), frozenset(unsafe)


def _numpy_save_usage_errors(
    tree: ast.Module,
    numpy_module_aliases: frozenset[str],
    alias_source_ids: frozenset[int],
    unsafe_module_names: frozenset[str],
    save_aliases: frozenset[str],
) -> list[str]:
    """Reject NumPy/save values that escape a direct, statically traceable save call."""
    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent

    errors: list[str] = []
    numpy_submodule_aliases: set[str] = set()
    numpy_save_aliases_from_submodules: set[str] = set()
    for imported in ast.walk(tree):
        if isinstance(imported, ast.Import):
            for item in imported.names:
                if item.name.startswith("numpy."):
                    numpy_submodule_aliases.add(item.asname or item.name.split(".")[0])
        elif isinstance(imported, ast.ImportFrom) and imported.module:
            if imported.module == "numpy" and any(
                item.name == "*" for item in imported.names
            ):
                errors.append(
                    "Wildcard import from NumPy is not supported when verifying saved render output."
                )
            if imported.module.startswith("numpy."):
                for item in imported.names:
                    if item.name == "*":
                        errors.append(
                            "Wildcard import from a NumPy submodule is not supported when verifying saved render output."
                        )
                    elif item.name == "save":
                        numpy_save_aliases_from_submodules.add(item.asname or item.name)
                    else:
                        # `from numpy.lib import _npyio_impl as nio` and similar
                        # imports can expose a secondary save implementation.
                        numpy_submodule_aliases.add(item.asname or item.name)
            elif imported.module == "numpy":
                for item in imported.names:
                    if item.name != "save" and item.name != "*":
                        numpy_submodule_aliases.add(item.asname or item.name)

    def root_name(expr: ast.AST) -> str | None:
        while isinstance(expr, ast.Attribute):
            expr = expr.value
        return expr.id if isinstance(expr, ast.Name) else None

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in numpy_module_aliases:
            parent = parents.get(node)
            is_attribute_receiver = (
                isinstance(parent, ast.Attribute) and parent.value is node
            )
            is_simple_alias_source = id(node) in alias_source_ids
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                continue
            if (
                node.id in unsafe_module_names
                and is_attribute_receiver
                and isinstance(parent, ast.Attribute)
                and parent.attr == "save"
            ):
                errors.append(
                    f"NumPy alias `{node.id}` is rebound ambiguously and cannot be used for saving."
                )
            elif not (is_attribute_receiver or is_simple_alias_source):
                errors.append(
                    f"NumPy module `{node.id}` is used outside a direct attribute access or a simple save-check alias."
                )
        if isinstance(node, ast.Attribute):
            receiver = node.value
            receiver_name = receiver.id if isinstance(receiver, ast.Name) else None
            receiver_root = root_name(receiver)
            if node.attr == "save" and receiver_root in numpy_submodule_aliases:
                errors.append(
                    f"NumPy submodule save at line {getattr(node, 'lineno', 0)} is not supported; use a direct numpy.save call."
                )
            if (
                node.attr == "save"
                and receiver_root in numpy_module_aliases
                and receiver_name not in numpy_module_aliases
            ):
                errors.append(
                    f"NumPy submodule save at line {getattr(node, 'lineno', 0)} is not supported; use a direct numpy.save call."
                )
            if receiver_name in numpy_module_aliases and node.attr == "save":
                parent = parents.get(node)
                if not (isinstance(parent, ast.Call) and parent.func is node):
                    errors.append(
                        f"NumPy save at line {getattr(node, 'lineno', 0)} is referenced indirectly; call `np.save(...)` directly."
                    )
            elif receiver_name in numpy_module_aliases and node.attr in {
                "__dict__",
                "__getattribute__",
                "__getattr__",
            }:
                errors.append(
                    f"NumPy module introspection at line {getattr(node, 'lineno', 0)} can bypass direct-save tracking."
                )
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
        ):
            if (
                node.args
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id in numpy_module_aliases
            ):
                errors.append(
                    f"Dynamic NumPy attribute lookup at line {getattr(node, 'lineno', 0)} is not traceable; call `np.save(...)` directly."
                )
        if isinstance(node, ast.Name) and node.id in save_aliases:
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                errors.append(
                    f"Imported NumPy save alias `{node.id}` is rebound at line {getattr(node, 'lineno', 0)}."
                )
            elif isinstance(node.ctx, ast.Load):
                parent = parents.get(node)
                if not (isinstance(parent, ast.Call) and parent.func is node):
                    errors.append(
                        f"Imported NumPy save alias `{node.id}` escapes a direct call at line {getattr(node, 'lineno', 0)}."
                    )

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in numpy_save_aliases_from_submodules:
            if isinstance(node.ctx, ast.Load):
                errors.append(
                    f"NumPy submodule save alias `{node.id}` is not supported; use a direct numpy.save call."
                )

    # Keep diagnostics deterministic and avoid repeating the same structural finding.
    return list(dict.fromkeys(errors))


def _numpy_save_path_info(tree: ast.Module) -> tuple[frozenset[str], frozenset[int]]:
    """Return only destinations proven to be one literal string binding."""
    stores: dict[str, list[ast.AST]] = {}
    literal_bindings: dict[str, ast.Constant] = {}
    handled_store_ids: set[int] = set()

    def bind_name(target: ast.Name, value: ast.AST | None) -> None:
        name = target.id
        handled_store_ids.add(id(target))
        marker = value if isinstance(value, ast.AST) else ast.Constant(None)
        stores.setdefault(name, []).append(marker)
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            literal_bindings[name] = value

    def names_in_target(target: ast.AST) -> list[ast.Name]:
        if isinstance(target, ast.Name):
            return [target]
        if isinstance(target, (ast.Tuple, ast.List)):
            return [name for item in target.elts for name in names_in_target(item)]
        return []

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                for name in names_in_target(target):
                    bind_name(name, node.value if isinstance(target, ast.Name) else None)
        elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)):
            for name in names_in_target(node.target):
                bind_name(name, node.value if isinstance(node.target, ast.Name) else None)
        elif isinstance(node, ast.AugAssign):
            for name in names_in_target(node.target):
                bind_name(name, None)
        elif (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Store)
            and id(node) not in handled_store_ids
        ):
            # Targets handled above are counted there; all others (loop, with, match,
            # exception, and destructuring targets) make the binding ambiguous.
            stores.setdefault(node.id, []).append(ast.Constant(None))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            stores.setdefault(node.name, []).append(ast.Constant(None))
        elif isinstance(node, ast.arg):
            stores.setdefault(node.arg, []).append(ast.Constant(None))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for item in node.names:
                bound = item.asname or (item.name.split('.')[0] if isinstance(node, ast.Import) else item.name)
                stores.setdefault(bound, []).append(ast.Constant(None))
        elif isinstance(node, ast.ExceptHandler) and node.name:
            stores.setdefault(node.name, []).append(ast.Constant(None))
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            stores.setdefault(node.name, []).append(ast.Constant(None))
        elif isinstance(node, ast.MatchMapping) and node.rest:
            stores.setdefault(node.rest, []).append(ast.Constant(None))

    trusted_names = frozenset(
        name for name, values in stores.items()
        if len(values) == 1 and name in literal_bindings
    )
    trusted_expr_ids = {
        id(node) for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    trusted_expr_ids.update(
        id(node) for node in ast.walk(tree)
        if isinstance(node, ast.Name) and node.id in trusted_names
    )
    return trusted_names, frozenset(trusted_expr_ids)

def _numpy_save_output_info(tree: ast.Module) -> tuple[frozenset[str], frozenset[int]]:
    """Identify aliases of DLENS_OUTPUT or the sandbox's literal output.npy."""
    os_modules: set[str] = set()
    environ_names: set[str] = set()
    getenv_names: set[str] = set()
    path_types: set[str] = set()
    pathlib_modules: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                if item.name == "os":
                    os_modules.add(item.asname or "os")
                elif item.name == "pathlib":
                    pathlib_modules.add(item.asname or "pathlib")
        elif isinstance(node, ast.ImportFrom):
            for item in node.names:
                bound = item.asname or item.name
                if node.module == "os":
                    if item.name == "environ":
                        environ_names.add(bound)
                    elif item.name == "getenv":
                        getenv_names.add(bound)
                elif node.module == "pathlib" and item.name in {
                    "Path",
                    "PurePath",
                    "PurePosixPath",
                    "PureWindowsPath",
                }:
                    path_types.add(bound)

    def is_environ(node: ast.AST) -> bool:
        return (isinstance(node, ast.Name) and node.id in environ_names) or (
            isinstance(node, ast.Attribute)
            and node.attr == "environ"
            and isinstance(node.value, ast.Name)
            and node.value.id in os_modules
        )

    def is_output_expr(node: ast.AST, known: set[str]) -> bool:
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, str):
                return False
            import os

            basename = os.path.basename(os.path.normpath(node.value)).casefold()
            if not basename.endswith(".npy"):
                basename += ".npy"
            return basename == "output.npy"

        if isinstance(node, ast.Name):
            return node.id in known

        if isinstance(node, ast.JoinedStr):
            return any(
                isinstance(value, ast.FormattedValue)
                and is_output_expr(value.value, known)
                for value in node.values
            )

        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return is_output_expr(node.left, known) or is_output_expr(node.right, known)

        if isinstance(node, (ast.List, ast.Tuple)):
            return any(is_output_expr(value, known) for value in node.elts)

        if isinstance(node, ast.Dict):
            return any(
                value is not None and is_output_expr(value, known)
                for value in node.values
            )

        if isinstance(node, ast.Subscript) and is_environ(node.value):
            return (
                isinstance(node.slice, ast.Constant)
                and node.slice.value == "DLENS_OUTPUT"
            )

        if isinstance(node, ast.Subscript):
            if is_output_expr(node.value, known):
                return True
            if isinstance(node.value, (ast.List, ast.Tuple)):
                index = node.slice
                if isinstance(index, ast.Constant) and isinstance(index.value, int):
                    try:
                        return is_output_expr(node.value.elts[index.value], known)
                    except IndexError:
                        return False
            if isinstance(node.value, ast.Dict) and isinstance(node.slice, ast.Constant):
                for key, value in zip(node.value.keys, node.value.values):
                    if isinstance(key, ast.Constant) and key.value == node.slice.value:
                        return value is not None and is_output_expr(value, known)
            return False

        if isinstance(node, ast.Call):
            func = node.func

            if (
                isinstance(func, ast.Name)
                and func.id in getenv_names
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == "DLENS_OUTPUT"
            ):
                return True

            if (
                isinstance(func, ast.Attribute)
                and func.attr == "get"
                and is_environ(func.value)
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == "DLENS_OUTPUT"
            ):
                return True

            if (
                isinstance(func, ast.Attribute)
                and func.attr == "getenv"
                and isinstance(func.value, ast.Name)
                and func.value.id in os_modules
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == "DLENS_OUTPUT"
            ):
                return True

            if isinstance(func, ast.Name) and func.id in path_types and node.args:
                return is_output_expr(node.args[0], known)

            if isinstance(func, ast.Name) and func.id == "str" and node.args:
                return is_output_expr(node.args[0], known)

            if (
                isinstance(func, ast.Attribute)
                and func.attr == "fspath"
                and isinstance(func.value, ast.Name)
                and func.value.id in os_modules
                and node.args
            ):
                return is_output_expr(node.args[0], known)

            if (
                isinstance(func, ast.Attribute)
                and func.attr == "format"
                and isinstance(func.value, ast.Constant)
                and isinstance(func.value.value, str)
            ):
                return any(is_output_expr(arg, known) for arg in node.args) or any(
                    kw.value is not None and is_output_expr(kw.value, known)
                    for kw in node.keywords
                )

            if (
                isinstance(func, ast.Attribute)
                and func.attr
                in {"Path", "PurePath", "PurePosixPath", "PureWindowsPath"}
                and isinstance(func.value, ast.Name)
                and func.value.id in pathlib_modules
                and node.args
            ):
                return is_output_expr(node.args[0], known)

            if isinstance(func, ast.Name) and func.id == "open" and node.args:
                return is_output_expr(node.args[0], known)

            if (
                isinstance(func, ast.Attribute)
                and func.attr in {"resolve", "absolute"}
                and not node.args
            ):
                return is_output_expr(func.value, known)

            if (
                isinstance(func, ast.Attribute)
                and func.attr == "with_suffix"
                and node.args
            ):
                return is_output_expr(func.value, known)

            if (
                isinstance(func, ast.Attribute)
                and func.attr == "with_name"
                and node.args
            ):
                return is_output_expr(node.args[0], known)

            if (
                isinstance(func, ast.Attribute)
                and func.attr
                in {"join", "abspath", "normpath", "realpath", "expanduser"}
                and isinstance(func.value, ast.Attribute)
                and func.value.attr == "path"
                and isinstance(func.value.value, ast.Name)
                and func.value.value.id in os_modules
                and node.args
            ):
                return bool(node.args) and is_output_expr(node.args[-1], known)

        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            return is_output_expr(node.right, known)

        return False

    functions = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in functions
    ]

    bindings: dict[str, list[ast.AST]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue

        for target in targets:
            if isinstance(target, ast.Name):
                bindings.setdefault(target.id, []).append(value)

    for fn in functions.values():
        positional = [*fn.args.posonlyargs, *fn.args.args]
        defaults = dict(zip(positional[len(positional) - len(fn.args.defaults) :], fn.args.defaults))
        defaults.update(
            {
                arg: default
                for arg, default in zip(fn.args.kwonlyargs, fn.args.kw_defaults)
                if default is not None
            }
        )
        for arg, default in defaults.items():
            bindings.setdefault(arg.arg, []).append(default)

    # A file handle opened on the output path is an output destination too.
    for node in ast.walk(tree):
        if isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if isinstance(item.optional_vars, ast.Name):
                    bindings.setdefault(item.optional_vars.id, []).append(
                        item.context_expr
                    )

    known: set[str] = set()
    for _ in range(len(bindings) + len(functions) + 2):
        changed = False

        for name, values in bindings.items():
            if (
                name not in known
                and values
                and all(is_output_expr(value, known) for value in values)
            ):
                known.add(name)
                changed = True

        # Follow direct helper calls that receive the output path.
        for name, fn in functions.items():
            sites = [call for call in calls if call.func.id == name]
            if not sites:
                continue

            params = [
                arg.arg
                for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)
            ]

            for index, param in enumerate(params):
                actuals = []
                for call in sites:
                    actual = (
                        call.args[index]
                        if index < len(call.args)
                        and not isinstance(call.args[index], ast.Starred)
                        else next(
                            (kw.value for kw in call.keywords if kw.arg == param),
                            None,
                        )
                    )
                    actuals.append(actual)

                if (
                    param not in known
                    and actuals
                    and all(
                        actual is not None and is_output_expr(actual, known)
                        for actual in actuals
                    )
                ):
                    known.add(param)
                    changed = True

        if not changed:
            break

    expr_ids = frozenset(
        id(node) for node in ast.walk(tree) if is_output_expr(node, known)
    )
    return frozenset(known), expr_ids


def _numpy_output_write_errors(
    tree: ast.Module,
    path_names: frozenset[str],
    path_expr_ids: frozenset[int],
    output_names: frozenset[str],
    output_expr_ids: frozenset[int],
) -> list[str]:
    """Flag writes/copies/renames that may target the sandbox output outside np.save."""
    os_modules: set[str] = set()
    shutil_modules: set[str] = set()
    subprocess_modules: set[str] = set()
    pathlib_modules: set[str] = set()
    logging_modules: set[str] = set()
    warnings_modules: set[str] = set()
    json_modules: set[str] = set()
    warning_functions: set[str] = set()
    sys_modules: set[str] = set()
    logger_names: set[str] = set()
    logging_getters: set[str] = set()
    path_constructors: set[str] = {
        "Path",
        "PurePath",
        "PurePosixPath",
        "PureWindowsPath",
    }
    save_aliases: set[str] = set()
    shutil_functions: dict[str, str] = {}
    os_functions: dict[str, str] = {}
    process_functions: dict[str, str] = {}
    numpy_module_aliases = _numpy_save_module_aliases(tree)[0]
    wildcard_process_imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                if item.name == "os":
                    os_modules.add(item.asname or "os")
                elif item.name == "shutil":
                    shutil_modules.add(item.asname or "shutil")
                elif item.name == "subprocess":
                    subprocess_modules.add(item.asname or "subprocess")
                elif item.name == "pathlib":
                    pathlib_modules.add(item.asname or "pathlib")
                elif item.name == "logging":
                    logging_modules.add(item.asname or "logging")
                elif item.name == "sys":
                    sys_modules.add(item.asname or "sys")
                elif item.name == "warnings":
                    warnings_modules.add(item.asname or "warnings")
                elif item.name == "json":
                    json_modules.add(item.asname or "json")
        elif isinstance(node, ast.ImportFrom):
            for item in node.names:
                bound = item.asname or item.name
                if node.module == "logging" and item.name == "getLogger":
                    logging_getters.add(bound)
                if node.module == "warnings" and item.name == "warn":
                    warning_functions.add(bound)
                if item.name == "*" and node.module in {"os", "subprocess"}:
                    wildcard_process_imports.add(node.module)
                if node.module == "pathlib" and item.name in path_constructors:
                    path_constructors.add(bound)
                elif node.module == "numpy" and item.name == "save":
                    save_aliases.add(bound)
                elif node.module == "subprocess" and item.name in {
                    "run",
                    "Popen",
                    "call",
                    "check_call",
                    "check_output",
                    "getoutput",
                    "getstatusoutput",
                }:
                    process_functions[bound] = item.name
                elif node.module == "shutil" and item.name in {
                    "copy",
                    "copy2",
                    "copyfile",
                    "move",
                    "copyfileobj",
                }:
                    shutil_functions[bound] = item.name
                elif node.module == "os" and (
                    item.name
                    in {"replace", "rename", "link", "symlink", "system", "popen"}
                    or item.name.startswith(("exec", "spawn"))
                ):
                    os_functions[bound] = item.name

    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            value = node.value
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if isinstance(value, ast.Call):
                func = value.func
                is_get_logger = (
                    isinstance(func, ast.Name) and func.id in logging_getters
                ) or (
                    isinstance(func, ast.Attribute)
                    and func.attr == "getLogger"
                    and isinstance(func.value, ast.Name)
                    and func.value.id in logging_modules
                )
                if is_get_logger:
                    logger_names.update(
                        target.id for target in targets if isinstance(target, ast.Name)
                    )

    user_defined_call_names = {
        node.name for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }

    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent

    def known_path(node: ast.AST) -> bool:
        return id(node) in path_expr_ids or (
            isinstance(node, ast.Name) and node.id in path_names
        )

    def output_path(node: ast.AST) -> bool:
        return id(node) in output_expr_ids or (
            isinstance(node, ast.Name) and node.id in output_names
        )

    def may_be_output(node: ast.AST) -> bool:
        # Only a statically known, different filename is safe to ignore. Unknown names,
        # file handles, environment paths, and expressions are fail-closed.
        return not (known_path(node) and not output_path(node))

    def mode_writes(node: ast.AST | None) -> bool:
        if node is None:
            return False
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return any(flag in node.value for flag in ("w", "a", "x", "+"))
        return True

    # Resolve only the spelling of NumPy file APIs, not arbitrary objects that happen
    # to share their method names. Imports and aliases are common in user scripts.
    numpy_modules: dict[str, str] = {name: "numpy" for name in numpy_module_aliases}
    numpy_functions: dict[str, str] = {}
    for imported in ast.walk(tree):
        if isinstance(imported, ast.Import):
            for item in imported.names:
                if item.name == "numpy":
                    numpy_modules[item.asname or "numpy"] = "numpy"
                elif item.name.startswith("numpy."):
                    numpy_modules[item.asname or item.name.split(".")[0]] = item.name
        elif isinstance(imported, ast.ImportFrom):
            for item in imported.names:
                if item.name in {"load", "memmap"} and imported.module == "numpy":
                    numpy_functions[item.asname or item.name] = f"numpy.{item.name}"
                elif item.name == "open_memmap" and imported.module == "numpy.lib.format":
                    numpy_functions[item.asname or item.name] = (
                        "numpy.lib.format.open_memmap"
                    )

    def numpy_file_api(func: ast.AST) -> str | None:
        if isinstance(func, ast.Name):
            return numpy_functions.get(func.id)
        parts: list[str] = []
        current = func
        while isinstance(current, ast.Attribute):
            parts.append(current.attr)
            current = current.value
        if not isinstance(current, ast.Name):
            return None
        root = numpy_modules.get(current.id)
        if root is None:
            return None
        return ".".join((root, *reversed(parts)))

    safe_path_helpers: set[str] = set()
    for definition in ast.walk(tree):
        if not isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        parameters = {
            arg.arg
            for arg in (
                *definition.args.posonlyargs,
                *definition.args.args,
                *definition.args.kwonlyargs,
            )
        }
        for call in ast.walk(definition):
            if (
                isinstance(call, ast.Call)
                and numpy_file_api(call.func) == "numpy.save"
                and call.args
                and isinstance(call.args[0], ast.Name)
                and call.args[0].id in parameters
            ):
                safe_path_helpers.add(definition.name)
                break
        if len(definition.body) == 1 and isinstance(definition.body[0], ast.Return):
            returned = definition.body[0].value
            if isinstance(returned, ast.Name) and returned.id in parameters:
                safe_path_helpers.add(definition.name)

    def mode_argument(call: ast.Call, position: int, name: str) -> ast.AST | None:
        positional, keywords, ambiguous = expanded_arguments(call)
        if ambiguous:
            return None
        if len(positional) > position:
            return positional[position]
        return keywords.get(name)

    def expanded_arguments(
        call: ast.Call,
    ) -> tuple[list[ast.AST], dict[str, ast.AST], bool]:
        positional: list[ast.AST] = []
        keywords: dict[str, ast.AST] = {}
        ambiguous = False
        for arg in call.args:
            if isinstance(arg, ast.Starred):
                if isinstance(arg.value, (ast.List, ast.Tuple)):
                    positional.extend(arg.value.elts)
                else:
                    ambiguous = True
            else:
                positional.append(arg)
        for kw in call.keywords:
            if kw.arg is not None:
                keywords[kw.arg] = kw.value
            elif isinstance(kw.value, ast.Dict):
                for key, value in zip(kw.value.keys, kw.value.values):
                    if isinstance(key, ast.Constant) and isinstance(key.value, str) and value is not None:
                        keywords[key.value] = value
                    else:
                        ambiguous = True
            else:
                ambiguous = True
        return positional, keywords, ambiguous

    def literal_mode(node: ast.AST | None) -> str | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        return None

    errors: list[str] = [
        f"Wildcard import from {module} is not supported when verifying saved render output."
        for module in sorted(wildcard_process_imports)
    ]

    def _root_attribute_name(expr: ast.AST) -> str | None:
        while isinstance(expr, ast.Attribute):
            expr = expr.value
        return expr.id if isinstance(expr, ast.Name) else None

    process_attributes = {
        "run",
        "Popen",
        "call",
        "check_call",
        "check_output",
        "getoutput",
        "getstatusoutput",
    }
    os_process_attributes = {"system", "popen"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if root_name := _root_attribute_name(node.value):
                if root_name in subprocess_modules and node.attr in process_attributes:
                    parent = parents.get(node)
                    if not (isinstance(parent, ast.Call) and parent.func is node):
                        errors.append(
                            f"Indirect subprocess.{node.attr} reference at line {getattr(node, 'lineno', 0)} can bypass saved-output verification."
                        )
                if root_name in os_modules and (
                    node.attr in os_process_attributes
                    or node.attr.startswith(("exec", "spawn"))
                ):
                    parent = parents.get(node)
                    if not (isinstance(parent, ast.Call) and parent.func is node):
                        errors.append(
                            f"Indirect os.{node.attr} reference at line {getattr(node, 'lineno', 0)} can bypass saved-output verification."
                        )
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id in process_functions or node.id in os_functions:
                parent = parents.get(node)
                if not (isinstance(parent, ast.Call) and parent.func is node):
                    errors.append(
                        f"Indirect process-spawning function reference `{node.id}` at line {getattr(node, 'lineno', 0)} can bypass saved-output verification."
                    )
            parent = parents.get(node)
            if (
                isinstance(parent, ast.Call)
                and isinstance(parent.func, ast.Name)
                and parent.func.id == "getattr"
            ):
                if parent.args and parent.args[0] is node and len(parent.args) > 1:
                    attr_value = parent.args[1]
                    if isinstance(attr_value, ast.Constant) and isinstance(
                        attr_value.value, str
                    ):
                        if (
                            node.id in subprocess_modules
                            and attr_value.value in process_attributes
                        ):
                            errors.append(
                                "Dynamic subprocess lookup can bypass saved-output verification."
                            )
                        if node.id in os_modules and (
                            attr_value.value in os_process_attributes
                            or attr_value.value.startswith(("exec", "spawn"))
                        ):
                            errors.append(
                                "Dynamic os process-spawning lookup can bypass saved-output verification."
                            )

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = _call_name(node)
        lineno = getattr(node, "lineno", 0)
        expanded_positional, expanded_keywords, unpack_ambiguous = expanded_arguments(node)

        api = numpy_file_api(func)
        if api in {"numpy.load", "numpy.memmap", "numpy.lib.format.open_memmap"}:
            mode_index = 1 if api != "numpy.memmap" else 2
            mode_node = (
                expanded_positional[mode_index]
                if len(expanded_positional) > mode_index
                else expanded_keywords.get("mmap_mode" if api == "numpy.load" else "mode")
            )
            has_unknown_unpack = unpack_ambiguous
            allowed = {"r", "c"}
            if api == "numpy.load":
                allowed.add("None")
                mode_missing_is_safe = True
            else:
                mode_missing_is_safe = False
            mode_value = literal_mode(mode_node)
            valid_mode = (
                mode_node is None and mode_missing_is_safe
            ) or (
                isinstance(mode_node, ast.Constant)
                and mode_node.value is None
                and api == "numpy.load"
            ) or (mode_value in allowed)
            if has_unknown_unpack or not valid_mode:
                errors.append(
                    f"Writable or ambiguous NumPy memory map via {api} at line {lineno} is not allowed."
                )

        # Unpacking can hide the destination argument or a writable mode. Fail closed
        # for APIs that can create, replace, or alias a filesystem destination.
        unpacked = unpack_ambiguous
        if unpacked:
            direct_os_write = (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and func.value.id in os_modules
                and func.attr in {"replace", "rename", "link", "symlink"}
            )
            direct_shutil_write = (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and func.value.id in shutil_modules
                and func.attr in {"copy", "copy2", "copyfile", "move", "copyfileobj"}
            )
            path_write = isinstance(func, ast.Name) and func.id == "open"
            path_method_write = isinstance(func, ast.Attribute) and func.attr in {
                "replace", "rename"
            }
            if direct_os_write or direct_shutil_write or path_write or path_method_write:
                errors.append(
                    f"Unpacked destination arguments to `{name}` at line {lineno} cannot be verified."
                )

        # Any subprocess route can overwrite the sandbox output without passing through
        # the provenance-aware save call. Reject process spawning whenever render output
        # validation is active.
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id in subprocess_modules
        ) or (isinstance(func, ast.Name) and func.id in process_functions):
            errors.append(
                f"Process spawning at line {lineno} can bypass saved-output verification."
            )

        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id in os_modules
        ):
            if func.attr in {"system", "popen"} or func.attr.startswith(
                ("exec", "spawn")
            ):
                errors.append(
                    f"Process spawning via os.{func.attr}() at line {lineno} can bypass saved-output verification."
                )

        if isinstance(func, ast.Name) and func.id in os_functions:
            if os_functions[func.id] in {"system", "popen"} or os_functions[
                func.id
            ].startswith(("exec", "spawn")):
                errors.append(
                    f"Process spawning via imported os.{os_functions[func.id]}() at line {lineno} can bypass saved-output verification."
                )

        # Only known, statically different filenames may safely flow to arbitrary
        # consumers. An output path may be transformed by Path/os.path or displayed,
        # but must otherwise go directly to a tracked save.
        def path_consumer_is_allowed() -> bool:
            if isinstance(func, ast.Name):
                safe_names = (
                    {"str", "print"}
                    | path_constructors
                    | save_aliases
                    | safe_path_helpers
                    | warning_functions
                )
                if func.id in safe_names:
                    return True
                exception_names = {
                    "BaseException", "Exception", "RuntimeError", "OSError",
                    "ValueError", "TypeError", "IOError", "FileNotFoundError",
                }
                return func.id in exception_names and func.id not in user_defined_call_names
            if isinstance(func, ast.Attribute):
                if func.attr == "warn" and isinstance(func.value, ast.Name) and func.value.id in warnings_modules:
                    return True
                if func.attr == "dumps" and isinstance(func.value, ast.Name) and func.value.id in json_modules:
                    return True
                if func.attr == "fspath" and isinstance(func.value, ast.Name) and func.value.id in os_modules:
                    return True
                if func.attr == "format" and isinstance(func.value, ast.Constant) and isinstance(func.value.value, str):
                    return True
                if func.attr in {
                    "debug",
                    "info",
                    "warning",
                    "warn",
                    "error",
                    "exception",
                    "critical",
                    "fatal",
                    "log",
                }:
                    if isinstance(func.value, ast.Name) and func.value.id in logging_modules | logger_names:
                        return True
                if func.attr == "write" and isinstance(func.value, ast.Attribute):
                    if (
                        func.value.attr in {"stdout", "stderr"}
                        and isinstance(func.value.value, ast.Name)
                        and func.value.value.id in sys_modules
                    ):
                        return True
                if (
                    func.attr == "get"
                    and isinstance(func.value, ast.Attribute)
                    and func.value.attr == "environ"
                    and isinstance(func.value.value, ast.Name)
                    and func.value.value.id in os_modules
                ):
                    return True
                if (
                    func.attr == "save"
                    and isinstance(func.value, ast.Name)
                    and func.value.id in numpy_module_aliases
                    and isinstance(parents.get(func), ast.Call)
                    and parents[func].func is func
                ):
                    return True
                if numpy_file_api(func) == "numpy.load":
                    return True
                if (
                    isinstance(func.value, ast.Attribute)
                    and func.value.attr == "path"
                    and isinstance(func.value.value, ast.Name)
                    and func.value.value.id in os_modules
                ):
                    return True
                if (
                    func.attr
                    in {"Path", "PurePath", "PurePosixPath", "PureWindowsPath"}
                    and isinstance(func.value, ast.Name)
                    and func.value.id in pathlib_modules
                ):
                    return True
                if func.attr in {
                    "resolve",
                    "absolute",
                    "with_suffix",
                    "with_name",
                    "joinpath",
                }:
                    return True
            return False

        if not path_consumer_is_allowed():
            path_args = [*expanded_positional, *expanded_keywords.values()]
            for arg in path_args:
                if (known_path(arg) or output_path(arg)) and may_be_output(arg):
                    errors.append(
                        f"Possible sandbox output path passed to `{name}` at line {lineno}; only direct np.save and path-formatting/read-only helpers are allowed."
                    )
                    break

        # open(path, write_mode) creates a writable route to the destination. This also
        # covers a later numpy.lib.format.write_array(file_handle, array).
        if isinstance(func, ast.Name) and func.id == "open" and expanded_positional:
            mode = (
                expanded_positional[1]
                if len(expanded_positional) > 1
                else expanded_keywords.get("mode")
            )
            if mode is not None and mode_writes(mode) and may_be_output(expanded_positional[0]):
                errors.append(
                    f"Output file write via open() at line {lineno} is not traceable to a direct np.save()."
                )

        # Path and file-object write methods. A file object opened on the output
        # path is tracked by _numpy_save_output_info, including ``with open(...)``.
        if isinstance(func, ast.Attribute) and func.attr in {
            "write",
            "writelines",
            "write_bytes",
            "write_text",
            "truncate",
        }:
            is_console_stream = (
                isinstance(func.value, ast.Attribute)
                and func.value.attr in {"stdout", "stderr"}
                and isinstance(func.value.value, ast.Name)
                and func.value.value.id in sys_modules
            )
            if not is_console_stream and may_be_output(func.value):
                errors.append(
                    f"Output file write via .{func.attr}() at line {lineno} is not traceable to a direct np.save()."
                )
        if isinstance(func, ast.Attribute) and func.attr == "open":
            mode = (
                node.args[0]
                if node.args
                else next((kw.value for kw in node.keywords if kw.arg == "mode"), None)
            )
            if mode is not None and mode_writes(mode) and may_be_output(func.value):
                errors.append(
                    f"Output file write via Path.open() at line {lineno} is not traceable to a direct np.save()."
                )

        # shutil.copy/copy2/copyfile/move: destination is the second argument.
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id in shutil_modules
        ):
            if name in {"copy", "copy2", "copyfile", "move"} and len(expanded_positional) >= 2:
                if may_be_output(expanded_positional[1]):
                    errors.append(
                        f"Output file replacement via shutil.{name}() at line {lineno} is not traceable to a direct np.save()."
                    )
            elif name == "copyfileobj" and len(expanded_positional) >= 2:
                if may_be_output(expanded_positional[1]):
                    errors.append(
                        f"Output file write via shutil.copyfileobj() at line {lineno} is not traceable to a direct np.save()."
                    )
            if name in {"copy", "copy2", "copyfile", "move", "copyfileobj"}:
                parent = parents.get(func)
                if not (isinstance(parent, ast.Call) and parent.func is func):
                    errors.append(
                        f"Indirect shutil.{name} reference at line {lineno} may bypass output tracking."
                    )

        if isinstance(func, ast.Name) and func.id in shutil_functions:
            kind = shutil_functions[func.id]
            if (
                kind in {"copy", "copy2", "copyfile", "move", "copyfileobj"}
                and len(expanded_positional) >= 2
            ):
                if may_be_output(expanded_positional[1]):
                    errors.append(
                        f"Output file replacement via imported shutil.{kind}() at line {lineno} is not traceable to a direct np.save()."
                    )

        # rename/replace/link/symlink can make an otherwise unrelated saved file become
        # the sandbox output (or make an alias to the existing output).
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id in os_modules
        ):
            if name in {"replace", "rename"} and len(expanded_positional) >= 2:
                if may_be_output(expanded_positional[1]):
                    errors.append(
                        f"Output path replacement via os.{name}() at line {lineno} is not traceable to a direct np.save()."
                    )
            elif name in {"link", "symlink"} and len(expanded_positional) >= 2:
                if may_be_output(expanded_positional[0]) or may_be_output(expanded_positional[1]):
                    errors.append(
                        f"Output path alias via os.{name}() at line {lineno} is not traceable to a direct np.save()."
                    )
            if name in {"replace", "rename", "link", "symlink"}:
                parent = parents.get(func)
                if not (isinstance(parent, ast.Call) and parent.func is func):
                    errors.append(
                        f"Indirect os.{name} reference at line {lineno} may bypass output tracking."
                    )

        if isinstance(func, ast.Name) and func.id in os_functions:
            kind = os_functions[func.id]
            if kind in {"replace", "rename"} and len(expanded_positional) >= 2:
                if may_be_output(expanded_positional[1]):
                    errors.append(
                        f"Output path replacement via imported os.{kind}() at line {lineno} is not traceable to a direct np.save()."
                    )
            elif kind in {"link", "symlink"} and len(expanded_positional) >= 2:
                if may_be_output(expanded_positional[0]) or may_be_output(expanded_positional[1]):
                    errors.append(
                        f"Output path alias via imported os.{kind}() at line {lineno} is not traceable to a direct np.save()."
                    )

        # Path.replace/rename and Path.symlink_to/hardlink_to mutate paths
        # without calling the os module functions directly.
        if isinstance(func, ast.Attribute) and func.attr in {
            "replace",
            "rename",
            "symlink_to",
            "hardlink_to",
        }:
            receiver_is_path = known_path(func.value) or output_path(func.value)
            target_may_be_output = bool(node.args and may_be_output(node.args[0]))
            if (receiver_is_path and may_be_output(func.value)) or target_may_be_output:
                errors.append(
                    f"Output path mutation via Path.{func.attr}() at line {lineno} is not traceable to a direct np.save()."
                )

        # numpy.lib.format.write_array(file, array) bypasses the direct np.save call
        # that the provenance event tracker understands.
        if name == "write_array" and node.args and may_be_output(node.args[0]):
            errors.append(
                f"Output array write via write_array() at line {lineno} is not traceable to a direct np.save()."
            )

    return list(dict.fromkeys(errors))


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


def _is_lenstronomy_module(name: str | None) -> bool:
    return name is not None and (name == "lenstronomy" or name.startswith("lenstronomy."))


@dataclass(frozen=True)
class _BuilderProvenance:
    """Whole-script provenance of lenstronomy builder names and module roots."""

    direct: frozenset[str]
    module_roots: frozenset[str]


def _builder_provenance(
    tree: ast.Module, binding_sites: Counter[str] | None = None
) -> _BuilderProvenance:
    """Determine which builder names and attribute roots provably come from lenstronomy."""
    sites = binding_sites if binding_sites is not None else _binding_sites(tree)
    direct_ok: Counter[str] = Counter()
    module_ok: Counter[str] = Counter()
    foreign_star = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _is_lenstronomy_module(alias.name):
                    module_ok[alias.asname or alias.name.split(".")[0]] += 1
        elif (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and _is_lenstronomy_module(node.module)
        ):
            for alias in node.names:
                if alias.name == "*":
                    continue
                bound = alias.asname or alias.name
                module_ok[bound] += 1
                if alias.name == bound and bound in _BUILDERS:
                    direct_ok[bound] += 1
        elif isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names):
            foreign_star = True
    # A name the script never binds still counts, unless another module's star import may bind it.
    direct = frozenset(
        name for name in _BUILDERS
        if direct_ok[name] == sites[name] and (sites[name] or not foreign_star)
    )
    module_roots = frozenset(
        name for name, count in module_ok.items() if count == sites[name]
    )
    return _BuilderProvenance(direct=direct, module_roots=module_roots)


def _is_valid_builder_call(
    call: ast.Call,
    provenance: _BuilderProvenance | None,
) -> bool:
    """True when ``call`` invokes a lenstronomy builder with provable provenance."""
    func = call.func
    if isinstance(func, ast.Name):
        if func.id not in _BUILDERS:
            return False
        return True if provenance is None else func.id in provenance.direct
    if isinstance(func, ast.Attribute):
        if func.attr not in _BUILDERS:
            return False
        root = _root_name(func.value)
        if root is None:
            return False
        return True if provenance is None else root in provenance.module_roots
    return False


def _root_name(node: ast.AST) -> str | None:
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None

def _has_lenstronomy_escape(tree: ast.Module) -> bool:
    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent

    def _in_class_body_scope(node: ast.AST) -> bool:
        cur: ast.AST = node
        while cur in parents:
            parent = parents[cur]
            if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                return False
            if isinstance(parent, ast.ClassDef):
                return cur in parent.body
            cur = parent
        return False

    lens_names: set[str] = set()
    packages: set[str] = set()  # names of the package itself, which has __version__
    imports: Counter[str] = Counter()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _is_lenstronomy_module(alias.name):
                    if _in_class_body_scope(node):
                        return True
                    name = alias.asname or "lenstronomy"
                    lens_names.add(name)
                    imports[name] += 1
                    if alias.asname is None or alias.name == "lenstronomy":
                        packages.add(name)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and _is_lenstronomy_module(node.module):
                if _in_class_body_scope(node):
                    return True
                for alias in node.names:
                    if alias.name == "*":
                        lens_names.update(_BUILDERS)
                    else:
                        lens_names.add(alias.asname or alias.name)
                    imports[alias.asname or alias.name] += 1

    if not lens_names:
        return False

    # Names that nothing but a lenstronomy import binds.
    sites = _binding_sites(tree)
    only_imported = {name for name, count in imports.items() if sites[name] == count}

    def _is_version(value: ast.AST) -> bool:
        """True for ``lenstronomy.__version__``: a plain string, so its name isn't tracked."""
        return (
            isinstance(value, ast.Attribute)
            and value.attr == "__version__"
            and isinstance(value.value, ast.Name)
            and value.value.id in packages
            and value.value.id in only_imported
        )

    changed = True
    while changed:
        changed = False
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Assign)
                and _root_name(node.value) in lens_names
                and not _is_version(node.value)
            ):
                if _in_class_body_scope(node):
                    return True
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id not in lens_names:
                        lens_names.add(target.id)
                        changed = True
            elif (
                isinstance(node, ast.AnnAssign)
                and node.value is not None
                and isinstance(node.target, ast.Name)
                and _root_name(node.value) in lens_names
                and not _is_version(node.value)
            ):
                if _in_class_body_scope(node):
                    return True
                if node.target.id not in lens_names:
                    lens_names.add(node.target.id)
                    changed = True

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in ("__setattr__", "__delattr__"):
            return True
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value.strip().startswith("lenstronomy."):
                return True
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in lens_names:
            cur: ast.AST = node
            attrs: list[str] = []
            while isinstance(parents.get(cur), ast.Attribute):
                cur = parents[cur]
                attrs.append(cur.attr)
            if "mro" in attrs or "__get__" in attrs or "__call__" in attrs:
                return True
            parent = parents.get(cur)
            if (
                isinstance(cur, ast.Attribute)
                and cur.attr == "__version__"
                and isinstance(cur.ctx, ast.Load)
            ):
                continue
            if isinstance(parent, ast.Call) and parent.func is cur:
                continue
            if isinstance(parent, ast.Assign) and parent.value is cur and all(
                isinstance(t, ast.Name) for t in parent.targets
            ):
                continue
            if isinstance(parent, ast.AnnAssign) and parent.value is cur and isinstance(
                parent.target, ast.Name
            ):
                continue
            if (
                isinstance(parent, ast.Call)
                and isinstance(parent.func, ast.Name)
                and parent.func.id in ("isinstance", "issubclass")
                and parent.func.id not in sites
                and len(parent.args) == 2
                and parent.args[1] is cur
                and not parent.keywords
            ):
                continue
            if (
                isinstance(parent, ast.Compare)
                and len(parent.ops) == 1
                and isinstance(parent.ops[0], ast.IsNot)
                and len(parent.comparators) == 1
                and isinstance(parent.comparators[0], ast.Constant)
                and parent.comparators[0].value is None
                and parent.left is node
                and node.id in only_imported
                and isinstance(parents.get(parent), ast.Assert)
            ):
                continue
            return True

    return False

def _resolve(
    node: ast.AST,
    symbols: dict[str, Any],
    alloc: Callable[[], int] | None = None,
    built: dict[int, Any] | None = None,
    mutated: set[int] | None = None,
    bound: frozenset[str] = frozenset(),
    builder_provenance: _BuilderProvenance | None = None,
) -> Any:
    """Resolve a node to a Python value, UNRESOLVED, or containers thereof."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        val = _resolve(node.operand, symbols, alloc, built, mutated, bound, builder_provenance)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return -val if isinstance(node.op, ast.USub) else val
        return UNRESOLVED
    if isinstance(node, ast.Name):
        return symbols.get(node.id, UNRESOLVED)
    if isinstance(node, ast.NamedExpr):
        return _resolve(node.target, symbols, alloc, built, mutated, bound, builder_provenance)
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
    ):
        left = _resolve(node.left, symbols, alloc, built, mutated, bound, builder_provenance)
        right = _resolve(node.right, symbols, alloc, built, mutated, bound, builder_provenance)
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
        base = _resolve(node.value, symbols, alloc, built, mutated, bound, builder_provenance)
        if isinstance(node.slice, ast.Slice) and isinstance(base, (list, tuple)):
            bounds: list[int | None] = []
            for bound_node in (node.slice.lower, node.slice.upper, node.slice.step):
                if bound_node is None:
                    bounds.append(None)
                else:
                    val = _resolve(bound_node, symbols, alloc, built, mutated, bound, builder_provenance)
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
        key = _resolve(node.slice, symbols, alloc, built, mutated, bound, builder_provenance)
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
                seq = _resolve(el.value, symbols, alloc, built, mutated, bound, builder_provenance)
                if not isinstance(seq, (list, tuple)):
                    return UNRESOLVED
                items.extend(seq)
            else:
                items.append(_resolve(el, symbols, alloc, built, mutated, bound, builder_provenance))
        if isinstance(node, ast.Tuple):
            return tuple(items)
        return _TrackedList(items, _new_ids(alloc)) if alloc else items
    if isinstance(node, ast.Dict):
        out: dict[Any, Any] = {}
        for k, v in zip(node.keys, node.values):
            if k is None:
                # **mapping: merged in order, so it can override an earlier key.
                mapping = _resolve(v, symbols, alloc, built, mutated, bound, builder_provenance)
                if not isinstance(mapping, dict):
                    return UNRESOLVED
                out.update(mapping)
                continue
            key = _resolve(k, symbols, alloc, built, mutated, bound, builder_provenance)
            if key == UNRESOLVED or not isinstance(key, (str, int, float, bool, type(None))):
                return UNRESOLVED  # an unknown key could override any of the others
            out[key] = _resolve(v, symbols, alloc, built, mutated, bound, builder_provenance)
        return _TrackedDict(out, _new_ids(alloc)) if alloc else out
    if isinstance(node, ast.Call):
        if built is not None and id(node) in built:
            cached = built[id(node)]
            return _replace_mutated(cached, mutated, {}) if mutated else cached
        # Shallow-copy container idioms keep shared references to nested mutable elements
        # while giving the new outer container its own fresh identity.
        if (isinstance(node.func, ast.Attribute) and node.func.attr == "copy"
                and not node.args and not node.keywords):
            recv = _resolve(node.func.value, symbols, alloc, built, mutated, bound, builder_provenance)
            if isinstance(recv, list):
                return _TrackedList(recv, _new_ids(alloc)) if alloc else list(recv)
            if isinstance(recv, dict):
                return _TrackedDict(recv, _new_ids(alloc)) if alloc else dict(recv)
        if (isinstance(node.func, ast.Name) and node.func.id in _COPY_BUILTINS
                and node.func.id not in bound and len(node.args) == 1 and not node.keywords):
            if not isinstance(node.args[0], ast.Starred):
                arg_val = _resolve(node.args[0], symbols, alloc, built, mutated, bound, builder_provenance)
                if node.func.id == "list" and isinstance(arg_val, (list, tuple)):
                    return _TrackedList(arg_val, _new_ids(alloc)) if alloc else list(arg_val)
                if node.func.id == "tuple" and isinstance(arg_val, (list, tuple)):
                    return tuple(arg_val)
                if node.func.id == "dict" and isinstance(arg_val, dict):
                    return _TrackedDict(arg_val, _new_ids(alloc)) if alloc else dict(arg_val)
        return _build(node, symbols, alloc, built, mutated, bound, builder_provenance)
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


def _lazy_type_expr_runs_code(tree: ast.Module) -> bool:
    """True when a type-parameter bound or default, or the value of a ``type`` statement, could run code.

    Python evaluates these when something reads them. That can happen anywhere in the script, and
    after their names were rebound, so the whole script is checked, as for a dynamic escape.
    """
    expressions: list[ast.expr] = []
    imports: Counter[str] = Counter()
    types: Counter[str] = Counter()  # names of type statements and type parameters
    classes: Counter[str] = Counter()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ClassDef):
            classes[node.name] += 1
        elif isinstance(node, ast.TypeAlias):
            types[node.name.id] += 1
            expressions.append(node.value)
        elif isinstance(node, _TYPE_PARAM_NODES):
            types[node.name] += 1
            bounds = (getattr(node, "bound", None), getattr(node, "default_value", None))
            expressions += [expr for expr in bounds if expr is not None]
    sites = _binding_sites(tree)

    def static(node: ast.AST, alone: bool = False) -> bool:
        if isinstance(node, ast.Constant):
            return True
        if isinstance(node, ast.Name):
            name = node.id
            if sites[name] == imports[name] + types[name]:
                return sites[name] > 0 or name in _BUILTIN_NAMES
            # Box[int], Box | None and Union[Box, int] can run the code of the script's own class.
            return alone and sites[name] == imports[name] + types[name] + classes[name]
        if isinstance(node, (ast.Tuple, ast.List)):  # a list as in Callable[[str], float]
            return all(static(item, alone) for item in node.elts)
        if isinstance(node, ast.Attribute):  # np.ndarray, but Alias.__value__ could be a class again
            base = node.value
            if isinstance(base, ast.Name) and types[base.id]:
                return False
            return isinstance(base, (ast.Name, ast.Attribute)) and static(base)
        if isinstance(node, ast.Subscript):
            return static(node.value) and static(node.slice)
        if isinstance(node, ast.Starred):  # tuple[int, *Ts]: unpacking a type parameter runs nothing
            return static(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            # Literal[-1, 1]: a sign on a numeric literal is still a constant.
            return isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float))
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return static(node.left) and static(node.right)
        return False

    return not all(static(expr, alone=True) for expr in expressions)


def _has_dynamic_escape(tree: ast.Module) -> bool:
    """True when the script mentions dynamic execution or namespace/frame access anywhere.

    This is a best-effort denylist, not a sandbox: a script can still reach module
    state through a route that is not listed here. When a script mentions any listed
    name, every checked parameter is reported UNRESOLVED rather than matched.
    """
    dynamic_attribute_accessors = {"getattr", "setattr", "delattr"}
    if _lazy_type_expr_runs_code(tree):
        return True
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
                if alias.name.split(".", 1)[0] in _ESCAPE_MODULES:
                    return True
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".", 1)[0] in _ESCAPE_MODULES:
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
    given_twice: set[str] | None = None,
    extra_positional: str | None = None,
    builder_provenance: _BuilderProvenance | None = None,
) -> dict[str, Any]:
    """The call's arguments, resolved and bound to the callee's leading parameter ``names``.

    Keyword arguments are kept under their own names. An argument the call does
    not pass is absent, or UNRESOLVED when a ``*`` or ``**`` expansion that cannot
    be resolved might be passing it. A name passed more than once (by position and
    by keyword, or by a keyword and a ``**`` mapping) is UNRESOLVED, and is added
    to ``given_twice`` when that set is passed. For a lenstronomy call Python
    raises TypeError; a function of the script's own can still run, when the name
    is a positional-only parameter and also a key of its ``**`` parameter. With
    ``extra_positional``, positional arguments past the end of ``names`` are kept as
    UNRESOLVED under that key.
    """
    out: dict[str, Any] = {}
    twice: set[str] = set()

    def bind(name: str, value: Any) -> None:
        if name in out:
            twice.add(name)
        out[name] = value

    opaque = False
    for i, arg in enumerate(call.args):
        if isinstance(arg, ast.Starred):
            opaque = True
            break
        if i < len(names):
            bind(names[i], _resolve(arg, symbols, alloc, built, mutated, bound, builder_provenance))
        elif extra_positional is not None:
            out[extra_positional] = UNRESOLVED
    for keyword in call.keywords:
        if keyword.arg is not None:
            bind(keyword.arg, _resolve(keyword.value, symbols, alloc, built, mutated, bound, builder_provenance))
            continue
        mapping = _resolve(keyword.value, symbols, alloc, built, mutated, bound, builder_provenance)
        if isinstance(mapping, dict):
            for k, v in mapping.items():
                if isinstance(k, str):
                    bind(k, v)
                else:
                    opaque = True  # Python raises TypeError: keywords must be strings
        else:
            opaque = True
    for name in twice:
        out[name] = UNRESOLVED
    if given_twice is not None:
        given_twice.update(twice)
    if opaque:
        for name in names:
            out.setdefault(name, UNRESOLVED)
        if extra_positional is not None:
            out[extra_positional] = UNRESOLVED
    return out


def _undescribed_arguments(builder: str, args: dict[str, Any]) -> dict[str, Any]:
    """The arguments the call passes that the validated parameter set does not describe.

    One that equals its default is left out, so two builders that differ only in
    writing a default out stay equal when their branches meet.
    """
    described, defaults = _DESCRIBED_ARGUMENTS[builder], dict(_BUILDER_SIGNATURES[builder])
    return {
        k: v
        for k, v in args.items()
        if k not in described
        and not (defaults.get(k, _NO_DEFAULT) is not _NO_DEFAULT and _argument_is_default(defaults[k], v))
    }


def _undescribed_numerics(value: Any) -> dict[str, Any]:
    """The keys of kwargs_numerics that are not at Numerics' default.

    A kwargs_numerics the check cannot read (computed at runtime, not a dict, or with a
    key that is not a string) is reported under ``_OPAQUE_NUMERICS``.
    """
    if value is None:
        return {}
    if not isinstance(value, dict):
        return {_OPAQUE_NUMERICS: UNRESOLVED}
    defaults = dict(_BUILDER_SIGNATURES["kwargs_numerics"])
    out: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            out[_OPAQUE_NUMERICS] = UNRESOLVED
        elif key in defaults and item != UNRESOLVED and _argument_is_default(defaults[key], item):
            continue
        else:
            out[key] = item
    return out


def _build(
    call: ast.Call,
    symbols: dict[str, Any],
    alloc: Callable[[], int] | None = None,
    built: dict[int, Any] | None = None,
    mutated: set[int] | None = None,
    bound: frozenset[str] = frozenset(),
    builder_provenance: _BuilderProvenance | None = None,
) -> Any:
    """What a call returns, as far as the check follows it."""
    if not _is_valid_builder_call(call, builder_provenance):
        return UNRESOLVED
    name = _call_name(call)
    if name == "ImageData":
        # Followed when built as ImageData(**kwargs_data) from data_configure_simple.
        # **kwargs_data unpacks at call time, so snapshot its config into a fresh _Built:
        # top-level edits to kwargs_data (e.g. kwargs_data["image_data"] = image) do not
        # alter an already-constructed ImageData, while writes reaching inside shared
        # array values of kwargs_data (tracked via value_ids) still invalidate it.
        expansions = [k.value for k in call.keywords if k.arg is None]
        config = (
            _resolve(expansions[0], symbols, alloc, built, mutated, bound, builder_provenance)
            if len(expansions) == 1 and not call.args
            else UNRESOLVED
        )
        is_config = isinstance(config, _Built) and config.kind == "data_configure_simple"
        snapshot = (
            _Built(config.kind, dict(config.fields), _new_ids(alloc), config.value_ids)
            if is_config
            else UNRESOLVED
        )
        # Its other keywords (ra_shift=..., noise_map=...) are judged like the others'.
        extras = {
            k.arg: UNRESOLVED
            if k.arg in _KWARGS_DATA_KEYS
            else _resolve(k.value, symbols, alloc, built, mutated, bound, builder_provenance)
            for k in call.keywords
            if k.arg is not None
        }
        if call.args:
            extras[_EXTRA_POSITIONAL] = UNRESOLVED
        return _Built(
            "ImageData", {"config": snapshot, "extras": _undescribed_arguments("ImageData", extras)}, _new_ids(alloc)
        )
    given_twice: set[str] = set()
    args = _arguments(
        call, symbols, _PARAMETERS[name], alloc, built, mutated, bound, given_twice,
        extra_positional=_EXTRA_POSITIONAL if name in _BUILDER_SIGNATURES else None,
        builder_provenance=builder_provenance,
    )
    if given_twice:
        # Python raises TypeError on this call, so it builds nothing.
        return UNRESOLVED
    if name == "data_configure_simple":
        for camel, snake in _GRID_ALIASES:
            if snake in args:
                value = args.pop(snake)
                # Both spellings bound is the same argument given twice (TypeError).
                args[camel] = UNRESOLVED if camel in args else value
        # numPix and deltaPix are required; exposure_time and background_rms default to None.
        fields = {
            k: args.get(k, _MISSING if k in ("numPix", "deltaPix") else None)
            for k in ("numPix", "deltaPix", "exposure_time", "background_rms")
        }
        fields["extras"] = _undescribed_arguments(name, args)
        return _Built(name, fields, _new_ids(alloc), _new_ids(alloc))
    if name == "PSF":
        return _Built(
            "PSF",
            {"psf_type": args.get("psf_type", _PSF_DEFAULT_TYPE),
             "fwhm": args.get("fwhm"), "pixel_size": args.get("pixel_size"),
             "extras": _undescribed_arguments(name, args)},
            _new_ids(alloc),
        )
    if name == "ImageModel":
        return _Built(
            "ImageModel",
            {"data": args.get("data_class"), "psf": args.get("psf_class"),
             "lens": args.get("lens_model_class"), "source": args.get("source_model_class"),
             "extras": _undescribed_arguments(name, args),
             "numerics": _undescribed_numerics(args.get("kwargs_numerics"))},
            _new_ids(alloc),
        )
    # LensModel/LightModel read the model-name list at construction time, so snapshot it.
    models = args.get(_PARAMETERS[name][0], _MISSING)
    if isinstance(models, list):
        models = _TrackedList(models, _new_ids(alloc)) if alloc else list(models)
    return _Built(name, {"models": models, "extras": _undescribed_arguments(name, args)}, _new_ids(alloc))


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
) -> tuple[set[str], set[tuple[str, int]], set[str], list[ast.FunctionDef | ast.AsyncFunctionDef]]:
    """Return ``(globals, nonlocals, free_reads, reached_fns)`` reachable from ``fn``."""
    g_names: set[str] = set()
    nl_names: set[tuple[str, int]] = set()
    free_reads: set[str] = set()
    reached = {id(fn): fn}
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
                if callee is not None and id(callee) not in reached:
                    reached[id(callee)] = callee
                    todo.append(callee)
    return g_names, nl_names, free_reads, list(reached.values())


def _reads_image(fns: list[ast.FunctionDef | ast.AsyncFunctionDef]) -> bool:
    """Does any of ``fns`` read an ``image`` attribute, so that it may render?"""
    return any(
        isinstance(node, ast.Attribute) and node.attr == "image" and isinstance(node.ctx, ast.Load)
        for fn in fns for node in ast.walk(fn)
    )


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
            state.render_values.get(n, _ABSENT),
        )
        for n in names
    )


def _same_snapshot(a: tuple[Any, ...], b: tuple[Any, ...]) -> bool:
    return len(a) == len(b) and all(
        x[0] is y[0] and x[1] == y[1] and x[2] == y[2] and x[3] == y[3]
        for x, y in zip(a, b)
    )


class _State:
    """The names bound on one control-flow path, and what that path built and rendered."""

    def __init__(
        self,
        symbols: dict[str, Any] | None = None,
        found: dict[str, Any] | None = None,
        mutated: set[int] | None = None,
        aliases: dict[str, set[int]] | None = None,
        value_aliases: dict[str, set[int]] | None = None,
        render_values: dict[str, Any] | None = None,
        render_expr_values: dict[int, Any] | None = None,
        last_render_ids: Any = None,
        save_events: list[tuple[Any, Any, bool, int]] | None = None,
        return_render_ids: Any = None,
    ) -> None:
        self.symbols: dict[str, Any] = dict(symbols or {})
        self.found: dict[str, Any] = dict(found or {})
        self.mutated: set[int] = set(mutated or ())
        self.aliases: dict[str, set[int]] = {
            k: set(v) for k, v in (aliases or {}).items()
        }
        self.value_aliases: dict[str, set[int]] = {
            k: set(v) for k, v in (value_aliases or {}).items()
        }
        # Data-flow metadata for connecting a verified render to every saved array.
        self.render_values: dict[str, Any] = dict(render_values or {})
        self.render_expr_values: dict[int, Any] = dict(render_expr_values or {})
        self.last_render_ids = last_render_ids
        self.save_events: list[tuple[Any, Any, bool, int]] = list(save_events or ())
        self.return_render_ids = return_render_ids
        # For each escaped function walked on this path, the names it reads and what each held at
        # that time (see _snapshot): it is walked again only once one of them has changed
        # (see run_escaped).
        self.walked: dict[int, tuple[tuple[str, ...], tuple[Any, ...]]] = {}

    def copy(self) -> _State:
        out = _State(
            self.symbols,
            self.found,
            self.mutated,
            self.aliases,
            self.value_aliases,
            render_values=self.render_values,
            render_expr_values=self.render_expr_values,
            last_render_ids=self.last_render_ids,
            save_events=self.save_events,
            return_render_ids=self.return_render_ids,
        )
        out.walked = dict(self.walked)
        return out

    def take(self, other: _State) -> None:
        self.symbols, self.found = other.symbols, other.found
        self.mutated, self.aliases = other.mutated, other.aliases
        self.value_aliases = other.value_aliases
        self.render_values = other.render_values
        self.render_expr_values = other.render_expr_values
        self.last_render_ids = other.last_render_ids
        self.save_events = other.save_events
        self.return_render_ids = other.return_render_ids
        self.walked = other.walked


def _merge_render_value(values: list[Any]) -> Any:
    """Merge render provenance across control-flow paths."""
    if not values:
        return None

    if all(value == values[0] for value in values[1:]):
        return values[0]

    if all(isinstance(value, frozenset) for value in values):
        return frozenset().union(*values)

    if all(isinstance(value, tuple) for value in values):
        if len({len(value) for value in values}) != 1:
            return UNRESOLVED
        return tuple(
            _merge_render_value([value[i] for value in values])
            for i in range(len(values[0]))
        )

    if all(isinstance(value, _RenderDict) for value in values):
        entries = [value.entries for value in values]
        if len({len(value) for value in entries}) != 1:
            return UNRESOLVED
        merged = []
        for i in range(len(entries[0])):
            keys = [entry[i][0] for entry in entries]
            if not all(key == keys[0] for key in keys[1:]):
                return UNRESOLVED
            merged.append(
                (
                    keys[0],
                    _merge_render_value([entry[i][1] for entry in entries]),
                )
            )
        return _RenderDict(tuple(merged))

    return UNRESOLVED


def _merge_render_map(paths: list[_State], attr: str) -> dict:
    tables = [getattr(path, attr) for path in paths]
    merged = {}
    for key in {key for table in tables for key in table}:
        values = [table.get(key, _ABSENT) for table in tables]
        merged[key] = (
            UNRESOLVED
            if any(value is _ABSENT for value in values)
            else _merge_render_value(values)
        )
    return merged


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
    merged.render_values = _merge_render_map(paths, "render_values")
    merged.render_expr_values = _merge_render_map(paths, "render_expr_values")
    merged.last_render_ids = _merge_render_value(
        [path.last_render_ids for path in paths]
    )
    merged.return_render_ids = _merge_render_value(
        [path.return_render_ids for path in paths]
    )

    for path in paths:
        for event in path.save_events:
            if event not in merged.save_events:
                merged.save_events.append(event)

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

    for attr in ("render_values", "render_expr_values"):
        dst_table = getattr(dst, attr)
        src_table = getattr(src, attr)
        for key in set(dst_table) | set(src_table):
            left = dst_table.get(key, _ABSENT)
            right = src_table.get(key, _ABSENT)
            dst_table[key] = (
                UNRESOLVED
                if left is _ABSENT or right is _ABSENT
                else _merge_render_value([left, right])
            )

    dst.last_render_ids = _merge_render_value(
        [dst.last_render_ids, src.last_render_ids]
    )
    dst.return_render_ids = _merge_render_value(
        [dst.return_render_ids, src.return_render_ids]
    )
    for event in src.save_events:
        if event not in dst.save_events:
            dst.save_events.append(event)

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
        skippable_defs: frozenset[int] = frozenset(),
        builder_provenance: _BuilderProvenance | None = None,
    ) -> None:
        self.bound_names = bound_names
        self.own_operator_methods: frozenset[str] = frozenset()
        self._annotation_lambdas: dict[tuple[int, str], ast.Lambda] = {}
        self.binding_sites = binding_sites or Counter()
        self.shadowed_exits = shadowed_exits
        self.numpy_aliases = numpy_aliases
        self.builder_provenance = builder_provenance
        self.functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
        self._shadowed_builders: set[str] = set()
        # Names that may hold another function than the def in ``functions``.
        self._maybe_rebound: set[str] = set()
        # The defs those names held before, by name and id: a call may still run one of them.
        self._other_defs: dict[str, dict[int, ast.FunctionDef | ast.AsyncFunctionDef]] = {}
        # Defs escaped before the script used them, by id (see _walked_before).
        self._escaped_early: set[int] = set()
        # Set once a known value became unknown: a branch may then be walked that never runs.
        self._forgot_value = False
        self._skippable_defs = skippable_defs
        # The def a name held before it was redefined: a call may run either one.
        self.earlier_defs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
        # How deep the walk is inside an assignment target's sub-expressions.
        self.target_depth = 0
        self.active: list[str] = []
        self.returns: list[list[_State]] = []  # one list per running function
        self.loop_breaks: list[list[_State]] = []  # break exits per running loop
        self.loop_continues: list[list[_State]] = []  # continue edges per running loop
        self.program_exits: list[_State] = []  # sys.exit/exit/quit (run enclosing finally)
        self.hard_exits: list[_State] = []  # os._exit (skips enclosing finally)
        self.maybe_exited = False  # True once a shadowed possible exit has been recorded
        self._raises = 0  # raise statements walked so far; a with body that raises may be swallowed
        self._next_obj_id = 0
        self._next_render_id = 0
        self._lenstronomy_ids: set[int] = set()
        self._class_reached = False  # type(x) or x.__class__ gave the script a lenstronomy class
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
        self._class_names: set[str] = set()  # classes the script defines itself
        # Per function being walked: its parameters, each with the def of the same name that it
        # hides. That holds inside its own body only, not in the functions that body calls.
        self._param_shadowed_stack: list[
            dict[str, ast.FunctionDef | ast.AsyncFunctionDef | None]
        ] = []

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

    @staticmethod
    def _render_provenance_union(values: list[Any]) -> Any:
        """Combine render origins while preserving uncertainty."""
        origins: set[int] = set()
        unresolved = False

        def visit(value: Any) -> None:
            nonlocal unresolved
            if value is None:
                return
            if isinstance(value, str) and value == UNRESOLVED:
                unresolved = True
            elif isinstance(value, frozenset):
                origins.update(value)
            elif isinstance(value, (tuple, list)):
                for item in value:
                    visit(item)
            elif isinstance(value, _RenderDict):
                for _, item in value.entries:
                    visit(item)
            else:
                unresolved = True

        for value in values:
            visit(value)

        if unresolved:
            return UNRESOLVED
        return frozenset(origins) if origins else None

    def _render_provenance(
        self,
        expr: ast.AST | None,
        state: _State,
        built: dict[int, Any] | None = None,
    ) -> Any:
        """Trace whether an expression derives from a verified render.

        This is static provenance tracking, not semantic proof of image content.
        It cannot distinguish genuine processing from expressions such as
        ``image * 0 + unrelated_array``, ``image[:] = unrelated_array``,
        ``np.copyto(image, unrelated_array)`` or ``np.where(condition, unrelated_array, image)``;
        runtime fingerprinting is deliberately
        outside this check.
        """
        if expr is None:
            return None

        if isinstance(expr, ast.Name):
            return state.render_values.get(expr.id)

        if isinstance(expr, ast.NamedExpr):
            return self._render_provenance(expr.value, state, built)

        if isinstance(expr, (ast.List, ast.Tuple)):
            return tuple(
                self._render_provenance(item, state, built) for item in expr.elts
            )

        if isinstance(expr, ast.Dict):
            entries = []
            for key, value in zip(expr.keys, expr.values):
                if key is None:
                    return UNRESOLVED
                key_value = _resolve(
                    key, state.symbols, built=built, bound=self.bound_names
                )
                entries.append(
                    (
                        key_value,
                        self._render_provenance(value, state, built),
                    )
                )
            return _RenderDict(tuple(entries))

        if isinstance(expr, ast.Subscript):
            base = self._render_provenance(expr.value, state, built)
            index = _resolve(
                expr.slice, state.symbols, built=built, bound=self.bound_names
            )
            if isinstance(base, (tuple, list)) and isinstance(index, int):
                try:
                    return base[index]
                except IndexError:
                    return UNRESOLVED
            if isinstance(base, _RenderDict) and index != UNRESOLVED:
                for key, value in base.entries:
                    try:
                        if key == index:
                            return value
                    except (TypeError, ValueError):
                        return UNRESOLVED
                return None
            return base

        if isinstance(expr, ast.IfExp):
            condition = _truth(expr.test, state.symbols, self.bound_names)
            if condition is True:
                return self._render_provenance(expr.body, state, built)
            if condition is False:
                return self._render_provenance(expr.orelse, state, built)
            values = [
                self._render_provenance(expr.body, state, built),
                self._render_provenance(expr.orelse, state, built),
            ]
            # A conditional expression evaluates to exactly one branch. Unlike arithmetic
            # noise addition, an unverified alternative cannot be ignored.
            if any(value is None or value == UNRESOLVED for value in values):
                return UNRESOLVED
            return self._render_provenance_union(values)

        if isinstance(expr, ast.BoolOp):
            values = [
                self._render_provenance(item, state, built) for item in expr.values
            ]
            # Boolean operators also return one of their operands, so every possible
            # operand must carry render provenance.
            if any(value is None or value == UNRESOLVED for value in values):
                return UNRESOLVED
            return self._render_provenance_union(values)

        if isinstance(expr, ast.BinOp):
            return self._render_provenance_union(
                [
                    self._render_provenance(expr.left, state, built),
                    self._render_provenance(expr.right, state, built),
                ]
            )

        if isinstance(expr, ast.UnaryOp):
            return self._render_provenance(expr.operand, state, built)

        if isinstance(expr, ast.Attribute):
            if expr.attr in {"T", "real", "imag"}:
                return self._render_provenance(expr.value, state, built)
            return None

        if isinstance(expr, ast.Call):
            recorded = state.render_expr_values.get(id(expr), _ABSENT)
            if recorded is not _ABSENT:
                return recorded

            name = _call_name(expr)
            array_transforms = {
                "astype",
                "copy",
                "reshape",
                "transpose",
                "ravel",
                "flatten",
                "squeeze",
                "clip",
                "convolve",
                "convolve1d",
                "convolve2d",
                "gaussian_filter",
                "gaussian_filter1d",
                "fftconvolve",
                "oaconvolve",
                "correlate",
                "correlate2d",
                "median_filter",
                "uniform_filter",
                "normalize",
                "nan_to_num",
                "maximum",
                "minimum",
                "where",
                "add",
                "subtract",
                "multiply",
                "divide",
                "true_divide",
                "sqrt",
                "absolute",
                "abs",
                "exp",
                "log",
                "log1p",
                "power",
                "asarray",
                "array",
                "float16",
                "float32",
                "float64",
                "int16",
                "int32",
                "int64",
                "round",
                "around",
                "ascontiguousarray",
                "stack",
                "hstack",
                "vstack",
                "concatenate",
                "pad",
                "rot90",
                "flip",
                "flipud",
                "fliplr",
                "roll",
                "resize",
                "rescale",
                "resample",
                "fft2",
                "ifft2",
                "fftn",
                "ifftn",
                "fft",
                "ifft",
                "rfft",
                "irfft",
                "fftn",
                "ifftn",
                "real",
                "imag",
            }
            scalar_reductions = {
                "mean",
                "std",
                "sum",
                "max",
                "min",
                "amax",
                "amin",
                "median",
                "nanmean",
                "nanstd",
                "nansum",
                "nanmax",
                "nanmin",
                "nanmedian",
                "percentile",
                "nanpercentile",
                "quantile",
                "nanquantile",
            }
            noise_generators = {"standard_normal", "random", "rand", "randn"}
            shape_only = {"zeros_like", "ones_like", "empty_like", "full_like"}
            noise_helpers = {"add_poisson", "add_background"}
            if name == "normal":
                # A Gaussian draw with loc=image is image-derived; scale/size only
                # control the noise distribution and must not lend provenance alone.
                location = (
                    expr.args[0]
                    if expr.args
                    else next(
                        (kw.value for kw in expr.keywords if kw.arg == "loc"), None
                    )
                )
                return self._render_provenance(location, state, built)
            if name == "poisson":
                # Poisson noise is sampled from its lambda/rate array. Preserve that
                # input's provenance; an independent Gaussian/random draw must not
                # acquire image provenance merely because its scale used image.std().
                rate = (
                    expr.args[0]
                    if expr.args
                    else next(
                        (
                            kw.value
                            for kw in expr.keywords
                            if kw.arg in {"lam", "lambda_"}
                        ),
                        None,
                    )
                )
                return self._render_provenance(rate, state, built)
            values = [self._render_provenance(arg, state, built) for arg in expr.args]
            values.extend(
                self._render_provenance(kw.value, state, built) for kw in expr.keywords
            )
            if isinstance(expr.func, ast.Attribute):
                values.append(self._render_provenance(expr.func.value, state, built))

            if (
                name in scalar_reductions
                or name in noise_generators
                or name in noise_helpers
                or name in shape_only
            ):
                return None
            combined = self._render_provenance_union(values)
            if combined is None:
                return None
            if name in array_transforms:
                return combined
            return UNRESOLVED

        return None

    def _invalidate_render_container_provenance(
        self, target: ast.AST, state: _State, built: dict[int, Any] | None = None
    ) -> None:
        """Invalidate render provenance after mutating a list/dict and all its aliases."""
        value = _resolve(
            target,
            state.symbols,
            built=built,
            mutated=state.mutated,
            bound=self.bound_names,
        )
        if not isinstance(value, (list, dict)):
            return
        object_ids = set(_obj_ids(value))
        for name, current in state.symbols.items():
            is_container = isinstance(current, (list, dict))
            aliases = set(state.aliases.get(name, ()))
            if is_container and (
                current is value or (object_ids and object_ids & set(_obj_ids(current)))
            ):
                state.render_values[name] = UNRESOLVED
            elif object_ids and aliases & object_ids:
                state.render_values[name] = UNRESOLVED
        if isinstance(target, ast.Name):
            state.render_values[target.id] = UNRESOLVED

    def _invalidate_render_container_value(self, value: Any, state: _State) -> None:
        """Invalidate render provenance for the container a name held before an index ran."""
        if not isinstance(value, (list, dict)):
            return
        object_ids = set(_obj_ids(value))
        for name, current in state.symbols.items():
            is_container = isinstance(current, (list, dict))
            aliases = set(state.aliases.get(name, ()))
            if is_container and (
                current is value or (object_ids and object_ids & set(_obj_ids(current)))
            ):
                state.render_values[name] = UNRESOLVED
            elif object_ids and aliases & object_ids:
                state.render_values[name] = UNRESOLVED

    def _bind_render_provenance(
        self, target: ast.AST, provenance: Any, state: _State
    ) -> None:
        """Bind render provenance alongside a variable or unpacked container."""
        if isinstance(target, ast.Starred):
            self._bind_render_provenance(target.value, provenance, state)
        elif isinstance(target, ast.Name):
            if provenance is None:
                state.render_values.pop(target.id, None)
            else:
                state.render_values[target.id] = provenance
        elif isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(provenance, (tuple, list)) and len(provenance) == len(
                target.elts
            ):
                for item, origin in zip(target.elts, provenance):
                    self._bind_render_provenance(item, origin, state)
            else:
                for item in target.elts:
                    self._bind_render_provenance(
                        item, UNRESOLVED if provenance is not None else None, state
                    )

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

    def _loop_element_render_provenance(self, provenance: Any) -> Any:
        """Return provenance shared by every possible element of an iterable.

        A loop target is safe only when every possible value comes from a verified
        render. In particular, ``[image, unrelated]`` must not inherit the render
        provenance from only its first element.
        """
        if isinstance(provenance, (tuple, list)):
            if not provenance:
                return None
            if all(item is None for item in provenance):
                return None
            if any(item is None for item in provenance):
                return UNRESOLVED
            return self._render_provenance_union(list(provenance))
        return provenance

    def _bind_loop_target(
        self, target: ast.AST, iter_node: ast.AST, state: _State
    ) -> None:
        iterable_provenance = self._render_provenance(iter_node, state)
        # Work out each name's own elements first, then bind in target order, so an index
        # that uses an earlier name (``for alias, L[alias.update(...)] in ...``) sees
        # that name bound before the subscript is stored.
        elements = self._loop_target_aliases(target, iter_node, state)
        origins: list[Any] = [None] * len(elements)
        if isinstance(target, ast.Name):
            origins = [self._loop_element_render_provenance(iterable_provenance)]
        elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(
            iterable_provenance, (tuple, list)
        ):
            rows = iterable_provenance
            if rows and all(
                isinstance(row, (tuple, list)) and len(row) == len(target.elts)
                for row in rows
            ):
                columns = [
                    self._loop_element_render_provenance(column)
                    for column in zip(*rows)
                ]
                # A paired target gives one element per name; otherwise the whole target
                # is the single element and takes the whole origin.
                origins = [columns] if len(elements) == 1 and elements[0][0] is target else columns
        for (element, alias_ids), origin in zip(elements, origins):
            if self.bind(element, UNRESOLVED, state, alias_ids=alias_ids or None):
                return True
            # Stamp the origin now: a later index in the same target can rebind this name.
            self._bind_render_provenance(element, origin, state)

    def _loop_target_aliases(
        self, target: ast.AST, iter_node: ast.AST, state: _State
    ) -> list[tuple[ast.AST, set[int]]]:
        """Each name of a loop target with the ids of its own elements, in target order."""
        if isinstance(target, ast.Starred):
            return self._loop_target_aliases(target.value, iter_node, state)
        paired = (isinstance(target, (ast.Tuple, ast.List))
                  and not any(isinstance(el, ast.Starred) for el in target.elts))
        if isinstance(iter_node, ast.Call):
            name = _call_name(iter_node)
            if name == "enumerate" and iter_node.args:
                elem_ids = self._iter_element_ids(iter_node.args[0], state)
                if paired and len(target.elts) == 2:
                    return [(target.elts[0], set()), (target.elts[1], elem_ids)]
                return [(target, elem_ids)]
            if name == "items" and isinstance(iter_node.func, ast.Attribute):
                val_ids = self._dict_value_ids(iter_node.func.value, state)
                if paired and len(target.elts) == 2:
                    return [(target.elts[0], set()), (target.elts[1], val_ids)]
                return [(target, val_ids)]
            if name == "zip" and paired and len(target.elts) == len(iter_node.args):
                return [
                    (el, self._iter_element_ids(arg, state))
                    for el, arg in zip(target.elts, iter_node.args)
                ]
        val = _resolve(iter_node, state.symbols, bound=self.bound_names)
        if (paired and isinstance(val, (list, tuple)) and val
                and all(isinstance(row, (list, tuple)) and len(row) == len(target.elts) for row in val)):
            out: list[tuple[ast.AST, set[int]]] = []
            for index, item in enumerate(target.elts):
                column = [row[index] for row in val]
                out.append((item, self._all_element_ids(column)))
            return out
        return [(target, self._iter_element_ids(iter_node, state))]

    def _all_element_ids(self, values: list[Any]) -> set[int]:
        """Every tracked id in a column of loop elements, the element itself included."""
        ids: set[int] = set()
        for value in values:
            ids.update(_all_tracked_ids(value, include_self=True))
        return ids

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
            self._run_own_operator(target, state)
            self.invalidate(self._mutable_target_ids(target.value, state), state)

    def block(self, stmts: list[ast.stmt], state: _State) -> bool:
        for stmt in stmts:
            if self.statement(stmt, state):
                return True  # the rest of the block never runs
        return False

    def _walk_annotations(self, node: ast.stmt, state: _State) -> None:
        """An annotation may run now or later: walk it like the body of a lambda."""
        for expr in _annotation_expressions(node):
            if isinstance(expr, (ast.Constant, ast.Name)):
                continue  # nothing to run
            key = (id(node), ast.dump(expr))
            wrapper = self._annotation_lambdas.get(key)
            if wrapper is None:
                no_args = ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[])
                wrapper = ast.fix_missing_locations(ast.Lambda(args=no_args, body=expr))
                self._annotation_lambdas[key] = wrapper
            self._walk_extra(self.lambda_def(wrapper), set(), state)
            if any(isinstance(sub, ast.NamedExpr) for sub in ast.walk(expr)):
                after = state.copy()  # := binds in the enclosing scope, if the annotation runs
                self.calls(expr, after)
                state.take(_merge([state, after]))
                self._forgot_value = True

    def _walk_extra(self, fn: ast.FunctionDef | None, ids: set[int], state: _State) -> None:
        """Something may run here that isn't a call: note what ``fn``, or any escaped function, can change.

        The functions don't count as walked: one may render again after the next render, so a later
        call has to walk it again. And once a known value is unknown, a branch that never runs may be
        walked (see _replace_def).
        """
        walked, mutated = dict(state.walked), set(state.mutated)
        self.invalidate(ids, state)
        if fn is None:
            self.run_escaped(state)
        else:
            self.escape_function(fn, state)
        state.walked = walked
        self._forgot_value |= state.mutated != mutated

    def statement(self, node: ast.stmt, state: _State) -> bool:
        self._walk_annotations(node, state)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            a = node.args
            for expr in (*a.defaults, *(d for d in a.kw_defaults if d is not None)):
                if self.calls(expr, state):  # default values run when the def does
                    return True
            self._capture_defaults(node, state)
            if node.name in self.functions:
                self.earlier_defs[node.name] = self.functions[node.name]
            self._replace_def(node.name, node, state)  # the body runs only where it is called
            if self._frame_defs:
                self._frame_defs[-1].append(node)
            self._defs += 1
            for deco in reversed(node.decorator_list):
                # A decorator is called with the function: the function escapes into it.
                apply = ast.Call(func=deco, args=[ast.Name(id=node.name, ctx=ast.Load())], keywords=[])
                if self.calls(apply, state):
                    return True
            if node.decorator_list:
                self._replace_def(node.name, None, state)  # the name now holds what the decorators returned
            state.symbols[node.name] = UNRESOLVED
            state.aliases.pop(node.name, None)
            state.value_aliases.pop(node.name, None)
            state.render_values[node.name] = UNRESOLVED
            self._record_exc_point(state)
            return False
        if isinstance(node, ast.ClassDef):
            return self.class_def(node, state)
        if type(node).__name__ == "TypeAlias":
            # ``type X = ...`` is lazy: ``_has_dynamic_escape`` already rejected a value
            # that could run code, so only the name it binds is left to record.
            self.bind(node.name, UNRESOLVED, state)
            return False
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
            value = _resolve(
                node.value, state.symbols, self._alloc, built_now, state.mutated,
                self.bound_names, self.builder_provenance,
            )
            alias_ids = self._expr_aliases(node.value, state) if value == UNRESOLVED else set()
            value_alias_ids = self._expr_value_aliases(node.value, state) - _all_tracked_ids(value)
            render_provenance = self._render_provenance(node.value, state, built_now)
            for index, target in enumerate(node.targets):
                # Python evaluates the right-hand side once, before the first target, so every
                # target of a chained assignment gets the same object. An earlier target's
                # index can still change what it holds (``slots[bag.reverse() or 0] = out = bag``).
                if index and self._render_provenance(node.value, state, built_now) != render_provenance:
                    render_provenance = UNRESOLVED
                # The origin is set together with each name as it binds, so a call in a
                # later element (or its index) that invalidates an earlier name is not
                # undone by a stamp for the whole target.
                if self.bind(
                    target,
                    value,
                    state,
                    alias_ids=alias_ids,
                    value_alias_ids=value_alias_ids,
                    provenance=render_provenance,
                ):
                    return True
        elif isinstance(node, ast.AnnAssign):
            if node.value is not None:  # a bare annotation binds nothing
                value = _resolve(
                    node.value, state.symbols, self._alloc, built_now, state.mutated,
                    self.bound_names, self.builder_provenance,
                )
                alias_ids = self._expr_aliases(node.value, state) if value == UNRESOLVED else set()
                value_alias_ids = self._expr_value_aliases(node.value, state) - _all_tracked_ids(value)
                render_provenance = self._render_provenance(
                    node.value, state, built_now
                )
                if self.bind(
                    node.target,
                    value,
                    state,
                    alias_ids=alias_ids,
                    value_alias_ids=value_alias_ids,
                    provenance=render_provenance,
                ):
                    # A call in the target that never returns ends the block here.
                    return True
        elif isinstance(node, ast.AugAssign):
            if isinstance(node.op, _CONTAINER_AUG_OPS):
                self._invalidate_render_container_provenance(
                    node.target, state, built_now
                )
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
                # A placeholder keeps the old target apart from reads on the right.
                symbols, left = state.symbols.copy(), "<augmented target>"
                symbols[left] = old_value
                current = ast.BinOp(left=ast.Name(id=left, ctx=ast.Load()), op=node.op, right=node.value)
                render_current = ast.BinOp(
                    left=ast.Name(id=node.target.id, ctx=ast.Load()), op=node.op, right=node.value
                )
                render_provenance = self._render_provenance(render_current, state, built_now)
                self.bind(
                    node.target,
                    _resolve(
                        current, symbols, self._alloc, built_now, state.mutated,
                        self.bound_names, self.builder_provenance,
                    ),
                    state,
                )
                self._bind_render_provenance(node.target, render_provenance, state)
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
                state.return_render_ids = self._render_provenance(
                    node.value, state, built_now
                )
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
                    forgot = any(value != UNRESOLVED for value in state.symbols.values())
                    kept = dict(self.functions)
                    self._shadowed_builders.update(state.symbols)
                    for name in list(state.symbols):
                        self.bind(ast.Name(id=name, ctx=ast.Store()), UNRESOLVED, state)
                    self.functions = kept  # bind() drops them, and their marks
                    self._maybe_rebound.update(kept)
                    self._forgot_value |= forgot
                    continue
                name = alias.asname or alias.name
                self._shadowed_builders.discard(name)
                self.bind(ast.Name(id=name, ctx=ast.Store()), UNRESOLVED, state)
        return False

    def _walk_slice_exprs(self, node: ast.AST, state: _State, built: dict[int, Any]) -> bool:
        """Walk a subscript index: a plain expression, a slice, or a tuple of them."""
        if isinstance(node, ast.Slice):
            for part in (node.lower, node.upper, node.step):
                if part is not None and self.calls(part, state, built):
                    return True
            return False
        if isinstance(node, ast.Tuple):
            for el in node.elts:
                if self._walk_slice_exprs(el, state, built):
                    return True
            return False
        if self._dict_read_raises(node):
            # Reading a key a dict literal does not have raises KeyError here, so the
            # store never lands and nothing after it in the statement runs. The values of the
            # literal run first. It counts as a raise, so an enclosing try still runs its
            # finally body and handlers.
            if self.calls(node, state, built):
                return True
            self._raises += 1
            self._record_exc_point(state)
            return True
        return self.calls(node, state, built)

    @classmethod
    def _dict_read_raises(cls, node: ast.AST) -> bool:
        """True when an index expression that always runs reads a key its dict literal lacks.

        Only the node itself and the elements of a tuple index are evaluated on every
        path; a branch, a lambda body, a comprehension or a generator may never run, so a
        read inside one is not a reason to end the block.
        """
        if isinstance(node, ast.Tuple):
            return any(cls._dict_read_raises(el) for el in node.elts)
        if isinstance(node, ast.Slice):
            return any(
                part is not None and cls._dict_read_raises(part)
                for part in (node.lower, node.upper, node.step)
            )
        if not isinstance(node, ast.Subscript) or not isinstance(node.value, ast.Dict):
            return False
        if not isinstance(node.slice, ast.Constant):
            return False
        keys = list(node.value.keys)
        if any(not isinstance(k, ast.Constant) for k in keys):
            # ``**mapping`` or a computed key: the literal's key set is not known here.
            return False
        return node.slice.value not in [k.value for k in keys]

    def _param_shadows(self, name: str) -> bool:
        """True when a parameter of the function being walked has this name.

        Only the innermost body counts: a call into another function sees that function's
        own parameters (or none), never the caller's. A def in the body takes the name over
        (``if callback is None: def callback(): ...``), so from there on it is that def.
        """
        hidden = self._param_shadowed_stack[-1] if self._param_shadowed_stack else {}
        return name in hidden and self.functions.get(name) is hidden[name]

    def _context_value(self, node: ast.AST, state: _State) -> Any:
        """The value a with-target receives: ``nullcontext(x)`` hands over ``x`` itself."""
        if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
            # A name the script defines itself (or rebinds) is not contextlib's helper.
            shadowed = name is not None and (
                name in self.functions
                or name in self._class_names
                or self._param_shadows(name)
            )
            if name == "nullcontext" and not shadowed:
                return _resolve(
                    node.args[0],
                    state.symbols,
                    self._alloc,
                    None,
                    state.mutated,
                    self.bound_names,
                )
        return UNRESOLVED

    def with_stmt(self, node: ast.With | ast.AsyncWith, state: _State) -> bool:
        """Run a ``with`` block; a context manager (e.g. suppress) may swallow exceptions."""
        if len(node.items) > 1:
            inner = type(node)(items=node.items[1:], body=node.body)
            return self.with_stmt(type(node)(items=[node.items[0]], body=[inner]), state)
        item = node.items[0]
        if self.calls(item.context_expr, state):
            return True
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
            # The target is evaluated after the manager is entered, so an exception raised
            # while binding it can be swallowed by the manager's ``__exit__``. The body is
            # walked even when a call in the target never returns: the call may be a parameter
            # or an unresolved name, and the manager may still run the body.
            if item.optional_vars is not None:
                value = UNRESOLVED
                if isinstance(item.optional_vars, (ast.Tuple, ast.List)):
                    value = self._context_value(item.context_expr, state)
                    if value is not None and not isinstance(value, (int, float, complex)):
                        value = UNRESOLVED  # only a value that cannot be unpacked matters here
                self.bind(item.optional_vars, value, state)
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
        self._class_names.add(node.name)
        for expr in (*node.bases, *(k.value for k in node.keywords)):
            if self.calls(expr, state):
                return True
        saved, saved_maybe = dict(self.functions), set(self._maybe_rebound)
        saved_earlier = dict(self.earlier_defs)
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
        changed_shared = self._restore_functions(saved, saved_maybe, class_shared)
        self.earlier_defs = saved_earlier
        self._defs += 1
        self.invalidate(body.mutated, state)
        state.found = _merge([state, body]).found
        for event in body.save_events:
            if event not in state.save_events:
                state.save_events.append(event)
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
                self._may_rebind(class_shared, state)
            else:
                self._copy_shared(class_shared - overwritten_shared, body, state)
                self._may_rebind(overwritten_shared, state)
                for name in overwritten_shared:
                    if name in _CONVENTIONAL:
                        state.found[f"assigned:{_CONVENTIONAL[name]}"] = UNRESOLVED
        if ended:
            return True
        self._escape_changed(frame_defs, changed_shared, state)
        pending: list[ast.AST] = list(node.body)
        while pending:
            stmt = pending.pop(0)
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if stmt in node.body:
                    self.escape_function(stmt, state)
                else:  # a def under if, try, with, ...
                    self._walk_extra(stmt, set(), state)
            elif not isinstance(stmt, (ast.ClassDef, ast.expr)):
                pending.extend(ast.iter_child_nodes(stmt))
        self._replace_def(node.name, None, state)
        state.symbols[node.name] = UNRESOLVED
        state.aliases.pop(node.name, None)
        state.value_aliases.pop(node.name, None)
        state.render_values[node.name] = UNRESOLVED
        self._record_exc_point(state)
        for deco in reversed(node.decorator_list):
            if self.calls(ast.Call(func=deco, args=[ast.Name(id=node.name, ctx=ast.Load())], keywords=[]), state):
                return True
        return False

    def escape_function(
        self, fn: ast.FunctionDef | ast.AsyncFunctionDef, state: _State
    ) -> None:
        """Walk a function that is used other than as a direct call by name (decorated, aliased,
        passed along, a lambda, a method, a nested def): it may run anywhere, with arguments the
        check cannot see.

        What its body changes in tracked objects is invalidated, as if it had run here, and it
        runs again at each later call the check cannot follow once a name it reads has been
        rebound (see run_escaped).
        """
        self._escaped[id(fn)] = fn

        if self._walked_before(fn, state):
            return

        names = tuple(sorted(self.read_names(fn) - self.safe_rebound_names(fn)))
        if not self._escaping:
            self._escape_seen = set()
        if id(fn) in self._escape_seen:
            if fn.name in self.active:
                self._cut(fn, state)  # its own body calls it again, and a name it reads has changed
            return
        self._escape_seen.add(id(fn))
        walked, mutated, escaped = dict(state.walked), self._all_mutated(state), set(self._escaped)
        trial = state.copy()
        trial.walked[id(fn)] = (names, _snapshot(trial, names))  # until such a change, a call inside adds nothing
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

        # Escaped callbacks (including atexit handlers) may overwrite the
        # sandbox output after the normal statement walk has completed.
        for event in trial.save_events:
            if event not in state.save_events:
                state.save_events.append(event)

        shared = {n for node in ast.walk(fn) if isinstance(node, ast.Global) for n in node.names}
        shared |= {name for name, _ in _propagated_nonlocals(fn) | escaped_nonlocals} | escaped_globals
        # Escaping only means the function could run later. Its trial walk is not
        # evidence that its global assignments have already happened.
        self._may_rebind(shared, state)
        names = tuple(sorted(self.read_names(fn) - self.safe_rebound_names(fn)))
        state.walked[id(fn)] = (names, _snapshot(state, names))
        if fn.name in self.active:  # only what the rest of a recursion may do: see _cut
            state.walked = walked
            self._forgot_value |= self._all_mutated(state) != mutated
            left = self._escaped.keys() - escaped
            if left and _reads_image(_reachable_shared_writes(fn, self.functions)[3]):
                self._escaped_early |= left
        self._record_exc_point(state)

    def _all_mutated(self, state: _State) -> set[int]:
        """The objects unknown on this path, or where an enclosing ``try`` or ``with`` may catch an exception."""
        return state.mutated.union(*(scope.full.mutated for scope in self._exc_scopes))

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
            value = _resolve(
                expr, state.symbols, mutated=state.mutated, bound=self.bound_names,
                builder_provenance=self.builder_provenance,
            )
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
                    for other in self._possible_defs(node.id):
                        if id(other) not in seen:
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

                functions.extend(self._possible_defs(node.id))

                allowed, returned = safe_use(node, frozenset())
                if allowed and returned:
                    safe.add(node.id)
                else:
                    unsafe.add(node.id)

        out = frozenset(safe - unsafe)
        self._safe_reads[id(fn)] = (self._defs, out)
        return out

    def _walked_before(self, fn: ast.FunctionDef | ast.AsyncFunctionDef, state: _State) -> bool:
        """Would a walk of ``fn`` find what the last one on this path found?

        Never assumed for a def in ``_escaped_early``: the script may use it only from here on.
        """
        before = state.walked.get(id(fn))
        if before is None or id(fn) in self._escaped_early:
            return False
        names = tuple(sorted(self.read_names(fn) - self.safe_rebound_names(fn)))
        return before[0] == names and _same_snapshot(before[1], _snapshot(state, names))

    def run_escaped(self, state: _State) -> None:
        """A call the check cannot follow may run any function that escaped earlier.

        An escaped function is walked again only if a name it reads has changed since its last
        walk on this path: otherwise the walk would find what it found before.
        """
        if self._escaping:
            return
        for fn in list(self._escaped.values()):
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
        else:
            self._run_own_operator(node, state)

        entry = state.copy()
        all_breaks: list[_State] = []
        converged = False
        before_last = entry.copy()
        loop_save_start = len(state.save_events)
        loop_global_writes: set[str] = set()

        # Keep the parameter analysis' eight-pass bound while comparing all state
        # relevant to saved-render provenance as well as parameter aliases.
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
            if (
                joined.symbols == entry.symbols
                and joined.found == entry.found
                and joined.mutated == entry.mutated
                and joined.aliases == entry.aliases
                and joined.value_aliases == entry.value_aliases
                and joined.render_values == entry.render_values
                and joined.render_expr_values == entry.render_expr_values
                and joined.last_render_ids == entry.last_render_ids
                and joined.save_events == entry.save_events
                and joined.return_render_ids == entry.return_render_ids
            ):
                converged = True
                entry = joined
                break
            entry = joined

        loop_nodes = [*node.body]
        if isinstance(node, ast.While):
            loop_nodes.append(node.test)
        else:
            loop_nodes.append(node.iter)
        loop_writes: set[str] = set()
        for statement in loop_nodes:
            for child in ast.walk(statement):
                if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
                    loop_writes.add(child.id)
                elif isinstance(child, (ast.MatchAs, ast.MatchStar)) and child.name:
                    loop_writes.add(child.name)
                elif isinstance(child, ast.MatchMapping) and child.rest:
                    loop_writes.add(child.rest)
                elif isinstance(child, ast.ExceptHandler) and child.name:
                    loop_writes.add(child.name)
                elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    loop_writes.add(child.name)
                elif isinstance(child, (ast.Import, ast.ImportFrom)):
                    for alias in child.names:
                        loop_writes.add(
                            alias.asname
                            or (
                                alias.name.split(".")[0]
                                if isinstance(child, ast.Import)
                                else alias.name
                            )
                        )
        if isinstance(node, (ast.For, ast.AsyncFor)):
            loop_writes.update(
                child.id
                for child in ast.walk(node.target)
                if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store)
            )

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
                            if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store):
                                dependencies.setdefault(name.id, set()).update(sources)
                                if isinstance(child, ast.AugAssign):
                                    dependencies[name.id].add(name.id)

            parameter_unsettled = {
                name
                for name in set(before_last.symbols) | set(entry.symbols)
                if before_last.symbols.get(name, _MISSING)
                != entry.symbols.get(name, _MISSING)
            }
            changed = True
            while changed:
                changed = False
                for target, sources in dependencies.items():
                    if target not in parameter_unsettled and sources & parameter_unsettled:
                        parameter_unsettled.add(target)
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
            if isinstance(node, (ast.For, ast.AsyncFor)):
                stores.visit(node.target)
            for statement in node.body:
                stores.visit(statement)
            stores.names.update(loop_global_writes)
            parameter_unsettled.update(loop_global_writes)
            for candidate in [entry, *all_breaks]:
                for name in parameter_unsettled & stores.names:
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

            def mark_unsettled_render(candidate: _State) -> None:
                names = set(before_last.render_values) | set(candidate.render_values)
                unsettled = {
                    name
                    for name in names
                    if before_last.render_values.get(name, _ABSENT)
                    != candidate.render_values.get(name, _ABSENT)
                }
                changed = True
                while changed:
                    changed = False
                    for target, sources in dependencies.items():
                        if target not in unsettled and sources & unsettled:
                            unsettled.add(target)
                            changed = True
                if not unsettled:
                    unsettled = set(dependencies) & names
                for name in loop_writes | loop_global_writes | unsettled:
                    candidate.render_values[name] = UNRESOLVED
                candidate.save_events = candidate.save_events[:loop_save_start] + [
                    (event[0], UNRESOLVED, False, event[3])
                    for event in candidate.save_events[loop_save_start:]
                ]

            mark_unsettled_render(entry)
            for break_state in all_breaks:
                mark_unsettled_render(break_state)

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
        is_star = type(node).__name__ == "TryStar"
        for handler in node.handlers:
            if handler.type is not None:
                # Python evaluates the clause types one after another until one matches, so
                # a type that does not match has still run. Walk each on the shared
                # exception state with an exception scope of its own active, so what it
                # changes reaches the later clauses, the finally body and any outer try, and
                # a call in the type that rebinds a name and then raises keeps that change
                # where a swallowing finally can still reach it.
                type_scope = _ExcScope(
                    body_exc.copy(),
                    len(self._call_frames),
                    self._isolated_scope_depth,
                    track_conflicts=True,
                )
                self._exc_scopes.append(type_scope)
                try:
                    type_ended = self.calls(handler.type, body_exc)
                finally:
                    self._exc_scopes.pop()
                self._fold_into_scope(type_scope, body_exc, None)
                body_exc.take(_merge([body_exc, type_scope.full]))
                # The handlers are walked even when a call in the type never returns: the call
                # may be a parameter or an unresolved name, so the clause can still run.
                del type_ended
            path = body_exc.copy()
            if handler.name:
                path.symbols[handler.name] = UNRESOLVED
                path.aliases.pop(handler.name, None)
                path.value_aliases.pop(handler.name, None)
                path.render_values.pop(handler.name, None)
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
                if is_star:
                    # ``except*`` runs several bodies in turn, so a later clause also sees
                    # what the earlier bodies did.
                    body_exc.take(_merge([body_exc, path]))
            else:
                if not self.block(handler.body, path):
                    paths.append(path)
                elif self._raises != h_raises:
                    exc_states.append(path)
                if is_star:
                    # ``except*`` runs several bodies in turn, so a later clause also sees
                    # what the earlier bodies did.
                    body_exc.take(_merge([body_exc, path]))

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
        provenance: Any = None,
        store: bool = True,
    ) -> bool:
        self._record_built(value)
        # A call in an earlier target may have changed an object that this value holds.
        fresh = _replace_mutated(value, state.mutated, {})
        if fresh is not value:
            alias_ids = set(alias_ids or ()) | _all_tracked_ids(value, include_self=True)
            value = fresh
        if isinstance(target, ast.Name):
            self._replace_def(target.id, None, state)  # no longer the def that was bound to this name
            self.earlier_defs.pop(target.id, None)
            state.render_values.pop(target.id, None)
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
            # Set here, with the name, not after the whole target: a later index in the
            # same target can rebind this name, and the stamp must not undo that.
            self._bind_render_provenance(target, provenance, state)
            self._record_exc_point(state)
            return False
        elif isinstance(target, (ast.Tuple, ast.List)):
            if not isinstance(provenance, (tuple, list)) or len(provenance) != len(target.elts):
                provenance = [None if provenance is None else UNRESOLVED] * len(target.elts)
            parts = list(value) if isinstance(value, (list, tuple)) else None
            if parts is None and (
                value is None
                or (
                    not isinstance(value, (str, bytes))
                    and isinstance(value, (int, float, complex, bool))
                )
            ):
                # Unpacking a number or None raises TypeError before any element binds, so no
                # element in this target runs and the block ends here. A string or bytes is a
                # sequence (``a, b = "xy"`` binds two names), and an unknown value may be any
                # sequence at all, so neither ends the block.
                self._raises += 1
                self._record_exc_point(state)
                return True
            starred = any(isinstance(el, ast.Starred) for el in target.elts)
            if parts is None or starred or len(parts) != len(target.elts):
                elem_ids = _all_tracked_ids(value) | set(alias_ids or ()) | set(value_alias_ids or ())
                for el, origin in zip(target.elts, provenance):
                    inner = el.value if isinstance(el, ast.Starred) else el
                    if self.bind(inner, UNRESOLVED, state, alias_ids=elem_ids, provenance=origin):
                        return True
            else:
                extra_ids = set(alias_ids or ()) | set(value_alias_ids or ())
                for el, part, origin in zip(target.elts, parts, provenance):
                    if part == UNRESOLVED:
                        if self.bind(el, part, state, alias_ids=extra_ids or None, provenance=origin):
                            return True
                    elif extra_ids and isinstance(part, (list, tuple, dict, _Built)):
                        part_vids = extra_ids - _all_tracked_ids(part)
                        if self.bind(el, part, state, value_alias_ids=part_vids or None, provenance=origin):
                            return True
                    elif self.bind(el, part, state, provenance=origin):
                        return True
        elif isinstance(target, (ast.Subscript, ast.Attribute)):
            # Python evaluates the base and then the index before it stores, so a call
            # there runs even though the target itself only holds a value. Walk them
            # here, right before the store, left to right, exactly once.
            # Python reads the base before the index runs, so remember what the base was
            # then: an index can rebind the very name the base was read from, and that holds
            # for the index of a nested base (``kl[(kl := ...) and 0][k]``) too.
            base_ids = self._mutable_target_ids(target.value, state)
            # The store lands in the object the base held, and its aliases see it change.
            base_value = _resolve(
                target.value,
                state.symbols,
                built=None,
                mutated=state.mutated,
                bound=self.bound_names,
            )
            self.target_depth += 1
            try:
                ended = self.calls(target.value, state, {})
            finally:
                self.target_depth -= 1
            if ended:
                return True
            if isinstance(target, ast.Subscript):
                self.target_depth += 1
                try:
                    slice_ended = self._walk_slice_exprs(target.slice, state, {})
                finally:
                    self.target_depth -= 1
                if slice_ended:
                    return True
                if store:
                    self._invalidate_render_container_provenance(target.value, state)
                    self._invalidate_render_container_value(base_value, state)
            if store:
                self.invalidate(base_ids | self._mutable_target_ids(target.value, state), state)
                # Storing a tracked object on an attribute or subscript escapes it into an
                # untracked container/object whose subsequent reads aren't followed.
                rhs_ids = _all_tracked_ids(value, include_self=True) | set(alias_ids or ()) | set(value_alias_ids or ())
                if rhs_ids:
                    self.invalidate(rhs_ids, state)
        return False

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
            if node.attr == "__class__":
                self._class_reached = True
                lenstronomy_ids = self._lenstronomy_ids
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
    ) -> set[int]:
        """Invalidate the tracked objects the call hands over, and return their ids."""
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
        return escaped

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
        if self._follow_calls(
            node, state, built, in_loop_iter=in_loop_iter, walrus_state=walrus_state
        ):
            return True
        self._run_own_operator(node, state, built)
        return False

    def _run_own_operator(
        self, node: ast.AST, state: _State, built: dict[int, Any] | None = None
    ) -> None:
        """Treat an operation that could reach an own operator method as an unknown call."""
        methods, operands = _operator_use(node)
        if not methods & self.own_operator_methods or not operands:
            return
        values = [
            _resolve(o, state.symbols, built=built, mutated=state.mutated, bound=self.bound_names)
            for o in operands
        ]
        # Numbers, strings, lists, dicts and what lenstronomy returns keep their own operators.
        if all(v != UNRESOLVED for v in values):
            return
        # The method gets the other operand, the index of a subscript, and nothing tracked when the
        # object is iterated. What the object itself holds escaped when it was stored there.
        if isinstance(node, _ITERATING_NODES):
            operands = []
        elif isinstance(node, ast.Subscript):
            operands = [node.slice]
        ids: set[int] = set()
        for operand in operands:
            ids.update(self._expr_tracked_ids(operand, state, built))
        self._walk_extra(None, ids, state)

    def _follow_calls(
        self,
        node: ast.AST,
        state: _State,
        built: dict[int, Any] | None = None,
        *,
        in_loop_iter: bool = False,
        walrus_state: _State | None = None,
    ) -> bool:
        if isinstance(node, ast.Lambda):
            a = node.args
            for expr in (*a.defaults, *(d for d in a.kw_defaults if d is not None)):
                if self.calls(expr, state, built, walrus_state=walrus_state):
                    return True
            self._capture_defaults(self.lambda_def(node), state, built)
            # The body runs only when called, perhaps later or elsewhere: what it changes counts now.
            self.escape_function(self.lambda_def(node), state)
            return False
        if (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id in self.functions
            and not self._param_shadows(node.id)
        ):
            for fn in self._possible_defs(node.id):
                self.escape_function(fn, state)  # used other than as a direct call
            return False
        if isinstance(node, ast.NamedExpr):
            if self.calls(node.value, state, built, walrus_state=walrus_state):
                return True
            value = _resolve(
                node.value, state.symbols, self._alloc, built, state.mutated,
                self.bound_names, self.builder_provenance,
            )
            alias_ids = self._expr_aliases(node.value, state) if value == UNRESOLVED else set()
            value_alias_ids = self._expr_value_aliases(node.value, state) - _all_tracked_ids(value)
            render_provenance = self._render_provenance(node.value, state, built)
            self.bind(node.target, value, state, alias_ids=alias_ids, value_alias_ids=value_alias_ids)
            self._bind_render_provenance(node.target, render_provenance, state)
            if walrus_state is not None and walrus_state is not state:
                # Walrus inside a comprehension binds in the enclosing scope (0 or more iterations).
                after = walrus_state.copy()
                saved_iso = self._isolated_scope_depth
                self._isolated_scope_depth = self._walrus_iso_depth
                try:
                    self.bind(node.target, value, after, alias_ids=alias_ids, value_alias_ids=value_alias_ids)
                    self._bind_render_provenance(node.target, render_provenance, after)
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
        if isinstance(
            node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
        ):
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
                    self._run_own_operator(gen, comp, built)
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
            for event in comp.save_events:
                if event not in state.save_events:
                    state.save_events.append(event)
            self._may_rebind(comp_globals | {n for n, _ in comp_nonlocals}, state)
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
                direct = (
                    isinstance(node.func, ast.Name)
                    and node.func.id in self.functions
                    and not self._param_shadows(node.func.id)
                )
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
        # Python evaluates RHS before LHS target expressions in assignments, and each
        # target sub-expression runs once. ``bind`` walks the target right before the
        # store, so walking it here too would run its side effects twice. A bare
        # annotation stores nothing but still evaluates its target, so walk it here.
        if isinstance(node, ast.Assign):
            children = [node.value]
        elif isinstance(node, ast.AnnAssign):
            children = [node.value] if node.value is not None else [node.target]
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
            if attr_val == "__class__":
                self._class_reached = True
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

    def _record_numpy_save(
        self, call: ast.Call, state: _State, built: dict[int, Any] | None
    ) -> None:
        """Record whether a NumPy save call has a traceable path and render-derived array."""
        positional_file = call.args[0] if call.args else None
        positional_array = call.args[1] if len(call.args) > 1 else None

        keyword_files = [kw.value for kw in call.keywords if kw.arg == "file"]
        keyword_arrays = [kw.value for kw in call.keywords if kw.arg == "arr"]

        file_node = (
            positional_file
            if positional_file is not None
            else (keyword_files[0] if keyword_files else None)
        )
        array_node = (
            positional_array
            if positional_array is not None
            else (keyword_arrays[0] if keyword_arrays else None)
        )

        ambiguous = (
            any(isinstance(arg, ast.Starred) for arg in call.args)
            or any(kw.arg is None for kw in call.keywords)
            or len(keyword_files) > 1
            or len(keyword_arrays) > 1
            or (positional_file is not None and bool(keyword_files))
            or (positional_array is not None and bool(keyword_arrays))
            or len(call.args) > 4
        )

        output_path = file_node is not None and (
            id(file_node) in getattr(self, "numpy_output_path_expr_ids", frozenset())
            or (
                isinstance(file_node, ast.Name)
                and file_node.id
                in getattr(self, "numpy_output_path_names", frozenset())
            )
        )

        known_path = output_path or (
            file_node is not None
            and (
                id(file_node) in getattr(self, "numpy_save_path_expr_ids", frozenset())
                or (
                    isinstance(file_node, ast.Name)
                    and file_node.id
                    in getattr(self, "numpy_save_path_names", frozenset())
                )
            )
        )

        # Skip only statically known, different filenames (e.g. the corpus's k.npy
        # callback). Dynamic environment paths other than DLENS_OUTPUT are ambiguous
        # and must fail closed rather than being assumed unrelated.
        if known_path and not output_path:
            return

        has_array = (
            array_node is not None and not ambiguous and known_path and output_path
        )
        provenance = (
            self._render_provenance(array_node, state, built)
            if array_node is not None and not ambiguous
            else UNRESOLVED
        )

        state.save_events.append(
            (
                state.last_render_ids,
                provenance,
                has_array,
                getattr(call, "lineno", 0),
            )
        )

    def call(
        self,
        call: ast.Call,
        state: _State,
        built: dict[int, Any] | None = None,
        *,
        in_loop_iter: bool = False,
    ) -> bool:
        name = _call_name(call)
        if name in _BUILDERS and not _is_valid_builder_call(call, self.builder_provenance):
            # Not provably lenstronomy's, so the script has no "only object" of this kind to fall back to.
            state.found[f"built:{name}"] = UNRESOLVED
        shadowed = (
            isinstance(call.func, ast.Name) and call.func.id in self._shadowed_builders
        ) or (
            isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id in self._shadowed_builders
        )
        if _is_valid_builder_call(call, self.builder_provenance) and not shadowed:
            self._model_builder_call(call, name, state, built)
            modeled = True
        elif name == "image" and isinstance(call.func, ast.Attribute):
            self._model_image_call(call, state, built)
            modeled = True
        elif (
            isinstance(call.func, ast.Attribute)
            and call.func.attr == "save"
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id
            in getattr(self, "numpy_save_modules", self.numpy_aliases)
        ) or (
            isinstance(call.func, ast.Name)
            and call.func.id in getattr(self, "numpy_save_aliases", frozenset())
        ):
            self._record_numpy_save(call, state, built)
            modeled = False
        else:
            modeled = self._model_other_call(call, name, state, built, in_loop_iter)
        self._invalidate_out_argument(call, state, built)
        if self._record_exit(call, state):
            return True
        if (
            isinstance(call.func, ast.Name)
            and call.func.id in self.functions
            and not self._param_shadows(call.func.id)
        ):
            fn = self.functions[call.func.id]
            if call.func.id in self._maybe_rebound:
                return self._call_maybe_rebound(fn, call, state, built)
            if _runs_later(fn):
                # The call only creates a generator or coroutine: the body runs when that is
                # advanced or awaited, if ever, with the names as they are then.
                self._escape_call_args(call, state, built)
                self.escape_function(fn, state)
                return False
            earlier = self.earlier_defs.get(call.func.id) if self.target_depth else None
            if earlier is not None and earlier is not fn:
                # The name has two defs and either may be the one that runs: run both and
                # keep what each of them changed.
                other = state.copy()
                first = self.run(earlier, call, other, built)
                second = self.run(fn, call, state, built)
                state.take(_merge([other, state]))
                return first and second
            return self.run(fn, call, state, built)
        if not modeled and not self._is_safe_unmodeled_builtin(call, state, built, in_loop_iter):
            if (
                isinstance(call.func, ast.Name)
                and call.func.id == "type"
                and call.func.id not in self.bound_names
                and any(
                    self._expr_tracked_ids(arg, state, built, include_self=True) & self._lenstronomy_ids
                    for arg in call.args
                )
            ):
                self._class_reached = True
                self.invalidate(self._lenstronomy_ids, state)
            self._escape_call_args(call, state, built, include_receiver=True)
            self.run_escaped(state)
        return False

    def _call_maybe_rebound(
        self,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        call: ast.Call,
        state: _State,
        built: dict[int, Any] | None,
    ) -> bool:
        """The name may hold ``fn``, a def that ``fn`` replaced, or a function the check can't see: join all."""
        self._forgot_value = True  # each may change what is known, or never return
        paths = []
        for d in self._possible_defs(fn.name):
            path = state.copy()
            if _runs_later(d):
                self._escape_call_args(call, path, built)
                self.escape_function(d, path)
            else:
                self.run(d, call, path, built)
            paths.append(path)
        self._escape_call_args(call, state, built, include_receiver=True)
        self.run_escaped(state)
        state.take(_merge([*paths, state]))
        return False

    def _model_builder_call(self, call: ast.Call, name: str, state: _State, built: dict[int, Any] | None) -> None:
        """Record a lenstronomy builder call (ImageData(...), LensModel(...), ...)."""
        found = state.found
        key = f"built:{name}"
        previous = found.get(key, ())
        obj = _build(
            call, state.symbols, self._alloc, built, state.mutated,
            self.bound_names, self.builder_provenance,
        )
        self._record_built(obj)
        if built is not None:
            built[id(call)] = obj
        found[key] = UNRESOLVED if previous == UNRESOLVED else previous + (obj,)
        self._record_exc_point(state)

    def _model_image_call(
        self, call: ast.Call, state: _State, built: dict[int, Any] | None
    ) -> None:
        """Record a render call, <receiver>.image(...)."""
        found = state.found
        recv_val = _resolve(
            call.func.value, state.symbols, self._alloc, built, state.mutated,
            self.bound_names, self.builder_provenance,
        )
        args = _arguments(
            call, state.symbols, _PARAMETERS["image"], self._alloc, built, state.mutated,
            self.bound_names, builder_provenance=self.builder_provenance,
        )
        self._next_render_id += 1
        render_id = self._next_render_id
        # A later render invalidates output saves already recorded on this path.
        state.save_events = [
            (render_ids, provenance, False, lineno)
            for render_ids, provenance, _has_array, lineno in state.save_events
        ]
        state.last_render_ids = frozenset({render_id})
        state.render_expr_values[id(call)] = frozenset({render_id})
        previous = found.get("rendered")
        found["rendered"] = {
            "kwargs_lens": args.get("kwargs_lens", _MISSING),
            "kwargs_source": args.get("kwargs_source", _MISSING),
            "unconvolved": args.get("unconvolved", _RENDER_FLAG_DEFAULTS["unconvolved"]),
            "source_add": args.get("source_add", _RENDER_FLAG_DEFAULTS["source_add"]),
            # A class that was handed out may be patched, also for objects built since then.
            "image_model": UNRESOLVED if self._class_reached else recv_val,
            **{k: args.get(k) for k in _EXTRA_RENDER_KWARGS},
        }
        if self._forgot_value and self._raises and previous is not None and previous != found["rendered"]:
            found["rendered"] = UNRESOLVED  # a raise may come first: the earlier render may be the last one
        self._record_exc_point(state)
        if isinstance(recv_val, _Built) and recv_val.kind in _LENSTRONOMY_OBJECTS and recv_val.kind != "ImageModel":
            self.invalidate(set(recv_val.obj_ids), state)

    def _model_other_call(
        self,
        call: ast.Call,
        name: str,
        state: _State,
        built: dict[int, Any] | None,
        in_loop_iter: bool,
    ) -> bool:
        """Apply the effects of any other method or function call; return whether the call is modeled."""
        modeled = False
        handled_method = False
        if isinstance(call.func, ast.Attribute):
            modeled, handled_method = self._model_method_call(call, name, state, built, in_loop_iter)
        if not handled_method and name in _MUTATING_FUNCS and call.args:
            self._invalidate_render_container_provenance(call.args[0], state, built)
            mut_ids = self._first_arg_target_ids(call, state, built)
            if mut_ids:
                self.invalidate(mut_ids, state)
                modeled = True
        return modeled

    def _model_method_call(
        self,
        call: ast.Call,
        name: str,
        state: _State,
        built: dict[int, Any] | None,
        in_loop_iter: bool,
    ) -> tuple[bool, bool]:
        """Apply the effects of <receiver>.<name>(...); return (modeled, handled_method)."""
        recv = call.func.value
        recv_name = recv.attr if isinstance(recv, ast.Attribute) else (
            recv.id if isinstance(recv, ast.Name) else ""
        )
        if name in _MUTATING_METHODS:
            handled_method = False
            self._invalidate_render_container_provenance(recv, state, built)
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
        saved_maybe: set[str],
        shared: set[str],
    ) -> set[str]:
        """Restore the function table and return the ``shared`` names the frame may have rebound.

        Those keep their old def, marked: the frame may not have run, or not rebound them.
        """
        changed = {
            name for name in shared
            if name in self._maybe_rebound or self.functions.get(name) is not saved.get(name)
        }
        self.functions = saved
        self._maybe_rebound = saved_maybe | changed
        return changed

    def _possible_defs(self, name: str) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
        """The def that ``name`` holds, and those it may still hold (see _replace_def)."""
        fn = self.functions.get(name)
        return [] if fn is None else list({id(fn): fn, **self._other_defs.get(name, {})}.values())

    def _replace_def(
        self, name: str, new: ast.FunctionDef | ast.AsyncFunctionDef | None, state: _State
    ) -> None:
        """``name`` now holds ``new``, or something that is not a def (None).

        After a value was forgotten, this may be a branch that doesn't run: the old def stays possible.
        """
        old = self.functions.get(name)
        if self._forgot_value and (old is not None or id(new) in self._skippable_defs):
            if old is not new:  # a loop body is walked more than once: the same def again changes nothing
                if old is not None:  # else the name may still hold a lambda, an import, an object, ...
                    self.escape_function(old, state)
                    self._escaped_early.add(id(old))
                    self._other_defs.setdefault(name, {})[id(old)] = old
                self._maybe_rebound.add(name)
                self.functions[name] = new or old
            return
        self._maybe_rebound.discard(name)
        if new is None:
            self.functions.pop(name, None)
        else:
            self.functions[name] = new

    def _copy_shared(self, names: set[str], src: _State, dst: _State) -> None:
        """Copy the names a frame shares with its caller, and note a known value that is unknown now."""
        if any(
            dst.symbols.get(name, UNRESOLVED) != UNRESOLVED and _has_unresolved(src.symbols.get(name, UNRESOLVED))
            for name in names
        ):
            self._forgot_value = True
        _copy_shared_bindings(names, src, dst)

    def _escape_changed(
        self, defs: list[ast.FunctionDef | ast.AsyncFunctionDef], names: set[str], state: _State
    ) -> None:
        """Escape the defs a frame bound to ``names``, and note a known object that is unknown now."""
        mutated = set(state.mutated)
        for d in defs:
            if d.name in names:
                self.escape_function(d, state)
                self._escaped_early.add(id(d))
        self._forgot_value |= state.mutated != mutated

    def _may_rebind(self, names: set[str], state: _State) -> None:
        """The value of each name is unknown now, but it may still hold the objects it held."""
        for name in names:
            old = state.symbols.get(name)
            if old is not None and old != UNRESOLVED:
                self._forgot_value = True
            ids = state.aliases.get(name, set()) | _obj_ids(old)
            value_ids = state.value_aliases.get(name, set()) | _all_tracked_ids(old)
            state.symbols[name] = UNRESOLVED
            state.render_values[name] = UNRESOLVED
            state.aliases.pop(name, None)
            state.value_aliases.pop(name, None)
            if ids:
                state.aliases[name] = ids
            if value_ids:
                state.value_aliases[name] = value_ids

    def _cut(
        self,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        state: _State,
        built: dict[int, Any] | None = None,
        *,
        arg_ids: set[int] | frozenset[int] = frozenset(),
    ) -> None:
        """The walk stops at ``fn``: what it, or a function it reaches, may do counts as done.

        The escaped functions don't count as walked: one may render again after the next render, so a
        later call has to walk it again. And once a known value is unknown, a branch that never runs
        may be walked (see _replace_def).
        """
        walked, mutated = dict(state.walked), self._all_mutated(state)
        self.run_escaped(state)
        state.walked = walked
        self._forgot_value |= self._all_mutated(state) != mutated
        cut_globals, cut_nonlocals, cut_reads, reached = _reachable_shared_writes(fn, self.functions)
        escaped_ids: set[int] = set()
        for name in cut_reads:
            escaped_ids.update(
                self._expr_tracked_ids(ast.Name(id=name, ctx=ast.Load()), state, built, include_self=True)
            )
        renders = _reads_image(reached)
        left: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
        for r in reached:
            for ids in self._default_ids.get(id(r), {}).values():
                escaped_ids.update(ids)
            nodes = list(ast.walk(r))
            called = {id(n.func) for n in nodes if isinstance(n, ast.Call)}
            for node in nodes:
                # A function it leaves behind may run at any later call the check can't follow.
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node is not r:
                    left.append(node)
                elif isinstance(node, ast.Lambda):
                    left.append(self.lambda_def(node))
                elif isinstance(node, ast.Name) and id(node) not in called and node.id in self.functions:
                    left.append(self.functions[node.id])
        for f in left:
            if renders and id(f) not in self._escaped:
                self._escaped_early.add(id(f))  # it may render only later: see _walked_before
            self._escaped[id(f)] = f
        if renders or (escaped_ids | arg_ids) & self._image_model_ids:
            state.found["rendered"] = UNRESOLVED
        if escaped_ids:
            self._forgot_value = True
            self.invalidate(escaped_ids, state)
        if self._global_writes:
            self._global_writes[-1].update(cut_globals)
        if self._nonlocal_writes:
            self._nonlocal_writes[-1].update(cut_nonlocals)
        cut_names = cut_globals | {n for n, _ in cut_nonlocals}
        self._maybe_rebound |= cut_names
        self._may_rebind(cut_names, state)
        self._record_exc_point(state)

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
        # escape_function() may walk a running function once more: it bounds that itself.
        if (fn.name in self.active and not escaped) or len(self.active) >= _MAX_CALL_DEPTH:
            self._cut(fn, state, built, arg_ids=self._escape_call_args(call, state, built))
            return False
        a = fn.args
        positional = [p.arg for p in (*a.posonlyargs, *a.args)]
        given_twice: set[str] = set()
        given = _arguments(
            call, state.symbols, tuple(positional), self._alloc, built, state.mutated,
            self.bound_names, given_twice, builder_provenance=self.builder_provenance,
        )
        if given_twice:
            # The parameter is UNRESOLVED, so edits the body makes through it can't be followed.
            self._escape_call_args(call, state, built)
        for v in given.values():
            self._record_built(v)

        call_input_provenance = self._render_provenance_union(
            [
                *[
                    self._render_provenance(
                        arg.value if isinstance(arg, ast.Starred) else arg,
                        state,
                        built,
                    )
                    for arg in call.args
                ],
                *[
                    self._render_provenance(kw.value, state, built)
                    for kw in call.keywords
                ],
            ]
        )

        local = _State(
            state.symbols,
            state.found,
            aliases=state.aliases,
            value_aliases=state.value_aliases,
            render_values=state.render_values,
            render_expr_values=state.render_expr_values,
            last_render_ids=state.last_render_ids,
            save_events=state.save_events,
        )
        local.walked = dict(state.walked)  # what is already walked for these names stays walked
        defaults = dict(zip(positional[len(positional) - len(a.defaults):], a.defaults))
        defaults.update({p.arg: d for p, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None})
        captured = self._default_ids.get(id(fn), {})
        captured_values = self._default_values.get(id(fn), {})

        # Collect alias ids for arguments passed by position, keyword, *, or **.
        arg_aliases: dict[str, set[int]] = {}
        arg_value_aliases: dict[str, set[int]] = {}
        arg_render_values: dict[str, Any] = {}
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
                arg_render_values[positional[i]] = self._render_provenance(
                    arg, state, built
                )
        kw_star_ids: set[int] = set()
        for kw in call.keywords:
            if kw.arg is not None:
                arg_aliases[kw.arg] = self._expr_aliases(kw.value, state)
                arg_value_aliases[kw.arg] = self._expr_value_aliases(kw.value, state)
                arg_render_values[kw.arg] = self._render_provenance(
                    kw.value, state, built
                )
            else:
                kw_star_ids.update(self._mutable_target_ids(kw.value, state, built))
                kw_star_ids.update(
                    _all_tracked_ids(_resolve(kw.value, state.symbols, bound=self.bound_names), include_self=True)
                )
                kw_star_ids.update(self._expr_aliases(kw.value, state))
                kw_star_ids.update(self._expr_value_aliases(kw.value, state))

        expanded_render = any(
            self._render_provenance(arg.value, state, built) is not None
            for arg in call.args
            if isinstance(arg, ast.Starred)
        ) or any(
            self._render_provenance(kw.value, state, built) is not None
            for kw in call.keywords
            if kw.arg is None
        )

        for p in (*positional, *(k.arg for k in a.kwonlyargs)):
            local.aliases.pop(p, None)
            local.value_aliases.pop(p, None)
            local.render_values.pop(p, None)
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
                p_render = arg_render_values.get(p, _ABSENT)
                if p_render is not _ABSENT:
                    if p_render is not None:
                        local.render_values[p] = p_render
                elif expanded_render:
                    local.render_values[p] = UNRESOLVED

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
                        defaults[p], state.symbols, self._alloc, built, state.mutated,
                        self.bound_names, self.builder_provenance,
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
                default_render = self._render_provenance(defaults[p], state, built)
                if default_render is not None:
                    local.render_values[p] = default_render
            else:
                local.symbols[p] = UNRESOLVED
                if call_input_provenance is not None:
                    local.render_values[p] = UNRESOLVED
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
        self._nonlocal_writes.append(set(fn_nonlocal_pairs))
        self._frame_defs.append([])
        saved_functions, saved_maybe = dict(self.functions), set(self._maybe_rebound)
        saved_earlier_defs = dict(self.earlier_defs)
        # A parameter shadows any def of the same name: a call in the body runs the value
        # that was passed, not the function defined outside. The shadow stays inside this
        # body: a function this one calls still sees the module-level def.
        self._param_shadowed_stack.append(
            {
                name: self.functions.get(name)
                for name in (
                    *positional,
                    *(k.arg for k in a.kwonlyargs),
                    *([a.vararg.arg] if a.vararg is not None else []),
                    *([a.kwarg.arg] if a.kwarg is not None else []),
                )
            }
        )
        self.active.append(fn.name)
        self._call_frames.append((fn_globals, fn_nonlocals, fn_locals, self._isolated_scope_depth))
        self._global_writes.append(set(fn_globals))
        self.returns.append([])
        try:
            ended = self.block(fn.body, local)
        finally:
            self._param_shadowed_stack.pop()
            propagated_globals = self._global_writes.pop()
            if self._global_writes:
                self._global_writes[-1].update(propagated_globals)
        shared.update(propagated_globals)
        paths = self.returns.pop() + ([] if ended else [local])
        self._call_frames.pop()
        self.active.pop()
        frame_defs = self._frame_defs.pop()
        if self._frame_defs:
            self._frame_defs[-1].extend(frame_defs)
        functions_changed = self.functions != saved_functions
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
        changed_shared = self._restore_functions(saved_functions, saved_maybe, shared)
        self.earlier_defs = saved_earlier_defs
        if functions_changed:
            self._defs += 1
        if not paths:
            # It never returns, but what it changed and rendered before raising still counts.
            state.found = local.found
            state.last_render_ids = local.last_render_ids
            state.render_expr_values.update(local.render_expr_values)
            state.save_events = local.save_events
            self.invalidate(local.mutated, state)
            self._record_exc_point(state)
            return True
        final = _merge(paths)
        state.walked = final.walked
        state.found = final.found
        state.last_render_ids = final.last_render_ids
        state.render_expr_values.update(final.render_expr_values)
        # A name the function did not bind itself is the caller's, so what the body did to
        # its render provenance (a store through it, for instance) belongs to the caller.
        for name, provenance in final.render_values.items():
            if name not in fn_locals:
                state.render_values[name] = provenance
        state.save_events = final.save_events

        returned_provenance = final.return_render_ids
        if returned_provenance is None and call_input_provenance is not None:
            returned_provenance = UNRESOLVED
        state.render_expr_values[id(call)] = returned_provenance
        self.invalidate(final.mutated, state)
        overwritten_globals = (propagated_globals - fn_globals) & fn_locals
        overwritten_nonlocals = {name for name, _ in propagated_nonlocals} & fn_locals
        overwritten_shared = overwritten_globals | overwritten_nonlocals
        self._copy_shared(shared - overwritten_shared, final, state)
        self._may_rebind(overwritten_shared, state)
        for name in overwritten_shared:
            if name in _CONVENTIONAL:
                state.found[f"assigned:{_CONVENTIONAL[name]}"] = UNRESOLVED
        self._escape_changed(frame_defs, changed_shared, state)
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
    """Return globals declared directly in a block, excluding nested scopes."""
    names: set[str] = set()
    stack: list[ast.AST] = list(stmts)
    while stack:
        current = stack.pop()
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(current, ast.Global):
            names.update(current.names)
        else:
            stack.extend(ast.iter_child_nodes(current))
    return names


def _copy_shared_bindings(names: set[str], src: _State, dst: _State) -> None:
    """Copy global/nonlocal symbols, aliases and render provenance together."""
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
            if name in src.render_values:
                dst.render_values[name] = src.render_values[name]
            else:
                dst.render_values.pop(name, None)
            if name in _CONVENTIONAL:
                dst.found[f"assigned:{_CONVENTIONAL[name]}"] = src.symbols[name]
        else:
            dst.symbols.pop(name, None)
            dst.aliases.pop(name, None)
            dst.value_aliases.pop(name, None)
            dst.render_values.pop(name, None)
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


_OPERATOR_NAMES = {
    ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "truediv",
    ast.FloorDiv: "floordiv", ast.Mod: "mod", ast.Pow: "pow", ast.MatMult: "matmul",
    ast.BitOr: "or", ast.BitAnd: "and", ast.BitXor: "xor",
    ast.LShift: "lshift", ast.RShift: "rshift",
}
_UNARY_METHODS = {ast.USub: "__neg__", ast.UAdd: "__pos__", ast.Invert: "__invert__"}
_COMPARE_METHODS = {
    ast.Eq: ("__eq__",), ast.NotEq: ("__ne__", "__eq__"),
    ast.Lt: ("__lt__", "__gt__"), ast.Gt: ("__gt__", "__lt__"),
    ast.LtE: ("__le__", "__ge__"), ast.GtE: ("__ge__", "__le__"),
    ast.In: ("__contains__",), ast.NotIn: ("__contains__",),
}


_SUBSCRIPT_METHODS = {
    ast.Load: ("__getitem__", "__missing__", "__class_getitem__"),
    ast.Store: ("__setitem__",),
    ast.Del: ("__delitem__",),
}


def _operator_use(node: ast.AST) -> tuple[set[str], list[ast.expr]]:
    """The operator methods ``node`` could dispatch to, and the operands they receive."""
    if isinstance(node, (ast.BinOp, ast.AugAssign)):
        name = _OPERATOR_NAMES[type(node.op)]
        methods = {f"__{name}__", f"__r{name}__"}
        if isinstance(node, ast.BinOp):
            return methods, [node.left, node.right]
        return methods | {f"__i{name}__"}, [node.target, node.value]
    if isinstance(node, ast.Subscript):
        return set(_SUBSCRIPT_METHODS[type(node.ctx)]), [node.value]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_METHODS:
        return {_UNARY_METHODS[type(node.op)]}, [node.operand]
    if isinstance(node, ast.Compare):
        methods = {m for op in node.ops for m in _COMPARE_METHODS.get(type(op), ())}
        return methods, [node.left, *node.comparators]
    # A loop, an unpacking, * and ** over an own object run __getitem__ without brackets.
    if isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
        return {"__getitem__"}, [node.iter]
    if isinstance(node, ast.Starred):
        return {"__getitem__"}, [node.value] if isinstance(node.ctx, ast.Load) else []
    if isinstance(node, ast.Assign):
        unpacks = any(isinstance(t, (ast.Tuple, ast.List)) for t in node.targets)
        return {"__getitem__"}, [node.value] if unpacks else []
    if isinstance(node, ast.Dict):
        return {"__getitem__", "keys"}, [v for k, v in zip(node.keys, node.values) if k is None]
    if isinstance(node, ast.Call):  # list(k), tuple(k), f(**k), ...
        return {"__getitem__", "keys"}, [*node.args, *(k.value for k in node.keywords if k.arg is None)]
    return set(), []


_ITERATING_NODES = (
    ast.For, ast.AsyncFor, ast.comprehension, ast.Starred, ast.Assign, ast.Dict, ast.Call,
)


_DISPATCHED_METHODS = frozenset(
    {f"__{prefix}{name}__" for name in _OPERATOR_NAMES.values() for prefix in ("", "r", "i")}
    | set(_UNARY_METHODS.values())
    | {m for methods in _COMPARE_METHODS.values() for m in methods}
    | {m for methods in _SUBSCRIPT_METHODS.values() for m in methods}
)


def _own_operator_methods(tree: ast.Module) -> frozenset[str]:
    """Operator methods that the script could give a class, however it does so."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
            names.add(node.attr)
        elif isinstance(node, ast.Constant) and node.value in _DISPATCHED_METHODS:
            names.add(node.value)  # setattr(K, "__or__", f), type("K", (), {"__or__": f})
    # "keys" is an ordinary word, so only a definition or assignment of it counts.
    return frozenset(names & (_DISPATCHED_METHODS | {"keys"}))


def _annotation_expressions(node: ast.stmt) -> Iterator[ast.expr]:
    """The annotations of a def or annotated assignment, and every string in them that parses."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        a = node.args
        params = (*a.posonlyargs, *a.args, a.vararg, *a.kwonlyargs, a.kwarg)
        annotations = [p.annotation for p in params if p is not None] + [node.returns]
    elif isinstance(node, ast.AnnAssign):
        annotations = [node.annotation]
    else:
        return
    pending = [x for x in annotations if x is not None]
    while pending:
        expr = pending.pop(0)
        yield expr
        # typing.get_type_hints() and similar evaluate strings later, even nested ones.
        for sub in ast.walk(expr):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                try:
                    pending.append(ast.parse(sub.value, mode="eval").body)
                except (SyntaxError, ValueError, MemoryError, RecursionError):
                    continue


def extract_lenstronomy_inputs(code: str) -> _Extracted:
    """Walk the script and recover the lenstronomy input values."""
    tree = ast.parse(code)
    if _has_dynamic_escape(tree) or _has_lenstronomy_escape(tree):
        found = _Extracted()
        for attr in _ALL_EXTRACTED_FIELDS:
            setattr(found, attr, UNRESOLVED)
        return found
    binding_sites = _binding_sites(tree)
    state = _State()
    walker = _Walker(
        _bound_names(tree),
        _shadowed_exit_names(tree),
        _numpy_aliases(tree),
        binding_sites,
        _skippable_defs(tree),
        _builder_provenance(tree, binding_sites),
    )
    (
        walker.numpy_save_modules,
        walker.numpy_save_module_alias_sources,
        walker.numpy_save_unsafe_modules,
    ) = _numpy_save_module_aliases(tree)
    walker.numpy_save_aliases = _numpy_save_aliases(tree)
    walker.numpy_save_usage_errors = _numpy_save_usage_errors(
        tree,
        walker.numpy_save_modules,
        walker.numpy_save_module_alias_sources,
        walker.numpy_save_unsafe_modules,
        walker.numpy_save_aliases,
    )
    walker.numpy_save_path_names, walker.numpy_save_path_expr_ids = (
        _numpy_save_path_info(tree)
    )
    walker.numpy_output_path_names, walker.numpy_output_path_expr_ids = (
        _numpy_save_output_info(tree)
    )
    walker.numpy_output_write_errors = _numpy_output_write_errors(
        tree,
        walker.numpy_save_path_names,
        walker.numpy_save_path_expr_ids,
        walker.numpy_output_path_names,
        walker.numpy_output_path_expr_ids,
    )
    walker.own_operator_methods = _own_operator_methods(tree)
    ended = walker.block(tree.body, state)
    # Re-walk escaped callbacks at script completion only when the main walk found
    # a direct render call. This supplies final globals to atexit callbacks for the
    # saved-render check without changing the no-render fallback (#116).
    exit_states = tuple(walker.program_exits)
    has_rendered_call = any("rendered" in path.found for path in (state, *exit_states))
    if has_rendered_call:
        if not ended:
            walker.run_escaped(state)
        # A callback may itself call sys.exit(), appending another program-exit state.
        # Iterate the states recorded by the main walk, not the growing list, or a
        # signal/atexit handler can be re-run indefinitely.
        for exit_state in exit_states:
            walker.run_escaped(exit_state)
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

    # Every NumPy save must use a traceable path and an array derived from
    # the most recent verified ImageModel.image() result.
    if (
        rendered is not None
        and rendered != UNRESOLVED
        and isinstance(image_model, _Built)
        and image_model.kind == "ImageModel"
    ):
        found.output_errors.extend(getattr(walker, "numpy_save_usage_errors", ()))
        found.output_errors.extend(getattr(walker, "numpy_output_write_errors", ()))
        final_render_ids = state.last_render_ids

        for save_render_ids, saved_provenance, has_array, line in state.save_events:
            valid = (
                has_array
                and isinstance(save_render_ids, frozenset)
                and bool(save_render_ids)
                and isinstance(final_render_ids, frozenset)
                and bool(final_render_ids)
                and saved_provenance == save_render_ids
                and save_render_ids <= final_render_ids
            )
            if not valid:
                found.output_errors.append(
                    f"np.save at line {line}: the saved array or destination cannot "
                    "be verified as belonging to the final ImageModel.image() output. "
                    "Save that render result or a supported post-processing of it."
                )

    for attr, role, kind in (("lens_model_list", "lens", "LensModel"),
                             ("source_model_list", "source", "LightModel")):
        model = _component(image_model, role, kind, f)
        if isinstance(model, _Built):
            setattr(found, attr, model.fields["models"])
            found.builder_extras[kind] = model.fields["extras"]
        elif model == UNRESOLVED:
            setattr(found, attr, UNRESOLVED)
        elif model is None:
            setattr(found, attr, f.get(f"assigned:{attr}", _MISSING))

    if isinstance(image_model, _Built) and image_model.kind == "ImageModel":
        found.builder_extras["ImageModel"] = image_model.fields["extras"]
        found.builder_extras["kwargs_numerics"] = image_model.fields["numerics"]

    psf = _component(image_model, "psf", "PSF", f)
    if isinstance(psf, _Built):
        found.psf_type, found.psf_fwhm = psf.fields["psf_type"], psf.fields["fwhm"]
        found.psf_pixel_size = psf.fields["pixel_size"]
        found.builder_extras["PSF"] = psf.fields["extras"]
    elif psf == UNRESOLVED:
        found.psf_type = found.psf_fwhm = found.psf_pixel_size = UNRESOLVED

    data = _component(image_model, "data", "ImageData", f)
    config = data.fields["config"] if isinstance(data, _Built) else data
    if config is None:  # no ImageModel or ImageData: the only data_configure_simple call
        config = _only(f.get("built:data_configure_simple"))
    if isinstance(config, _Built):
        found.builder_extras["data_configure_simple"] = config.fields["extras"]
    if isinstance(data, _Built):
        found.builder_extras["ImageData"] = data.fields["extras"]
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


def _argument_is_default(default: Any, actual: Any) -> bool:
    """Whether a builder argument equals lenstronomy's default, compared as record() compares."""
    if default is None:
        return actual is None
    if isinstance(default, bool):
        return isinstance(actual, (bool, int)) and bool(actual) == default
    if isinstance(default, str):
        return isinstance(actual, str) and actual == default
    return _numbers_match(default, actual)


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
        # compile() runs nothing, but rejects what ast.parse accepts and Python
        # does not: a module-level return, break, continue, yield or await, a
        # module-level nonlocal, a name assigned before its global statement,
        # and return or yield in a class body. A script nested too deeply for
        # Python to parse or compile raises RecursionError, or MemoryError when it
        # overflows the parser's own stack, and a lone surrogate in the text raises
        # ValueError, so Python could not run it either.
        with warnings.catch_warnings():
            # Compiling can warn (e.g. `x is 1`); the check reports, it does not print.
            warnings.simplefilter("ignore")
            compile(code, "<script>", "exec", dont_inherit=True)
    except (SyntaxError, ValueError, MemoryError, RecursionError) as exc:
        return CodeParamComparison(
            passed=False, matched=[], diverged=[], missing=["<script>"],
            unresolved=[], messages=[f"script is not parseable: {exc}"],
        )
    try:
        with warnings.catch_warnings():
            # ast.parse warns as compile() does, and under `python -W error` the warning would raise.
            warnings.simplefilter("ignore")
            found = extract_lenstronomy_inputs(code)
    except RecursionError:
        # Python compiles and runs the script, but the walk can't finish.
        return CodeParamComparison(
            passed=False, matched=[], diverged=[], missing=[],
            unresolved=["<script>"], messages=["script too deeply nested to check"],
        )

    matched: list[str] = []
    diverged: list[FieldComparison] = []
    missing: list[str] = []
    unresolved: list[str] = []
    omitted_default_fields: set[str] = set()
    extra_unknown_fields: set[str] = set()
    unknown_argument_fields: set[str] = set()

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
    if found.psf_type == _PIXEL_PSF_TYPE:
        # Whatever the parameter set says, the render uses a kernel it has no field for.
        unresolved.append(_PSF_KERNEL_FIELD)
    for builder, extras in found.builder_extras.items():
        defaults = dict(_BUILDER_SIGNATURES[builder])
        for name, actual in sorted(extras.items()):
            field = f"{builder}.{name}"
            if name == _OPAQUE_NUMERICS:
                unresolved.append("ImageModel.kwargs_numerics")
            elif name not in defaults:
                unknown_argument_fields.add(field)
                unresolved.append(field)
            elif actual == UNRESOLVED or defaults[name] is _NO_DEFAULT:
                unresolved.append(field)
            elif not _argument_is_default(defaults[name], actual):
                omitted_default_fields.add(field)
                shown = f"a {actual.kind} object" if isinstance(actual, _Built) else _unwrap(actual)
                diverged.append(FieldComparison(field=field, expected=defaults[name], actual=shown))

    messages: list[str] = list(found.output_errors)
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
        elif f in unknown_argument_fields:
            messages.append(
                f"{f}: not an argument lenstronomy 1.9.2 documents for this call, so its "
                "effect on the image cannot be verified — remove it."
            )
        elif f in {f"ImageData.{key}" for key in _KWARGS_DATA_KEYS}:
            messages.append(
                f"{f}: kwargs_data already holds it — build ImageData(**kwargs_data) and leave it out."
            )
        elif f == _PSF_KERNEL_FIELD:
            messages.append(
                f"{f}: the script renders with a PIXEL PSF, and the validated parameter "
                "set has no kernel to compare kernel_point_source against, so the "
                "rendered PSF cannot be verified."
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
        passed=not (diverged or missing or unresolved or extra_messages or found.output_errors),
        matched=sorted(matched),
        diverged=diverged,
        missing=sorted(missing),
        unresolved=sorted(unresolved),
        messages=messages,
    )
