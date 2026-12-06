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
``del``, mutating methods like ``update``/``append``/``pop``, or in-place
augmented assignments) are not evaluated symbolically; the mutated object and
any aliases become UNRESOLVED so stale pre-mutation values cannot silently pass.
A None the script passes, explicitly or as lenstronomy's default, is compared
like any other value; a field is missing only when nothing in the script sets it.

The script is followed the way it runs. A branch whose condition is known
statically (``if False:``, ``if DEBUG:`` with ``DEBUG = True``, ``if __name__ ==
"__main__":``) contributes only the side that runs; a function body counts
only where the function is called, in its own scope, and nothing after a return,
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
from dataclasses import dataclass, field
from typing import Any, Callable

from dlens.schemas._lens_params import CodeParamComparison, FieldComparison, LensParameterSet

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
    "image": ("kwargs_lens", "kwargs_source"),
}
_PSF_DEFAULT_TYPE = "NONE"
# The calls whose results the check follows through names.
_BUILDERS = ("LensModel", "LightModel", "PSF", "ImageModel", "ImageData", "data_configure_simple")

# Names whose assignments stand in for a field when nothing more direct is found.
_CONVENTIONAL = {"lens_model_list": "lens_model_list", "source_model_list": "source_model_list",
                 "light_model_list": "source_model_list", "kwargs_lens": "kwargs_lens",
                 "kwargs_source": "kwargs_source"}

# Container and lenstronomy object methods that mutate their receiver in place.
_MUTATING_METHODS = frozenset({
    "clear", "pop", "popitem", "setdefault", "update",
    "append", "extend", "insert", "remove", "reverse", "sort",
    "__setitem__", "__delitem__", "__iadd__", "__imul__", "__ior__", "__setattr__", "__delattr__",
    "update_data",
})
_MUTATING_FUNCS = frozenset({
    "setattr", "delattr", "setitem", "delitem", "iadd", "imul", "ior", "iconcat",
})
_DYNAMIC_EXEC = frozenset({"exec", "eval"})
_DYNAMIC_NS = frozenset({"globals", "locals", "vars"})
_GLOBAL_NS_ID = -1
_LOCAL_NS_ID = -2
_UNBOUND_MUTATOR_TYPES = frozenset({"dict", "list", "object"})
_ITER_WRAPPERS = frozenset({"iter", "list", "reversed", "tuple"})
_CONTAINER_AUG_OPS = (ast.Add, ast.Mult, ast.BitOr)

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
        for v in value.fields.values():
            ids.update(_all_tracked_ids(v, include_self=True))
    return ids


def _replace_mutated(value: Any, bad_ids: set[int], memo: dict[int, Any]) -> Any:
    """Copy-on-write replacement of mutated tracked objects with UNRESOLVED."""
    if not bad_ids:
        return value
    oids = _obj_ids(value)
    if oids and (oids & bad_ids):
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
            value.kind, fields, value.obj_ids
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
        return _Built(first.kind, fields, oids)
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


def _new_ids(alloc: Callable[[], int] | None) -> frozenset[int]:
    return frozenset((alloc(),)) if alloc else frozenset()


def _resolve(
    node: ast.AST,
    symbols: dict[str, Any],
    alloc: Callable[[], int] | None = None,
    built: dict[int, Any] | None = None,
    mutated: set[int] | None = None,
) -> Any:
    """Resolve a node to a Python value, UNRESOLVED, or containers thereof."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        val = _resolve(node.operand, symbols, alloc, built, mutated)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return -val if isinstance(node.op, ast.USub) else val
        return UNRESOLVED
    if isinstance(node, ast.Name):
        return symbols.get(node.id, UNRESOLVED)
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
    ):
        left = _resolve(node.left, symbols, alloc, built, mutated)
        right = _resolve(node.right, symbols, alloc, built, mutated)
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
        base = _resolve(node.value, symbols, alloc, built, mutated)
        if isinstance(node.slice, ast.Slice) and isinstance(base, (list, tuple)):
            bounds: list[int | None] = []
            for bound in (node.slice.lower, node.slice.upper, node.slice.step):
                if bound is None:
                    bounds.append(None)
                else:
                    val = _resolve(bound, symbols, alloc, built, mutated)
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
        key = _resolve(node.slice, symbols, alloc, built, mutated)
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
                seq = _resolve(el.value, symbols, alloc, built, mutated)
                if not isinstance(seq, (list, tuple)):
                    return UNRESOLVED
                items.extend(seq)
            else:
                items.append(_resolve(el, symbols, alloc, built, mutated))
        if isinstance(node, ast.Tuple):
            return tuple(items)
        return _TrackedList(items, _new_ids(alloc)) if alloc else items
    if isinstance(node, ast.Dict):
        out: dict[Any, Any] = {}
        for k, v in zip(node.keys, node.values):
            if k is None:
                # **mapping: merged in order, so it can override an earlier key.
                mapping = _resolve(v, symbols, alloc, built, mutated)
                if not isinstance(mapping, dict):
                    return UNRESOLVED
                out.update(mapping)
                continue
            key = _resolve(k, symbols, alloc, built, mutated)
            if key == UNRESOLVED or not isinstance(key, (str, int, float, bool, type(None))):
                return UNRESOLVED  # an unknown key could override any of the others
            out[key] = _resolve(v, symbols, alloc, built, mutated)
        return _TrackedDict(out, _new_ids(alloc)) if alloc else out
    if isinstance(node, ast.Call):
        if built is not None and id(node) in built:
            cached = built[id(node)]
            return _replace_mutated(cached, mutated, {}) if mutated else cached
        # Shallow-copy container idioms keep shared references to nested mutable elements
        # while giving the new outer container its own fresh identity.
        if (isinstance(node.func, ast.Attribute) and node.func.attr == "copy"
                and not node.args and not node.keywords):
            recv = _resolve(node.func.value, symbols, alloc, built, mutated)
            if isinstance(recv, list):
                return _TrackedList(recv, _new_ids(alloc)) if alloc else list(recv)
            if isinstance(recv, dict):
                return _TrackedDict(recv, _new_ids(alloc)) if alloc else dict(recv)
        if isinstance(node.func, ast.Name) and len(node.args) == 1 and not node.keywords:
            if not isinstance(node.args[0], ast.Starred):
                arg_val = _resolve(node.args[0], symbols, alloc, built, mutated)
                if node.func.id == "list" and isinstance(arg_val, (list, tuple)):
                    return _TrackedList(arg_val, _new_ids(alloc)) if alloc else list(arg_val)
                if node.func.id == "tuple" and isinstance(arg_val, (list, tuple)):
                    return tuple(arg_val)
                if node.func.id == "dict" and isinstance(arg_val, dict):
                    return _TrackedDict(arg_val, _new_ids(alloc)) if alloc else dict(arg_val)
        return _build(node, symbols, alloc, built, mutated)
    return UNRESOLVED


def _call_name(call: ast.Call) -> str:
    func = call.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return ""


def _builtin_name(call: ast.Call, names: frozenset[str]) -> str | None:
    """Return the builtin name if ``call`` invokes ``name(...)`` or ``builtins.name(...)``."""
    func = call.func
    if isinstance(func, ast.Name) and func.id in names:
        return func.id
    if (isinstance(func, ast.Attribute) and func.attr in names
            and isinstance(func.value, ast.Name) and func.value.id == "builtins"):
        return func.attr
    return None


def _arguments(
    call: ast.Call,
    symbols: dict[str, Any],
    names: tuple[str, ...],
    alloc: Callable[[], int] | None = None,
    built: dict[int, Any] | None = None,
    mutated: set[int] | None = None,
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
            out[names[i]] = _resolve(arg, symbols, alloc, built, mutated)
    for keyword in call.keywords:
        if keyword.arg is not None:
            out[keyword.arg] = _resolve(keyword.value, symbols, alloc, built, mutated)
            continue
        mapping = _resolve(keyword.value, symbols, alloc, built, mutated)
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
) -> Any:
    """What a call returns, as far as the check follows it."""
    name = _call_name(call)
    if name not in _BUILDERS:
        return UNRESOLVED
    if name == "ImageData":
        # Followed when built as ImageData(**kwargs_data) from data_configure_simple.
        # **kwargs_data unpacks at call time, so snapshot its config into a fresh _Built:
        # later edits to kwargs_data (e.g. kwargs_data["image_data"] = image) do not
        # alter an already-constructed ImageData.
        expansions = [k.value for k in call.keywords if k.arg is None]
        config = (
            _resolve(expansions[0], symbols, alloc, built, mutated)
            if len(expansions) == 1 and not call.args
            else UNRESOLVED
        )
        is_config = isinstance(config, _Built) and config.kind == "data_configure_simple"
        snapshot = (
            _Built(config.kind, dict(config.fields), _new_ids(alloc))
            if is_config
            else UNRESOLVED
        )
        return _Built("ImageData", {"config": snapshot}, _new_ids(alloc))
    args = _arguments(call, symbols, _PARAMETERS[name], alloc, built, mutated)
    if name == "data_configure_simple":
        for camel, snake in _GRID_ALIASES:
            if snake in args:
                args[camel] = args.pop(snake)
        # numPix and deltaPix are required; exposure_time and background_rms default to None.
        return _Built(
            name,
            {k: args.get(k, _MISSING if k in ("numPix", "deltaPix") else None) for k in _PARAMETERS[name]},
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


def _truth(node: ast.AST, symbols: dict[str, Any]) -> bool | None:
    """The condition's value when it is known statically, else None."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        value = _truth(node.operand, symbols)
        return None if value is None else not value
    if isinstance(node, ast.BoolOp):
        values = [_truth(v, symbols) for v in node.values]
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
        a, b = _resolve(left, symbols), _resolve(right, symbols)
        scalars = (str, int, float, bool, type(None))
        if a == UNRESOLVED or b == UNRESOLVED or not (isinstance(a, scalars) and isinstance(b, scalars)):
            return None
        op = node.ops[0]
        try:
            if isinstance(op, ast.Eq):
                return a == b
            if isinstance(op, ast.NotEq):
                return a != b
            if isinstance(op, ast.Is):
                return a is b
            if isinstance(op, ast.IsNot):
                return a is not b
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
    value = _resolve(node, symbols)
    if value == UNRESOLVED or isinstance(value, _Built):
        return None
    return bool(value)


def _names_bound(target: ast.AST) -> list[str]:
    """Every plain name an assignment target or loop variable binds."""
    return [n.id for n in ast.walk(target) if isinstance(n, ast.Name)]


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


class _State:
    """The names bound on one control-flow path, and what that path built and rendered."""

    def __init__(self, symbols: dict[str, Any] | None = None,
                 found: dict[str, Any] | None = None,
                 mutated: set[int] | None = None,
                 aliases: dict[str, set[int]] | None = None,
                 tainted_globals: bool = False,
                 tainted_rendered: bool = False,
                 local_names: set[str] | None = None) -> None:
        self.symbols: dict[str, Any] = dict(symbols or {})
        self.found: dict[str, Any] = dict(found or {})
        self.mutated: set[int] = set(mutated or ())
        self.aliases: dict[str, set[int]] = {k: set(v) for k, v in (aliases or {}).items()}
        self.tainted_globals = tainted_globals
        self.tainted_rendered = tainted_rendered
        self.local_names: set[str] = set(local_names or ())

    def copy(self) -> _State:
        return _State(
            self.symbols, self.found, self.mutated, self.aliases,
            self.tainted_globals, self.tainted_rendered, self.local_names,
        )

    def take(self, other: _State) -> None:
        self.symbols, self.found = other.symbols, other.found
        self.mutated, self.aliases = other.mutated, other.aliases
        self.tainted_globals = other.tainted_globals
        self.tainted_rendered = other.tainted_rendered
        self.local_names = other.local_names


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
    merged.tainted_globals = any(p.tainted_globals for p in paths)
    merged.tainted_rendered = any(p.tainted_rendered for p in paths)
    merged.local_names = set().union(*(p.local_names for p in paths))
    for key in {k for p in paths for k in (*p.symbols, *p.aliases)}:
        ids: set[int] = set()
        for p in paths:
            ids.update(p.aliases.get(key, ()))
            ids.update(_obj_ids(p.symbols.get(key)))
        cur_oids = _obj_ids(merged.symbols.get(key))
        if ids and (not cur_oids or not ids <= cur_oids):
            merged.aliases[key] = ids
    return merged


class _Walker:
    """Follows the script statement by statement, the way it runs.

    ``block`` and ``statement`` return True when control cannot fall through: after a
    return, raise, break or continue, or a call that never returns. A return keeps
    its path's state for the function's caller, a break or continue for the loop's
    exit, and sys.exit() for the end of the program. A raise drops its path: a script
    that raises renders nothing.
    """

    def __init__(self) -> None:
        self.functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
        self.active: list[str] = []
        self.returns: list[list[_State]] = []  # one list per running function
        self.loop_exits: list[list[_State]] = []  # one list per running loop
        self.program_exits: list[_State] = []
        self.global_decls: list[set[str]] = []  # `global` names per active function
        self._next_obj_id = 0

    def _alloc(self) -> int:
        self._next_obj_id += 1
        return self._next_obj_id

    def _mutable_target_ids(self, node: ast.AST, state: _State) -> set[int]:
        """Object ids of the mutable container/object mutated when editing ``node``."""
        cur: ast.AST = node
        while True:
            val = _resolve(cur, state.symbols)
            ids = set(_obj_ids(val))
            if isinstance(cur, ast.Name):
                ids.update(state.aliases.get(cur.id, ()))
            elif isinstance(cur, ast.Call):
                ids.update(self._expr_aliases(cur, state))
            if ids:
                return ids
            if isinstance(cur, (ast.Subscript, ast.Attribute)):
                cur = cur.value
                continue
            return set()

    def _expr_aliases(self, expr: ast.AST, state: _State) -> set[int]:
        """Tracked object ids aliased by ``expr`` when ``expr`` resolves to UNRESOLVED."""
        if isinstance(expr, ast.Name):
            return set(state.aliases.get(expr.id, ()))
        if isinstance(expr, ast.Subscript):
            base = _resolve(expr.value, state.symbols)
            if base != UNRESOLVED:
                return _all_tracked_ids(base)
            return self._expr_aliases(expr.value, state)
        if isinstance(expr, ast.Call):
            dyn_ns = _builtin_name(expr, _DYNAMIC_NS)
            if dyn_ns == "globals":
                return {_GLOBAL_NS_ID}
            if dyn_ns == "locals" or (dyn_ns == "vars" and not expr.args and not expr.keywords):
                return {_GLOBAL_NS_ID if not self.active else _LOCAL_NS_ID}
            if (dyn_ns == "vars" and len(expr.args) == 1
                    and not isinstance(expr.args[0], ast.Starred) and not expr.keywords):
                return (
                    self._mutable_target_ids(expr.args[0], state)
                    | _all_tracked_ids(_resolve(expr.args[0], state.symbols), include_self=True)
                )
            if isinstance(expr.func, ast.Attribute) and expr.func.attr == "get" and expr.args:
                recv = _resolve(expr.func.value, state.symbols)
                default_ids = (
                    _all_tracked_ids(_resolve(expr.args[1], state.symbols), include_self=True)
                    | self._expr_aliases(expr.args[1], state)
                    if len(expr.args) >= 2 and not isinstance(expr.args[1], ast.Starred)
                    else set()
                )
                if recv != UNRESOLVED:
                    if isinstance(recv, dict) and not isinstance(expr.args[0], ast.Starred):
                        key = _resolve(expr.args[0], state.symbols)
                        if key != UNRESOLVED:
                            try:
                                present = key in recv
                            except TypeError:
                                present = False
                            if present:
                                return _all_tracked_ids(recv[key], include_self=True)
                            return default_ids
                    return _all_tracked_ids(recv) | default_ids
                return self._expr_aliases(expr.func.value, state) | default_ids
            if (isinstance(expr.func, ast.Attribute) and expr.func.attr == "copy"
                    and not expr.args and not expr.keywords):
                return self._expr_aliases(expr.func.value, state)
            if (isinstance(expr.func, ast.Name) and expr.func.id in ("list", "tuple", "dict")
                    and len(expr.args) == 1 and not isinstance(expr.args[0], ast.Starred)):
                return self._expr_aliases(expr.args[0], state)
        return set()

    def _dict_value_ids(self, dict_node: ast.AST, state: _State) -> set[int]:
        val = _resolve(dict_node, state.symbols)
        if isinstance(val, dict):
            return _all_tracked_ids(val)
        if isinstance(dict_node, ast.Name):
            return set(state.aliases.get(dict_node.id, ()))
        return set()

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
        val = _resolve(iter_node, state.symbols)
        if isinstance(val, dict):
            return set()  # iterating a dict yields keys, not its mutable values
        ids = _all_tracked_ids(val)
        if ids:
            return ids
        if isinstance(iter_node, ast.Name):
            return set(state.aliases.get(iter_node.id, ()))
        return set()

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
        val = _resolve(iter_node, state.symbols)
        if (paired and isinstance(val, (list, tuple)) and val
                and all(isinstance(row, (list, tuple)) and len(row) == len(target.elts) for row in val)):
            for idx, el in enumerate(target.elts):
                col_ids: set[int] = set()
                for row in val:
                    col_ids.update(_all_tracked_ids(row[idx], include_self=True))
                self._assign_aliases(el, col_ids, state)
            return
        self._assign_aliases(target, self._iter_element_ids(iter_node, state), state)

    def _invalidate_scope(
        self,
        state: _State,
        *,
        include_globals: bool,
        invalidate_rendered: bool = False,
    ) -> None:
        """Mark every tracked value reachable in the current scope as UNRESOLVED."""
        if not include_globals and self.active:
            # Function-local locals()/0-arg vars(): invalidate only this frame's local bindings
            # and any mutable containers reachable through them, leaving untouched module globals intact.
            local_names = state.local_names
            reachable: set[int] = set()
            for name in local_names:
                if name in state.symbols:
                    reachable.update(_all_tracked_ids(state.symbols[name], include_self=True))
                for oid in state.aliases.get(name, ()):
                    if oid > 0:
                        reachable.add(oid)
            for name in list(local_names):
                if name in state.symbols:
                    state.symbols[name] = UNRESOLVED
                ns_ids = state.aliases.get(name, set()) & {_GLOBAL_NS_ID, _LOCAL_NS_ID}
                if ns_ids:
                    state.aliases[name] = ns_ids
                else:
                    state.aliases.pop(name, None)
            if reachable:
                self.invalidate(reachable, state)
            return

        reachable = set()
        for val in state.symbols.values():
            reachable.update(_all_tracked_ids(val, include_self=True))
        for ids in state.aliases.values():
            reachable.update(oid for oid in ids if oid > 0)
        for key, val in state.found.items():
            if key != "rendered":
                reachable.update(_all_tracked_ids(val, include_self=True))
        state.mutated.update(reachable)
        for name in list(state.symbols):
            state.symbols[name] = UNRESOLVED
        for name in list(state.aliases):
            ns_ids = state.aliases[name] & {_GLOBAL_NS_ID, _LOCAL_NS_ID}
            if ns_ids:
                state.aliases[name] = ns_ids
            else:
                state.aliases.pop(name, None)
        for key in list(state.found):
            if key == "rendered":
                if invalidate_rendered:
                    state.found[key] = UNRESOLVED
                continue
            state.found[key] = UNRESOLVED
        if include_globals:
            state.tainted_globals = True
        if invalidate_rendered:
            state.tainted_rendered = True

    def invalidate(self, bad_ids: set[int], state: _State) -> None:
        """Mark mutated objects UNRESOLVED across the current path without altering rendered snapshots."""
        if not bad_ids:
            return
        if _GLOBAL_NS_ID in bad_ids:
            self._invalidate_scope(state, include_globals=True)
        elif _LOCAL_NS_ID in bad_ids:
            self._invalidate_scope(state, include_globals=not self.active)
        tainted = {oid for oid in bad_ids if oid > 0}
        if not tainted:
            return
        state.mutated.update(tainted)
        memo: dict[int, Any] = {}
        for name in list(state.symbols):
            if state.aliases.get(name, set()) & tainted:
                state.symbols[name] = UNRESOLVED
                if name in _CONVENTIONAL:
                    state.found[f"assigned:{_CONVENTIONAL[name]}"] = UNRESOLVED
            else:
                state.symbols[name] = _replace_mutated(state.symbols[name], tainted, memo)
        for key in list(state.found):
            if key == "rendered":
                continue
            state.found[key] = _replace_mutated(state.found[key], tainted, memo)

    def delete(self, target: ast.AST, state: _State) -> None:
        if isinstance(target, ast.Name):
            state.symbols.pop(target.id, None)
            state.aliases.pop(target.id, None)
            if target.id in _CONVENTIONAL:
                state.found.pop(f"assigned:{_CONVENTIONAL[target.id]}", None)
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
            self.functions[node.name] = node  # the body runs only where it is called
            state.symbols[node.name] = UNRESOLVED
            state.aliases.pop(node.name, None)
            return False
        if isinstance(node, ast.ClassDef):
            state.symbols[node.name] = UNRESOLVED
            state.aliases.pop(node.name, None)
            return False
        if isinstance(node, ast.If):
            if self.calls(node.test, state):
                return True
            value = _truth(node.test, state.symbols)
            if value is not None:
                return self.block(node.body if value else node.orelse, state)
            return self.branches([(node.body, state.copy()), (node.orelse, state.copy())], state)
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            return self.loop(node, state)
        if isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if self.calls(item.context_expr, state):
                    return True
                if item.optional_vars is not None:
                    self.bind(item.optional_vars, UNRESOLVED, state)
            return self.block(node.body, state)
        if isinstance(node, ast.Try) or type(node).__name__ == "TryStar":
            return self.attempt(node, state)
        if isinstance(node, ast.Match):
            if self.calls(node.subject, state):
                return True
            cases = []
            for case in node.cases:
                path = state.copy()
                for name in _names_bound(case.pattern):
                    path.symbols[name] = UNRESOLVED
                    path.aliases.pop(name, None)
                cases.append((case.body, path))
            return self.branches([*cases, ([], state.copy())], state)  # or no case matches
        built_now: dict[int, Any] = {}
        if self.calls(node, state, built_now):
            return True
        if isinstance(node, ast.Assign):
            value = _resolve(node.value, state.symbols, self._alloc, built_now, state.mutated)
            alias_ids = self._expr_aliases(node.value, state) if value == UNRESOLVED else set()
            for target in node.targets:
                self.bind(target, value, state, alias_ids=alias_ids)
        elif isinstance(node, ast.AnnAssign):
            if node.value is not None:  # a bare annotation binds nothing
                value = _resolve(node.value, state.symbols, self._alloc, built_now, state.mutated)
                alias_ids = self._expr_aliases(node.value, state) if value == UNRESOLVED else set()
                self.bind(node.target, value, state, alias_ids=alias_ids)
        elif isinstance(node, ast.AugAssign):
            if isinstance(node.target, ast.Name):
                # x += v is x = x + v for numbers, but mutates containers in place (list +=, list *=, dict |=).
                if isinstance(node.op, _CONTAINER_AUG_OPS):
                    mut_ids = self._mutable_target_ids(node.target, state)
                    if mut_ids:
                        self.invalidate(mut_ids, state)
                current = ast.BinOp(left=ast.Name(id=node.target.id, ctx=ast.Load()), op=node.op, right=node.value)
                self.bind(
                    node.target,
                    _resolve(current, state.symbols, self._alloc, built_now, state.mutated),
                    state,
                )
            elif isinstance(node.target, (ast.Subscript, ast.Attribute)):
                mut_ids = self._mutable_target_ids(node.target.value, state)
                direct_val = _resolve(node.target, state.symbols)
                direct_ids = _obj_ids(direct_val)
                if direct_ids:
                    mut_ids.update(direct_ids)
                elif isinstance(node.target, ast.Subscript) and isinstance(node.op, _CONTAINER_AUG_OPS):
                    # Unresolved subscript target (e.g. wrapper[idx] |= ...) may mutate any nested element.
                    mut_ids.update(_all_tracked_ids(_resolve(node.target.value, state.symbols)))
                self.invalidate(mut_ids, state)
        elif isinstance(node, ast.Delete):
            for target in node.targets:
                self.delete(target, state)
        elif isinstance(node, ast.Return):
            if self.returns:
                self.returns[-1].append(state.copy())
            return True
        elif isinstance(node, ast.Raise):
            return True
        elif isinstance(node, (ast.Break, ast.Continue)):
            if self.loop_exits:
                self.loop_exits[-1].append(state.copy())
            return True
        return False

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
            if _truth(node.test, state.symbols) is False:
                return self.block(node.orelse, state)
        elif self.calls(node.iter, state):
            return True
        entry = state.copy()
        for _ in range(3):
            body = entry.copy()
            if not isinstance(node, ast.While):
                self._bind_loop_target(node.target, node.iter, body)
            self.loop_exits.append([])
            ended = self.block(node.body, body)
            exits = self.loop_exits.pop()
            joined = _merge([state, *([] if ended else [body]), *exits])
            if (joined.symbols == entry.symbols and joined.found == entry.found
                    and joined.mutated == entry.mutated and joined.aliases == entry.aliases
                    and joined.tainted_globals == entry.tainted_globals
                    and joined.tainted_rendered == entry.tainted_rendered
                    and joined.local_names == entry.local_names):
                break
            entry = joined
        state.take(entry)
        return self.block(node.orelse, state)

    def attempt(self, node: ast.AST, state: _State) -> bool:
        """try/except: a handler may start from any point in the body."""
        before = state.copy()
        ended = self.block(node.body, state) or self.block(node.orelse, state)
        paths = [] if ended else [state.copy()]
        for handler in node.handlers:
            path = _merge([before, state])
            if handler.name:
                path.symbols[handler.name] = UNRESOLVED
                path.aliases.pop(handler.name, None)
                if self.active and handler.name not in self.global_decls[-1]:
                    path.local_names.add(handler.name)
            if not self.block(handler.body, path):
                paths.append(path)
        if paths:
            state.take(_merge(paths))
        return self.block(node.finalbody, state) or not paths

    def bind(
        self,
        target: ast.AST,
        value: Any,
        state: _State,
        *,
        alias_ids: set[int] | None = None,
    ) -> None:
        if isinstance(target, ast.Name):
            state.symbols[target.id] = value
            if self.active and target.id not in self.global_decls[-1]:
                state.local_names.add(target.id)
            if alias_ids:
                state.aliases[target.id] = set(alias_ids)
            else:
                state.aliases.pop(target.id, None)
            if target.id in _CONVENTIONAL:
                state.found[f"assigned:{_CONVENTIONAL[target.id]}"] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            parts = list(value) if isinstance(value, (list, tuple)) else None
            starred = any(isinstance(el, ast.Starred) for el in target.elts)
            if parts is None or starred or len(parts) != len(target.elts):
                elem_ids = _all_tracked_ids(value) | set(alias_ids or ())
                for el in target.elts:
                    inner = el.value if isinstance(el, ast.Starred) else el
                    self.bind(inner, UNRESOLVED, state, alias_ids=elem_ids)
            else:
                for el, part in zip(target.elts, parts):
                    self.bind(el, part, state)
        elif isinstance(target, (ast.Subscript, ast.Attribute)):
            self.invalidate(self._mutable_target_ids(target.value, state), state)

    def calls(self, node: ast.AST, state: _State, built: dict[int, Any] | None = None) -> bool:
        """Follow the calls in an expression or simple statement; True if one never returns."""
        if isinstance(node, ast.Lambda):
            return False  # its body runs only when called
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            comp = _State(state.symbols, state.found, aliases=state.aliases)

            def sync_comp() -> None:
                if comp.tainted_globals:
                    self._invalidate_scope(
                        state,
                        include_globals=True,
                        invalidate_rendered=comp.tainted_rendered and "rendered" in state.found,
                    )
                    if comp.tainted_rendered:
                        state.tainted_rendered = True
                self.invalidate(comp.mutated, state)
                state.found = _merge([state, comp]).found

            for gen in node.generators:
                if self.calls(gen.iter, comp, built):
                    sync_comp()
                    return True
                self._bind_loop_target(gen.target, gen.iter, comp)
                for cond in gen.ifs:
                    if self.calls(cond, comp, built):
                        sync_comp()
                        return True
            elements = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
            for elem in elements:
                if self.calls(elem, comp, built):
                    sync_comp()
                    return True
            sync_comp()
            return False
        # Python evaluates RHS before LHS target expressions in assignments.
        if isinstance(node, ast.Assign):
            children = [node.value, *node.targets]
        elif isinstance(node, ast.AnnAssign):
            children = ([node.value] if node.value is not None else []) + [node.target]
        else:
            children = list(ast.iter_child_nodes(node))
        for child in children:
            if self.calls(child, state, built):
                return True
        if isinstance(node, ast.Call):
            return self.call(node, state, built)
        return False

    def call(self, call: ast.Call, state: _State, built: dict[int, Any] | None = None) -> bool:
        name, found = _call_name(call), state.found
        if name in _BUILDERS:
            key = f"built:{name}"
            previous = found.get(key, ())
            obj = _build(call, state.symbols, self._alloc, built, state.mutated)
            if built is not None:
                built[id(call)] = obj
            found[key] = UNRESOLVED if previous == UNRESOLVED else previous + (obj,)
        elif name == "image" and isinstance(call.func, ast.Attribute):
            args = _arguments(call, state.symbols, _PARAMETERS["image"], self._alloc, built, state.mutated)
            found["rendered"] = {
                "kwargs_lens": args.get("kwargs_lens", _MISSING),
                "kwargs_source": args.get("kwargs_source", _MISSING),
                "image_model": _resolve(call.func.value, state.symbols, self._alloc, built, state.mutated),
            }
        elif isinstance(call.func, ast.Attribute) and name in _MUTATING_METHODS:
            recv = call.func.value
            recv_name = recv.attr if isinstance(recv, ast.Attribute) else (
                recv.id if isinstance(recv, ast.Name) else ""
            )
            if recv_name in _UNBOUND_MUTATOR_TYPES and call.args:
                self.invalidate(self._mutable_target_ids(call.args[0], state), state)
            else:
                self.invalidate(self._mutable_target_ids(recv, state), state)
        elif name in _MUTATING_FUNCS and call.args:
            self.invalidate(self._mutable_target_ids(call.args[0], state), state)
        elif _builtin_name(call, _DYNAMIC_EXEC) is not None:
            # exec/eval can modify any reachable binding/container or re-render dynamically.
            self._invalidate_scope(state, include_globals=True, invalidate_rendered="rendered" in state.found)
            state.tainted_rendered = True
        elif (dyn_ns := _builtin_name(call, _DYNAMIC_NS)) is not None:
            if dyn_ns == "globals":
                self._invalidate_scope(state, include_globals=True)
            elif dyn_ns == "locals" or (dyn_ns == "vars" and not call.args and not call.keywords):
                self._invalidate_scope(state, include_globals=not self.active)
            elif (len(call.args) == 1 and not isinstance(call.args[0], ast.Starred)
                  and not call.keywords):
                target_ids = (
                    self._mutable_target_ids(call.args[0], state)
                    | _all_tracked_ids(_resolve(call.args[0], state.symbols), include_self=True)
                )
                if target_ids:
                    self.invalidate(target_ids, state)
                else:
                    self._invalidate_scope(state, include_globals=True)
            else:
                self._invalidate_scope(state, include_globals=True)
        if _is_exit_call(call):
            self.program_exits.append(state.copy())
            return True
        if isinstance(call.func, ast.Name) and call.func.id in self.functions:
            return self.run(self.functions[call.func.id], call, state, built)
        return False

    def run(
        self,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        call: ast.Call,
        state: _State,
        built: dict[int, Any] | None = None,
    ) -> bool:
        """Run a called function's body in its own scope; what it builds still counts.

        Returns True when the function never returns (every path raises or exits).
        """
        if fn.name in self.active or len(self.active) >= _MAX_CALL_DEPTH:
            return False
        a = fn.args
        positional = [p.arg for p in (*a.posonlyargs, *a.args)]
        given = _arguments(call, state.symbols, tuple(positional), self._alloc, built, state.mutated)
        local = _State(state.symbols, state.found, aliases=state.aliases)
        defaults = dict(zip(positional[len(positional) - len(a.defaults):], a.defaults))
        defaults.update({p.arg: d for p, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None})

        # Collect alias ids for arguments passed by position, keyword, *, or **.
        arg_aliases: dict[str, set[int]] = {}
        starred_ids: set[int] = set()
        seen_star = False
        for i, arg in enumerate(call.args):
            if isinstance(arg, ast.Starred):
                seen_star = True
                starred_ids.update(self._mutable_target_ids(arg.value, state))
                starred_ids.update(_all_tracked_ids(_resolve(arg.value, state.symbols), include_self=True))
                starred_ids.update(self._expr_aliases(arg.value, state))
            elif not seen_star and i < len(positional):
                arg_aliases[positional[i]] = self._expr_aliases(arg, state)
        kw_star_ids: set[int] = set()
        for kw in call.keywords:
            if kw.arg is not None:
                arg_aliases[kw.arg] = self._expr_aliases(kw.value, state)
            else:
                kw_star_ids.update(self._mutable_target_ids(kw.value, state))
                kw_star_ids.update(_all_tracked_ids(_resolve(kw.value, state.symbols), include_self=True))
                kw_star_ids.update(self._expr_aliases(kw.value, state))

        for p in (*positional, *(k.arg for k in a.kwonlyargs)):
            local.aliases.pop(p, None)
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
            elif p in defaults:
                local.symbols[p] = _resolve(defaults[p], state.symbols, self._alloc, built, state.mutated)
            else:
                local.symbols[p] = UNRESOLVED
        if a.vararg is not None:
            local.symbols[a.vararg.arg] = UNRESOLVED
            var_ids = set(starred_ids)
            for arg in call.args[len(positional):]:
                inner = arg.value if isinstance(arg, ast.Starred) else arg
                var_ids.update(self._mutable_target_ids(inner, state))
                var_ids.update(_all_tracked_ids(_resolve(inner, state.symbols), include_self=True))
                var_ids.update(self._expr_aliases(inner, state))
            if var_ids:
                local.aliases[a.vararg.arg] = var_ids
            else:
                local.aliases.pop(a.vararg.arg, None)
        if a.kwarg is not None:
            local.symbols[a.kwarg.arg] = UNRESOLVED
            named = set(positional) | {k.arg for k in a.kwonlyargs}
            kw_ids = set(kw_star_ids)
            for kw in call.keywords:
                if kw.arg is None or kw.arg not in named:
                    kw_ids.update(self._mutable_target_ids(kw.value, state))
                    kw_ids.update(_all_tracked_ids(_resolve(kw.value, state.symbols), include_self=True))
                    kw_ids.update(self._expr_aliases(kw.value, state))
            if kw_ids:
                local.aliases[a.kwarg.arg] = kw_ids
            else:
                local.aliases.pop(a.kwarg.arg, None)
        shared = {n for node in ast.walk(fn) if isinstance(node, ast.Global) for n in node.names}
        frame_locals = set(positional) | {k.arg for k in a.kwonlyargs}
        if a.vararg is not None:
            frame_locals.add(a.vararg.arg)
        if a.kwarg is not None:
            frame_locals.add(a.kwarg.arg)
        local.local_names = frame_locals
        self.active.append(fn.name)
        self.global_decls.append(shared)
        self.returns.append([])
        ended = self.block(fn.body, local)
        paths = self.returns.pop() + ([] if ended else [local])
        self.global_decls.pop()
        self.active.pop()
        if not paths:
            return True
        final = _merge(paths)
        if final.tainted_globals:
            # Invalidate caller's pre-call bindings/found before adopting what fn built after the dynamic call.
            self._invalidate_scope(
                state,
                include_globals=True,
                invalidate_rendered=final.tainted_rendered and "rendered" in state.found,
            )
            if final.tainted_rendered:
                state.tainted_rendered = True
        state.found = final.found
        self.invalidate(final.mutated, state)
        for name in shared:
            if name in final.symbols:
                state.symbols[name] = final.symbols[name]
                if name in final.aliases:
                    state.aliases[name] = set(final.aliases[name])
                else:
                    state.aliases.pop(name, None)
            else:
                state.symbols.pop(name, None)
                state.aliases.pop(name, None)
                if name in _CONVENTIONAL:
                    state.found.pop(f"assigned:{_CONVENTIONAL[name]}", None)
        return False


def _is_exit_call(call: ast.Call) -> bool:
    """sys.exit(), os._exit(), exit() or quit(): the program ends here."""
    func = call.func
    if isinstance(func, ast.Name):
        return func.id in ("exit", "quit")
    return (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
            and (func.value.id, func.attr) in (("sys", "exit"), ("os", "_exit")))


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
    state = _State()
    walker = _Walker()
    ended = walker.block(tree.body, state)
    # The script ends where it falls off the end or calls sys.exit(); if every path
    # raises, there is no successful run, so the state as walked is kept.
    paths = walker.program_exits + ([] if ended else [state])
    if paths:
        state = _merge(paths)
    symbols, f = state.symbols, state.found
    found = _Extracted()
    if state.tainted_rendered:
        # exec()/eval() ran on a live execution path and could hijack builders or re-render dynamically.
        for attr in (
            "lens_model_list", "source_model_list", "kwargs_lens", "kwargs_source",
            "numPix", "deltaPix", "exposure_time", "background_rms",
            "psf_type", "psf_fwhm", "psf_pixel_size",
        ):
            setattr(found, attr, UNRESOLVED)
        return found

    rendered = f.get("rendered")
    image_model: Any = None
    if rendered == UNRESOLVED:
        found.kwargs_lens = found.kwargs_source = image_model = UNRESOLVED
    elif rendered is not None:
        # The arguments of the last image() call outrank same-named assignments.
        found.kwargs_lens, found.kwargs_source = rendered["kwargs_lens"], rendered["kwargs_source"]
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


def _numbers_match(expected: float, actual: Any) -> bool:
    if not isinstance(actual, (int, float)) or isinstance(actual, bool):
        return False
    return abs(float(actual) - float(expected)) <= _REL_TOL * max(1.0, abs(float(expected)))


def compare_code_to_params(code: str, params: LensParameterSet) -> CodeParamComparison:
    """Diff the script's lenstronomy inputs against the validated parameter set.

    Only the validated set's own fields are checked (extra keys the script adds
    are fine). ``passed`` requires every checked field to match — diverged,
    missing, and unresolved all block, so a script that computes values at
    runtime cannot silently pass.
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

    for label, expected_kwargs, actual_kwargs in (
        ("kwargs_lens", params.kwargs_lens, found.kwargs_lens),
        ("kwargs_source", params.kwargs_source, found.kwargs_source),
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

    data = params.kwargs_data
    record("numPix", data.numPix, found.numPix)
    record("deltaPix", data.deltaPix, found.deltaPix)
    if data.exposure_time is not None:
        record("exposure_time", data.exposure_time, found.exposure_time)
    if data.background_rms is not None:
        record("background_rms", data.background_rms, found.background_rms)
    psf = params.kwargs_psf
    for field, expected, actual in (("psf_type", psf.psf_type, found.psf_type),
                                    ("psf_fwhm", psf.fwhm, found.psf_fwhm),
                                    ("psf_pixel_size", psf.pixel_size, found.psf_pixel_size)):
        if expected is not None:
            record(field, expected, actual)

    messages: list[str] = []
    for d in diverged:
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
        messages.append(
            f"{f}: value is computed at runtime and cannot be verified — write the "
            "validated value as a literal."
        )

    return CodeParamComparison(
        passed=not (diverged or missing or unresolved),
        matched=sorted(matched),
        diverged=diverged,
        missing=sorted(missing),
        unresolved=sorted(unresolved),
        messages=messages,
    )
