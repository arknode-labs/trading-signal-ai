from __future__ import annotations

import ast
import builtins
import copy
import inspect
from collections.abc import Callable
from types import MappingProxyType, ModuleType
from typing import Final, Protocol, TypeAlias, TypeGuard

import pandas as pd

from src.strategies.base import StrategyBase

ConfigValue: TypeAlias = str | int | float | bool | None | list[str | int | float | bool | None]

SAFE_IMPORT_ROOTS: Final = frozenset({"math", "numpy", "pandas"})
NUMERIC_ROOTS: Final = frozenset({"numpy", "pandas"})
NUMERIC_SCALAR_CONSTANTS: Final = frozenset({"inf", "nan"})
STANDARD_MODULE_CAPABILITIES: Final = {
    "math": frozenset(
        {
            "acos",
            "acosh",
            "asin",
            "asinh",
            "atan",
            "atan2",
            "atanh",
            "ceil",
            "comb",
            "copysign",
            "cos",
            "cosh",
            "degrees",
            "dist",
            "erf",
            "erfc",
            "exp",
            "exp2",
            "expm1",
            "fabs",
            "factorial",
            "floor",
            "fmod",
            "frexp",
            "fsum",
            "gamma",
            "gcd",
            "hypot",
            "isclose",
            "isfinite",
            "isinf",
            "isnan",
            "lcm",
            "ldexp",
            "lgamma",
            "log",
            "log10",
            "log1p",
            "log2",
            "modf",
            "nextafter",
            "perm",
            "pow",
            "prod",
            "radians",
            "remainder",
            "sin",
            "sinh",
            "sqrt",
            "tan",
            "tanh",
            "trunc",
            "ulp",
        }
    )
}
STANDARD_MODULE_CONSTANTS: Final = {"math": frozenset({"e", "inf", "nan", "pi", "tau"})}
SAFE_BUILTINS: Final = frozenset(
    {
        "abs",
        "all",
        "any",
        "bool",
        "dict",
        "enumerate",
        "filter",
        "float",
        "int",
        "isinstance",
        "len",
        "list",
        "max",
        "min",
        "range",
        "reversed",
        "round",
        "set",
        "sorted",
        "str",
        "sum",
        "tuple",
        "zip",
    }
)
FORBIDDEN_NAMES: Final = frozenset(
    {"__builtins__", "__import__", "compile", "eval", "exec", "getattr", "globals", "input", "open", "setattr"}
)
NUMERIC_CAPABILITIES: Final = frozenset(
    {
        "DataFrame",
        "DatetimeIndex",
        "Index",
        "Series",
        "abs",
        "allclose",
        "arange",
        "argsort",
        "asarray",
        "clip",
        "concat",
        "cumsum",
        "cut",
        "diff",
        "dropna",
        "full",
        "isfinite",
        "isna",
        "isnan",
        "log",
        "log1p",
        "linalg.lstsq",
        "linalg.matrix_power",
        "max",
        "mean",
        "min",
        "polyfit",
        "reset_index",
        "sort_values",
        "sqrt",
        "std",
        "sum",
        "to_datetime",
        "zeros",
    }
)
RESULT_CAPABILITIES: Final = frozenset(
    {"abs", "clip", "diff", "dropna", "max", "mean", "min", "reset_index", "reshape", "sort_values", "std", "sum"}
)
FRAME_METHODS: Final = frozenset(
    {
        "assign",
        "astype",
        "copy",
        "diff",
        "dropna",
        "fillna",
        "get",
        "iterrows",
        "mean",
        "pct_change",
        "quantile",
        "rank",
        "reset_index",
        "rolling",
        "shift",
        "sort_index",
        "sort_values",
        "std",
        "sum",
        "to_numpy",
        "where",
    }
)
FRAME_PROPERTIES: Final = frozenset({"columns", "empty", "iloc", "index", "loc", "values"})
ARRAY_METHODS: Final = frozenset({"reshape"})
ARRAY_PROPERTIES: Final = frozenset({"shape"})


class SubmissionConfigError(Exception):
    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)


class StrategyPolicyError(SubmissionConfigError):
    """Raised when untrusted strategy source violates the sandbox policy."""


class LoadedStrategy(Protocol):
    def generate_signals(self, df: pd.DataFrame, ticker: str) -> pd.DataFrame: ...


class _StrategyFactory(Protocol):
    def __call__(self, params: dict[str, ConfigValue]) -> LoadedStrategy: ...


class PureStrategyPolicy:
    @classmethod
    def validate(cls, source: str) -> ast.Module:
        try:
            tree = ast.parse(source)
        except SyntaxError as error:
            raise StrategyPolicyError(f"strategy source is invalid Python: {error.msg}") from error
        _PolicyValidator(tree).validate()
        return tree


class _PolicyValidator:
    def __init__(self, tree: ast.Module) -> None:
        self.tree = tree
        self.parents = {id(child): node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        self.numeric_aliases: dict[int, dict[str, str]] = {}
        self.standard_module_aliases: dict[int, dict[str, str]] = {}
        self.tracked_values: dict[str, str] = {
            arg.arg: "frame" for arg in ast.walk(tree) if isinstance(arg, ast.arg) and arg.arg == "df"
        }
        self.function_returns: dict[str, str] = {}
        self.forwarded_parameters: dict[str, int] = {}
        self.function_parameters: dict[str, list[str]] = {}
        self.base_aliases: set[str] = {"StrategyBase"}

    def validate(self) -> None:
        self._validate_imports()
        self._discover_tracked_values()
        self._discover_base_aliases()
        self._validate_nodes()
        self._validate_contract()

    def _validate_imports(self) -> None:
        for node in ast.walk(self.tree):
            match node:
                case ast.Import(names=names):
                    for alias in names:
                        root = alias.name.split(".", maxsplit=1)[0]
                        if root not in SAFE_IMPORT_ROOTS or alias.name != root:
                            raise StrategyPolicyError(f"import {alias.name} is not allowed")
                        if root in NUMERIC_ROOTS:
                            scope = self._scope(node)
                            if not isinstance(scope, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                                raise StrategyPolicyError("numeric imports must appear at module or function scope")
                            self.numeric_aliases.setdefault(id(scope), {})[alias.asname or root] = root
                        else:
                            scope = self._scope(node)
                            if not isinstance(scope, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                                raise StrategyPolicyError(
                                    "standard-library imports must appear at module or function scope"
                                )
                            self.standard_module_aliases.setdefault(id(scope), {})[alias.asname or root] = root
                case ast.ImportFrom(
                    module="src.strategies.base", level=0, names=[ast.alias(name="StrategyBase", asname=None)]
                ):
                    if not isinstance(self.parents.get(id(node)), ast.Module):
                        raise StrategyPolicyError("imports must appear at the top level")
                case ast.ImportFrom(module="__future__", level=0, names=[ast.alias(name="annotations", asname=None)]):
                    if not isinstance(self.parents.get(id(node)), ast.Module):
                        raise StrategyPolicyError("imports must appear at the top level")
                case ast.ImportFrom(module=module, level=0) if module is not None:
                    root = module.split(".", maxsplit=1)[0]
                    if root not in SAFE_IMPORT_ROOTS or root in NUMERIC_ROOTS:
                        raise StrategyPolicyError(f"import from {module} is not allowed")
                    raise StrategyPolicyError(f"import from {module} is not allowed")
                case ast.ImportFrom():
                    raise StrategyPolicyError("relative imports are not allowed")

    def _validate_contract(self) -> None:
        imports_base = any(
            isinstance(node, ast.ImportFrom)
            and node.module == "src.strategies.base"
            and node.level == 0
            and len(node.names) == 1
            and node.names[0].name == "StrategyBase"
            and node.names[0].asname is None
            for node in self.tree.body
        )
        classes = [
            node
            for node in self.tree.body
            if isinstance(node, ast.ClassDef)
            and len(node.bases) == 1
            and isinstance(node.bases[0], ast.Name)
            and node.bases[0].id == "StrategyBase"
        ]
        if not imports_base:
            raise StrategyPolicyError("submission must import StrategyBase from src.strategies.base")
        if len(classes) != 1:
            raise StrategyPolicyError("submission must define exactly one StrategyBase subclass")

    def _validate_nodes(self) -> None:
        for node in ast.walk(self.tree):
            match node:
                case ast.Assign(value=value, targets=targets) if self._provenance(value) is not None and any(
                    isinstance(target, (ast.Attribute, ast.Subscript)) for target in targets
                ):
                    raise StrategyPolicyError(
                        "tracked dataframe and array values may not be stored on attributes or in containers"
                    )
                case ast.AnnAssign(value=value, target=target) if (
                    value is not None
                    and self._provenance(value) is not None
                    and isinstance(target, (ast.Attribute, ast.Subscript))
                ):
                    raise StrategyPolicyError(
                        "tracked dataframe and array values may not be stored on attributes or in containers"
                    )
                case ast.AugAssign(value=value) if self._provenance(value) is not None:
                    raise StrategyPolicyError("tracked dataframe and array values may not be mutated into containers")
                case ast.Match(subject=subject) if self._provenance(subject) is not None:
                    raise StrategyPolicyError("pattern matching on tracked dataframe and array values is not allowed")
                case ast.comprehension(iter=iterator) if self._provenance(iterator) is not None:
                    raise StrategyPolicyError("comprehensions over tracked dataframe and array values are not allowed")
                case ast.Name(id=name, ctx=(ast.Store() | ast.Del())) if self._module_for(node, name) is not None:
                    raise StrategyPolicyError(f"module binding {name} may not be rebound")
                case ast.arg(arg=name) if self._module_for(node, name) is not None:
                    raise StrategyPolicyError(f"module binding {name} may not be rebound")
                case ast.ExceptHandler(name=name) if name is not None and self._module_for(node, name) is not None:
                    raise StrategyPolicyError(f"module binding {name} may not be rebound")
                case ast.Name(id=name, ctx=ast.Load()) if self._module_for(node, name) is not None:
                    parent = self.parents.get(id(node))
                    if not isinstance(parent, ast.Attribute) or parent.value is not node:
                        raise StrategyPolicyError(
                            "numeric modules may only be used as the receiver of an immediate capability call"
                        )
                case ast.Name(id=name) if name in FORBIDDEN_NAMES:
                    raise StrategyPolicyError(f"name {name} is not allowed")
                case ast.Attribute(attr=attribute) if attribute.startswith("__"):
                    raise StrategyPolicyError("dunder attribute access is not allowed")
                case ast.Attribute(attr="mro"):
                    raise StrategyPolicyError(
                        "mro is not allowed: it is the one non-dunder route from a class to the objects behind it"
                    )
                case ast.Attribute() as attribute:
                    self._validate_attribute_target(attribute)
                    self._validate_numeric_attribute(attribute)
                    self._validate_standard_module_attribute(attribute)
                    self._validate_tracked_value_attribute(attribute)
                case ast.Call(func=ast.Name(id=name)) if name in FORBIDDEN_NAMES:
                    raise StrategyPolicyError(f"call to {name} is not allowed")
                case ast.Call() as call:
                    self._validate_time_direction(call)
                    self._validate_tracked_call(call)

    def _validate_time_direction(self, node: ast.Call) -> None:
        """Fast path in front of the worker's truncation-invariance check, not the check itself.

        One rule, deliberately: a negative integer literal as ``periods`` on ``shift``, called
        on a *tracked* dataframe or array. Both halves of that are narrowing.

        *Literal* because the policy cannot know a value it cannot see. ``shift(lag)``,
        ``shift(self.params["lag"])`` and ``shift(-lag)`` all fall through to the worker
        check, which judges the parameter's actual run-time value - 99 of the 415 readable
        recorded submissions use ``shift(<positive param>)``, and a fast path that refuses
        what the real check passes is the wrong shape.

        *Tracked receiver* because the name ``shift`` is not the sandbox's to reserve. A
        submission-local helper with its own ``shift`` method (``Offset().shift(-1)``) is
        ordinary Python that may well be causal, and refusing it on the method name alone
        rejects a rule the ground truth accepts, for the same reason.

        Everything else is left to the ground truth on purpose: a centred rolling window, a
        negative ``diff``/``pct_change``, a parameter that turns out negative at run time,
        and lookahead reached through ``iloc``, ``index``, ``values`` or a full-sample
        statistic used as a threshold are all caught by :mod:`src.sandbox.signal_causality`,
        which replays every accepted rule on truncated bars inside the worker. Extending this
        rule never closes that gap; do not describe this method as the lookahead guard.
        """
        if not isinstance(node.func, ast.Attribute) or node.func.attr != "shift":
            return
        if self._provenance(node.func.value) is None:
            return
        periods = node.args[0] if node.args else None
        for keyword in node.keywords:
            if keyword.arg == "periods":
                periods = keyword.value
        if periods is not None and _is_negative_int_literal(periods):
            raise StrategyPolicyError("shift periods must not be negative: it reads bars after the signal bar")

    def _validate_numeric_attribute(self, node: ast.Attribute) -> None:
        root = self._root_name(node.value)
        if root is None or self._module_for(root, root.id) not in NUMERIC_ROOTS:
            return
        parent = self.parents.get(id(node))
        if isinstance(parent, ast.Attribute) and parent.value is node:
            return
        capability = self._capability(node)
        if capability in NUMERIC_SCALAR_CONSTANTS:
            return
        if not isinstance(parent, ast.Call) or parent.func is not node:
            raise StrategyPolicyError("numeric modules and capabilities may only be immediately called")
        if capability is None:
            if node.attr not in RESULT_CAPABILITIES:
                raise StrategyPolicyError(f"numeric capability {node.attr} is not allowed")
            return
        if capability not in NUMERIC_CAPABILITIES:
            raise StrategyPolicyError(f"numeric capability {capability} is not allowed")

    def _validate_standard_module_attribute(self, node: ast.Attribute) -> None:
        root = self._root_name(node.value)
        module = self._module_for(root, root.id) if root is not None else None
        if module is None or module in NUMERIC_ROOTS:
            return
        parent = self.parents.get(id(node))
        if isinstance(parent, ast.Attribute) and parent.value is node:
            return
        capability = self._capability(node)
        if capability in STANDARD_MODULE_CONSTANTS[module]:
            return
        if not isinstance(parent, ast.Call) or parent.func is not node:
            raise StrategyPolicyError("standard-library module capabilities may only be immediately called")
        if capability not in STANDARD_MODULE_CAPABILITIES[module]:
            raise StrategyPolicyError(f"standard-library capability {module}.{capability} is not allowed")

    def _validate_attribute_target(self, node: ast.Attribute) -> None:
        """Refuse an attribute store or delete onto an imported module or ``StrategyBase``.

        Both are keyed on the *receiver*, not the attribute name, because the name being
        written is the submission's choice: any accepted name is a memo, and a refusal keyed
        on a name is one rename wide (``Base = StrategyBase`` walks past it). Reads are
        untouched - ``x = np.inf``, ``math.pi`` and every allowed capability call load as
        before; only ``Store`` and ``Del`` are refused.

        * **An imported module.** ``math``, ``numpy`` and ``pandas`` come from
          ``sys.modules`` and are process-wide by construction, so ``np.inf = memo`` is a
          memo that outlives the exec and answers every truncation replay - the audited
          ``close[T + 1] > close[T]`` cheat, caught by 0 of 239 cuts. The load seam cannot
          rebuild these the way it rebuilds ``params`` and ``StrategyBase``, so for this
          receiver the refusal is the closure rather than defence in depth (ADR 0004).
        * **The imported ``StrategyBase``.** Here the closure *is* the per-load throwaway
          subclass :func:`_load_base_module` hands each exec; this rule exists so a
          submission that tries the base class as a memo gets a clear load-time error
          instead of a silent reset.

        It deliberately polices no other receiver. An object a submission builds in its own
        namespace - ``CACHE.window = 20`` - is rebuilt by every exec and the truncation check
        passes such a rule, and a syntactic rule that refuses what the ground truth accepts
        is the wrong shape (ADR 0004; the same ground on which the non-literal shift rule was
        withdrawn).
        """
        if not isinstance(node.ctx, (ast.Store, ast.Del)):
            return
        root = self._root_name(node.value)
        if root is None:
            return
        module = self._module_for(root, root.id)
        if module is not None:
            raise StrategyPolicyError(
                f"attribute {node.attr} may not be assigned on {module}: the imported module is shared "
                "by every load, so anything written there outlives the run and answers its replays"
            )
        if root.id not in self.base_aliases:
            return
        raise StrategyPolicyError(
            f"attribute {node.attr} may not be assigned on StrategyBase: every load builds its own "
            "base class, so nothing written there survives to the next call"
        )

    def _validate_tracked_value_attribute(self, node: ast.Attribute) -> None:
        provenance = self._provenance(node.value)
        if provenance is None:
            return
        parent = self.parents.get(id(node))
        methods = FRAME_METHODS if provenance == "frame" else {"get"} if provenance == "row" else ARRAY_METHODS
        properties = (
            FRAME_PROPERTIES if provenance == "frame" else frozenset() if provenance == "row" else ARRAY_PROPERTIES
        )
        if node.attr in properties:
            return
        if node.attr not in methods:
            raise StrategyPolicyError(f"{provenance} capability {node.attr} is not allowed")
        if not isinstance(parent, ast.Call) or parent.func is not node:
            raise StrategyPolicyError(f"{provenance} capabilities may only be immediately called")

    def _validate_tracked_call(self, node: ast.Call) -> None:
        if not any(
            self._contains_tracked_value(argument)
            for argument in (*node.args, *(keyword.value for keyword in node.keywords))
        ):
            return
        root = self._root_name(node.func.value) if isinstance(node.func, ast.Attribute) else None
        module = self._module_for(root, root.id) if root is not None else None
        match node.func:
            case ast.Name(id=name) if name in SAFE_BUILTINS:
                return
            case ast.Attribute() as attribute if self._provenance(attribute.value) is not None:
                return
            case ast.Attribute() if module in NUMERIC_ROOTS:
                return
        raise StrategyPolicyError("tracked dataframe and array values may not cross an ambiguous call boundary")

    def _contains_tracked_value(self, node: ast.expr) -> bool:
        if self._provenance(node) is not None:
            return True
        match node:
            case ast.Starred(value=value):
                return self._contains_tracked_value(value)
            case ast.List(elts=elements) | ast.Tuple(elts=elements) | ast.Set(elts=elements):
                return any(self._contains_tracked_value(element) for element in elements)
            case ast.Dict(keys=_, values=values):
                return any(self._contains_tracked_value(value) for value in values)
            case _:
                return False

    def _discover_base_aliases(self) -> None:
        """Names bound to the imported ``StrategyBase``, directly or down an alias chain.

        ``_validate_contract`` pins the import to the bare name, so ``StrategyBase`` seeds the
        set and ``Base = StrategyBase`` extends it. Following the chain is what keeps the
        refusal below from being one rename wide, and an unpacking binding
        (``Base, other = StrategyBase, 1``) renames it just as well as a plain one.
        """
        changed = True
        while changed:
            changed = False
            for node in ast.walk(self.tree):
                match node:
                    case ast.Assign(value=ast.Name(id=source), targets=targets) if source in self.base_aliases:
                        aliased = targets
                    case ast.Assign(value=ast.Tuple(elts=values) | ast.List(elts=values), targets=targets):
                        aliased = [element for target in targets for element in self._unpacked_aliases(target, values)]
                    case ast.AnnAssign(value=ast.Name(id=source), target=target) if source in self.base_aliases:
                        aliased = [target]
                    case ast.NamedExpr(value=ast.Name(id=source), target=target) if source in self.base_aliases:
                        aliased = [target]
                    case _:
                        continue
                for name in (name for target in aliased for name in self._target_names(target)):
                    if name not in self.base_aliases:
                        self.base_aliases.add(name)
                        changed = True

    def _unpacked_aliases(self, target: ast.expr, values: list[ast.expr]) -> list[ast.expr]:
        """Targets of a tuple or list binding that receive the base class.

        Paired positionally, nesting included, when both sides are flat and the same length.
        A starred or mismatched binding cannot be paired at all, so every target is treated as
        the alias whenever any value is one: this rule refuses writes, so over-reaching costs a
        submission an object it cannot usefully write to anyway, while under-reaching is the
        rename the refusal is supposed to follow.
        """
        if not isinstance(target, (ast.Tuple, ast.List)):
            return []
        elements = target.elts
        starred = any(isinstance(node, ast.Starred) for node in (*elements, *values))
        if starred or len(elements) != len(values):
            aliases = any(isinstance(value, ast.Name) and value.id in self.base_aliases for value in values)
            return list(elements) if aliases else []
        aliased: list[ast.expr] = []
        for element, value in zip(elements, values, strict=True):
            match value:
                case ast.Name(id=source) if source in self.base_aliases:
                    aliased.append(element)
                case ast.Tuple(elts=nested) | ast.List(elts=nested):
                    aliased.extend(self._unpacked_aliases(element, nested))
                case _:
                    continue
        return aliased

    def _discover_tracked_values(self) -> None:
        for _ in range(len(list(ast.walk(self.tree))) + 1):
            changed = False
            for node in ast.walk(self.tree):
                if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
                    value = self._provenance(node.value) if node.value is not None else None
                    if value is not None:
                        changed |= self._track_targets(
                            node.targets if isinstance(node, ast.Assign) else (node.target,), value
                        )
                elif isinstance(node, (ast.For, ast.AsyncFor)) and self._is_iterrows(node.iter):
                    if isinstance(node.target, (ast.Tuple, ast.List)) and len(node.target.elts) == 2:
                        row_target = node.target.elts[1]
                        for name in self._target_names(row_target):
                            if self.tracked_values.get(name) != "row":
                                self.tracked_values[name] = "row"
                                changed = True
                elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
                    value = self._provenance(node.iter)
                    if value is not None:
                        changed |= self._track_targets((node.target,), value)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    parameters = [*node.args.posonlyargs, *node.args.args]
                    self.function_parameters[node.name] = [parameter.arg for parameter in parameters]
                    for parameter, default in zip(
                        parameters[-len(node.args.defaults) :] if node.args.defaults else [],
                        node.args.defaults,
                        strict=True,
                    ):
                        value = self._provenance(default)
                        if value is not None and self.tracked_values.get(parameter.arg) != value:
                            self.tracked_values[parameter.arg] = value
                            changed = True
                    returns = [
                        return_node.value
                        for return_node in ast.walk(node)
                        if isinstance(return_node, ast.Return) and return_node.value is not None
                    ]
                    provenances = {
                        value for return_value in returns if (value := self._provenance(return_value)) is not None
                    }
                    if len(provenances) == 1 and self.function_returns.get(node.name) != next(iter(provenances)):
                        self.function_returns[node.name] = next(iter(provenances))
                        changed = True
                    if len(returns) == 1 and isinstance(returns[0], ast.Name):
                        for index, parameter in enumerate(parameters):
                            if returns[0].id == parameter.arg and self.forwarded_parameters.get(node.name) != index:
                                self.forwarded_parameters[node.name] = index
                                changed = True
                elif isinstance(node, ast.Call):
                    name = self._called_function_name(node.func)
                    parameters = self.function_parameters.get(name, []) if name is not None else []
                    for parameter, argument in zip(parameters, node.args, strict=False):
                        value = self._provenance(argument)
                        if value is not None and self.tracked_values.get(parameter) != value:
                            self.tracked_values[parameter] = value
                            changed = True
            if not changed:
                return

    def _track_targets(self, targets: tuple[ast.expr, ...] | list[ast.expr], provenance: str) -> bool:
        changed = False
        for target in targets:
            for name in self._target_names(target):
                if self.tracked_values.get(name) != provenance:
                    self.tracked_values[name] = provenance
                    changed = True
        return changed

    def _target_names(self, target: ast.expr) -> list[str]:
        match target:
            case ast.Name(id=name):
                return [name]
            case ast.Starred(value=value):
                return self._target_names(value)
            case ast.Tuple(elts=elements) | ast.List(elts=elements):
                return [name for element in elements for name in self._target_names(element)]
            case _:
                return []

    def _called_function_name(self, node: ast.expr) -> str | None:
        match node:
            case ast.Name(id=name):
                return name
            case ast.Attribute(value=ast.Name(id="self"), attr=name):
                return name
            case _:
                return None

    def _is_iterrows(self, node: ast.expr) -> bool:
        return isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "iterrows"

    def _provenance(self, node: ast.expr) -> str | None:
        match node:
            case ast.Name(id=name):
                return self.tracked_values.get(name)
            case ast.Attribute(value=value, attr="values"):
                return "array" if self._provenance(value) is not None else None
            case ast.Attribute(value=value, attr=("index" | "columns")):
                return "index" if self._provenance(value) is not None else None
            case ast.Attribute(value=value):
                return self._provenance(value)
            case ast.Subscript(value=ast.Attribute(attr=("index" | "columns"))):
                return None
            case ast.Subscript(value=value):
                provenance = self._provenance(value)
                return None if provenance in {"array", "index", "row"} else provenance
            case ast.BinOp(left=left, right=right):
                return self._provenance(left) or self._provenance(right)
            case ast.UnaryOp(operand=operand):
                return self._provenance(operand)
            case ast.IfExp(body=body, orelse=orelse):
                return self._provenance(body) or self._provenance(orelse)
            case ast.List(elts=elements) | ast.Tuple(elts=elements) | ast.Set(elts=elements):
                return self._first_provenance(elements)
            case ast.Dict(keys=_, values=values):
                return self._first_provenance(values)
            case ast.Call(func=ast.Attribute() as function, args=arguments):
                root = self._root_name(function.value)
                module = self._module_for(root, root.id) if root is not None else None
                if module == "numpy":
                    capability = self._capability(function)
                    return "array" if capability == "asarray" else self._first_provenance(arguments) or "array"
                if module == "pandas":
                    return "frame"
                receiver = self._provenance(function.value)
                if receiver is not None:
                    if receiver == "row":
                        return None
                    return "array" if function.attr == "to_numpy" else receiver
                if (
                    function.attr in self.function_returns
                    and isinstance(function.value, ast.Name)
                    and function.value.id == "self"
                ):
                    return self.function_returns[function.attr]
                if (
                    function.attr in self.forwarded_parameters
                    and isinstance(function.value, ast.Name)
                    and function.value.id == "self"
                ):
                    index = self.forwarded_parameters[function.attr]
                    return self._provenance(arguments[index]) if len(arguments) > index else None
                return None
            case ast.Call(func=ast.Name(id=name), args=arguments):
                if name in self.function_returns:
                    return self.function_returns[name]
                if name in self.forwarded_parameters:
                    index = self.forwarded_parameters[name]
                    return self._provenance(arguments[index]) if len(arguments) > index else None
                return None
            case _:
                return None

    def _first_provenance(self, values: list[ast.expr]) -> str | None:
        for value in values:
            provenance = self._provenance(value)
            if provenance is not None:
                return provenance
        return None

    def _root_name(self, node: ast.expr) -> ast.Name | None:
        match node:
            case ast.Name() as name:
                return name
            case ast.Attribute(value=value):
                return self._root_name(value)
            case ast.Call(func=func):
                return self._root_name(func)
            case _:
                return None

    def _scope(self, node: ast.AST) -> ast.AST:
        current: ast.AST | None = node
        while current is not None:
            if isinstance(current, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                return current
            current = self.parents.get(id(current))
        return self.tree

    def _is_numeric_alias(self, node: ast.AST, name: str) -> bool:
        return self._module_for(node, name) in NUMERIC_ROOTS

    def _module_for(self, node: ast.AST, name: str) -> str | None:
        current: ast.AST | None = self._scope(node)
        while current is not None:
            numeric_module = self.numeric_aliases.get(id(current), {}).get(name)
            if numeric_module is not None:
                return numeric_module
            module = self.standard_module_aliases.get(id(current), {}).get(name)
            if module is not None:
                return module
            parent = self.parents.get(id(current))
            current = self._scope(parent) if parent is not None else None
            if (
                current is self.tree
                and name not in self.numeric_aliases.get(id(current), {})
                and name not in self.standard_module_aliases.get(id(current), {})
            ):
                return None
        return None

    def _capability(self, node: ast.Attribute) -> str | None:
        parts: list[str] = [node.attr]
        value = node.value
        while isinstance(value, ast.Attribute):
            parts.append(value.attr)
            value = value.value
        return ".".join(reversed(parts)) if isinstance(value, ast.Name) else None


def _is_negative_int_literal(node: ast.expr) -> bool:
    match node:
        case ast.UnaryOp(op=ast.USub(), operand=ast.Constant(value=value)):
            return type(value) is int and value > 0
        case ast.Constant(value=value):
            return type(value) is int and value < 0
        case _:
            return False


def validate_strategy_source(source: str) -> ast.Module:
    return PureStrategyPolicy.validate(source)


def _load_base_module() -> ModuleType:
    """A ``src.strategies.base`` shim whose ``StrategyBase`` belongs to this load alone.

    The real class is process-wide, so ``StrategyBase.memo = ...`` from a submission would
    outlive the module exec that the truncation replays depend on and answer every replay -
    the same state channel the shared params dict was. Each load imports a throwaway
    subclass instead, so such a write dies with the load, while ``issubclass(submitted,
    StrategyBase)`` still holds and the class scan below still sees exactly one submission
    class (the shim's ``__module__`` is not ``sandbox_submission``).
    """
    module = ModuleType(StrategyBase.__module__)
    module.StrategyBase = type("StrategyBase", (StrategyBase,), {"__module__": StrategyBase.__module__})
    return module


def _safe_importer(base_module: ModuleType) -> Callable[..., object]:
    def importer(
        name: str,
        globals: dict[str, object] | None = None,
        locals: dict[str, object] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> object:
        if name == StrategyBase.__module__ and level == 0 and fromlist == ("StrategyBase",):
            return base_module
        if name == "__future__" and level == 0 and fromlist == ("annotations",):
            return builtins.__import__(name, globals, locals, fromlist, level)
        root = name.split(".", maxsplit=1)[0]
        if level != 0 or root not in SAFE_IMPORT_ROOTS:
            raise StrategyPolicyError(f"import {root} is not allowed")
        return builtins.__import__(name, globals, locals, fromlist, level)

    return importer


def _restricted_builtins(base_module: ModuleType) -> MappingProxyType[str, object]:
    namespace = {name: getattr(builtins, name) for name in SAFE_BUILTINS}
    namespace["__build_class__"] = builtins.__build_class__
    namespace["__import__"] = _safe_importer(base_module)
    return MappingProxyType(namespace)


def _is_submitted_strategy(value: object) -> TypeGuard[_StrategyFactory]:
    return (
        inspect.isclass(value)
        and value.__module__ == "sandbox_submission"
        and value is not StrategyBase
        and issubclass(value, StrategyBase)
    )


def load_strategy(source: str, params: dict[str, ConfigValue]) -> LoadedStrategy:
    """Validate then instantiate the sole StrategyBase subclass from submitted source."""
    PureStrategyPolicy.validate(source)
    return _instantiate(source, params)


def _instantiate(source: str, params: dict[str, ConfigValue]) -> LoadedStrategy:
    """Exec validated source in a namespace that shares nothing with any other load.

    The freshness the truncation replays depend on lives here rather than in the policy: the
    module namespace, the class object, the ``StrategyBase`` the submission imports and the
    ``params`` dict are all built for this call. Each was, in turn, a shared object a
    memoising cheat used to answer every replay from state instead of from bars, so this is
    load-bearing and not hygiene. Split out from :func:`load_strategy` so the causality
    tests can exercise the seam with the policy out of the way, which is how they prove the
    seam - not a syntactic refusal an alias walks past - is what holds.
    """
    namespace: dict[str, object] = {
        "__name__": "sandbox_submission",
        "__builtins__": _restricted_builtins(_load_base_module()),
    }
    exec(source, namespace)  # noqa: S102
    classes = [value for value in namespace.values() if _is_submitted_strategy(value)]
    if len(classes) != 1:
        raise StrategyPolicyError("submission must define exactly one StrategyBase subclass")
    try:
        # A private deep copy: StrategyBase keeps the dict it is handed, so a shared caller
        # object would be state that survives a fresh module exec - the params-dict memo
        # that defeated the causality replays. Every load gets its own params, lists included.
        return classes[0](copy.deepcopy(params))
    except TypeError as error:
        raise StrategyPolicyError("StrategyBase subclass must be constructible with params") from error
