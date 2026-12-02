"""Campaign specification: dataclasses and strict YAML loading."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from tensorcrucible.precision import FORMATS, get_format
from tensorcrucible.status import SupportStatus

SCHEMA_VERSION = 1

OPERATIONS = ("linear_solve",)
FAMILIES = ("positive_definite", "bounded_vector")
SPECTRUM_KINDS = ("geometric", "linear", "explicit")
DISTRIBUTIONS = ("uniform",)
BACKENDS = ("numpy", "scipy", "pytorch")
DEVICES = ("cpu", "cuda")
DETERMINISTIC_POLICIES = ("record_only", "record_and_repeat")
NORMS = ("inf",)
SCREENING_REFERENCES = ("float64",)
CONFIRMATION_METHODS = ("adaptive_precision",)
SEARCH_METHODS = ("random", "structured_population")

OPERATION_INPUTS = {"linear_solve": ("matrix", "rhs")}
OPERATION_METRICS = {"linear_solve": ("normwise_backward_error", "forward_error")}

_DOTTED_PATH = re.compile(r"^[A-Za-z_]\w*(\.[A-Za-z_]\w*)+$")


class SpecificationError(ValueError):
    status = SupportStatus.INVALID_SPECIFICATION

    def __init__(self, path: str, message: str) -> None:
        self.path = path
        self.message = message
        super().__init__(f"{path}: {message}")


# Dataclasses


@dataclass(frozen=True)
class Spectrum:
    kind: str
    minimum: float | None = None
    maximum: float | None = None
    values: tuple[float, ...] | None = None

    @property
    def smallest(self) -> float:
        return min(self.values) if self.values is not None else self.minimum

    @property
    def largest(self) -> float:
        return max(self.values) if self.values is not None else self.maximum


@dataclass(frozen=True)
class Interval:
    """Closed interval. None means unbounded on that side."""

    minimum: float | None
    maximum: float | None


@dataclass(frozen=True)
class PositiveDefiniteSpec:
    size: int
    spectrum: Spectrum
    condition_2: Interval | None = None
    family: str = field(default="positive_definite", init=False)


@dataclass(frozen=True)
class BoundedVectorSpec:
    length: int
    minimum: float
    maximum: float
    distribution: str = "uniform"
    family: str = field(default="bounded_vector", init=False)


InputSpec = PositiveDefiniteSpec | BoundedVectorSpec


@dataclass(frozen=True)
class ExecutionSpec:
    backend: str
    input_dtype: str
    device: str = "cpu"
    implementation: str | None = None
    threads: int | None = None
    deterministic_policy: str = "record_and_repeat"


@dataclass(frozen=True)
class ConfirmationSpec:
    method: str = "adaptive_precision"
    initial_decimal_digits: int = 80
    maximum_decimal_digits: int = 320
    stability_tolerance: float = 2.0**-60


@dataclass(frozen=True)
class AccuracySpec:
    metric: str
    norm: str = "inf"
    screening_reference: str = "float64"
    confirmation: ConfirmationSpec = ConfirmationSpec()
    threshold_factor: float | None = None


@dataclass(frozen=True)
class BudgetSpec:
    wall_seconds: float | None = None
    evaluations: int | None = None


@dataclass(frozen=True)
class SearchSpec:
    seed: int
    budget: BudgetSpec
    method: str = "random"
    maximum_cases: int = 20


@dataclass(frozen=True)
class Specification:
    operation: str
    inputs: dict[str, InputSpec]
    execution: ExecutionSpec
    accuracy: AccuracySpec
    search: SearchSpec
    output_directory: str | None = None
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "operation": self.operation,
            "inputs": {name: _input_to_dict(spec) for name, spec in self.inputs.items()},
            "execution": {
                "backend": self.execution.backend,
                "device": self.execution.device,
                "input_dtype": self.execution.input_dtype,
                "implementation": self.execution.implementation,
                "threads": self.execution.threads,
                "deterministic_policy": self.execution.deterministic_policy,
            },
            "accuracy": {
                "metric": self.accuracy.metric,
                "norm": self.accuracy.norm,
                "screening_reference": self.accuracy.screening_reference,
                "threshold_factor": self.accuracy.threshold_factor,
                "confirmation": {
                    "method": self.accuracy.confirmation.method,
                    "initial_decimal_digits": self.accuracy.confirmation.initial_decimal_digits,
                    "maximum_decimal_digits": self.accuracy.confirmation.maximum_decimal_digits,
                    "stability_tolerance": self.accuracy.confirmation.stability_tolerance,
                },
            },
            "search": {
                "method": self.search.method,
                "seed": self.search.seed,
                "budget": {
                    "wall_seconds": self.search.budget.wall_seconds,
                    "evaluations": self.search.budget.evaluations,
                },
                "archive": {"maximum_cases": self.search.maximum_cases},
            },
            "output": {"directory": self.output_directory},
        }

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False)


def _input_to_dict(spec: InputSpec) -> dict[str, Any]:
    if isinstance(spec, PositiveDefiniteSpec):
        s = spec.spectrum
        spectrum: dict[str, Any] = {"type": s.kind}
        if s.values is not None:
            spectrum["values"] = list(s.values)
        else:
            spectrum["minimum"] = s.minimum
            spectrum["maximum"] = s.maximum
        out: dict[str, Any] = {
            "family": spec.family,
            "shape": [spec.size, spec.size],
            "spectrum": spectrum,
        }
        constraints: dict[str, Any] = {"positive_definite": True}
        if spec.condition_2 is not None:
            constraints["condition_2"] = {
                "minimum": spec.condition_2.minimum,
                "maximum": spec.condition_2.maximum,
            }
        out["realized_constraints"] = constraints
        return out
    return {
        "family": spec.family,
        "length": spec.length,
        "minimum": spec.minimum,
        "maximum": spec.maximum,
        "distribution": spec.distribution,
    }


# Strict reader

_MISSING: Any = object()  # no default: key is required
_ABSENT: Any = object()  # key absent or null


class _Reader:
    def __init__(self, data: Any, path: str) -> None:
        where = path or "<root>"
        if not isinstance(data, dict):
            raise SpecificationError(where, "expected a mapping")
        for key in data:
            if not isinstance(key, str):
                raise SpecificationError(where, f"keys must be strings, got {key!r}")
        self.data = data
        self.path = path
        self.used: set[str] = set()

    def child(self, key: str) -> str:
        return f"{self.path}.{key}" if self.path else key

    def raw(self, key: str, default: Any = _MISSING) -> Any:
        """Value, or _ABSENT if missing or null and a default exists."""
        self.used.add(key)
        if self.data.get(key) is None:
            if default is _MISSING:
                raise SpecificationError(self.child(key), "required")
            return _ABSENT
        return self.data[key]

    def mapping(self, key: str, default: Any = _MISSING) -> _Reader:
        value = self.raw(key, default)
        return _Reader({} if value is _ABSENT else value, self.child(key))

    def string(self, key: str, choices: tuple[str, ...] | None = None, default: Any = _MISSING):
        value = self.raw(key, default)
        if value is _ABSENT:
            return default
        if not isinstance(value, str):
            raise SpecificationError(self.child(key), f"expected a string, got {value!r}")
        if choices is not None and value not in choices:
            raise SpecificationError(self.child(key), f"{value!r} not one of {list(choices)}")
        return value

    def number(self, key: str, default: Any = _MISSING):
        value = self.raw(key, default)
        if value is _ABSENT:
            return default
        return _as_number(value, self.child(key))

    def integer(self, key: str, default: Any = _MISSING, minimum: int | None = None):
        value = self.raw(key, default)
        if value is _ABSENT:
            return default
        if isinstance(value, bool) or not isinstance(value, int):
            raise SpecificationError(self.child(key), f"expected an integer, got {value!r}")
        if minimum is not None and value < minimum:
            raise SpecificationError(self.child(key), f"must be at least {minimum}")
        return value

    def boolean(self, key: str, default: Any = _MISSING):
        value = self.raw(key, default)
        if value is _ABSENT:
            return default
        if not isinstance(value, bool):
            raise SpecificationError(self.child(key), f"expected true or false, got {value!r}")
        return value

    def done(self) -> None:
        unknown = [k for k in self.data if k not in self.used]
        if unknown:
            names = ", ".join(sorted(map(str, unknown)))
            raise SpecificationError(self.path or "<root>", f"unknown keys: {names}")


def _as_number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        hint = ""
        if isinstance(value, str):
            try:
                float(value)
                hint = "; YAML reads exponents without a decimal point as strings, write 1.0e-6"
            except ValueError:
                pass
        raise SpecificationError(path, f"expected a number, got {value!r}{hint}")
    number = float(value)
    if not math.isfinite(number):
        raise SpecificationError(path, "must be finite")
    return number


# Parsing


def _parse_spectrum(r: _Reader, size: int) -> Spectrum:
    kind = r.string("type", SPECTRUM_KINDS)
    if kind == "explicit":
        raw = r.raw("values")
        if not isinstance(raw, list):
            raise SpecificationError(r.child("values"), "expected a list")
        values = tuple(_as_number(v, f"{r.child('values')}[{i}]") for i, v in enumerate(raw))
        if len(values) != size:
            raise SpecificationError(
                r.child("values"), f"expected {size} values, got {len(values)}"
            )
        if min(values) <= 0:
            raise SpecificationError(r.child("values"), "eigenvalues must be positive")
        r.done()
        return Spectrum(kind, values=values)
    minimum = r.number("minimum")
    maximum = r.number("maximum")
    if minimum <= 0:
        raise SpecificationError(r.child("minimum"), "eigenvalues must be positive")
    if maximum < minimum:
        raise SpecificationError(r.child("maximum"), "must be at least minimum")
    if size == 1 and maximum != minimum:
        raise SpecificationError(r.path, "size 1 requires minimum == maximum")
    r.done()
    return Spectrum(kind, minimum=minimum, maximum=maximum)


def _parse_interval(r: _Reader, lower_bound: float) -> Interval:
    minimum = r.number("minimum", None)
    maximum = r.number("maximum", None)
    r.done()
    if minimum is None and maximum is None:
        raise SpecificationError(r.path, "needs minimum or maximum")
    if minimum is not None and minimum < lower_bound:
        raise SpecificationError(r.child("minimum"), f"must be at least {lower_bound}")
    if minimum is not None and maximum is not None and maximum < minimum:
        raise SpecificationError(r.child("maximum"), "must be at least minimum")
    return Interval(minimum, maximum)


def _parse_input(r: _Reader) -> InputSpec:
    family = r.string("family", FAMILIES)
    if family == "positive_definite":
        shape = r.raw("shape")
        ok = (
            isinstance(shape, list)
            and len(shape) == 2
            and all(isinstance(d, int) and not isinstance(d, bool) for d in shape)
        )
        if not ok:
            raise SpecificationError(r.child("shape"), f"expected [n, n], got {shape!r}")
        if shape[0] != shape[1]:
            raise SpecificationError(r.child("shape"), "must be square")
        if shape[0] < 1:
            raise SpecificationError(r.child("shape"), "must be positive")
        size = shape[0]
        spectrum = _parse_spectrum(r.mapping("spectrum"), size)
        constraints = r.mapping("realized_constraints", default={})
        if not constraints.boolean("positive_definite", default=True):
            raise SpecificationError(
                constraints.child("positive_definite"),
                "positive_definite family requires true",
            )
        condition = None
        if constraints.raw("condition_2", None) is not _ABSENT:
            condition = _parse_interval(constraints.mapping("condition_2"), 1.0)
        constraints.done()
        r.done()
        return PositiveDefiniteSpec(size, spectrum, condition)

    length = r.integer("length", minimum=1)
    minimum = r.number("minimum")
    maximum = r.number("maximum")
    if maximum < minimum:
        raise SpecificationError(r.child("maximum"), "must be at least minimum")
    distribution = r.string("distribution", DISTRIBUTIONS, default="uniform")
    r.done()
    return BoundedVectorSpec(length, minimum, maximum, distribution)


def _check_operation_inputs(operation: str, inputs: dict[str, InputSpec]) -> None:
    expected = OPERATION_INPUTS[operation]
    if set(inputs) != set(expected):
        raise SpecificationError("inputs", f"{operation} needs exactly {list(expected)}")
    if operation == "linear_solve":
        matrix, rhs = inputs["matrix"], inputs["rhs"]
        if not isinstance(matrix, PositiveDefiniteSpec):
            raise SpecificationError("inputs.matrix", "must be a square matrix family")
        if not isinstance(rhs, BoundedVectorSpec):
            raise SpecificationError("inputs.rhs", "must be a vector family")
        if rhs.length != matrix.size:
            raise SpecificationError(
                "inputs.rhs.length", f"must equal matrix size {matrix.size}, got {rhs.length}"
            )


def _check_representable(inputs: dict[str, InputSpec], dtype: str) -> None:
    limit = get_format(dtype).max_finite
    for name, spec in inputs.items():
        if isinstance(spec, PositiveDefiniteSpec):
            if spec.spectrum.largest > limit:
                raise SpecificationError(
                    f"inputs.{name}.spectrum", f"largest eigenvalue exceeds {dtype} maximum"
                )
        elif max(abs(spec.minimum), abs(spec.maximum)) > limit:
            raise SpecificationError(f"inputs.{name}", f"bounds exceed {dtype} maximum")


def from_dict(data: Any) -> Specification:
    root = _Reader(data, "")
    version = root.integer("schema_version")
    if version != SCHEMA_VERSION:
        raise SpecificationError("schema_version", f"unsupported version {version}")
    operation = root.string("operation", OPERATIONS)

    inputs_reader = root.mapping("inputs")
    inputs = {name: _parse_input(inputs_reader.mapping(name)) for name in inputs_reader.data}
    _check_operation_inputs(operation, inputs)

    ex = root.mapping("execution")
    execution = ExecutionSpec(
        backend=ex.string("backend", BACKENDS),
        input_dtype=ex.string("input_dtype", tuple(FORMATS)),
        device=ex.string("device", DEVICES, default="cpu"),
        implementation=ex.string("implementation", default=None),
        threads=ex.integer("threads", default=None, minimum=1),
        deterministic_policy=ex.string(
            "deterministic_policy", DETERMINISTIC_POLICIES, default="record_and_repeat"
        ),
    )
    ex.done()
    if execution.implementation is not None and not _DOTTED_PATH.match(execution.implementation):
        raise SpecificationError("execution.implementation", "expected a dotted import path")
    _check_representable(inputs, execution.input_dtype)

    ac = root.mapping("accuracy")
    metric = ac.string("metric", OPERATION_METRICS[operation])
    norm = ac.string("norm", NORMS, default="inf")
    screening = ac.string("screening_reference", SCREENING_REFERENCES, default="float64")
    factor = ac.number("threshold_factor", None)
    if factor is not None and factor <= 0:
        raise SpecificationError("accuracy.threshold_factor", "must be positive")
    co = ac.mapping("confirmation", default={})
    confirmation = ConfirmationSpec(
        method=co.string("method", CONFIRMATION_METHODS, default="adaptive_precision"),
        initial_decimal_digits=co.integer("initial_decimal_digits", default=80, minimum=17),
        maximum_decimal_digits=co.integer("maximum_decimal_digits", default=320, minimum=17),
        stability_tolerance=co.number("stability_tolerance", 2.0**-60),
    )
    co.done()
    ac.done()
    if confirmation.maximum_decimal_digits < confirmation.initial_decimal_digits:
        raise SpecificationError(
            "accuracy.confirmation.maximum_decimal_digits", "must be at least initial"
        )
    if not 0 < confirmation.stability_tolerance < 1:
        raise SpecificationError("accuracy.confirmation.stability_tolerance", "must be in (0, 1)")
    accuracy = AccuracySpec(metric, norm, screening, confirmation, factor)

    se = root.mapping("search")
    method = se.string("method", SEARCH_METHODS, default="random")
    seed = se.integer("seed", minimum=0)
    bu = se.mapping("budget")
    wall = bu.number("wall_seconds", None)
    evaluations = bu.integer("evaluations", default=None, minimum=1)
    bu.done()
    if wall is None and evaluations is None:
        raise SpecificationError("search.budget", "needs wall_seconds or evaluations")
    if wall is not None and wall <= 0:
        raise SpecificationError("search.budget.wall_seconds", "must be positive")
    ar = se.mapping("archive", default={})
    maximum_cases = ar.integer("maximum_cases", default=20, minimum=1)
    ar.done()
    se.done()
    search = SearchSpec(seed, BudgetSpec(wall, evaluations), method, maximum_cases)

    out = root.mapping("output", default={})
    directory = out.string("directory", default=None)
    out.done()
    root.done()

    return Specification(operation, inputs, execution, accuracy, search, directory, version)


# YAML


class _StrictLoader(yaml.SafeLoader):
    pass


def _construct_mapping(loader: _StrictLoader, node: yaml.MappingNode) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=True)
        line = f"line {key_node.start_mark.line + 1}"
        try:
            duplicate = key in mapping
        except TypeError:
            raise SpecificationError(line, f"unhashable key {key!r}") from None
        if duplicate:
            raise SpecificationError(line, f"duplicate key {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=True)
    return mapping


_StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)


def parse_specification(text: str) -> Specification:
    try:
        data = yaml.load(text, Loader=_StrictLoader)  # SafeLoader subclass
    except yaml.YAMLError as error:
        raise SpecificationError("<yaml>", str(error)) from None
    return from_dict(data)


def load_specification(path: str | Path) -> Specification:
    return parse_specification(Path(path).read_text(encoding="utf-8"))
