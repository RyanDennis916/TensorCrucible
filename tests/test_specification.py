import copy
from pathlib import Path

import pytest
import yaml

from tensorcrucible.specification import (
    BoundedVectorSpec,
    Interval,
    PositiveDefiniteSpec,
    SpecificationError,
    Spectrum,
    from_dict,
    load_specification,
    parse_specification,
)
from tensorcrucible.status import SupportStatus

EXAMPLE = Path(__file__).parent.parent / "examples" / "solve_spd_float32.yaml"
BASE = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
DELETE = object()


def mutated(changes):
    """Copy of BASE with dotted-path changes applied. DELETE removes the key."""
    data = copy.deepcopy(BASE)
    for path, value in changes.items():
        *parents, last = path.split(".")
        node = data
        for key in parents:
            node = node.setdefault(key, {})
        if value is DELETE:
            node.pop(last, None)
        else:
            node[last] = value
    return data


def fails_at(changes, path, fragment=""):
    with pytest.raises(SpecificationError) as info:
        from_dict(mutated(changes))
    assert info.value.path == path, info.value
    assert fragment in info.value.message, info.value
    return info.value


# Valid input


def test_example_parses():
    spec = load_specification(EXAMPLE)
    assert spec.operation == "linear_solve"
    assert spec.inputs["matrix"] == PositiveDefiniteSpec(
        64, Spectrum("geometric", 1.0, 100.0), Interval(30.0, 120.0)
    )
    assert spec.inputs["rhs"] == BoundedVectorSpec(64, -1.0, 1.0)
    assert spec.execution.backend == "numpy"
    assert spec.execution.input_dtype == "float32"
    assert spec.accuracy.metric == "normwise_backward_error"
    assert spec.accuracy.confirmation.initial_decimal_digits == 80
    assert spec.search.seed == 11
    assert spec.search.budget.wall_seconds == 600.0
    assert spec.search.budget.evaluations is None
    assert spec.output_directory == "cases/solve_campaign"


def test_defaults():
    data = mutated(
        {
            "execution.device": DELETE,
            "execution.deterministic_policy": DELETE,
            "accuracy.confirmation": DELETE,
            "accuracy.screening_reference": DELETE,
            "search.method": DELETE,
            "search.archive": DELETE,
            "output": DELETE,
            "inputs.matrix.realized_constraints": DELETE,
        }
    )
    spec = from_dict(data)
    assert spec.execution.device == "cpu"
    assert spec.execution.deterministic_policy == "record_and_repeat"
    assert spec.execution.implementation is None
    assert spec.execution.threads is None
    assert spec.accuracy.norm == "inf"
    assert spec.accuracy.screening_reference == "float64"
    assert spec.accuracy.threshold_factor is None
    assert spec.accuracy.confirmation.maximum_decimal_digits == 320
    assert spec.accuracy.confirmation.stability_tolerance == 2.0**-60
    assert spec.search.method == "random"
    assert spec.search.maximum_cases == 20
    assert spec.output_directory is None
    assert spec.inputs["matrix"].condition_2 is None


def test_null_means_default():
    spec = from_dict(mutated({"execution.device": None, "search.archive": None}))
    assert spec.execution.device == "cpu"
    assert spec.search.maximum_cases == 20


def test_explicit_value_equal_to_default_still_checked():
    fails_at(
        {"accuracy.confirmation.initial_decimal_digits": 16},
        "accuracy.confirmation.initial_decimal_digits",
    )
    spec = from_dict(mutated({"accuracy.confirmation.initial_decimal_digits": 80}))
    assert spec.accuracy.confirmation.initial_decimal_digits == 80


@pytest.mark.parametrize(
    "changes",
    [
        {"inputs.matrix.spectrum": {"type": "linear", "minimum": 1.0, "maximum": 10.0}},
        {"inputs.matrix.spectrum": {"type": "explicit", "values": [1.0] * 63 + [50.0]}},
        {"inputs.matrix.realized_constraints.condition_2": {"maximum": 150.0}},
        {"inputs.matrix.realized_constraints.condition_2": {"minimum": 1.0}},
        {"execution.implementation": "scipy.linalg.solve", "execution.threads": 1},
        {"accuracy.metric": "forward_error", "accuracy.threshold_factor": 10},
        {"search.budget": {"evaluations": 1000}},
        {"search.budget": {"wall_seconds": 0.5, "evaluations": 10}},
        {"execution.deterministic_policy": "record_only"},
    ],
)
def test_other_valid_variants(changes):
    from_dict(mutated(changes))


@pytest.mark.parametrize(
    "changes",
    [
        {"execution.backend": "pytorch", "execution.device": "cuda"},
        {"execution.input_dtype": "bfloat16"},
        {"search.method": "structured_population"},
    ],
)
def test_valid_but_possibly_unsupported_still_parses(changes):
    from_dict(mutated(changes))


def test_round_trip():
    spec = load_specification(EXAMPLE)
    again = parse_specification(spec.to_yaml())
    assert again == spec
    assert again.to_dict() == spec.to_dict()


def test_round_trip_variants():
    for changes in (
        {"inputs.matrix.spectrum": {"type": "explicit", "values": [0.5] * 32 + [2.0**-20] * 32}},
        {"inputs.matrix.realized_constraints.condition_2": {"minimum": None, "maximum": 1e20}},
        {"accuracy.confirmation.stability_tolerance": 1e-30, "accuracy.threshold_factor": 2.5},
    ):
        spec = from_dict(mutated(changes))
        assert parse_specification(spec.to_yaml()) == spec


def test_size_one_matrix():
    spec = from_dict(
        mutated(
            {
                "inputs.matrix.shape": [1, 1],
                "inputs.matrix.spectrum": {"type": "geometric", "minimum": 2.0, "maximum": 2.0},
                "inputs.matrix.realized_constraints.condition_2": {"maximum": 2.0},
                "inputs.rhs.length": 1,
            }
        )
    )
    assert spec.inputs["matrix"].size == 1


# Invalid input: structure


def test_error_status():
    error = fails_at({"operation": "qr"}, "operation")
    assert error.status is SupportStatus.INVALID_SPECIFICATION


@pytest.mark.parametrize(
    ("changes", "path", "fragment"),
    [
        ({"extra": 1}, "<root>", "unknown keys: extra"),
        ({"execution.colour": "red"}, "execution", "unknown keys: colour"),
        (
            {"inputs.matrix.spectrum.values": [1.0]},
            "inputs.matrix.spectrum",
            "unknown keys: values",
        ),
        ({"schema_version": DELETE}, "schema_version", "required"),
        ({"schema_version": 2}, "schema_version", "unsupported"),
        ({"schema_version": True}, "schema_version", "integer"),
        ({"operation": "qr"}, "operation", "not one of"),
        ({"operation": 5}, "operation", "string"),
        ({"execution": DELETE}, "execution", "required"),
        ({"execution": [1, 2]}, "execution", "mapping"),
        ({"execution.backend": DELETE}, "execution.backend", "required"),
        ({"execution.backend": "jax"}, "execution.backend", "not one of"),
        ({"execution.device": "tpu"}, "execution.device", "not one of"),
        ({"execution.input_dtype": "float8"}, "execution.input_dtype", "not one of"),
        ({"execution.implementation": "solve"}, "execution.implementation", "dotted"),
        ({"execution.implementation": "numpy..solve"}, "execution.implementation", "dotted"),
        ({"execution.threads": 0}, "execution.threads", "at least 1"),
        ({"execution.threads": 2.0}, "execution.threads", "integer"),
        (
            {"execution.deterministic_policy": "always"},
            "execution.deterministic_policy",
            "not one of",
        ),
    ],
)
def test_structure_errors(changes, path, fragment):
    fails_at(changes, path, fragment)


# Invalid input: inputs


@pytest.mark.parametrize(
    ("changes", "path", "fragment"),
    [
        ({"inputs": {}}, "inputs", "needs exactly"),
        ({"inputs.rhs": DELETE}, "inputs", "needs exactly"),
        (
            {"inputs.extra": {"family": "bounded_vector", "length": 1, "minimum": 0, "maximum": 1}},
            "inputs",
            "needs exactly",
        ),
        ({"inputs.matrix.family": "sparse"}, "inputs.matrix.family", "not one of"),
        (
            {
                "inputs.matrix": {
                    "family": "bounded_vector",
                    "length": 64,
                    "minimum": 0,
                    "maximum": 1,
                }
            },
            "inputs.matrix",
            "square matrix",
        ),
        ({"inputs.rhs": copy.deepcopy(BASE["inputs"]["matrix"])}, "inputs.rhs", "vector"),
        ({"inputs.matrix.shape": [64, 32]}, "inputs.matrix.shape", "square"),
        ({"inputs.matrix.shape": [0, 0]}, "inputs.matrix.shape", "positive"),
        ({"inputs.matrix.shape": [64]}, "inputs.matrix.shape", "expected [n, n]"),
        ({"inputs.matrix.shape": [64.0, 64.0]}, "inputs.matrix.shape", "expected [n, n]"),
        ({"inputs.matrix.shape": [True, True]}, "inputs.matrix.shape", "expected [n, n]"),
        ({"inputs.matrix.shape": 64}, "inputs.matrix.shape", "expected [n, n]"),
        ({"inputs.rhs.length": 32}, "inputs.rhs.length", "must equal matrix size 64"),
        ({"inputs.rhs.length": 0}, "inputs.rhs.length", "at least 1"),
        ({"inputs.rhs.minimum": 2.0}, "inputs.rhs.maximum", "at least minimum"),
        ({"inputs.rhs.distribution": "gaussian"}, "inputs.rhs.distribution", "not one of"),
        ({"inputs.matrix.spectrum.type": "random"}, "inputs.matrix.spectrum.type", "not one of"),
        ({"inputs.matrix.spectrum.minimum": 0.0}, "inputs.matrix.spectrum.minimum", "positive"),
        ({"inputs.matrix.spectrum.minimum": -1.0}, "inputs.matrix.spectrum.minimum", "positive"),
        (
            {"inputs.matrix.spectrum.maximum": 0.5},
            "inputs.matrix.spectrum.maximum",
            "at least minimum",
        ),
        ({"inputs.matrix.spectrum.maximum": DELETE}, "inputs.matrix.spectrum.maximum", "required"),
        (
            {"inputs.matrix.spectrum": {"type": "explicit", "values": [1.0] * 63}},
            "inputs.matrix.spectrum.values",
            "expected 64",
        ),
        (
            {"inputs.matrix.spectrum": {"type": "explicit", "values": [1.0] * 63 + [0.0]}},
            "inputs.matrix.spectrum.values",
            "positive",
        ),
        (
            {"inputs.matrix.spectrum": {"type": "explicit", "values": [1.0] * 63 + ["x"]}},
            "inputs.matrix.spectrum.values[63]",
            "number",
        ),
        (
            {"inputs.matrix.spectrum": {"type": "explicit", "values": 1.0}},
            "inputs.matrix.spectrum.values",
            "list",
        ),
        (
            {"inputs.matrix.spectrum": {"type": "explicit", "values": [1.0] * 64, "minimum": 1.0}},
            "inputs.matrix.spectrum",
            "unknown keys: minimum",
        ),
        (
            {"inputs.matrix.realized_constraints.positive_definite": False},
            "inputs.matrix.realized_constraints.positive_definite",
            "requires true",
        ),
        (
            {"inputs.matrix.realized_constraints.positive_definite": "yes please"},
            "inputs.matrix.realized_constraints.positive_definite",
            "true or false",
        ),
        (
            {"inputs.matrix.realized_constraints.condition_2": {}},
            "inputs.matrix.realized_constraints.condition_2",
            "needs minimum or maximum",
        ),
        (
            {"inputs.matrix.realized_constraints.condition_2.minimum": 0.5},
            "inputs.matrix.realized_constraints.condition_2.minimum",
            "at least 1.0",
        ),
        (
            {"inputs.matrix.realized_constraints.condition_2.maximum": 10.0},
            "inputs.matrix.realized_constraints.condition_2.maximum",
            "at least minimum",
        ),
        (
            {"inputs.matrix.realized_constraints.rank": 3},
            "inputs.matrix.realized_constraints",
            "unknown keys: rank",
        ),
    ],
)
def test_input_errors(changes, path, fragment):
    fails_at(changes, path, fragment)


def test_size_one_needs_equal_bounds():
    fails_at(
        {
            "inputs.matrix.shape": [1, 1],
            "inputs.rhs.length": 1,
        },
        "inputs.matrix.spectrum",
        "size 1",
    )


@pytest.mark.parametrize(
    ("changes", "path"),
    [
        (
            {"execution.input_dtype": "float16", "inputs.matrix.spectrum.maximum": 70000.0},
            "inputs.matrix.spectrum",
        ),
        ({"execution.input_dtype": "float16", "inputs.rhs.minimum": -1e5}, "inputs.rhs"),
        ({"execution.input_dtype": "float32", "inputs.rhs.maximum": 1e39}, "inputs.rhs"),
    ],
)
def test_bounds_must_fit_dtype(changes, path):
    fails_at(changes, path, "exceed")


def test_bounds_at_dtype_maximum_allowed():
    from_dict(mutated({"execution.input_dtype": "float16", "inputs.rhs.maximum": 65504.0}))


# Invalid input: numbers


@pytest.mark.parametrize(
    ("value", "fragment"),
    [
        ("1e-6", "write 1.0e-6"),
        ("abc", "expected a number"),
        (True, "expected a number"),
        ([1.0], "expected a number"),
        (float("inf"), "finite"),
        (float("nan"), "finite"),
    ],
)
def test_number_errors(value, fragment):
    fails_at({"inputs.rhs.maximum": value}, "inputs.rhs.maximum", fragment)


def test_integer_given_for_float_is_accepted():
    spec = from_dict(mutated({"inputs.rhs.maximum": 2}))
    assert spec.inputs["rhs"].maximum == 2.0
    assert isinstance(spec.inputs["rhs"].maximum, float)


# Invalid input: accuracy and search


@pytest.mark.parametrize(
    ("changes", "path", "fragment"),
    [
        ({"accuracy.metric": "ulp"}, "accuracy.metric", "not one of"),
        ({"accuracy.norm": "2"}, "accuracy.norm", "not one of"),
        ({"accuracy.screening_reference": "float32"}, "accuracy.screening_reference", "not one of"),
        ({"accuracy.threshold_factor": 0}, "accuracy.threshold_factor", "positive"),
        (
            {"accuracy.confirmation.method": "interval"},
            "accuracy.confirmation.method",
            "not one of",
        ),
        (
            {"accuracy.confirmation.maximum_decimal_digits": 40},
            "accuracy.confirmation.maximum_decimal_digits",
            "at least initial",
        ),
        (
            {"accuracy.confirmation.stability_tolerance": 0.0},
            "accuracy.confirmation.stability_tolerance",
            "(0, 1)",
        ),
        (
            {"accuracy.confirmation.stability_tolerance": 1.0},
            "accuracy.confirmation.stability_tolerance",
            "(0, 1)",
        ),
        ({"search.seed": DELETE}, "search.seed", "required"),
        ({"search.seed": -1}, "search.seed", "at least 0"),
        ({"search.seed": 1.5}, "search.seed", "integer"),
        ({"search.method": "annealing"}, "search.method", "not one of"),
        ({"search.budget": {}}, "search.budget", "needs wall_seconds or evaluations"),
        ({"search.budget": DELETE}, "search.budget", "required"),
        ({"search.budget.wall_seconds": 0}, "search.budget.wall_seconds", "positive"),
        ({"search.budget.evaluations": 0}, "search.budget.evaluations", "at least 1"),
        ({"search.archive.maximum_cases": 0}, "search.archive.maximum_cases", "at least 1"),
        ({"output.directory": 3}, "output.directory", "string"),
        ({"output.format": "zip"}, "output", "unknown keys: format"),
    ],
)
def test_accuracy_and_search_errors(changes, path, fragment):
    fails_at(changes, path, fragment)


# YAML layer


def test_duplicate_key_rejected():
    text = EXAMPLE.read_text(encoding="utf-8").replace(
        "operation: linear_solve", "operation: linear_solve\noperation: linear_solve"
    )
    with pytest.raises(SpecificationError) as info:
        parse_specification(text)
    assert "duplicate key 'operation'" in str(info.value)
    assert info.value.path == "line 3"


def test_nested_duplicate_key_rejected():
    text = EXAMPLE.read_text(encoding="utf-8").replace("seed: 11", "seed: 11\n  seed: 12")
    with pytest.raises(SpecificationError, match="duplicate key 'seed'"):
        parse_specification(text)


@pytest.mark.parametrize(
    ("text", "path"),
    [
        ("", "<root>"),
        ("- 1\n- 2\n", "<root>"),
        ("schema_version: [1\n", "<yaml>"),
        ("1: a\n", "<root>"),
        ("? [a, b]\n: 1\n", "line 1"),
        ("base: &b {x: 1}\nother:\n  <<: *b\n", "<yaml>"),
    ],
)
def test_yaml_level_errors(text, path):
    with pytest.raises(SpecificationError) as info:
        parse_specification(text)
    assert info.value.path == path, info.value


def test_unsafe_tags_rejected():
    with pytest.raises(SpecificationError) as info:
        parse_specification("x: !!python/object/apply:os.system ['echo hi']\n")
    assert info.value.path == "<yaml>"


def test_load_from_file(tmp_path):
    path = tmp_path / "campaign.yaml"
    path.write_text(EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    assert load_specification(path) == load_specification(EXAMPLE)
