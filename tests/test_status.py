import json

import pytest

from tensorcrucible.status import (
    CaseCategory,
    Evidence,
    InvalidTransition,
    ReferenceLevel,
    Stage,
    SupportStatus,
    advance,
    allowed_transitions,
)

ENUMS = [SupportStatus, Stage, CaseCategory, ReferenceLevel, Evidence]

ALLOWED = {
    (Stage.PROPOSED, Stage.REALIZED),
    (Stage.PROPOSED, Stage.REJECTED),
    (Stage.REALIZED, Stage.VALIDATED),
    (Stage.REALIZED, Stage.REJECTED),
    (Stage.VALIDATED, Stage.SCREENED),
    (Stage.VALIDATED, Stage.REJECTED),
    (Stage.SCREENED, Stage.CONFIRMED),
    (Stage.SCREENED, Stage.REJECTED),
    (Stage.CONFIRMED, Stage.REPLAYED),
    (Stage.REPLAYED, Stage.REDUCED),
}


@pytest.mark.parametrize("enum", ENUMS)
def test_values_unique_snake_case(enum):
    values = [m.value for m in enum]
    assert len(values) == len(set(values))
    for v in values:
        assert v == v.lower() and " " not in v and "-" not in v


@pytest.mark.parametrize("enum", ENUMS)
def test_json_round_trip(enum):
    for member in enum:
        assert enum(json.loads(json.dumps(member))) is member


def test_case_category_count():
    assert len(CaseCategory) == 9


@pytest.mark.parametrize("current", list(Stage))
@pytest.mark.parametrize("target", list(Stage))
def test_transitions(current, target):
    if (current, target) in ALLOWED:
        reason = "failed validation" if target is Stage.REJECTED else None
        assert advance(current, target, reason) is target
        assert target in allowed_transitions(current)
    else:
        with pytest.raises(InvalidTransition):
            advance(current, target, "reason")


@pytest.mark.parametrize("reason", [None, "", "   "])
def test_rejection_requires_reason(reason):
    with pytest.raises(InvalidTransition):
        advance(Stage.REALIZED, Stage.REJECTED, reason)


def test_plain_strings_get_same_checks():
    assert advance("realized", "validated") is Stage.VALIDATED
    assert allowed_transitions("screened") == allowed_transitions(Stage.SCREENED)
    with pytest.raises(InvalidTransition):
        advance("realized", "rejected")
    with pytest.raises(InvalidTransition):
        advance("proposed", "confirmed", "reason")
    with pytest.raises(ValueError):
        advance("proposed", "unknown_stage")
