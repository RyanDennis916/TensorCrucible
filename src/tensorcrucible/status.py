"""Status vocabulary. Values are part of the artifact schema."""

from __future__ import annotations

from enum import StrEnum


class SupportStatus(StrEnum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    INVALID_SPECIFICATION = "invalid_specification"
    CONSTRUCTION_FAILED = "construction_failed"
    FEASIBILITY_UNKNOWN = "feasibility_unknown"
    PROVEN_INFEASIBLE = "proven_infeasible"


class Stage(StrEnum):
    PROPOSED = "proposed"
    REALIZED = "realized"
    VALIDATED = "validated"
    SCREENED = "screened"
    CONFIRMED = "confirmed"
    REPLAYED = "replayed"
    REDUCED = "reduced"
    REJECTED = "rejected"


class CaseCategory(StrEnum):
    CONFIRMED_CONTRACT_VIOLATION = "confirmed_contract_violation"
    ACCURACY_STRESS_CASE = "accuracy_stress_case"
    BACKEND_DISAGREEMENT = "backend_disagreement"
    INVALID_REALIZED_INPUT = "invalid_realized_input"
    REFERENCE_UNRESOLVED = "reference_unresolved"
    UNSUPPORTED_CONFIGURATION = "unsupported_configuration"
    NONDETERMINISTIC_CASE = "nondeterministic_case"
    EXPECTED_EXCEPTIONAL_CASE = "expected_exceptional_case"
    INFRASTRUCTURE_FAILURE = "infrastructure_failure"


class ReferenceLevel(StrEnum):
    SCREENING = "screening"
    CONFIRMATION = "confirmation"
    INDEPENDENT = "independent"
    CERTIFIED = "certified"


class Evidence(StrEnum):
    ESTIMATED = "estimated"
    VERIFIED = "verified"


class InvalidTransition(ValueError):
    pass


_TRANSITIONS: dict[Stage, frozenset[Stage]] = {
    Stage.PROPOSED: frozenset({Stage.REALIZED, Stage.REJECTED}),
    Stage.REALIZED: frozenset({Stage.VALIDATED, Stage.REJECTED}),
    Stage.VALIDATED: frozenset({Stage.SCREENED, Stage.REJECTED}),
    Stage.SCREENED: frozenset({Stage.CONFIRMED, Stage.REJECTED}),
    Stage.CONFIRMED: frozenset({Stage.REPLAYED}),
    Stage.REPLAYED: frozenset({Stage.REDUCED}),
    Stage.REDUCED: frozenset(),
    Stage.REJECTED: frozenset(),
}


def allowed_transitions(current: Stage | str) -> frozenset[Stage]:
    return _TRANSITIONS[Stage(current)]


def advance(current: Stage | str, target: Stage | str, reason: str | None = None) -> Stage:
    """Return target if the move is allowed. Rejection requires a reason."""
    current, target = Stage(current), Stage(target)
    if target not in _TRANSITIONS[current]:
        raise InvalidTransition(f"{current} -> {target} not allowed")
    if target is Stage.REJECTED and not (reason and reason.strip()):
        raise InvalidTransition("rejection requires a reason")
    return target
