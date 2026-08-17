from dataclasses import dataclass, field
from typing import TypeAlias


@dataclass
class Hypothesis:
    """A competing idea on the blackboard.

    ``score`` is a heuristic ordering weight, NOT a probability or a measure of
    correctness. It starts at a fixed 0.5 and is moved by hardcoded increments
    (reinforcement, contradiction, decay) defined by the active policy. Nothing
    in the current runtime compares a hypothesis against the task input, so the
    absolute value carries no meaning — only the relative ordering does, and even
    that reflects agent agreement rather than accuracy. Do not present it to end
    users as confidence.

    Replacing this with a measured fitness signal is Phase 1 of ROADMAP.md.

    ``novelty_score`` and ``anomaly_score`` are currently only set by policies
    that match on specific agent names, so they are zero for most task types
    (see ROADMAP.md Phase 3).
    """

    text: str
    source: str
    score: float = 0.5
    support: int = 1
    sources: list[str] = field(default_factory=list)
    opposition: int = 0
    critic_sources: list[str] = field(default_factory=list)
    trail_strength: float = 0.0
    novelty_score: float = 0.0
    anomaly_score: float = 0.0

    def __post_init__(self) -> None:
        if not self.sources:
            self.sources = [self.source]


@dataclass
class HypothesisSubmission:
    hypothesis: Hypothesis


@dataclass
class CritiqueSubmission:
    target_text: str
    source: str


Submission: TypeAlias = HypothesisSubmission | CritiqueSubmission
