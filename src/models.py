"""
PairRank-Bench v2 core data models.

The v2 pipeline uses:
- WritingBench raw queries as the text source
- 9-dimension meta capabilities as the only capability system
- bidirectional critic judgments
- weighted Bradley-Terry / am-MLE ranking
"""
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional


@dataclass
class Query:
    """Unified query model for the v2 annotated protocol."""

    query_id: int
    text: str
    capability_mask: List[str]
    domain_tags: List[str]
    language_tags: List[str]
    annotations: List[Dict[str, Any]] = field(default_factory=list)
    needs_review: bool = False
    review_reason: str = ""
    domain1: Optional[str] = None
    domain2: Optional[str] = None
    lang: Optional[str] = None
    checklist: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self):
        if not isinstance(self.capability_mask, list) or not self.capability_mask:
            raise ValueError("capability_mask must be a non-empty list")
        if not isinstance(self.domain_tags, list):
            raise ValueError("domain_tags must be a list")
        if not isinstance(self.language_tags, list):
            raise ValueError("language_tags must be a list")
        if not self.text:
            raise ValueError("text cannot be empty")

    @property
    def index(self) -> int:
        """Backward-compatible alias for legacy code paths."""
        return self.query_id

    @property
    def query(self) -> str:
        """Backward-compatible alias for legacy code paths."""
        return self.text


@dataclass
class Response:
    """Model response for a single query."""

    model_name: str
    query_id: int
    content: str
    generation_time: float
    timestamp: datetime = field(default_factory=datetime.now)
    generation_config: Optional[Dict[str, Any]] = None


@dataclass
class PairwiseJudgment:
    """Single critic comparison output."""

    preference_prob: float
    score_a: Optional[float] = None
    score_b: Optional[float] = None
    rubric: List[Dict[str, Any]] = field(default_factory=list)
    criterion_assessments: List[Dict[str, Any]] = field(default_factory=list)
    pointwise_evaluation: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    feature_alignment: List[Dict[str, Any]] = field(default_factory=list)
    penalty_assessment: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    defect_labels_a: List[str] = field(default_factory=list)
    defect_labels_b: List[str] = field(default_factory=list)
    reasoning: str = ""
    confidence: Optional[float] = None
    winner: Optional[str] = None
    tie_type: Optional[str] = None
    insufficient_info: bool = False

    def __post_init__(self):
        if not (0.0 <= self.preference_prob <= 1.0):
            raise ValueError("preference_prob must be between 0 and 1")
        if self.confidence is not None and not (0.0 <= self.confidence <= 1.0):
            raise ValueError("confidence must be between 0 and 1")


class MatchOutcome(Enum):
    MODEL_A_WIN = "a_win"
    MODEL_B_WIN = "b_win"
    TIE = "tie"


@dataclass
class EloOutcome:
    """Legacy compatibility helper kept to avoid import breakage."""

    score_a: float
    score_b: float

    @classmethod
    def from_discrete(cls, outcome: MatchOutcome) -> "EloOutcome":
        if outcome == MatchOutcome.MODEL_A_WIN:
            return cls(1.0, 0.0)
        if outcome == MatchOutcome.MODEL_B_WIN:
            return cls(0.0, 1.0)
        return cls(0.5, 0.5)


@dataclass
class ModelInfo:
    """Legacy compatibility helper kept for transitional modules."""

    name: str
    elo: float
    match_count: int
    win_count: int = 0
    loss_count: int = 0
    tie_count: int = 0


@dataclass
class ScheduledMatch:
    """A scheduled comparison sampled from a target dimension."""

    match_id: str
    model_a: str
    model_b: str
    query: Query
    sampled_dimension: str
    priority_score: float

    @property
    def capability(self) -> str:
        """Backward-compatible alias for logs and legacy scripts."""
        return self.sampled_dimension


@dataclass
class MatchResult:
    """Persistable output of a fully executed v2 match."""

    match_id: str
    model_a: str
    model_b: str
    query: Query
    sampled_dimension: str
    response_a: Response
    response_b: Response
    judgment_ab: PairwiseJudgment
    judgment_ba: PairwiseJudgment
    outcome: MatchOutcome
    final_winner: str
    final_preference_prob: float
    final_confidence: float
    entropy: float
    confidence_weight: float
    is_consistent: bool
    active_dimensions: List[str]
    used_for_mle: bool
    decision_reason: str
    timestamp: datetime = field(default_factory=datetime.now)

    @property
    def query_id(self) -> int:
        return self.query.query_id

    @property
    def capability(self) -> str:
        return self.sampled_dimension


@dataclass
class DimensionScore:
    """Current per-dimension model state derived from MLE history."""

    name: str
    beta: float
    match_count: int
    win_count: int = 0
    loss_count: int = 0
    tie_count: int = 0


@dataclass
class LeaderboardEntry:
    """Per-dimension ranking entry."""

    rank: int
    model_name: str
    beta_score: float
    match_count: int
    win_rate: float
    tie_rate: float
    confidence_level: str
    display_score: float = 0.0

    @property
    def elo_score(self) -> float:
        """Compatibility alias kept for legacy scripts."""
        return self.display_score if self.display_score else self.beta_score


@dataclass
class CapabilityLeaderboard:
    capability: str
    entries: List[LeaderboardEntry]
    last_updated: datetime = field(default_factory=datetime.now)
