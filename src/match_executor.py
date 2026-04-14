"""
Match execution pipeline for PairRank-Bench v2.

Pipeline:
1. generate two responses
2. run bidirectional critic
3. convert high-entropy / inconsistent cases into ties
4. persist multi-dimension match history
"""
import logging
from typing import Dict, Optional

from critic_evaluator import CriticEvaluator
from match_storage import MatchStorage
from models import MatchOutcome, MatchResult, Response, ScheduledMatch
from response_generator import ResponseGenerator

logger = logging.getLogger(__name__)


class MatchExecutor:
    def __init__(
        self,
        response_generators: Dict[str, ResponseGenerator],
        critic_evaluator: CriticEvaluator,
        match_storage: MatchStorage,
        entropy_threshold: float = 0.65,
        win_probability_threshold: float = 0.60,
    ):
        self.response_generators = response_generators
        self.critic_evaluator = critic_evaluator
        self.match_storage = match_storage
        self.entropy_threshold = entropy_threshold
        self.win_probability_threshold = win_probability_threshold

    def execute_match(self, scheduled_match: ScheduledMatch) -> Optional[MatchResult]:
        response_a = self._generate_response(
            scheduled_match.model_a,
            scheduled_match.query.text,
            scheduled_match.query.query_id,
        )
        response_b = self._generate_response(
            scheduled_match.model_b,
            scheduled_match.query.text,
            scheduled_match.query.query_id,
        )
        if response_a is None or response_b is None:
            return None

        bidirectional = self.critic_evaluator.evaluate_pair_bidirectional(
            query=scheduled_match.query.text,
            response_a=response_a.content,
            response_b=response_b.content,
            capability=scheduled_match.sampled_dimension,
            domain1=scheduled_match.query.domain1,
            domain2=scheduled_match.query.domain2,
        )
        if bidirectional is None:
            logger.error("Bidirectional critic failed for match %s", scheduled_match.match_id)
            return None

        outcome, final_winner, used_for_mle, reason = self._decide_outcome(bidirectional)
        match_result = MatchResult(
            match_id=scheduled_match.match_id,
            model_a=scheduled_match.model_a,
            model_b=scheduled_match.model_b,
            query=scheduled_match.query,
            sampled_dimension=scheduled_match.sampled_dimension,
            response_a=response_a,
            response_b=response_b,
            judgment_ab=bidirectional["judgment_ab"],
            judgment_ba=bidirectional["judgment_ba"],
            outcome=outcome,
            final_winner=final_winner,
            final_preference_prob=bidirectional["final_preference_prob"],
            final_confidence=bidirectional["final_confidence"],
            entropy=bidirectional["entropy"],
            confidence_weight=bidirectional["confidence_weight"],
            is_consistent=bidirectional["is_consistent"],
            active_dimensions=list(scheduled_match.query.capability_mask),
            used_for_mle=used_for_mle,
            decision_reason=reason,
        )

        if not self.match_storage.save(match_result):
            logger.error("Failed to save match %s", scheduled_match.match_id)
            return None

        return match_result

    def _generate_response(
        self,
        model_name: str,
        query: str,
        query_id: int,
    ) -> Optional[Response]:
        generator = self.response_generators.get(model_name)
        if generator is None:
            logger.error("No response generator configured for %s", model_name)
            return None
        response = generator.generate(query=query, model_name=model_name, query_id=query_id)
        if response is not None:
            generator.save_response(response, model_name)
        return response

    def _decide_outcome(self, bidirectional_result: Dict) -> tuple:
        if not bidirectional_result["is_consistent"]:
            used_for_mle = bool(bidirectional_result.get("has_decisive_observation", False))
            return MatchOutcome.TIE, "TIE", used_for_mle, "inconsistent_bidirectional_judgment"

        final_winner = bidirectional_result.get("final_winner")
        if final_winner == "A":
            return MatchOutcome.MODEL_A_WIN, "A", True, "critic_consensus_a"
        if final_winner == "B":
            return MatchOutcome.MODEL_B_WIN, "B", True, "critic_consensus_b"

        final_probability = bidirectional_result["final_preference_prob"]
        if final_probability >= self.win_probability_threshold:
            return MatchOutcome.MODEL_A_WIN, "A", True, "critic_consensus_a"
        if final_probability <= (1.0 - self.win_probability_threshold):
            return MatchOutcome.MODEL_B_WIN, "B", True, "critic_consensus_b"
        if bidirectional_result["entropy"] >= self.entropy_threshold:
            used_for_mle = bool(bidirectional_result.get("has_decisive_observation", False))
            return MatchOutcome.TIE, "TIE", used_for_mle, "high_entropy_tie"
        used_for_mle = bool(bidirectional_result.get("has_decisive_observation", False))
        return MatchOutcome.TIE, "TIE", used_for_mle, "low_margin_tie"
