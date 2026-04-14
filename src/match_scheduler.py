"""
Active proximity scheduler for PairRank-Bench v2.

Scheduling objective:
- prefer models with nearby MLE beta scores
- prefer models with fewer observed matches
- sample queries that activate the target dimension
"""
import logging
import random
import uuid
from typing import Dict, List, Optional, Tuple

from mle_engine import MLEEngine
from models import DimensionScore, Query, ScheduledMatch
from query_manager import QueryManager

logger = logging.getLogger(__name__)


class MatchScheduler:
    def __init__(
        self,
        mle_engine: MLEEngine,
        query_manager: QueryManager,
        query_reuse_balance: bool = True,
    ):
        self.mle_engine = mle_engine
        self.query_manager = query_manager
        self.query_reuse_balance = query_reuse_balance
        self.query_usage_count: Dict[str, Dict[int, int]] = {}

    def schedule_next_match(
        self,
        sampled_dimension: str,
        domain_tag: Optional[str] = None,
        language_tag: Optional[str] = None,
    ) -> Optional[ScheduledMatch]:
        models = self.mle_engine.get_models_by_dimension(sampled_dimension)
        if len(models) < 2:
            logger.warning("Not enough models to schedule %s", sampled_dimension)
            return None

        best_pair = self._pick_best_pair(models)
        if not best_pair:
            return None

        model_a, model_b, priority = best_pair
        query = self._select_query(sampled_dimension, model_a, model_b, domain_tag, language_tag)
        if query is None:
            logger.warning("No query available for %s", sampled_dimension)
            return None

        return ScheduledMatch(
            match_id=str(uuid.uuid4()),
            model_a=model_a.name,
            model_b=model_b.name,
            query=query,
            sampled_dimension=sampled_dimension,
            priority_score=priority,
        )

    def _pick_best_pair(
        self,
        models: List[DimensionScore],
    ) -> Optional[Tuple[DimensionScore, DimensionScore, float]]:
        candidates: List[Tuple[DimensionScore, DimensionScore, float]] = []
        for index, model_a in enumerate(models):
            for model_b in models[index + 1:]:
                proximity = 1.0 / (1.0 + abs(model_a.beta - model_b.beta))
                uncertainty = 1.0 / (1.0 + min(model_a.match_count, model_b.match_count))
                cold_start_bonus = 0.15 if min(model_a.match_count, model_b.match_count) == 0 else 0.0
                priority = 0.7 * proximity + 0.3 * uncertainty + cold_start_bonus
                candidates.append((model_a, model_b, priority))

        if not candidates:
            return None

        candidates.sort(key=lambda item: item[2], reverse=True)
        top_k = candidates[: min(5, len(candidates))]
        return random.choice(top_k)

    def _select_query(
        self,
        sampled_dimension: str,
        model_a: DimensionScore,
        model_b: DimensionScore,
        domain_tag: Optional[str],
        language_tag: Optional[str],
    ) -> Optional[Query]:
        available_queries = self.query_manager.get_queries(
            capability=sampled_dimension,
            domain_tag=domain_tag,
            language_tag=language_tag,
        )
        if not available_queries:
            return None

        if not self.query_reuse_balance:
            return random.choice(available_queries)

        usage = self.query_usage_count.setdefault(sampled_dimension, {})
        min_usage = min((usage.get(query.query_id, 0) for query in available_queries), default=0)
        candidates = [
            query for query in available_queries
            if usage.get(query.query_id, 0) == min_usage
        ]
        chosen = random.choice(candidates)
        usage[chosen.query_id] = usage.get(chosen.query_id, 0) + 1

        logger.debug(
            "Scheduled query %s for %s vs %s on %s",
            chosen.query_id,
            model_a.name,
            model_b.name,
            sampled_dimension,
        )
        return chosen

