"""
MLE-only leaderboard generation for PairRank-Bench v2.
"""
import logging
from datetime import datetime
from typing import Dict, List, Optional

from mle_engine import MLEEngine
from mle_solver import MLESolver
from models import CapabilityLeaderboard, DimensionScore, LeaderboardEntry

logger = logging.getLogger(__name__)


class LeaderboardGenerator:
    def __init__(self, mle_engine: MLEEngine):
        self.mle_engine = mle_engine
        self.solver = MLESolver()

    def _calculate_confidence_level(self, match_count: int) -> str:
        if match_count < 20:
            return "low"
        if match_count < 50:
            return "medium"
        return "high"

    def _build_entries_from_profiles(self, profiles: List[DimensionScore]) -> List[LeaderboardEntry]:
        display_scores = self.solver.beta_to_display_score(
            {profile.name: profile.beta for profile in profiles}
        )

        entries: List[LeaderboardEntry] = []
        for rank, profile in enumerate(profiles, start=1):
            total_matches = max(profile.match_count, 1)
            tie_rate = profile.tie_count / total_matches
            win_rate = profile.win_count / total_matches
            entries.append(
                LeaderboardEntry(
                    rank=rank,
                    model_name=profile.name,
                    beta_score=profile.beta,
                    match_count=profile.match_count,
                    win_rate=win_rate,
                    tie_rate=tie_rate,
                    confidence_level=self._calculate_confidence_level(profile.match_count),
                    display_score=display_scores.get(profile.name, profile.beta),
                )
            )
        return entries

    def _build_profiles_from_records(
        self,
        match_records: List[Dict],
        model_names: Optional[List[str]] = None,
    ) -> List[DimensionScore]:
        if not match_records:
            return []

        if model_names is None:
            model_names = sorted(
                {
                    str(record["model_a"])
                    for record in match_records
                }
                | {
                    str(record["model_b"])
                    for record in match_records
                }
            )

        beta_dict = self.solver.solve(match_records=match_records, model_names=model_names)
        stats: Dict[str, Dict[str, int]] = {
            model_name: {"match_count": 0, "win_count": 0, "loss_count": 0, "tie_count": 0}
            for model_name in model_names
        }

        for record in match_records:
            model_a = record["model_a"]
            model_b = record["model_b"]
            stats.setdefault(model_a, {"match_count": 0, "win_count": 0, "loss_count": 0, "tie_count": 0})
            stats.setdefault(model_b, {"match_count": 0, "win_count": 0, "loss_count": 0, "tie_count": 0})

            stats[model_a]["match_count"] += 1
            stats[model_b]["match_count"] += 1

            result = record["result"]
            if result == "a_win":
                stats[model_a]["win_count"] += 1
                stats[model_b]["loss_count"] += 1
            elif result == "b_win":
                stats[model_b]["win_count"] += 1
                stats[model_a]["loss_count"] += 1
            else:
                stats[model_a]["tie_count"] += 1
                stats[model_b]["tie_count"] += 1

        profiles = [
            DimensionScore(
                name=model_name,
                beta=float(beta_dict.get(model_name, 0.0)),
                match_count=stats[model_name]["match_count"],
                win_count=stats[model_name]["win_count"],
                loss_count=stats[model_name]["loss_count"],
                tie_count=stats[model_name]["tie_count"],
            )
            for model_name in model_names
            if stats[model_name]["match_count"] > 0
        ]
        profiles.sort(key=lambda profile: (profile.beta, profile.name), reverse=True)
        return profiles

    def generate_filtered_leaderboard(
        self,
        capability: str,
        match_records: List[Dict],
        model_names: Optional[List[str]] = None,
    ) -> CapabilityLeaderboard:
        profiles = self._build_profiles_from_records(
            match_records=match_records,
            model_names=model_names,
        )
        return CapabilityLeaderboard(
            capability=capability,
            entries=self._build_entries_from_profiles(profiles),
            last_updated=datetime.now(),
        )

    def generate_capability_leaderboard(
        self,
        capability: str,
        force_resolve: bool = True,
    ) -> CapabilityLeaderboard:
        if force_resolve:
            self.mle_engine.solve_dimension(capability)

        profiles = self.mle_engine.get_models_by_dimension(capability)
        return CapabilityLeaderboard(
            capability=capability,
            entries=self._build_entries_from_profiles(profiles),
            last_updated=datetime.now(),
        )
