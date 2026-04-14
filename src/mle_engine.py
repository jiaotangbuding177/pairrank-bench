"""
MLE engine for PairRank-Bench v2.

Responsibilities:
- model registry
- latest per-dimension beta snapshot
- dimension-level am-MLE solving
- score retrieval for scheduler / leaderboard
"""
import json
import logging
from typing import Dict, List, Optional

from database_manager import DatabaseManager
from match_storage import MatchStorage
from mle_solver import MLESolver
from models import DimensionScore

logger = logging.getLogger(__name__)


class MLEEngine:
    def __init__(
        self,
        db_manager: DatabaseManager,
        match_storage: MatchStorage,
        solver: Optional[MLESolver] = None,
    ):
        self.db_manager = db_manager
        self.match_storage = match_storage
        self.solver = solver or MLESolver()

    def register_model(self, model_name: str) -> bool:
        try:
            query = "INSERT OR IGNORE INTO models (model_name) VALUES (?)"
            self.db_manager.execute_update(query, (model_name,))
            return True
        except Exception as exc:
            logger.error("Failed to register model %s: %s", model_name, exc)
            return False

    def register_models(self, model_names: List[str]) -> bool:
        success = True
        for model_name in model_names:
            success = self.register_model(model_name) and success
        return success

    def get_registered_models(self) -> List[str]:
        rows = self.db_manager.execute_query(
            "SELECT model_name FROM models ORDER BY model_name ASC"
        )
        return [row["model_name"] for row in rows]

    def get_latest_scores(self, dimension: str) -> Dict[str, float]:
        rows = self.db_manager.execute_query(
            """
            SELECT model_scores_json
            FROM mle_solve_history
            WHERE dimension = ?
            ORDER BY created_at DESC, solve_id DESC
            LIMIT 1
            """,
            (dimension,),
        )
        if not rows:
            return {}
        payload = json.loads(rows[0]["model_scores_json"])
        return {model_name: float(beta) for model_name, beta in payload.items()}

    def get_models_by_dimension(self, dimension: str) -> List[DimensionScore]:
        registered_models = self.get_registered_models()
        latest_scores = self.get_latest_scores(dimension)
        dimension_records = self.match_storage.get_dimension_records(dimension=dimension)

        stats: Dict[str, Dict[str, int]] = {
            model_name: {"match_count": 0, "win_count": 0, "loss_count": 0, "tie_count": 0}
            for model_name in registered_models
        }

        for record in dimension_records:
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
                beta=float(latest_scores.get(model_name, 0.0)),
                match_count=stats[model_name]["match_count"],
                win_count=stats[model_name]["win_count"],
                loss_count=stats[model_name]["loss_count"],
                tie_count=stats[model_name]["tie_count"],
            )
            for model_name in sorted(stats.keys())
        ]
        profiles.sort(key=lambda profile: profile.beta, reverse=True)
        return profiles

    def solve_dimension(self, dimension: str) -> Dict[str, float]:
        match_records = self.match_storage.get_dimension_records(
            dimension=dimension,
            only_mle=True,
        )
        model_names = self.get_registered_models()
        metadata = self.solver.solve(
            match_records=match_records,
            model_names=model_names,
            return_metadata=True,
        )

        validation = self.solver.validate_solution(
            metadata["beta_dict"],
            match_records,
            gamma=float(metadata.get("gamma", 0.0)),
        )

        self.db_manager.execute_update(
            """
            INSERT INTO mle_solve_history (
                dimension, model_scores_json, match_count,
                convergence_status, log_likelihood, solve_time, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dimension,
                json.dumps(metadata["beta_dict"], ensure_ascii=False),
                len(match_records),
                "converged" if metadata["converged"] else "not_converged",
                metadata["log_likelihood"],
                metadata["solve_time"],
                json.dumps(
                    {
                        "message": str(metadata["message"]),
                        "validation": validation,
                        "sample_count": metadata["sample_count"],
                        "position_bias_gamma": metadata.get("gamma", 0.0),
                    },
                    ensure_ascii=False,
                ),
            ),
        )

        return metadata["beta_dict"]

    def solve_dimensions(self, dimensions: List[str]) -> Dict[str, Dict[str, float]]:
        return {
            dimension: self.solve_dimension(dimension)
            for dimension in dimensions
        }
