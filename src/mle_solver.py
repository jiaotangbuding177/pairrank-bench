"""
Position-aware Bradley-Terry / am-MLE solver used by PairRank-Bench v2.
"""
import logging
import time
from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import minimize

logger = logging.getLogger(__name__)


class MLESolver:
    """Batch Bradley-Terry solver with weighted match history and position bias."""

    def __init__(self):
        logger.info("MLESolver initialized")

    def solve(
        self,
        match_records: List[Dict],
        model_names: List[str],
        initial_beta: Optional[np.ndarray] = None,
        method: str = "L-BFGS-B",
        max_iter: int = 1000,
        return_metadata: bool = False,
    ):
        if len(model_names) < 2:
            beta_dict = {name: 0.0 for name in model_names}
            metadata = {
                "beta_dict": beta_dict,
                "gamma": 0.0,
                "converged": True,
                "log_likelihood": 0.0,
                "solve_time": 0.0,
                "message": "insufficient_models",
                "sample_count": 0,
            }
            return metadata if return_metadata else beta_dict

        filtered_records = [
            record for record in match_records
            if record.get("raw_winner") in {"A", "B"}
            and record.get("model_pos1")
            and record.get("model_pos2")
            and record.get("model_pos1") != record.get("model_pos2")
        ]

        if not filtered_records:
            beta_dict = {name: 0.0 for name in model_names}
            metadata = {
                "beta_dict": beta_dict,
                "gamma": 0.0,
                "converged": True,
                "log_likelihood": 0.0,
                "solve_time": 0.0,
                "message": "no_usable_matches",
                "sample_count": 0,
            }
            return metadata if return_metadata else beta_dict

        start_time = time.time()
        model_to_idx = {name: idx for idx, name in enumerate(model_names)}
        n_models = len(model_names)
        observations = []
        for record in filtered_records:
            model_pos1 = record["model_pos1"]
            model_pos2 = record["model_pos2"]
            raw_winner = record["raw_winner"]
            if model_pos1 not in model_to_idx or model_pos2 not in model_to_idx:
                continue
            observations.append(
                (
                    model_to_idx[model_pos1],
                    model_to_idx[model_pos2],
                    1.0 if raw_winner == "A" else 0.0,
                    max(float(record.get("weight", 1.0)), 0.0),
                )
            )

        if not observations:
            beta_dict = {name: 0.0 for name in model_names}
            metadata = {
                "beta_dict": beta_dict,
                "gamma": 0.0,
                "converged": True,
                "log_likelihood": 0.0,
                "solve_time": 0.0,
                "message": "no_indexed_matches",
                "sample_count": 0,
            }
            return metadata if return_metadata else beta_dict

        param_init = (
            np.zeros(n_models + 1, dtype=float)
            if initial_beta is None
            else np.concatenate([np.asarray(initial_beta, dtype=float), np.array([0.0], dtype=float)])
        )

        def log_sigmoid(delta: float) -> float:
            if delta >= 0:
                return -np.log1p(np.exp(-delta))
            return delta - np.log1p(np.exp(delta))

        def objective(params: np.ndarray) -> float:
            beta = params[:n_models]
            gamma = params[-1]
            log_likelihood = 0.0
            for pos1_idx, pos2_idx, pos1_win, weight in observations:
                if weight == 0.0:
                    continue
                delta = beta[pos1_idx] - beta[pos2_idx] + gamma
                log_likelihood += weight * (
                    log_sigmoid(delta) if pos1_win == 1.0 else log_sigmoid(-delta)
                )
            return -log_likelihood

        def gradient(params: np.ndarray) -> np.ndarray:
            beta = params[:n_models]
            gamma = params[-1]
            grad = np.zeros(n_models + 1, dtype=float)
            for pos1_idx, pos2_idx, pos1_win, weight in observations:
                if weight == 0.0:
                    continue
                delta = beta[pos1_idx] - beta[pos2_idx] + gamma
                p_pos1 = 1.0 / (1.0 + np.exp(-delta))
                error = weight * (pos1_win - p_pos1)
                grad[pos1_idx] += error
                grad[pos2_idx] -= error
                grad[-1] += error
            return -grad

        result = minimize(
            objective,
            param_init,
            method=method,
            jac=gradient,
            options={"maxiter": max_iter},
        )

        beta = result.x[:n_models] - np.mean(result.x[:n_models])
        gamma = float(result.x[-1])
        beta_dict = {model_names[index]: float(beta[index]) for index in range(n_models)}
        solve_time = time.time() - start_time

        metadata = {
            "beta_dict": beta_dict,
            "gamma": gamma,
            "converged": bool(result.success),
            "log_likelihood": float(-result.fun),
            "solve_time": solve_time,
            "message": result.message,
            "sample_count": len(observations),
        }

        logger.info(
            "Position-aware MLE solved: models=%s, observations=%s, converged=%s, gamma=%.4f, ll=%.4f, time=%.3fs",
            len(model_names),
            len(observations),
            result.success,
            gamma,
            metadata["log_likelihood"],
            solve_time,
        )
        return metadata if return_metadata else beta_dict

    def beta_to_display_score(
        self,
        beta_dict: Dict[str, float],
        center: float = 0.0,
        scale: float = 100.0,
    ) -> Dict[str, float]:
        return {
            model_name: center + scale * beta
            for model_name, beta in beta_dict.items()
        }

    def calculate_win_probability(self, beta_i: float, beta_j: float, gamma: float = 0.0) -> float:
        delta = beta_i - beta_j + gamma
        return 1.0 / (1.0 + np.exp(-delta))

    def validate_solution(
        self,
        beta_dict: Dict[str, float],
        match_records: List[Dict],
        gamma: float = 0.0,
    ) -> Dict[str, float]:
        filtered_records = [
            record for record in match_records
            if record.get("raw_winner") in {"A", "B"}
            and record.get("model_pos1") in beta_dict
            and record.get("model_pos2") in beta_dict
        ]

        if not filtered_records:
            return {"mae": 0.0, "rmse": 0.0, "sample_count": 0}

        errors = []
        for record in filtered_records:
            predicted = self.calculate_win_probability(
                beta_dict[record["model_pos1"]],
                beta_dict[record["model_pos2"]],
                gamma=gamma,
            )
            target = 1.0 if record["raw_winner"] == "A" else 0.0
            errors.append(abs(predicted - target))

        mae = float(np.mean(errors))
        rmse = float(np.sqrt(np.mean(np.square(errors))))
        return {
            "mae": mae,
            "rmse": rmse,
            "sample_count": len(errors),
        }
